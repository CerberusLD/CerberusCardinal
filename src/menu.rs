//! Menu inicial de `cardinal`: chatear con un modelo, iniciar el servidor de
//! inferencia local en segundo plano, o detener modelos cargados (servidores de
//! Cardinal y modelos que Ollama tenga en memoria).

use crate::json::Json;
use crate::ollama;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// Lo que el usuario eligio para lanzar despues del menu.
pub enum Choice {
    Agent(String),
    /// chat rapido: ultimo modelo con su ultima configuracion, sin preguntas
    Quick(String),
    Exit,
}

fn cache_dir() -> PathBuf {
    let base = std::env::var("XDG_CACHE_HOME").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/tmp".into())).join(".cache"));
    base.join("cardinal")
}

fn servers_dir() -> PathBuf {
    cache_dir().join("servers")
}

// ------------------------------------------------------------------ registro de servidores

pub struct Server {
    pub pid: i32,
    pub model: String,
    pub addr: String,
}

/// `cardinal serve` se registra al arrancar (el archivo se ignora si el proceso ya no existe).
pub fn register_server(model: &str, addr: &str) {
    let d = servers_dir();
    let _ = std::fs::create_dir_all(&d);
    let pid = std::process::id();
    let j = crate::json::obj(vec![("pid", (pid as usize).into()), ("model", model.into()), ("addr", addr.into())]);
    let _ = std::fs::write(d.join(format!("{pid}.json")), j.dump());
}

fn alive(pid: i32) -> bool {
    std::fs::read(format!("/proc/{pid}/cmdline")).is_ok_and(|c| String::from_utf8_lossy(&c).contains("serve"))
}

pub fn servers() -> Vec<Server> {
    let mut v = Vec::new();
    let Ok(rd) = std::fs::read_dir(servers_dir()) else { return v };
    for e in rd.flatten() {
        let p = e.path();
        let s = std::fs::read_to_string(&p).ok().and_then(|t| Json::parse(&t).ok()).and_then(|j| {
            Some(Server {
                pid: j.get("pid")?.num()? as i32,
                model: j.get("model")?.str()?.to_string(),
                addr: j.get("addr")?.str()?.to_string(),
            })
        });
        match s {
            Some(s) if alive(s.pid) => v.push(s),
            _ => {
                let _ = std::fs::remove_file(&p);
            }
        }
    }
    v.sort_by_key(|s| s.pid);
    v
}

// ------------------------------------------------------------------ Ollama

fn ollama_loaded() -> Vec<(String, u64)> {
    let host = std::env::var("OLLAMA_HOST").unwrap_or_else(|_| "127.0.0.1:11434".into());
    let host = host.trim_start_matches("http://").trim_end_matches('/').to_string();
    let out = std::process::Command::new("curl").args(["-s", "--max-time", "2", &format!("http://{host}/api/ps")]).output();
    let Ok(o) = out else { return Vec::new() };
    let Ok(j) = Json::parse(&String::from_utf8_lossy(&o.stdout)) else { return Vec::new() };
    j.get("models")
        .and_then(|m| m.arr())
        .unwrap_or(&[])
        .iter()
        .filter_map(|m| Some((m.get("name")?.str()?.to_string(), m.get("size_vram").and_then(|v| v.num()).unwrap_or(0.0) as u64)))
        .collect()
}

fn ollama_stop(name: &str) -> bool {
    std::process::Command::new("ollama")
        .args(["stop", name])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

// ------------------------------------------------------------------ interfaz

pub fn read_line(prompt: &str) -> Option<String> {
    eprint!("{prompt}");
    let _ = std::io::stderr().flush();
    let mut s = String::new();
    match std::io::stdin().lock().read_line(&mut s) {
        Ok(0) | Err(_) => None,
        Ok(_) => Some(s.trim().to_string()),
    }
}

pub fn last_model() -> Option<String> {
    let base = std::env::var("XDG_CONFIG_HOME").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".config"));
    std::fs::read_to_string(base.join("cardinal").join("model")).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

/// Lista los modelos y deja elegir uno (Enter = el ultimo usado).
pub fn pick_model(title: &str) -> Option<String> {
    let l = ollama::list();
    if l.is_empty() {
        eprintln!("\x1b[31mNo hay modelos.\x1b[0m Descarga uno con la opción «Descargar un modelo» o `cardinal pull qwen3:1.7b`.");
        return None;
    }
    let last = last_model();
    let def = last.as_ref().and_then(|m| l.iter().position(|(n, _)| n == m));
    eprintln!("\n\x1b[1m{title}\x1b[0m");
    for (i, (n, s)) in l.iter().enumerate() {
        let mark = if Some(i) == def { " \x1b[2m(ultimo usado)\x1b[0m" } else { "" };
        eprintln!("  \x1b[1;36m{:>2}\x1b[0m  {:<46} {:>6.2} GB{mark}", i + 1, n, *s as f64 / 1e9);
    }
    eprintln!("  \x1b[1;36m{:>2}\x1b[0m  volver", 0);
    let hint = def.map(|d| format!(" [Enter = {}]", d + 1)).unwrap_or_default();
    loop {
        let s = read_line(&format!("Modelo{hint}: "))?;
        if s.is_empty() {
            if let Some(d) = def {
                return Some(l[d].0.clone());
            }
            continue;
        }
        match s.parse::<usize>() {
            Ok(0) => return None,
            Ok(i) if i <= l.len() => return Some(l[i - 1].0.clone()),
            _ => {
                // tambien se acepta el nombre o una ruta .gguf
                if ollama::resolve(&s).is_ok() {
                    return Some(s);
                }
                eprintln!("\x1b[33mopcion no valida\x1b[0m");
            }
        }
    }
}

fn port_free(port: u16) -> bool {
    std::net::TcpListener::bind(("127.0.0.1", port)).is_ok()
}

fn start_server() {
    let Some(model) = pick_model("¿Qué modelo servir?") else { return };
    let mut port = 11435u16;
    while !port_free(port) && port < 11500 {
        port += 1;
    }
    let Some(s) = read_line(&format!("Puerto [Enter = {port}]: ")) else { return };
    if !s.is_empty() {
        match s.parse::<u16>() {
            Ok(p) if port_free(p) => port = p,
            Ok(_) => {
                eprintln!("\x1b[31mel puerto {s} esta ocupado\x1b[0m");
                return;
            }
            Err(_) => {
                eprintln!("\x1b[31mpuerto no valido\x1b[0m");
                return;
            }
        }
    }
    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("cardinal"));
    let _ = std::fs::create_dir_all(cache_dir());
    let log = cache_dir().join(format!("serve-{port}.log"));
    let Ok(f) = std::fs::File::create(&log) else {
        eprintln!("\x1b[31mno se pudo crear {}\x1b[0m", log.display());
        return;
    };
    use std::os::unix::process::CommandExt;
    let child = std::process::Command::new(exe)
        .args(["serve", &model, "--port", &port.to_string()])
        .env("CARDINAL_NO_UPDATE", "1")
        .stdin(std::process::Stdio::null())
        .stdout(f.try_clone().unwrap())
        .stderr(f)
        .process_group(0) // no muere con Ctrl+C ni al cerrar este menu
        .spawn();
    let mut child = match child {
        Ok(c) => c,
        Err(e) => {
            eprintln!("\x1b[31mno se pudo iniciar: {e}\x1b[0m");
            return;
        }
    };
    eprint!("Iniciando servidor con {model} ");
    let t0 = Instant::now();
    loop {
        if std::net::TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), Duration::from_millis(300)).is_ok() {
            eprintln!(
                "\n\x1b[1;32m✓ servidor listo\x1b[0m en \x1b[1mhttp://127.0.0.1:{port}\x1b[0m (pid {})\n  API Ollama: /api/chat, /api/generate · API OpenAI: /v1/chat/completions\n  registro: {}",
                child.id(),
                log.display()
            );
            return;
        }
        if let Ok(Some(st)) = child.try_wait() {
            eprintln!("\n\x1b[31m✗ el servidor termino ({st}); mira {}\x1b[0m", log.display());
            return;
        }
        if t0.elapsed() > Duration::from_secs(120) {
            eprintln!("\n\x1b[33mel servidor sigue cargando; mira {}\x1b[0m", log.display());
            return;
        }
        eprint!(".");
        std::thread::sleep(Duration::from_millis(500));
    }
}

fn show_loaded() -> (Vec<Server>, Vec<(String, u64)>) {
    let s = servers();
    let o = ollama_loaded();
    if s.is_empty() && o.is_empty() {
        eprintln!("  \x1b[2mningun modelo cargado\x1b[0m");
    }
    for v in &s {
        eprintln!("  \x1b[32m●\x1b[0m Cardinal  {:<40} http://{}  (pid {})", v.model, v.addr, v.pid);
    }
    for (n, vram) in &o {
        eprintln!("  \x1b[33m●\x1b[0m Ollama    {:<40} {:.2} GB en VRAM", n, *vram as f64 / 1e9);
    }
    (s, o)
}

fn stop_menu() {
    let s = servers();
    let o = ollama_loaded();
    if s.is_empty() && o.is_empty() {
        eprintln!("\n  \x1b[2mNo hay modelos cargados.\x1b[0m");
        return;
    }
    eprintln!("\n\x1b[1m¿Qué detener?\x1b[0m");
    let mut items: Vec<String> = Vec::new();
    for v in &s {
        items.push(format!("Cardinal  {}  http://{}  (pid {})", v.model, v.addr, v.pid));
    }
    for (n, _) in &o {
        items.push(format!("Ollama    {n}"));
    }
    for (i, t) in items.iter().enumerate() {
        eprintln!("  \x1b[1;36m{:>2}\x1b[0m  {t}", i + 1);
    }
    eprintln!("  \x1b[1;36m{:>2}\x1b[0m  todos", items.len() + 1);
    eprintln!("  \x1b[1;36m{:>2}\x1b[0m  volver", 0);
    let Some(x) = read_line("Opcion: ") else { return };
    let Ok(i) = x.parse::<usize>() else { return };
    if i == 0 || i > items.len() + 1 {
        return;
    }
    let all = i == items.len() + 1;
    for (k, v) in s.iter().enumerate() {
        if all || i == k + 1 {
            let ok = crate::sys::send_signal(v.pid, 15);
            // esperar a que libere la VRAM
            let t0 = Instant::now();
            while ok && alive(v.pid) && t0.elapsed() < Duration::from_secs(5) {
                std::thread::sleep(Duration::from_millis(100));
            }
            let _ = std::fs::remove_file(servers_dir().join(format!("{}.json", v.pid)));
            eprintln!("  {} servidor {} (pid {})", if ok { "\x1b[32m✓ detenido\x1b[0m" } else { "\x1b[31m✗ no se pudo detener\x1b[0m" }, v.model, v.pid);
        }
    }
    for (k, (n, _)) in o.iter().enumerate() {
        if all || i == s.len() + k + 1 {
            let ok = ollama_stop(n);
            eprintln!("  {} Ollama {n}", if ok { "\x1b[32m✓ descargado\x1b[0m" } else { "\x1b[31m✗ no se pudo descargar\x1b[0m" });
        }
    }
}

fn download_menu() {
    let dir = crate::ollama::cardinal_dir();
    eprintln!("\n\x1b[1mDescargar un modelo\x1b[0m  \x1b[2m(destino: {})\x1b[0m", dir.display());
    eprintln!("  \x1b[2mEjemplos: qwen3:4b · gemma3:4b · llama3.2:3b · hf.co/unsloth/Qwen3-4B-GGUF:Q4_K_M · https://…/modelo.gguf\x1b[0m");
    let Some(name) = read_line("Modelo (Enter = volver): ") else { return };
    if name.is_empty() {
        return;
    }
    eprintln!("consultando {name}...");
    let plan = match crate::pull::plan(&name) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("\x1b[31m✗ {e}\x1b[0m");
            return;
        }
    };
    let size = if plan.total > 0 { format!("{:.2} GB", plan.total as f64 / 1e9) } else { "tamaño desconocido".into() };
    let Some(ok) = read_line(&format!("¿Descargar {} ({size}) en {}? [S/n]: ", plan.name, dir.display())) else { return };
    if !(ok.is_empty() || matches!(ok.to_lowercase().as_str(), "s" | "si" | "sí" | "y" | "yes")) {
        return;
    }
    match crate::pull::run(&plan) {
        Ok(n) => eprintln!("\x1b[32m✓ descargado:\x1b[0m {n} (ya aparece en «Chatear con un modelo»)"),
        Err(e) => eprintln!("\x1b[31m✗ {e}\x1b[0m"),
    }
}

fn ask_dir(prompt: &str) -> Option<PathBuf> {
    let s = read_line(prompt)?;
    if s.is_empty() {
        return None;
    }
    let d = crate::config::abs(&s);
    if !d.is_dir() {
        let a = read_line(&format!("{} no existe. ¿Crearla? [S/n]: ", d.display()))?;
        if !(a.is_empty() || matches!(a.to_lowercase().as_str(), "s" | "si" | "sí" | "y")) {
            return None;
        }
        if let Err(e) = std::fs::create_dir_all(&d) {
            eprintln!("\x1b[31m✗ {e}\x1b[0m");
            return None;
        }
    }
    Some(d)
}

fn settings_menu() {
    loop {
        let mut c = crate::config::Config::load();
        let md = c.models_dir();
        let wd = c.workdir.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "la carpeta desde la que ejecutas cardinal".into());
        eprintln!("\n\x1b[1mAjustes\x1b[0m");
        eprintln!("  \x1b[1;36m1\x1b[0m  Carpeta de modelos (descargas y carga): \x1b[1m{}\x1b[0m{}", md.display(), if c.models_dir.is_none() { " \x1b[2m(por defecto)\x1b[0m" } else { "" });
        eprintln!("  \x1b[1;36m2\x1b[0m  Usar también los modelos de Ollama: \x1b[1m{}\x1b[0m", if c.use_ollama() { "sí" } else { "no" });
        eprintln!("  \x1b[1;36m3\x1b[0m  Carpeta de trabajo del agente: \x1b[1m{wd}\x1b[0m");
        eprintln!("  \x1b[1;36m4\x1b[0m  Restablecer carpetas por defecto");
        eprintln!("  \x1b[1;36m0\x1b[0m  Volver");
        let Some(o) = read_line("Opcion: ") else { return };
        match o.as_str() {
            "1" => {
                eprintln!("  \x1b[2mPuede ser una carpeta de modelos de Ollama (p. ej. ~/.ollama/models): se comparten los archivos.\x1b[0m");
                if let Some(d) = ask_dir("Nueva carpeta de modelos: ") {
                    c.models_dir = Some(d);
                }
            }
            "2" => c.use_ollama = Some(!c.use_ollama()),
            "3" => {
                if let Some(d) = ask_dir("Nueva carpeta de trabajo: ") {
                    c.workdir = Some(d);
                }
            }
            "4" => {
                c.models_dir = None;
                c.workdir = None;
            }
            _ => return,
        }
        match c.save() {
            Ok(()) => eprintln!("\x1b[32m✓ guardado\x1b[0m"),
            Err(e) => eprintln!("\x1b[31m✗ no se pudo guardar: {e}\x1b[0m"),
        }
    }
}

pub fn run() -> Choice {
    eprintln!("\x1b[1;31m{}\x1b[0m", crate::BANNER);
    eprintln!("  \x1b[2mCardinal {} ({}) · motor de inferencia local GPU+CPU\x1b[0m", env!("CARGO_PKG_VERSION"), &crate::update::BUILD_SHA[..7.min(crate::update::BUILD_SHA.len())]);
    loop {
        eprintln!("\n\x1b[1mModelos cargados\x1b[0m");
        show_loaded();
        eprintln!("\n\x1b[1m¿Qué quieres hacer?\x1b[0m");
        // chat rapido con el ultimo modelo usado (si sigue disponible)
        let quick = last_model().filter(|m| ollama::resolve(m).is_ok());
        if let Some(m) = &quick {
            let cfg = crate::config::Config::load().agent_cfg(m);
            let det = match &cfg {
                Some(c) => format!(
                    "contexto {} · {} pasos · {}",
                    c.ctx,
                    c.max_steps,
                    if c.max_tokens == 0 { "sin limite de tokens".to_string() } else { format!("max {} tokens", c.max_tokens) }
                ),
                None => "configuracion recomendada".into(),
            };
            eprintln!("  \x1b[1;36mr\x1b[0m  Chat rapido: \x1b[1m{m}\x1b[0m \x1b[2m({det})\x1b[0m");
        }
        eprintln!("  \x1b[1;36m1\x1b[0m  Chatear con un modelo (agente con internet, archivos y comandos)");
        eprintln!("  \x1b[1;36m2\x1b[0m  Iniciar el servidor de inferencia local (API Ollama / OpenAI)");
        eprintln!("  \x1b[1;36m3\x1b[0m  Detener un modelo cargado");
        eprintln!("  \x1b[1;36m4\x1b[0m  Descargar un modelo");
        eprintln!("  \x1b[1;36m5\x1b[0m  Ajustes (carpeta de modelos, carpeta de trabajo)");
        eprintln!("  \x1b[1;36m6\x1b[0m  Buscar actualizaciones");
        eprintln!("  \x1b[1;36m0\x1b[0m  Salir");
        let prompt = if quick.is_some() { "Opcion [Enter = r]: " } else { "Opcion [Enter = 1]: " };
        let Some(c) = read_line(prompt) else { return Choice::Exit };
        let c = if c.is_empty() && quick.is_some() { "r".to_string() } else { c };
        match c.as_str() {
            "r" | "R" if quick.is_some() => return Choice::Quick(quick.clone().unwrap()),
            "" | "1" => {
                if let Some(m) = pick_model("¿Con qué modelo quieres chatear?") {
                    return Choice::Agent(m);
                }
            }
            "2" => start_server(),
            "3" => stop_menu(),
            "4" => download_menu(),
            "5" => settings_menu(),
            "6" => {
                if let Err(e) = crate::update::cmd() {
                    eprintln!("\x1b[31m{e}\x1b[0m");
                }
            }
            "0" | "q" | "salir" | "exit" => return Choice::Exit,
            _ => eprintln!("\x1b[33mopcion no valida\x1b[0m"),
        }
    }
}
