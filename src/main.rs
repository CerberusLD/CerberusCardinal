//! CerberusCardinal — motor de inferencia LLM ultra-optimizado en Rust.

mod agent;
mod chat;
mod config;
mod cuda;
mod gpu;
mod ptx;
mod pull;
mod engine;
mod gguf;
mod json;
mod kernels;
mod menu;
mod model;
mod ollama;
mod pool;
mod quant;
mod sampler;
mod server;
mod sys;
mod tokenizer;
mod tui;
mod update;

use chat::Message;
use engine::{Engine, EngineOpts, GenRequest};
use sampler::SamplerCfg;
use std::io::{BufRead, Write};
use std::time::Instant;

const BANNER: &str = r#"
   ____          _                         ____              _ _             _
  / ___|___ _ __| |__   ___ _ __ _   _ ___/ ___|__ _ _ __ __| (_)_ __   __ _| |
 | |   / _ \ '__| '_ \ / _ \ '__| | | / __| |   / _` | '__/ _` | | '_ \ / _` | |
 | |__|  __/ |  | |_) |  __/ |  | |_| \__ \ |__| (_| | | | (_| | | | | | (_| | |
  \____\___|_|  |_.__/ \___|_|   \__,_|___/\____\__,_|_|  \__,_|_|_| |_|\__,_|_|
"#;

fn usage() {
    eprintln!(
        "{BANNER}
CerberusCardinal {} — motor de inferencia LLM (GGUF) en Rust, cero dependencias

USO:
  cardinal                                menu: chatear, iniciar el servidor local o detener modelos cargados
  cardinal rapido                         chat rapido con el ultimo modelo y su ultima configuracion
  cardinal agent <modelo>                 agente: chat autonomo: busca/lee/escribe/archiva y ejecuta comandos (build/test sin preguntar)
  cardinal run   <modelo> [-p \"prompt\"]   chat simple, o una respuesta si se da -p
  cardinal serve <modelo> [--port 11435]   servidor compatible con Ollama y OpenAI
  cardinal bench <modelo> [--pp 128] [--tg 64]   mide velocidad de prompt y generacion
  cardinal info  <modelo>                  metadatos y tensores del modelo
  cardinal list                            modelos disponibles (carpeta de Cardinal y de Ollama)
  cardinal pull  <modelo>                  descargar: qwen3:4b | hf.co/usuario/repo:Q4_K_M | URL .gguf
  cardinal config <modelo> [opciones]      ver o guardar la configuracion de ese modelo (contexto, tokens, muestreo)
  cardinal update                          buscar y compilar la ultima version de GitHub

<modelo> puede ser una ruta .gguf o un nombre de Ollama (p.ej. qwen3:1.7b-q4_K_M).

OPCIONES:
  -t, --threads N       hilos (por defecto: nucleos fisicos = {})
  -c, --ctx N           tamano de contexto (por defecto 4096); alias --num-ctx
  -n, --max-tokens N    maximo de tokens a generar (0 = sin limite); alias --num-predict
  --temp F  --top-k N  --top-p F  --min-p F  --repeat-penalty F  --repeat-last-n N  --seed N
  --mirostat N          Mirostat: 0 desactivado, 1 v1, 2 v2 (con --mirostat-tau, --mirostat-eta, --mirostat-m)
  -s, --system TEXTO    mensaje de sistema
  --no-think            desactiva el razonamiento <think> (Qwen3)
  --raw                 con -p: no aplicar plantilla de chat
  --draft N             tokens de borrador especulativo por paso (8; 0 = desactivar)
  --no-gpu              no usar la GPU (por defecto se usa si hay una NVIDIA)
  --gpu-frac F          fraccion maxima de FFN/logits en la GPU (0-1); el resto lo calcula la CPU
  --no-spec             desactiva la decodificacion especulativa
  --mlock               fija el modelo en RAM
  --prefault            carga todas las paginas del modelo antes de empezar
  --host H --port P     direccion del servidor (127.0.0.1:11435)
  -w, --workdir DIR     agente: carpeta de trabajo (por defecto la de los ajustes o la actual)
  --max-steps N         agente: pasos maximos de herramientas por turno
  --auto                agente: escribir archivos y ejecutar comandos sin pedir confirmacion
  CARDINAL_MAX_STEPS    maximo de pasos de herramientas por turno del agente (por defecto 40)
  CARDINAL_CMD_TIMEOUT  timeout en segundos de cada comando del agente (por defecto 120)
  -q, --quiet           sin estadisticas

Auto-actualizacion: al arrancar se comprueba GitHub cada 6 h (CARDINAL_NO_UPDATE=1 la desactiva).",
        env!("CARGO_PKG_VERSION"),
        engine::default_threads()
    );
}

struct Args {
    cmd: String,
    model: Option<String>,
    prompt: Option<String>,
    threads: usize,
    ctx: usize,
    ctx_set: bool,
    quick: bool,
    workdir: Option<String>,
    auto: bool,
    max_tokens: Option<usize>,
    max_steps: Option<usize>,
    sampler: SamplerCfg,
    sampler_set: Vec<&'static str>,
    system: Option<String>,
    no_think: bool,
    raw: bool,
    mlock: bool,
    prefault: bool,
    host: String,
    port: u16,
    quiet: bool,
    pp: usize,
    tg: usize,
    reps: usize,
    draft: usize,
    gpu: bool,
    gpu_frac: Option<f32>,
}

fn parse_args() -> Result<Args, String> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut a = Args {
        cmd: String::new(),
        model: None,
        prompt: None,
        threads: engine::default_threads(),
        ctx: 4096,
        ctx_set: false,
        quick: false,
        workdir: None,
        auto: false,
        max_tokens: None,
        max_steps: None,
        sampler: SamplerCfg::default(),
        sampler_set: Vec::new(),
        system: None,
        no_think: false,
        raw: false,
        mlock: false,
        prefault: false,
        host: "127.0.0.1".into(),
        port: 11435,
        quiet: false,
        pp: 128,
        tg: 64,
        reps: 2,
        draft: 8,
        gpu: true,
        gpu_frac: None,
    };
    let mut i = 0;
    let mut pos = Vec::new();
    while i < argv.len() {
        let k = argv[i].as_str();
        let mut val = || -> Result<String, String> {
            i += 1;
            argv.get(i).cloned().ok_or_else(|| format!("falta valor para {k}"))
        };
        macro_rules! num {
            ($t:ty) => {
                val()?.parse::<$t>().map_err(|_| format!("valor invalido para {k}"))?
            };
        }
        match k {
            "-p" | "--prompt" => a.prompt = Some(val()?),
            "-w" | "--workdir" => a.workdir = Some(val()?),
            "-t" | "--threads" => a.threads = num!(usize),
            "-c" | "--ctx" | "--num-ctx" => {
                a.ctx = num!(usize);
                a.ctx_set = true
            }
            "--auto" | "--yes" => a.auto = true,
            "-n" | "--max-tokens" | "--num-predict" => a.max_tokens = Some(num!(usize)),
            "--max-steps" => a.max_steps = Some(num!(usize)),
            "--temp" | "--temperature" => {
                a.sampler.temperature = num!(f32);
                a.sampler_set.push("temperature")
            }
            "--top-k" => {
                a.sampler.top_k = num!(usize);
                a.sampler_set.push("top_k")
            }
            "--top-p" => {
                a.sampler.top_p = num!(f32);
                a.sampler_set.push("top_p")
            }
            "--min-p" => {
                a.sampler.min_p = num!(f32);
                a.sampler_set.push("min_p")
            }
            "--repeat-penalty" => {
                a.sampler.repeat_penalty = num!(f32);
                a.sampler_set.push("repeat_penalty")
            }
            "--repeat-last-n" => {
                a.sampler.repeat_last_n = num!(usize);
                a.sampler_set.push("repeat_last_n")
            }
            "--presence-penalty" => {
                a.sampler.presence_penalty = num!(f32);
                a.sampler_set.push("presence_penalty")
            }
            "--frequency-penalty" => {
                a.sampler.frequency_penalty = num!(f32);
                a.sampler_set.push("frequency_penalty")
            }
            "--mirostat" => {
                a.sampler.mirostat = num!(u8);
                a.sampler_set.push("mirostat")
            }
            "--mirostat-tau" => {
                a.sampler.mirostat_tau = num!(f32);
                a.sampler_set.push("mirostat_tau")
            }
            "--mirostat-eta" => {
                a.sampler.mirostat_eta = num!(f32);
                a.sampler_set.push("mirostat_eta")
            }
            "--mirostat-m" => {
                a.sampler.mirostat_m = num!(usize);
                a.sampler_set.push("mirostat_m")
            }
            "--seed" => {
                a.sampler.seed = num!(u64);
                a.sampler_set.push("seed")
            }
            "-s" | "--system" => a.system = Some(val()?),
            "--no-think" => a.no_think = true,
            "--raw" => a.raw = true,
            "--mlock" => a.mlock = true,
            "--prefault" => a.prefault = true,
            "--host" => a.host = val()?,
            "--port" => a.port = num!(u16),
            "--pp" => a.pp = num!(usize),
            "--tg" => a.tg = num!(usize),
            "--reps" => a.reps = num!(usize),
            "--draft" => a.draft = num!(usize),
            "--no-spec" => a.draft = 0,
            "--no-gpu" | "--cpu" => a.gpu = false,
            "--gpu" => a.gpu = true,
            "--gpu-frac" => a.gpu_frac = Some(num!(f32)),
            "-q" | "--quiet" => a.quiet = true,
            "-h" | "--help" => {
                usage();
                std::process::exit(0)
            }
            _ if k.starts_with('-') => return Err(format!("opcion desconocida: {k}")),
            _ => pos.push(argv[i].clone()),
        }
        i += 1;
    }
    let mut pos = pos.into_iter();
    a.cmd = pos.next().unwrap_or_default();
    a.model = pos.next();
    if a.prompt.is_none() {
        let rest: Vec<String> = pos.collect();
        if !rest.is_empty() {
            a.prompt = Some(rest.join(" "));
        }
    }
    Ok(a)
}

fn main() {
    let a = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}\n");
            usage();
            std::process::exit(2);
        }
    };
    let cmd = a.cmd.clone();
    let r = match cmd.as_str() {
        "list" | "ls" => cmd_list(),
        "config" | "configurar" => cmd_config(&a),
        "" => match menu::run() {
            menu::Choice::Agent(m) => {
                let mut a = a;
                a.model = Some(m);
                cmd_agent(a)
            }
            menu::Choice::Quick(m) => {
                let mut a = a;
                a.model = Some(m);
                a.quick = true;
                cmd_agent(a)
            }
            menu::Choice::Exit => Ok(()),
        },
        "agent" | "agente" => cmd_agent(a),
        "quick" | "rapido" | "r" => match menu::last_model() {
            Some(m) => {
                let mut a = a;
                a.model = Some(m);
                a.quick = true;
                cmd_agent(a)
            }
            None => Err("todavia no hay un ultimo modelo usado: ejecuta `cardinal` y elige uno".into()),
        },
        "update" | "actualizar" => update::cmd(),
        "pull" | "descargar" => pull::cmd(a.model.as_deref()),
        "version" | "--version" => {
            println!("cardinal {} ({})", env!("CARGO_PKG_VERSION"), update::BUILD_SHA);
            Ok(())
        }
        "info" | "show" => cmd_info(&a),
        "run" | "chat" => {
            update::auto();
            cmd_run(&a)
        }
        "serve" => cmd_serve(&a),
        "bench" => cmd_bench(&a),
        "tokenize" => cmd_tokenize(&a),
        "logprobs" => cmd_logprobs(&a),
        "gpubw" => cmd_gpubw(),
        "gputest" => gpu::kernel_selftest(),
        "microbench" => {
            for (ty, rows, cols) in [(quant::GType::Q4_K, 6144, 2048), (quant::GType::Q6_K, 2048, 6144), (quant::GType::Q8_0, 2048, 2048)] {
                for b in [1usize, 4, 64] {
                    for rc in [4usize, 16, 64] {
                        println!("{:?} {}x{} b={b:<3} filas/bloque={rc:<3}: {:.2} GMAC/s", ty, rows, cols, kernels::microbench(ty, rows, cols, b, rc));
                    }
                }
            }
            Ok(())
        }
        other => Err(format!("comando desconocido: {other}")),
    };
    if let Err(e) = r {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

/// Depuracion: decodificacion voraz mostrando los 4 tokens mas probables por paso.
/// Ancho de banda de lectura de la VRAM (diagnostico): lee 256 MiB con LD.128 coalescido.
fn cmd_gpubw() -> Result<(), String> {
    use crate::cuda::{Arg, Cuda};
    let cu = Cuda::load()?;
    let n: usize = std::env::var("BW_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(256) << 20;
    let buf = cu.alloc(n)?;
    let out = cu.alloc(1 << 20)?;
    cu.memset(buf, 1, n)?;
    let ptx = r#".version 7.0
.target sm_50
.address_size 64
.visible .entry rd(.param .u64 src, .param .u64 dst, .param .u32 n16)
{
  .reg .u32 %r<16>; .reg .u64 %d<8>; .reg .pred %p;
  ld.param.u64 %d1, [src]; ld.param.u64 %d2, [dst]; ld.param.u32 %r1, [n16];
  cvta.to.global.u64 %d1, %d1; cvta.to.global.u64 %d2, %d2;
  mov.u32 %r2, %tid.x; mov.u32 %r3, %ctaid.x; mov.u32 %r4, %ntid.x; mov.u32 %r5, %nctaid.x;
  mad.lo.u32 %r6, %r3, %r4, %r2; mul.lo.u32 %r7, %r4, %r5; mov.u32 %r8, 0;
L: setp.ge.u32 %p, %r6, %r1; @%p bra D;
  mul.wide.u32 %d3, %r6, 16; add.u64 %d4, %d1, %d3;
  ld.global.nc.v4.u32 {%r9, %r10, %r11, %r12}, [%d4];
  xor.b32 %r8, %r8, %r9; xor.b32 %r8, %r8, %r10; xor.b32 %r8, %r8, %r11; xor.b32 %r8, %r8, %r12;
  add.u32 %r6, %r6, %r7; bra.uni L;
D: setp.eq.u32 %p, %r8, 12345; @!%p bra E;
  st.global.u32 [%d2], %r8;
E: ret;
}
"#;
    let m = cu.load_ptx(ptx)?;
    let f = cu.function(m, "rd")?;
    for &(blocks, th) in &[(5u32 * 8, 256u32), (5 * 16, 256), (5 * 32, 256), (5 * 64, 128), (1024, 256)] {
        let (a, b) = (cu.event(), cu.event());
        cu.launch(f, (blocks, 1), th, &[Arg::U64(buf), Arg::U64(out), Arg::U32((n / 16) as u32)])?;
        cu.record(a);
        for _ in 0..5 {
            cu.launch(f, (blocks, 1), th, &[Arg::U64(buf), Arg::U64(out), Arg::U32((n / 16) as u32)])?;
        }
        cu.record(b);
        cu.sync()?;
        let ms = cu.elapsed_ms(a, b) / 5.0;
        println!("bloques {blocks:5} x {th:3} hilos: {:.1} GB/s", n as f64 / ms as f64 / 1e6);
    }
    Ok(())
}

fn cmd_logprobs(a: &Args) -> Result<(), String> {
    let mut l = load(a)?;
    let e = &mut l.engine;
    let ids = e.tok.encode(a.prompt.as_deref().unwrap_or(""), true, true);
    // repartir la VRAM como en una peticion normal (crea tambien la GPU de Qwen3.5)
    e.prepare(ids.len() + a.max_tokens.unwrap_or(12) + 1);
    let vocab = e.model.cfg.vocab;
    let chunk: usize = std::env::var("CERBERUS_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(ids.len());
    let mut p0 = 0;
    while p0 < ids.len() {
        let p1 = (p0 + chunk).min(ids.len());
        e.fwd(&ids[p0..p1], p0, 1);
        p0 = p1;
    }
    let mut pos = ids.len();
    for _ in 0..a.max_tokens.unwrap_or(12) {
        let lg = &e.st.logits[..vocab];
        let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let lse = mx + lg.iter().map(|v| (v - mx).exp()).sum::<f32>().ln();
        let mut idx: Vec<usize> = (0..vocab).collect();
        idx.select_nth_unstable_by(4, |&x, &y| lg[y].partial_cmp(&lg[x]).unwrap());
        let mut top: Vec<usize> = idx[..4].to_vec();
        top.sort_by(|&x, &y| lg[y].partial_cmp(&lg[x]).unwrap());
        let show = |i: usize| format!("({:?},{:.3})", e.tok.decode(&[i as u32]), lg[i] - lse);
        println!("{:?} {:.3} [{}]", e.tok.decode(&[top[0] as u32]), lg[top[0]] - lse, top.iter().map(|&i| show(i)).collect::<Vec<_>>().join(", "));
        let t = top[0] as u32;
        e.fwd(&[t], pos, 1);
        pos += 1;
    }
    Ok(())
}

fn cmd_tokenize(a: &Args) -> Result<(), String> {
    let r = ollama::resolve(a.model.as_deref().ok_or("falta el modelo")?)?;
    let g = gguf::Gguf::open(&r.path)?;
    let t = tokenizer::Tokenizer::from_gguf(&g)?;
    let ids = t.encode(a.prompt.as_deref().unwrap_or(""), !a.raw, true);
    println!("{}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
    Ok(())
}

fn cmd_list() -> Result<(), String> {
    let l = ollama::list();
    if l.is_empty() {
        println!("No se encontraron modelos de Ollama (define OLLAMA_MODELS o pasa una ruta .gguf).");
    }
    println!("{:<48} {:>10}", "NOMBRE", "TAMANO");
    for (n, s) in l {
        println!("{:<48} {:>8.2} GB", n, s as f64 / 1e9);
    }
    Ok(())
}

fn cmd_info(a: &Args) -> Result<(), String> {
    let name = a.model.as_deref().ok_or("falta el modelo")?;
    let r = ollama::resolve(name)?;
    let g = gguf::Gguf::open(&r.path)?;
    println!("archivo: {}", r.path.display());
    println!("GGUF v{} | {} tensores | {} metadatos", g.version, g.tensors.len(), g.kv.len());
    let mut keys: Vec<_> = g.kv.keys().collect();
    keys.sort();
    for k in keys {
        let v = &g.kv[k];
        let s = match v {
            gguf::Value::Arr(x) => format!("[{} elementos]", x.len()),
            gguf::Value::Str(s) if s.len() > 80 => format!("\"{}...\" ({} chars)", s.chars().take(60).collect::<String>().replace('\n', "\\n"), s.len()),
            other => format!("{other:?}"),
        };
        println!("  {k} = {s}");
    }
    let mut types: std::collections::BTreeMap<String, usize> = Default::default();
    for t in g.tensors.values() {
        *types.entry(quant::type_name_id(t.type_id)).or_default() += 1;
    }
    println!("tipos de tensor: {types:?}");
    if std::env::var("CERBERUS_TENSORS").is_ok() {
        let mut names: Vec<_> = g.tensors.keys().collect();
        names.sort();
        for n in names {
            let t = &g.tensors[n];
            if n.starts_with("blk.") && !n.starts_with("blk.0.") && !n.starts_with("blk.1.") { continue; }
            println!("  {n:<28} {:<6} {:?}", quant::type_name_id(t.type_id), t.dims);
        }
    }
    match model::Model::load(&r.path) {
        Ok(m) => println!("soportado: SI ({}, {:.2} GiB de pesos)", m.cfg.arch, m.weights_bytes() as f64 / (1u64 << 30) as f64),
        Err(e) => println!("soportado: NO — {e}"),
    }
    Ok(())
}

struct Loaded {
    engine: Engine,
    sampler: SamplerCfg,
    stop: Vec<String>,
    system: Option<String>,
}

/// Configuracion guardada para el modelo de la linea de comandos (si la hay).
fn saved_model_cfg(a: &Args) -> Option<config::AgentCfg> {
    let name = a.model.as_deref()?;
    config::Config::load().agent_cfg(name)
}

fn load(a: &Args) -> Result<Loaded, String> {
    // Sin -c se usa el contexto guardado del modelo; si no hay, el de la linea de comandos.
    let ctx = if a.ctx_set {
        a.ctx
    } else {
        saved_model_cfg(a).map(|c| c.ctx).filter(|&n| n > 0).unwrap_or(a.ctx)
    };
    load_with(a, ctx)
}

fn load_with(a: &Args, ctx: usize) -> Result<Loaded, String> {
    let name = a.model.as_deref().ok_or("falta el modelo (ruta .gguf o nombre de Ollama)")?;
    load_named(a, name, ctx, true)
}

/// Carga un modelo por nombre. `cli_overrides` aplica los ajustes de la linea de
/// comandos (-s, --temp, ...) solo al modelo inicial; al cambiar de modelo dentro
/// del agente se usan los del propio modelo (Modelfile + configuracion guardada).
fn load_named(a: &Args, name: &str, ctx: usize, cli_overrides: bool) -> Result<Loaded, String> {
    let r = ollama::resolve(name)?;
    let opts = EngineOpts { threads: a.threads, ctx, mlock: a.mlock, prefault: a.prefault, verbose: !a.quiet, spec_draft: a.draft, gpu: a.gpu, gpu_frac: a.gpu_frac };
    let engine = Engine::load(&r.path, &r.name, &opts)?;
    // Precedencia: valores por defecto -> Modelfile de Ollama -> configuracion guardada
    // del modelo -> opciones de la linea de comandos.
    let mut sampler = SamplerCfg::default();
    let mut stop = Vec::new();
    if let Some(p) = &r.params {
        ollama::apply_params(p, &mut sampler, &mut stop);
    }
    if let Some(s) = config::Config::load().agent_cfg(name).and_then(|c| c.sampler) {
        sampler = s;
    }
    if cli_overrides {
        for k in &a.sampler_set {
            match *k {
                "temperature" => sampler.temperature = a.sampler.temperature,
                "top_k" => sampler.top_k = a.sampler.top_k,
                "top_p" => sampler.top_p = a.sampler.top_p,
                "min_p" => sampler.min_p = a.sampler.min_p,
                "repeat_penalty" => sampler.repeat_penalty = a.sampler.repeat_penalty,
                "repeat_last_n" => sampler.repeat_last_n = a.sampler.repeat_last_n,
                "presence_penalty" => sampler.presence_penalty = a.sampler.presence_penalty,
                "frequency_penalty" => sampler.frequency_penalty = a.sampler.frequency_penalty,
                "seed" => sampler.seed = a.sampler.seed,
                "mirostat" => sampler.mirostat = a.sampler.mirostat,
                "mirostat_tau" => sampler.mirostat_tau = a.sampler.mirostat_tau,
                "mirostat_eta" => sampler.mirostat_eta = a.sampler.mirostat_eta,
                "mirostat_m" => sampler.mirostat_m = a.sampler.mirostat_m,
                _ => {}
            }
        }
    }
    let system = if cli_overrides { a.system.clone().or(r.system) } else { r.system };
    Ok(Loaded { engine, sampler, stop, system })
}

/// Configuracion de un modelo: la guardada o, si no hay, la recomendada.
fn model_cfg(conf: &config::Config, name: &str) -> config::AgentCfg {
    let rec = agent::recommended(name);
    let mut cfg = conf.agent_cfg(name).unwrap_or(config::AgentCfg {
        ctx: rec.ctx,
        max_steps: rec.max_steps,
        max_tokens: 0,
        sampler: None,
    });
    if cfg.ctx == 0 {
        cfg.ctx = rec.ctx;
    }
    if cfg.max_steps == 0 {
        cfg.max_steps = rec.max_steps;
    }
    cfg
}

/// Maximo de tokens por respuesta: -n de la linea de comandos o el guardado del modelo.
fn eff_max_tokens(a: &Args) -> usize {
    a.max_tokens.or_else(|| saved_model_cfg(a).map(|c| c.max_tokens)).unwrap_or(0)
}

fn print_stats(st: &engine::GenStats) {
    eprintln!(
        "\n\x1b[2m[prompt: {} tok ({} en cache) {:.1} tok/s | generacion: {} tok {:.2} tok/s | especulativo: {}/{} aceptados | {} | VRAM repartida en {:.0} ms]\x1b[0m",
        st.prompt_tokens,
        st.cached_tokens,
        st.prompt_tps(),
        st.gen_tokens,
        st.gen_tps(),
        st.accepted,
        st.drafted,
        st.stop_reason,
        st.prepare_ms
    );
}

fn cmd_run(a: &Args) -> Result<(), String> {
    let mut l = load(a)?;
    let think = if a.no_think { Some(false) } else { None };
    let max = eff_max_tokens(a);
    let stdout = std::io::stdout();
    if let Some(p) = &a.prompt {
        let text = if a.raw {
            p.clone()
        } else {
            let mut msgs = Vec::new();
            if let Some(s) = &l.system {
                msgs.push(Message { role: "system".into(), content: s.clone() });
            }
            msgs.push(Message { role: "user".into(), content: p.clone() });
            l.engine.template.render(&msgs, think, "")
        };
        let prompt = l.engine.tok.encode(&text, true, !a.raw);
        let st = l.engine.generate(
            GenRequest { prompt, max_tokens: max, sampler: l.sampler.clone(), stop: l.stop.clone() },
            &mut |t| {
                let mut o = stdout.lock();
                let _ = o.write_all(t.as_bytes());
                let _ = o.flush();
                true
            },
        );
        println!();
        if !a.quiet {
            print_stats(&st);
        }
        return Ok(());
    }
    // chat interactivo
    eprintln!("\x1b[1;31m{BANNER}\x1b[0m");
    eprintln!("Chat interactivo. Comandos: /reset (nueva conversacion), /exit. Ctrl+D para salir.\n");
    let mut history: Vec<Message> = Vec::new();
    if let Some(s) = &l.system {
        history.push(Message { role: "system".into(), content: s.clone() });
    }
    let stdin = std::io::stdin();
    loop {
        eprint!("\x1b[1;36m>>> \x1b[0m");
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            break;
        }
        let line = line.trim_end_matches(['\n', '\r']).to_string();
        if line.trim().is_empty() {
            continue;
        }
        match line.trim() {
            "/exit" | "/bye" | "/quit" => break,
            "/reset" | "/clear" => {
                history.retain(|m| m.role == "system");
                l.engine.reset();
                eprintln!("(conversacion reiniciada)");
                continue;
            }
            _ => {}
        }
        history.push(Message { role: "user".into(), content: line });
        let text = l.engine.template.render(&history, think, "");
        let prompt = l.engine.tok.encode(&text, true, true);
        let mut reply = String::new();
        let st = l.engine.generate(
            GenRequest { prompt, max_tokens: max, sampler: l.sampler.clone(), stop: l.stop.clone() },
            &mut |t| {
                reply += t;
                let mut o = stdout.lock();
                let _ = o.write_all(t.as_bytes());
                let _ = o.flush();
                true
            },
        );
        println!();
        if !a.quiet {
            print_stats(&st);
        }
        history.push(Message { role: "assistant".into(), content: reply });
    }
    Ok(())
}

fn config_model_path() -> std::path::PathBuf {
    let base = std::env::var("XDG_CONFIG_HOME")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".config"));
    base.join("cardinal").join("model")
}

/// Muestra o guarda la configuracion de un modelo: contexto, pasos, max tokens y
/// parametros de muestreo (temperatura, top_p, top_k, penalizaciones, mirostat).
fn cmd_config(a: &Args) -> Result<(), String> {
    let name = a
        .model
        .clone()
        .or_else(|| std::fs::read_to_string(config_model_path()).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()))
        .ok_or("falta el modelo: cardinal config <modelo> [opciones]")?;
    let mut conf = config::Config::load();
    let rec = agent::recommended(&name);
    let mut cfg = conf.agent_cfg(&name).unwrap_or(config::AgentCfg {
        ctx: rec.ctx,
        max_steps: rec.max_steps,
        max_tokens: 0,
        sampler: None,
    });
    // Base del muestreo: la guardada, o el Modelfile de Ollama / valores por defecto.
    let mut s = cfg.sampler.clone().unwrap_or_else(|| ollama::default_sampler(&name));
    let mut changed = false;
    if a.ctx_set {
        cfg.ctx = a.ctx;
        changed = true;
    }
    if let Some(n) = a.max_tokens {
        cfg.max_tokens = n;
        changed = true;
    }
    if let Some(n) = a.max_steps {
        cfg.max_steps = n;
        changed = true;
    }
    let sampler_changed = !a.sampler_set.is_empty();
    for k in &a.sampler_set {
        match *k {
            "temperature" => s.temperature = a.sampler.temperature,
            "top_k" => s.top_k = a.sampler.top_k,
            "top_p" => s.top_p = a.sampler.top_p,
            "min_p" => s.min_p = a.sampler.min_p,
            "repeat_penalty" => s.repeat_penalty = a.sampler.repeat_penalty,
            "repeat_last_n" => s.repeat_last_n = a.sampler.repeat_last_n,
            "presence_penalty" => s.presence_penalty = a.sampler.presence_penalty,
            "frequency_penalty" => s.frequency_penalty = a.sampler.frequency_penalty,
            "seed" => s.seed = a.sampler.seed,
            "mirostat" => s.mirostat = a.sampler.mirostat.min(2),
            "mirostat_tau" => s.mirostat_tau = a.sampler.mirostat_tau,
            "mirostat_eta" => s.mirostat_eta = a.sampler.mirostat_eta,
            "mirostat_m" => s.mirostat_m = a.sampler.mirostat_m,
            _ => {}
        }
    }
    if sampler_changed || cfg.sampler.is_some() {
        cfg.sampler = Some(s.clone());
    }
    if changed || sampler_changed {
        conf.set_agent_cfg(&name, &cfg)?;
        println!("Guardado para {name}:");
    } else {
        println!("Configuracion de {name}:");
    }
    println!("  contexto (num_ctx):          {}", cfg.ctx);
    println!("  pasos de herramientas:       {}", cfg.max_steps);
    println!("  max tokens (num_predict):    {} (0 = sin limite)", cfg.max_tokens);
    println!("  temperature:                 {:.2}", s.temperature);
    println!("  top_p:                       {:.2}", s.top_p);
    println!("  top_k:                       {}", s.top_k);
    println!("  min_p:                       {:.2}", s.min_p);
    println!("  repeat_penalty:              {:.2}", s.repeat_penalty);
    println!("  repeat_last_n:               {}", s.repeat_last_n);
    println!("  presence/frequency penalty:  {:.2} / {:.2}", s.presence_penalty, s.frequency_penalty);
    println!("  mirostat:                    {} (tau {:.1}, eta {:.2}, m {})", s.mirostat, s.mirostat_tau, s.mirostat_eta, s.mirostat_m);
    println!("  seed:                        {}", if s.seed == 0 { "aleatoria".to_string() } else { s.seed.to_string() });
    Ok(())
}

fn cmd_agent(mut a: Args) -> Result<(), String> {
    update::auto();
    if a.model.is_none() {
        a.model = Some(menu::pick_model("¿Con qué modelo quieres chatear?").ok_or("no se eligio modelo")?);
    }
    let name = a.model.clone().unwrap();
    // Configuracion inicial: la guardada del modelo o la recomendada; las opciones de
    // la linea de comandos (-c, -n, --max-steps) mandan sobre ella.
    let mut conf = config::Config::load();
    let saved = conf.agent_cfg(&name);
    let mut cfg = model_cfg(&conf, &name);
    if a.ctx_set {
        cfg.ctx = a.ctx;
    }
    if let Some(n) = a.max_tokens {
        cfg.max_tokens = n;
    }
    if let Some(n) = a.max_steps {
        cfg.max_steps = n;
    }
    // Antes de iniciar el chat: ajustar la configuracion o cargar la ultima usada
    // (el chat rapido usa directamente la ultima, sin preguntar).
    let cfg = if a.quick {
        eprintln!(
            "\x1b[2mChat rapido: {name} · contexto {} · {} pasos · max {} tok\x1b[0m",
            cfg.ctx, cfg.max_steps, cfg.max_tokens
        );
        cfg
    } else {
        agent::pre_chat_cfg(&name, cfg, saved)
    };
    if conf.set_agent_cfg(&name, &cfg).is_ok() {
        let _ = conf.save();
    }
    let wd = a.workdir.as_deref().map(config::abs).or_else(|| conf.workdir.clone());
    if let Some(w) = wd {
        std::env::set_current_dir(&w).map_err(|e| format!("carpeta de trabajo {}: {e}", w.display()))?;
    }
    let mut l = load_with(&a, cfg.ctx)?;
    if !a.quiet {
        let s = &l.sampler;
        eprintln!(
            "\x1b[2mMuestreo: temp {:.2} · top_p {:.2} · top_k {} · repeat {:.2} (ultimos {}) · mirostat {} · contexto {} · max {} tok\x1b[0m",
            s.temperature, s.top_p, s.top_k, s.repeat_penalty, s.repeat_last_n, s.mirostat, cfg.ctx, cfg.max_tokens
        );
    }
    let p = config_model_path();
    if let Some(d) = p.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    let _ = std::fs::write(&p, &name);
    let mut o = agent::AgentOpts {
        think: if a.no_think { Some(false) } else { None },
        max_tokens: cfg.max_tokens,
        quiet: a.quiet,
        auto: a.auto,
        system: l.system.take(),
        max_steps: std::env::var("CARDINAL_MAX_STEPS").ok().and_then(|v| v.parse().ok()).filter(|n| *n > 0).unwrap_or(cfg.max_steps),
    };
    // Cargador para /model: resuelve el nombre, usa su configuracion guardada (o la
    // recomendada), guarda la eleccion y devuelve el motor listo para el agente.
    let mut loader = |target: &str| -> Result<agent::LoadedModel, String> {
        let mut c = config::Config::load();
        let cfg = model_cfg(&c, target);
        let lm = load_named(&a, target, cfg.ctx, false)?;
        if c.set_agent_cfg(target, &cfg).is_ok() {
            let _ = c.save();
        }
        let p = config_model_path();
        if let Some(d) = p.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let _ = std::fs::write(&p, target);
        let max_steps = std::env::var("CARDINAL_MAX_STEPS").ok().and_then(|v| v.parse().ok()).filter(|n| *n > 0).unwrap_or(cfg.max_steps);
        Ok(agent::LoadedModel {
            engine: lm.engine,
            sampler: lm.sampler,
            stops: lm.stop,
            system: lm.system,
            max_tokens: cfg.max_tokens,
            max_steps,
        })
    };
    agent::run(l.engine, &mut l.sampler, &l.stop, &mut o, &name, &mut loader)
}

fn cmd_serve(a: &Args) -> Result<(), String> {
    let l = load(a)?;
    let d = server::Defaults {
        sampler: l.sampler,
        stop: l.stop,
        system: l.system,
        // Por defecto sin razonamiento: los clientes API (OpenCode, etc.) esperan
        // respuestas limpias y rapidas. --no-think sigue forzando Some(false).
        think: Some(false),
        max_tokens: eff_max_tokens(a),
    };
    let addr = format!("{}:{}", a.host, a.port);
    menu::register_server(a.model.as_deref().unwrap_or(""), &addr);
    server::serve(l.engine, d, &addr).map_err(|e| format!("servidor: {e}"))
}

fn cmd_bench(a: &Args) -> Result<(), String> {
    let mut l = load(a)?;
    let e = &mut l.engine;
    let vocab = e.model.cfg.vocab as u32;
    // tokens pseudoaleatorios pero validos
    let toks: Vec<u32> = (0..a.pp).map(|i| (1000 + i as u32 * 7919) % vocab.max(2)).collect();
    e.prepare(a.pp + a.tg + 1);
    // calentamiento
    e.eval(&toks[..toks.len().min(8)], 0);
    println!("| prueba        | tokens | tiempo (s) | tok/s    |");
    println!("|---------------|--------|------------|----------|");
    let mut best_pp = 0f64;
    let mut best_tg = 0f64;
    for _ in 0..a.reps.max(1) {
        let t0 = Instant::now();
        e.eval(&toks, 0);
        let dt = t0.elapsed().as_secs_f64();
        let tps = a.pp as f64 / dt;
        best_pp = best_pp.max(tps);
        println!("| prompt pp{:<4} | {:>6} | {:>10.3} | {:>8.2} |", a.pp, a.pp, dt, tps);
        model::prof::report();
        if let Some(g) = &e.gpu {
            g.prof_report();
        }
    }
    // CERBERUS_TG_LONG=1: generar despues del prompt (mide la generacion con contexto largo)
    let long = std::env::var("CERBERUS_TG_LONG").is_ok();
    for _ in 0..a.reps.max(1) {
        let p0 = if long { a.pp } else { 1 };
        if !long {
            e.eval(&toks[..1], 0);
        }
        let t0 = Instant::now();
        let mut t = toks[0];
        for i in 0..a.tg {
            e.eval(&[t], p0 + i);
            t = sampler::argmax(&e.st.logits);
        }
        let dt = t0.elapsed().as_secs_f64();
        let tps = a.tg as f64 / dt;
        best_tg = best_tg.max(tps);
        println!("| generar tg{:<3} | {:>6} | {:>10.3} | {:>8.2} |", a.tg, a.tg, dt, tps);
        model::prof::report();
        if let Some(g) = &e.gpu {
            g.prof_report();
        }
    }
    let wb = e.model.weights_bytes() as f64;
    println!(
        "\nmejor: prompt {:.2} tok/s | generacion {:.2} tok/s (~{:.1} GB/s de pesos leidos)",
        best_pp,
        best_tg,
        best_tg * wb / 1e9
    );
    Ok(())
}
