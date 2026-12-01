//! Auto-actualizacion desde GitHub. Se compara el commit con el que se compilo este
//! binario con el ultimo commit de la rama principal del repositorio; si hay uno
//! nuevo y su CI paso, se recompila en segundo plano con `cargo install` (con
//! `-C target-cpu=native`, para que use las instrucciones exactas de esta CPU) y el
//! binario nuevo queda listo para el siguiente arranque.
//! Desactivar: CARDINAL_NO_UPDATE=1.

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime};

pub const REPO: &str = "CerberusLD/CerberusCardinal";
pub const BRANCH: &str = "main";
pub const BUILD_SHA: &str = env!("CARDINAL_GIT_SHA");
const CHECK_EVERY: Duration = Duration::from_secs(6 * 3600);

fn cache_dir() -> PathBuf {
    let base = std::env::var("XDG_CACHE_HOME").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/tmp".into())).join(".cache"));
    base.join("cardinal")
}

fn install_root() -> PathBuf {
    // binario en <root>/bin/cardinal
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().and_then(|b| b.parent()).map(|r| r.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".local"))
}

fn cargo() -> Option<PathBuf> {
    if Command::new("cargo").arg("--version").stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok_and(|s| s.success()) {
        return Some(PathBuf::from("cargo"));
    }
    let p = PathBuf::from(std::env::var("HOME").ok()?).join(".cargo/bin/cargo");
    p.exists().then_some(p)
}

fn api(path: &str) -> Result<String, String> {
    let out = Command::new("curl")
        .args(["-sSf", "--max-time", "6", "-H", "Accept: application/vnd.github+json", "-A", "cardinal-updater", &format!("https://api.github.com/repos/{REPO}/{path}")])
        .stderr(Stdio::null())
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err("no se pudo consultar GitHub".into());
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Ultimo commit de la rama principal cuyo CI no fallo: Ok(Some(sha)) si es distinto del actual.
pub fn check() -> Result<Option<String>, String> {
    let j = crate::json::Json::parse(&api(&format!("commits/{BRANCH}"))?)?;
    let sha = j.get("sha").and_then(|v| v.str()).ok_or("respuesta inesperada de GitHub")?.to_string();
    if sha == BUILD_SHA {
        return Ok(None);
    }
    // No actualizar a un commit cuyo CI fallo o sigue en curso.
    if let Ok(r) = api(&format!("commits/{sha}/check-runs")) {
        if let Ok(c) = crate::json::Json::parse(&r) {
            for run in c.get("check_runs").and_then(|v| v.arr()).unwrap_or(&[]) {
                let status = run.get("status").and_then(|v| v.str()).unwrap_or("");
                let concl = run.get("conclusion").and_then(|v| v.str()).unwrap_or("");
                if status != "completed" || !matches!(concl, "success" | "skipped" | "neutral") {
                    return Ok(None);
                }
            }
        }
    }
    Ok(Some(sha))
}

fn lock_path() -> PathBuf {
    cache_dir().join("update.lock")
}

fn updating() -> bool {
    // un lock de menos de 1 h indica una compilacion en curso
    std::fs::metadata(lock_path()).and_then(|m| m.modified()).is_ok_and(|t| t.elapsed().unwrap_or_default() < Duration::from_secs(3600))
}

/// Lanza `cargo install` del commit dado. `background`: proceso separado con baja prioridad.
pub fn install(sha: &str, background: bool) -> Result<(), String> {
    let cargo = cargo().ok_or("no se encontro cargo (instala Rust desde https://rustup.rs)")?;
    let root = install_root();
    let dir = cache_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let log = dir.join("update.log");
    let lock = lock_path();
    let script = format!(
        "touch '{lock}'; RUSTFLAGS='-C target-cpu=native' CARDINAL_GIT_SHA='{sha}' {nice}'{cargo}' install --git https://github.com/{REPO} --rev '{sha}' --bin cardinal --root '{root}' --force --locked {redir}; s=$?; rm -f '{lock}'; exit $s",
        lock = lock.display(),
        nice = if background { "nice -n 19 " } else { "" },
        cargo = cargo.display(),
        root = root.display(),
        redir = if background { format!("> '{}' 2>&1", log.display()) } else { String::new() },
    );
    let mut c = Command::new("bash");
    c.args(["-c", &script]);
    if background {
        c.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().map_err(|e| e.to_string())?;
        Ok(())
    } else {
        let s = c.status().map_err(|e| e.to_string())?;
        if s.success() { Ok(()) } else { Err("la compilacion de la actualizacion fallo".into()) }
    }
}

/// Comprobacion automatica al arrancar (como mucho cada 6 h, sin bloquear mas de ~6 s).
pub fn auto() {
    if std::env::var("CARDINAL_NO_UPDATE").is_ok() || BUILD_SHA == "unknown" {
        return;
    }
    let stamp = cache_dir().join("last_check");
    let recent = std::fs::metadata(&stamp).and_then(|m| m.modified()).is_ok_and(|t| SystemTime::now().duration_since(t).unwrap_or_default() < CHECK_EVERY);
    if recent || updating() {
        return;
    }
    let _ = std::fs::create_dir_all(cache_dir());
    let _ = std::fs::write(&stamp, BUILD_SHA);
    if let Ok(Some(sha)) = check() {
        match install(&sha, true) {
            Ok(()) => eprintln!(
                "\x1b[33m[cardinal] hay una version nueva ({}); se esta compilando en segundo plano y se usara en el proximo arranque.\x1b[0m",
                &sha[..7.min(sha.len())]
            ),
            Err(e) => eprintln!("\x1b[33m[cardinal] hay una version nueva pero no se pudo actualizar: {e}\x1b[0m"),
        }
    }
}

/// `cardinal update`: comprobar y actualizar ahora, mostrando la compilacion.
pub fn cmd() -> Result<(), String> {
    eprintln!("version instalada: {} ({})", env!("CARGO_PKG_VERSION"), &BUILD_SHA[..7.min(BUILD_SHA.len())]);
    match check()? {
        None => {
            eprintln!("ya tienes la ultima version.");
            Ok(())
        }
        Some(sha) => {
            eprintln!("actualizando a {} ...", &sha[..7]);
            install(&sha, false)?;
            let _ = std::fs::write(cache_dir().join("last_check"), &sha);
            eprintln!("listo: cardinal actualizado a {}.", &sha[..7]);
            Ok(())
        }
    }
}
