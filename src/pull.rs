//! Descarga de modelos a la carpeta de Cardinal, sin necesitar Ollama:
//! - nombres del registro de Ollama (`qwen3:4b`, `usuario/modelo:tag`)
//! - modelos GGUF de Hugging Face (`hf.co/usuario/repo:Q4_K_M`), por la misma API
//! - una URL directa a un archivo `.gguf`
//! Se guardan con la estructura de Ollama (manifests/ + blobs/), asi que Ollama
//! tambien puede usarlos si apunta a esa carpeta. Las descargas se reanudan y se
//! verifican con SHA-256.

use crate::json::Json;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const ACCEPT: &str = "Accept: application/vnd.docker.distribution.manifest.v2+json";

pub struct Plan {
    pub name: String,
    pub total: u64,
    kind: Kind,
}

enum Kind {
    Registry { host: String, ns: String, model: String, tag: String, manifest: String, blobs: Vec<(String, u64)> },
    Url { url: String, file: String },
}

fn curl_text(url: &str, headers: &[&str]) -> Result<String, String> {
    let mut c = Command::new("curl");
    c.args(["-sSL", "--max-time", "30", "-A", "cardinal"]);
    for h in headers {
        c.args(["-H", h]);
    }
    let o = c.args(["-w", "\n%{http_code}", url]).output().map_err(|e| format!("curl: {e}"))?;
    let s = String::from_utf8_lossy(&o.stdout).into_owned();
    let (body, code) = s.rsplit_once('\n').unwrap_or((&s, "0"));
    match code.trim() {
        "200" => Ok(body.to_string()),
        "404" => Err("no existe en el registro (revisa el nombre y la etiqueta)".into()),
        c => Err(format!("el registro respondio HTTP {c}")),
    }
}

/// Consulta el manifiesto / tamano sin descargar nada.
pub fn plan(name: &str) -> Result<Plan, String> {
    let name = name.trim();
    if name.starts_with("http://") || name.starts_with("https://") {
        let file = name.rsplit('/').next().unwrap_or("modelo.gguf").split('?').next().unwrap_or("modelo.gguf").to_string();
        let file = if file.to_lowercase().ends_with(".gguf") { file } else { format!("{file}.gguf") };
        let o = Command::new("curl").args(["-sSLI", "--max-time", "30", "-A", "cardinal", name]).output().map_err(|e| e.to_string())?;
        let h = String::from_utf8_lossy(&o.stdout).to_lowercase();
        let total = h.lines().filter_map(|l| l.strip_prefix("content-length:")).filter_map(|v| v.trim().parse::<u64>().ok()).last().unwrap_or(0);
        return Ok(Plan { name: file.clone(), total, kind: Kind::Url { url: name.to_string(), file } });
    }
    let name = name.strip_prefix("https://").unwrap_or(name);
    let name = name.strip_prefix("huggingface.co/").map(|r| format!("hf.co/{r}")).unwrap_or_else(|| name.to_string());
    let (host, ns, model, tag) = crate::ollama::split_name(&name);
    let url = format!("https://{host}/v2/{ns}/{model}/manifests/{tag}");
    let manifest = curl_text(&url, &[ACCEPT])?;
    let j = Json::parse(&manifest).map_err(|e| format!("manifiesto invalido: {e}"))?;
    let mut blobs = Vec::new();
    let mut has_model = false;
    let cfg = j.get("config").into_iter();
    for l in cfg.chain(j.get("layers").and_then(|v| v.arr()).unwrap_or(&[]).iter()) {
        let d = l.get("digest").and_then(|v| v.str()).ok_or("manifiesto sin digest")?.to_string();
        let sz = l.get("size").and_then(|v| v.num()).unwrap_or(0.0) as u64;
        if l.get("mediaType").and_then(|v| v.str()) == Some("application/vnd.ollama.image.model") {
            has_model = true;
        }
        blobs.push((d, sz));
    }
    if !has_model {
        return Err("ese manifiesto no contiene un modelo GGUF".into());
    }
    let total = blobs.iter().map(|b| b.1).sum();
    let display = if host == "registry.ollama.ai" && ns == "library" { format!("{model}:{tag}") } else if host == "registry.ollama.ai" { format!("{ns}/{model}:{tag}") } else { format!("{host}/{ns}/{model}:{tag}") };
    Ok(Plan { name: display, total, kind: Kind::Registry { host, ns, model, tag, manifest, blobs } })
}

fn free_space(dir: &Path) -> Option<u64> {
    let o = Command::new("df").args(["-B1", "--output=avail"]).arg(dir).output().ok()?;
    String::from_utf8_lossy(&o.stdout).lines().nth(1)?.trim().parse().ok()
}

fn sha256(p: &Path) -> Option<String> {
    let o = Command::new("sha256sum").arg(p).output().ok()?;
    Some(String::from_utf8_lossy(&o.stdout).split_whitespace().next()?.to_string())
}

/// curl con barra de progreso y reanudacion (-C -).
fn download(url: &str, dest: &Path) -> Result<(), String> {
    let s = Command::new("curl")
        .args(["-fL", "-C", "-", "--retry", "5", "--retry-delay", "2", "-#", "-A", "cardinal", "-o"])
        .arg(dest)
        .arg(url)
        .stdin(Stdio::null())
        .status()
        .map_err(|e| format!("curl: {e}"))?;
    if s.success() { Ok(()) } else { Err(format!("la descarga fallo ({s})")) }
}

/// Ejecuta la descarga. Devuelve el nombre con el que se puede usar el modelo.
pub fn run(plan: &Plan) -> Result<String, String> {
    let dir = crate::ollama::cardinal_dir();
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if let Some(free) = free_space(&dir) {
        if plan.total > 0 && free < plan.total + (256 << 20) {
            return Err(format!("espacio insuficiente en {}: hacen falta {:.2} GB y hay {:.2} GB libres", dir.display(), plan.total as f64 / 1e9, free as f64 / 1e9));
        }
    }
    match &plan.kind {
        Kind::Url { url, file } => {
            let dest = dir.join(file);
            let part = dir.join(format!("{file}.part"));
            eprintln!("descargando {file} en {}", dir.display());
            download(url, &part)?;
            let mut magic = [0u8; 4];
            let ok = std::fs::File::open(&part).and_then(|mut f| std::io::Read::read_exact(&mut f, &mut magic)).is_ok() && &magic == b"GGUF";
            if !ok {
                let _ = std::fs::remove_file(&part);
                return Err("el archivo descargado no es un GGUF".into());
            }
            std::fs::rename(&part, &dest).map_err(|e| e.to_string())?;
            Ok(file.clone())
        }
        Kind::Registry { host, ns, model, tag, manifest, blobs } => {
            let bdir = dir.join("blobs");
            std::fs::create_dir_all(&bdir).map_err(|e| e.to_string())?;
            for (i, (d, sz)) in blobs.iter().enumerate() {
                let fname = d.replace(':', "-");
                let dest = bdir.join(&fname);
                if std::fs::metadata(&dest).is_ok_and(|m| m.len() == *sz) {
                    continue;
                }
                let part: PathBuf = bdir.join(format!("{fname}-partial"));
                if *sz > (1 << 20) {
                    eprintln!("[{}/{}] {:.2} GB", i + 1, blobs.len(), *sz as f64 / 1e9);
                }
                download(&format!("https://{host}/v2/{ns}/{model}/blobs/{d}"), &part)?;
                if *sz > (1 << 20) {
                    eprint!("verificando SHA-256... ");
                    let _ = std::io::stderr().flush();
                }
                let want = d.strip_prefix("sha256:").unwrap_or(d);
                match sha256(&part) {
                    Some(h) if h == want => {}
                    Some(_) => {
                        let _ = std::fs::remove_file(&part);
                        return Err(format!("el blob {fname} esta corrupto (SHA-256 distinto); vuelve a intentarlo"));
                    }
                    None => return Err("no se pudo calcular el SHA-256 (falta sha256sum)".into()),
                }
                if *sz > (1 << 20) {
                    eprintln!("ok");
                }
                std::fs::rename(&part, &dest).map_err(|e| e.to_string())?;
            }
            let mdir = dir.join("manifests").join(host).join(ns).join(model);
            std::fs::create_dir_all(&mdir).map_err(|e| e.to_string())?;
            std::fs::write(mdir.join(tag), manifest).map_err(|e| e.to_string())?;
            Ok(plan.name.clone())
        }
    }
}

/// `cardinal pull <modelo>`
pub fn cmd(name: Option<&str>) -> Result<(), String> {
    let name = name.ok_or("uso: cardinal pull <modelo de Ollama | hf.co/usuario/repo:quant | URL .gguf>")?;
    eprintln!("consultando {name}...");
    let p = plan(name)?;
    eprintln!("{}: {:.2} GB -> {}", p.name, p.total as f64 / 1e9, crate::ollama::cardinal_dir().display());
    let n = run(&p)?;
    eprintln!("\x1b[32m✓ listo:\x1b[0m cardinal agent {n}");
    Ok(())
}
