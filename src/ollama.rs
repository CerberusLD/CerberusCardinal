//! Usa directamente los modelos ya descargados por Ollama (sin duplicar archivos):
//! `cerberus run qwen3:1.7b-q4_K_M` resuelve el manifiesto y abre el blob GGUF.

use crate::json::Json;
use std::path::{Path, PathBuf};

pub struct Resolved {
    pub path: PathBuf,
    pub name: String,
    pub params: Option<Json>,
    pub system: Option<String>,
}

/// Carpeta propia de Cardinal (descargas y archivos .gguf sueltos).
pub fn cardinal_dir() -> PathBuf {
    crate::config::Config::load().models_dir()
}

/// Archivos .gguf sueltos en la carpeta de Cardinal: (nombre, ruta).
fn loose_ggufs() -> Vec<(String, PathBuf)> {
    let mut v = Vec::new();
    for e in std::fs::read_dir(cardinal_dir()).into_iter().flatten().flatten() {
        let p = e.path();
        if p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf")) && p.is_file() {
            v.push((p.file_name().unwrap().to_string_lossy().into_owned(), p));
        }
    }
    v
}

pub fn models_dirs() -> Vec<PathBuf> {
    let cardinal = cardinal_dir();
    let mut v = vec![cardinal.clone()];
    if !crate::config::Config::load().use_ollama() {
        return if cardinal.join("manifests").is_dir() { v } else { Vec::new() };
    }
    if let Ok(d) = std::env::var("CERBERUS_MODELS") {
        v.push(PathBuf::from(d));
    }
    if let Ok(d) = std::env::var("OLLAMA_MODELS") {
        v.push(PathBuf::from(d));
    }
    // OLLAMA_MODELS definido en el servicio systemd
    let mut units = vec![PathBuf::from("/etc/systemd/system/ollama.service")];
    if let Ok(rd) = std::fs::read_dir("/etc/systemd/system/ollama.service.d") {
        units.extend(rd.flatten().map(|e| e.path()));
    }
    for u in units {
        if let Ok(s) = std::fs::read_to_string(&u) {
            for line in s.lines() {
                if let Some(p) = line.find("OLLAMA_MODELS=") {
                    let val = line[p + 14..].trim_end_matches('"').trim();
                    v.push(PathBuf::from(val));
                }
            }
        }
    }
    if let Ok(h) = std::env::var("HOME") {
        v.push(Path::new(&h).join(".ollama/models"));
    }
    v.push(PathBuf::from("/usr/share/ollama/.ollama/models"));
    v.push(PathBuf::from("/var/lib/ollama/.ollama/models"));
    let mut seen = std::collections::HashSet::new();
    v.retain(|p| p.join("manifests").is_dir() && seen.insert(p.clone()));
    v
}

pub fn split_name(name: &str) -> (String, String, String, String) {
    let (base, tag) = match name.rfind(':') {
        Some(p) if !name[p..].contains('/') => (&name[..p], &name[p + 1..]),
        _ => (name, "latest"),
    };
    let parts: Vec<&str> = base.split('/').collect();
    let (host, ns, model) = match parts.len() {
        1 => ("registry.ollama.ai", "library", parts[0]),
        2 => ("registry.ollama.ai", parts[0], parts[1]),
        _ => (parts[0], parts[1], parts[2]),
    };
    (host.to_string(), ns.to_string(), model.to_string(), tag.to_string())
}

pub fn resolve(name: &str) -> Result<Resolved, String> {
    let p = Path::new(name);
    if p.is_file() {
        return Ok(Resolved {
            path: p.to_path_buf(),
            name: p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
            params: None,
            system: None,
        });
    }
    if let Some((_, p)) = loose_ggufs().into_iter().find(|(n, _)| n == name || n.strip_suffix(".gguf").is_some_and(|s| s == name)) {
        return Ok(Resolved { name: name.to_string(), path: p, params: None, system: None });
    }
    let (host, ns, model, tag) = split_name(name);
    for dir in models_dirs() {
        let mf = dir.join("manifests").join(&host).join(&ns).join(&model).join(&tag);
        let Ok(text) = std::fs::read_to_string(&mf) else { continue };
        let j = Json::parse(&text).map_err(|e| format!("manifiesto invalido {}: {e}", mf.display()))?;
        let mut out = Resolved { path: PathBuf::new(), name: name.to_string(), params: None, system: None };
        for layer in j.get("layers").and_then(|l| l.arr()).unwrap_or(&[]) {
            let mt = layer.get("mediaType").and_then(|v| v.str()).unwrap_or("");
            let dg = layer.get("digest").and_then(|v| v.str()).unwrap_or("").replace(':', "-");
            let blob = dir.join("blobs").join(&dg);
            match mt {
                "application/vnd.ollama.image.model" => out.path = blob,
                "application/vnd.ollama.image.params" => {
                    out.params = std::fs::read_to_string(&blob).ok().and_then(|s| Json::parse(&s).ok())
                }
                "application/vnd.ollama.image.system" => out.system = std::fs::read_to_string(&blob).ok(),
                _ => {}
            }
        }
        if out.path.as_os_str().is_empty() {
            return Err(format!("el manifiesto de {name} no contiene un modelo GGUF"));
        }
        return Ok(out);
    }
    Err(format!("modelo '{name}' no encontrado (ni archivo .gguf ni modelo de Ollama)"))
}

/// Lista (nombre, bytes del GGUF) de todos los modelos de Ollama disponibles.
pub fn list() -> Vec<(String, u64)> {
    let mut out = Vec::new();
    for dir in models_dirs() {
        let root = dir.join("manifests");
        let Ok(hosts) = std::fs::read_dir(&root) else { continue };
        for h in hosts.flatten() {
            for ns in std::fs::read_dir(h.path()).into_iter().flatten().flatten() {
                for m in std::fs::read_dir(ns.path()).into_iter().flatten().flatten() {
                    for t in std::fs::read_dir(m.path()).into_iter().flatten().flatten() {
                        let host = h.file_name().to_string_lossy().into_owned();
                        let nsn = ns.file_name().to_string_lossy().into_owned();
                        let mn = m.file_name().to_string_lossy().into_owned();
                        let tn = t.file_name().to_string_lossy().into_owned();
                        let name = if host == "registry.ollama.ai" && nsn == "library" {
                            format!("{mn}:{tn}")
                        } else if host == "registry.ollama.ai" {
                            format!("{nsn}/{mn}:{tn}")
                        } else {
                            format!("{host}/{nsn}/{mn}:{tn}")
                        };
                        let size = resolve(&name).ok().and_then(|r| std::fs::metadata(r.path).ok()).map(|m| m.len()).unwrap_or(0);
                        out.push((name, size));
                    }
                }
            }
        }
    }
    for (n, p) in loose_ggufs() {
        out.push((n, std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)));
    }
    out.sort();
    out.dedup_by(|a, b| a.0 == b.0);
    out
}

/// Parametros de muestreo por defecto de un modelo: los de su Modelfile de Ollama
/// si los tiene, o los valores generales de Cardinal.
pub fn default_sampler(name: &str) -> crate::sampler::SamplerCfg {
    let mut s = crate::sampler::SamplerCfg::default();
    let mut stop = Vec::new();
    if let Ok(r) = resolve(name) {
        if let Some(p) = &r.params {
            apply_params(p, &mut s, &mut stop);
        }
    }
    s
}

/// Aplica los parametros por defecto del Modelfile de Ollama al muestreador.
pub fn apply_params(p: &Json, s: &mut crate::sampler::SamplerCfg, stops: &mut Vec<String>) {
    if let Some(v) = p.get("temperature").and_then(|v| v.num()) {
        s.temperature = v as f32;
    }
    if let Some(v) = p.get("top_k").and_then(|v| v.num()) {
        s.top_k = v as usize;
    }
    if let Some(v) = p.get("top_p").and_then(|v| v.num()) {
        s.top_p = v as f32;
    }
    if let Some(v) = p.get("min_p").and_then(|v| v.num()) {
        s.min_p = v as f32;
    }
    if let Some(v) = p.get("repeat_penalty").and_then(|v| v.num()) {
        s.repeat_penalty = v as f32;
    }
    if let Some(v) = p.get("presence_penalty").and_then(|v| v.num()) {
        s.presence_penalty = v as f32;
    }
    if let Some(v) = p.get("frequency_penalty").and_then(|v| v.num()) {
        s.frequency_penalty = v as f32;
    }
    if let Some(v) = p.get("repeat_last_n").and_then(|v| v.num()) {
        s.repeat_last_n = v as usize;
    }
    if let Some(v) = p.get("seed").and_then(|v| v.num()) {
        s.seed = v as u64;
    }
    if let Some(v) = p.get("mirostat").and_then(|v| v.num()) {
        s.mirostat = v.clamp(0.0, 2.0) as u8;
    }
    if let Some(v) = p.get("mirostat_tau").and_then(|v| v.num()) {
        s.mirostat_tau = v as f32;
    }
    if let Some(v) = p.get("mirostat_eta").and_then(|v| v.num()) {
        s.mirostat_eta = v as f32;
    }
    if let Some(v) = p.get("mirostat_m").and_then(|v| v.num()) {
        s.mirostat_m = v as usize;
    }
    if let Some(a) = p.get("stop").and_then(|v| v.arr()) {
        for x in a {
            if let Some(t) = x.str() {
                if !stops.iter().any(|s| s == t) {
                    stops.push(t.to_string());
                }
            }
        }
    }
}
