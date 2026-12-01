//! Configuracion persistente de Cardinal (~/.config/cardinal/config.json):
//! carpeta de modelos (donde se descargan y desde donde se cargan), si tambien se
//! usan los modelos de Ollama, y carpeta de trabajo del agente.

use crate::json::{obj, Json};
use std::path::PathBuf;

#[derive(Clone, Debug, Default)]
pub struct Config {
    pub models_dir: Option<PathBuf>,
    pub workdir: Option<PathBuf>,
    /// None = si (por defecto)
    pub use_ollama: Option<bool>,
}

pub fn config_dir() -> PathBuf {
    let base = std::env::var("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".config"));
    base.join("cardinal")
}

fn path() -> PathBuf {
    config_dir().join("config.json")
}

/// Expande `~` y convierte rutas relativas en absolutas.
pub fn abs(p: &str) -> PathBuf {
    let p = p.trim();
    let pb = match p.strip_prefix("~") {
        Some(rest) if rest.is_empty() || rest.starts_with('/') => PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(rest.trim_start_matches('/')),
        _ => PathBuf::from(p),
    };
    if pb.is_absolute() {
        pb
    } else {
        std::env::current_dir().map(|c| c.join(&pb)).unwrap_or(pb)
    }
}

impl Config {
    pub fn load() -> Config {
        let Ok(t) = std::fs::read_to_string(path()) else { return Config::default() };
        let Ok(j) = Json::parse(&t) else { return Config::default() };
        let s = |k: &str| j.get(k).and_then(|v| v.str()).filter(|s| !s.is_empty()).map(PathBuf::from);
        Config { models_dir: s("models_dir"), workdir: s("workdir"), use_ollama: j.get("use_ollama").and_then(|v| v.bool()) }
    }

    pub fn save(&self) -> Result<(), String> {
        std::fs::create_dir_all(config_dir()).map_err(|e| e.to_string())?;
        let p = |o: &Option<PathBuf>| o.as_ref().map(|p| Json::from(p.display().to_string())).unwrap_or(Json::Null);
        let mut kv = vec![("models_dir", p(&self.models_dir)), ("workdir", p(&self.workdir))];
        if let Some(b) = self.use_ollama {
            kv.push(("use_ollama", Json::Bool(b)));
        }
        std::fs::write(path(), obj(kv).dump()).map_err(|e| e.to_string())
    }

    /// Carpeta de modelos de Cardinal (descargas): configurada, CARDINAL_MODELS, o ~/.local/share/cardinal/models.
    pub fn models_dir(&self) -> PathBuf {
        if let Ok(d) = std::env::var("CARDINAL_MODELS") {
            return abs(&d);
        }
        self.models_dir.clone().unwrap_or_else(|| {
            let base = std::env::var("XDG_DATA_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".local/share"));
            base.join("cardinal").join("models")
        })
    }

    pub fn use_ollama(&self) -> bool {
        self.use_ollama.unwrap_or(true)
    }
}
