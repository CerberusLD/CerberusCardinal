//! Configuracion persistente de Cardinal (~/.config/cardinal/config.json):
//! carpeta de modelos (donde se descargan y desde donde se cargan), si tambien se
//! usan los modelos de Ollama, carpeta de trabajo del agente, y configuraciones
//! de agente por modelo (contexto, pasos de herramientas, max tokens).

use crate::json::{obj, Json};
use std::collections::HashMap;
use std::path::PathBuf;

/// Configuracion de agente para un modelo concreto (guardada al usarlo).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AgentCfg {
    pub ctx: usize,
    pub max_steps: usize,
    pub max_tokens: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Config {
    pub models_dir: Option<PathBuf>,
    pub workdir: Option<PathBuf>,
    /// None = si (por defecto)
    pub use_ollama: Option<bool>,
    /// Configuraciones de agente por modelo: nombre -> AgentCfg.
    pub agent_cfgs: Option<HashMap<String, AgentCfg>>,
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
        let mut agent_cfgs = None;
        if let Some(Json::Obj(m)) = j.get("agent_cfgs") {
            let mut hm = HashMap::new();
            for (k, v) in m {
                if let Json::Obj(f) = v {
                    hm.insert(k.clone(), AgentCfg {
                        ctx: f.get("ctx").and_then(|x| x.num()).map(|n| n.max(64.0) as usize).unwrap_or(8192),
                        max_steps: f.get("max_steps").and_then(|x| x.num()).map(|n| n.max(1.0) as usize).unwrap_or(40),
                        max_tokens: f.get("max_tokens").and_then(|x| x.num()).map(|n| n.max(0.0) as usize).unwrap_or(0),
                    });
                }
            }
            agent_cfgs = Some(hm);
        }
        Config { models_dir: s("models_dir"), workdir: s("workdir"), use_ollama: j.get("use_ollama").and_then(|v| v.bool()), agent_cfgs }
    }

    pub fn save(&self) -> Result<(), String> {
        std::fs::create_dir_all(config_dir()).map_err(|e| e.to_string())?;
        let p = |o: &Option<PathBuf>| o.as_ref().map(|p| Json::from(p.display().to_string())).unwrap_or(Json::Null);
        let mut kv = vec![("models_dir", p(&self.models_dir)), ("workdir", p(&self.workdir))];
        if let Some(b) = self.use_ollama {
            kv.push(("use_ollama", Json::Bool(b)));
        }
        if let Some(m) = &self.agent_cfgs {
            let mut obj_map = std::collections::BTreeMap::new();
            for (k, v) in m {
                obj_map.insert(k.clone(), Json::Obj(vec![("ctx", Json::Num(v.ctx as f64)), ("max_steps", Json::Num(v.max_steps as f64)), ("max_tokens", Json::Num(v.max_tokens as f64))].into_iter().map(|(a, b)| (a.to_string(), b)).collect()));
            }
            kv.push(("agent_cfgs", Json::Obj(obj_map)));
        }
        std::fs::write(path(), obj(kv).dump()).map_err(|e| e.to_string())
    }

    /// Configuracion de agente guardada para un modelo (None = no hay).
    pub fn agent_cfg(&self, model: &str) -> Option<AgentCfg> {
        self.agent_cfgs.as_ref()?.get(model).cloned()
    }

    /// Guarda la configuracion de agente usada para un modelo.
    pub fn set_agent_cfg(&mut self, model: &str, cfg: &AgentCfg) -> Result<(), String> {
        self.agent_cfgs.get_or_insert_with(HashMap::new).insert(model.to_string(), cfg.clone());
        self.save()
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
