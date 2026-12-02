//! Configuracion persistente de Cardinal (~/.config/cardinal/config.json):
//! carpeta de modelos (donde se descargan y desde donde se cargan), si tambien se
//! usan los modelos de Ollama, carpeta de trabajo del agente, y configuraciones
//! de agente por modelo (contexto, pasos de herramientas, max tokens).

use crate::json::{obj, Json};
use crate::sampler::SamplerCfg;
use std::collections::HashMap;
use std::path::PathBuf;

/// Configuracion de agente para un modelo concreto (guardada al usarlo).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AgentCfg {
    pub ctx: usize,
    pub max_steps: usize,
    pub max_tokens: usize,
    /// Parametros de muestreo guardados para este modelo (None = usar los del
    /// Modelfile de Ollama o los valores por defecto).
    pub sampler: Option<SamplerCfg>,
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

/// Lee los parametros de muestreo de una entrada de modelo. Devuelve None si la
/// entrada no trae ninguno (configuraciones antiguas), para no pisar el Modelfile.
fn sampler_from_json(f: &std::collections::BTreeMap<String, Json>) -> Option<SamplerCfg> {
    let mut s = SamplerCfg::default();
    let mut any = false;
    macro_rules! num {
        ($k:literal, $field:ident, $t:ty) => {
            if let Some(v) = f.get($k).and_then(|x| x.num()) {
                s.$field = v as $t;
                any = true;
            }
        };
    }
    num!("temperature", temperature, f32);
    num!("top_k", top_k, usize);
    num!("top_p", top_p, f32);
    num!("min_p", min_p, f32);
    num!("repeat_penalty", repeat_penalty, f32);
    num!("presence_penalty", presence_penalty, f32);
    num!("frequency_penalty", frequency_penalty, f32);
    num!("repeat_last_n", repeat_last_n, usize);
    num!("seed", seed, u64);
    num!("mirostat_tau", mirostat_tau, f32);
    num!("mirostat_eta", mirostat_eta, f32);
    num!("mirostat_m", mirostat_m, usize);
    if let Some(v) = f.get("mirostat").and_then(|x| x.num()) {
        s.mirostat = v.clamp(0.0, 2.0) as u8;
        any = true;
    }
    any.then_some(s)
}

impl Config {
    pub fn load() -> Config {
        let Ok(t) = std::fs::read_to_string(path()) else { return Config::default() };
        let Ok(j) = Json::parse(&t) else { return Config::default() };
        Config::from_json(&j)
    }

    /// Lee la configuracion desde JSON (sin tocar el disco).
    pub fn from_json(j: &Json) -> Config {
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
                        sampler: sampler_from_json(f),
                    });
                }
            }
            agent_cfgs = Some(hm);
        }
        Config { models_dir: s("models_dir"), workdir: s("workdir"), use_ollama: j.get("use_ollama").and_then(|v| v.bool()), agent_cfgs }
    }

    /// Serializa la configuracion a JSON (sin tocar el disco).
    pub fn to_json(&self) -> Json {
        let p = |o: &Option<PathBuf>| o.as_ref().map(|p| Json::from(p.display().to_string())).unwrap_or(Json::Null);
        let mut kv = vec![("models_dir", p(&self.models_dir)), ("workdir", p(&self.workdir))];
        if let Some(b) = self.use_ollama {
            kv.push(("use_ollama", Json::Bool(b)));
        }
        if let Some(m) = &self.agent_cfgs {
            let mut obj_map = std::collections::BTreeMap::new();
            for (k, v) in m {
                let mut f = std::collections::BTreeMap::new();
                f.insert("ctx".to_string(), Json::Num(v.ctx as f64));
                f.insert("max_steps".to_string(), Json::Num(v.max_steps as f64));
                f.insert("max_tokens".to_string(), Json::Num(v.max_tokens as f64));
                if let Some(s) = &v.sampler {
                    f.insert("temperature".to_string(), Json::Num(s.temperature as f64));
                    f.insert("top_k".to_string(), Json::Num(s.top_k as f64));
                    f.insert("top_p".to_string(), Json::Num(s.top_p as f64));
                    f.insert("min_p".to_string(), Json::Num(s.min_p as f64));
                    f.insert("repeat_penalty".to_string(), Json::Num(s.repeat_penalty as f64));
                    f.insert("presence_penalty".to_string(), Json::Num(s.presence_penalty as f64));
                    f.insert("frequency_penalty".to_string(), Json::Num(s.frequency_penalty as f64));
                    f.insert("repeat_last_n".to_string(), Json::Num(s.repeat_last_n as f64));
                    f.insert("seed".to_string(), Json::Num(s.seed as f64));
                    f.insert("mirostat".to_string(), Json::Num(s.mirostat as f64));
                    f.insert("mirostat_tau".to_string(), Json::Num(s.mirostat_tau as f64));
                    f.insert("mirostat_eta".to_string(), Json::Num(s.mirostat_eta as f64));
                    f.insert("mirostat_m".to_string(), Json::Num(s.mirostat_m as f64));
                }
                obj_map.insert(k.clone(), Json::Obj(f));
            }
            kv.push(("agent_cfgs", Json::Obj(obj_map)));
        }
        obj(kv)
    }

    pub fn save(&self) -> Result<(), String> {
        std::fs::create_dir_all(config_dir()).map_err(|e| e.to_string())?;
        std::fs::write(path(), self.to_json().dump()).map_err(|e| e.to_string())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampler_roundtrip() {
        let s = SamplerCfg {
            temperature: 0.55,
            top_p: 0.85,
            top_k: 30,
            repeat_penalty: 1.15,
            repeat_last_n: 128,
            mirostat: 0,
            ..Default::default()
        };
        let mut m = HashMap::new();
        m.insert("m".to_string(), AgentCfg { ctx: 4096, max_steps: 30, max_tokens: 768, sampler: Some(s.clone()) });
        let c = Config { agent_cfgs: Some(m), ..Default::default() };
        let c2 = Config::from_json(&c.to_json());
        let a = c2.agent_cfg("m").unwrap();
        assert_eq!(a.ctx, 4096);
        assert_eq!(a.max_tokens, 768);
        assert_eq!(a.sampler.unwrap(), s);
    }

    #[test]
    fn old_config_without_sampler() {
        let j = Json::parse(r#"{"agent_cfgs":{"m":{"ctx":2048,"max_steps":5,"max_tokens":100}}}"#).unwrap();
        let c = Config::from_json(&j);
        let a = c.agent_cfg("m").unwrap();
        assert_eq!(a.ctx, 2048);
        assert!(a.sampler.is_none());
    }
}
