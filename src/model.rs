//! Transformer decoder (familias Llama / Mistral / Qwen2 / Qwen3 / Gemma2 / Gemma3)
//! ejecutado directamente sobre los pesos cuantizados mapeados en memoria.

use crate::gguf::{Gguf, Result};
use crate::pool::{Pool, SyncPtr};
use crate::kernels::{self, ActBatch};
use crate::quant::{self, GType, QK, QK_K};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    Silu,
    GeluTanh,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub arch: String,
    pub n_layer: usize,
    pub dim: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub rope_base_swa: f32,
    pub rope_scale: f32,
    pub n_rot: usize,
    pub rope_neox: bool,
    pub ctx_train: usize,
    pub act: Act,
    pub emb_scale: f32,
    pub swa_window: usize,
    pub swa_pattern: usize,
    pub attn_softcap: f32,
    pub final_softcap: f32,
    pub attn_scale: f32,
    /// Qwen3.5: la proyeccion Q incluye una compuerta por cabeza (sigmoid) para la salida de atencion.
    pub q_gate: bool,
    /// Capas recurrentes Gated DeltaNet (Qwen3.5); None en modelos solo de atencion.
    pub ssm: Option<SsmCfg>,
    /// Indice de cada capa en la cache KV (las capas recurrentes no ocupan sitio).
    pub kv_slot: Vec<usize>,
    pub n_kv_layers: usize,
}

/// Hiperparametros de las capas Gated DeltaNet.
#[derive(Clone, Debug)]
pub struct SsmCfg {
    pub conv_k: usize,
    /// cabezas de K/Q (grupos) y de V
    pub nk: usize,
    pub nv: usize,
    /// dimension por cabeza (estado de nv x dk x dv)
    pub dk: usize,
    pub dv: usize,
}

impl SsmCfg {
    pub fn channels(&self) -> usize {
        2 * self.nk * self.dk + self.nv * self.dv
    }
    pub fn d_inner(&self) -> usize {
        self.nv * self.dv
    }
}

impl Config {
    pub fn is_swa(&self, l: usize) -> bool {
        match self.swa_pattern {
            0 => false,
            p => l % p < p - 1,
        }
    }
}

/// Tensor de pesos dentro del mmap.
#[derive(Clone, Copy)]
pub struct W {
    pub(crate) ptr: *const u8,
    pub ty: GType,
    pub cols: usize,
    pub rows: usize,
    pub(crate) row_bytes: usize,
    /// distancia en bytes entre filas (== row_bytes salvo en vistas de columnas)
    pub(crate) stride: usize,
}
unsafe impl Send for W {}
unsafe impl Sync for W {}

impl W {
    #[inline(always)]
    pub fn row(&self, r: usize) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.add(r * self.stride), self.row_bytes) }
    }
    /// Vista de las filas [r0, r1).
    pub fn rows_range(&self, r0: usize, r1: usize) -> W {
        W { ptr: unsafe { self.ptr.add(r0 * self.stride) }, rows: r1 - r0, ..*self }
    }
    /// Vista de las columnas [c0, c1) (alineadas al bloque del tipo).
    pub fn cols_range(&self, c0: usize, c1: usize) -> W {
        let blk = self.ty.block();
        assert!(c0 % blk == 0 && c1 % blk == 0);
        W {
            ptr: unsafe { self.ptr.add(self.ty.row_bytes(c0)) },
            cols: c1 - c0,
            row_bytes: self.ty.row_bytes(c1 - c0),
            ..*self
        }
    }
    pub fn bytes(&self) -> usize {
        self.row_bytes * self.rows
    }
}

pub struct Layer {
    pub(crate) attn_norm: Vec<f32>,
    pub(crate) wq: W,
    pub(crate) wk: W,
    pub(crate) wv: W,
    pub(crate) wo: W,
    pub(crate) bq: Option<Vec<f32>>,
    pub(crate) bk: Option<Vec<f32>>,
    pub(crate) bv: Option<Vec<f32>>,
    pub(crate) q_norm: Option<Vec<f32>>,
    pub(crate) k_norm: Option<Vec<f32>>,
    pub(crate) post_attn_norm: Option<Vec<f32>>,
    pub(crate) ffn_norm: Vec<f32>,
    pub(crate) w_gate: W,
    pub(crate) w_up: W,
    pub(crate) w_down: W,
    pub(crate) post_ffn_norm: Option<Vec<f32>>,
    pub(crate) ssm: Option<SsmLayer>,
}

/// Pesos de una capa Gated DeltaNet.
pub struct SsmLayer {
    pub(crate) wqkv: W,
    pub(crate) wz: W,
    pub(crate) w_alpha: W,
    pub(crate) w_beta: W,
    /// [canal][k] del conv1d causal
    pub(crate) conv: Vec<f32>,
    pub(crate) dt_bias: Vec<f32>,
    /// -exp(A_log)
    pub(crate) a: Vec<f32>,
    pub(crate) norm: Vec<f32>,
    pub(crate) wout: W,
}

pub struct Model {
    pub cfg: Config,
    pub gguf: Gguf,
    pub(crate) tok_embd: W,
    pub(crate) output: W,
    pub(crate) output_norm: Vec<f32>,
    pub(crate) rope_freqs: Option<Vec<f32>>,
    pub(crate) layers: Vec<Layer>,
}

fn arch_key(g: &Gguf, arch: &str, k: &str) -> Option<f64> {
    let key = format!("{arch}.{k}");
    match g.get(&key) {
        Some(v) => v.as_f64().or_else(|| v.as_arr().and_then(|a| a.first()).and_then(|x| x.as_f64())),
        None => None,
    }
}

impl Model {
    pub fn load(path: &Path) -> Result<Model> {
        let gguf = Gguf::open(path)?;
        let arch = gguf.arch().to_string();
        let supported = ["llama", "mistral", "qwen2", "qwen3", "qwen35", "gemma2", "gemma3", "granite", "internlm2", "k2-horizon"];
        if !supported.contains(&arch.as_str()) {
            return Err(format!(
                "arquitectura '{arch}' aun no soportada (soportadas: {})",
                supported.join(", ")
            ));
        }
        let req = |k: &str| -> Result<usize> {
            arch_key(&gguf, &arch, k).map(|v| v as usize).ok_or_else(|| format!("falta metadato {arch}.{k}"))
        };
        let n_layer = req("block_count")?;
        let dim = req("embedding_length")?;
        let n_head = req("attention.head_count")?;
        let n_kv = arch_key(&gguf, &arch, "attention.head_count_kv").map(|v| v as usize).unwrap_or(n_head);
        let head_dim = arch_key(&gguf, &arch, "attention.key_length").map(|v| v as usize).unwrap_or(dim / n_head);
        let ffn = req("feed_forward_length")?;
        let eps = arch_key(&gguf, &arch, "attention.layer_norm_rms_epsilon").unwrap_or(1e-5) as f32;
        let rope_base = arch_key(&gguf, &arch, "rope.freq_base").unwrap_or(10000.0) as f32;
        let n_rot = arch_key(&gguf, &arch, "rope.dimension_count").map(|v| v as usize).unwrap_or(head_dim);
        let ctx_train = arch_key(&gguf, &arch, "context_length").map(|v| v as usize).unwrap_or(4096);
        let gemma = arch.starts_with("gemma");
        let rope_neox = matches!(arch.as_str(), "qwen2" | "qwen3" | "qwen35" | "gemma2" | "gemma3" | "k2-horizon");
        let mut rope_scale = 1.0f32;
        match gguf.get_str(&format!("{arch}.rope.scaling.type")) {
            Some("linear") => {
                let f = arch_key(&gguf, &arch, "rope.scaling.factor").unwrap_or(1.0) as f32;
                if f > 0.0 {
                    rope_scale = 1.0 / f;
                }
            }
            Some("none") | None => {}
            Some(other) => eprintln!("[aviso] escalado RoPE '{other}' no implementado; se ignora"),
        }
        let (swa_window, swa_pattern, rope_base_swa) = match arch.as_str() {
            "gemma3" => (
                arch_key(&gguf, &arch, "attention.sliding_window").unwrap_or(512.0) as usize,
                6,
                arch_key(&gguf, &arch, "rope.freq_base_swa").unwrap_or(10000.0) as f32,
            ),
            "gemma2" => (arch_key(&gguf, &arch, "attention.sliding_window").unwrap_or(4096.0) as usize, 2, rope_base),
            _ => (0, 0, rope_base),
        };
        let attn_softcap = arch_key(&gguf, &arch, "attn_logit_softcapping").unwrap_or(0.0) as f32;
        let final_softcap = arch_key(&gguf, &arch, "final_logit_softcapping").unwrap_or(0.0) as f32;

        let t = |name: &str| -> Result<W> {
            let ti = gguf.tensors.get(name).ok_or_else(|| format!("falta tensor {name}"))?;
            let ty = GType::from_id(ti.type_id).ok_or_else(|| {
                format!("tensor {name}: cuantizacion {} no soportada aun", quant::type_name_id(ti.type_id))
            })?;
            let cols = ti.dims[0] as usize;
            let rows = ti.dims.iter().skip(1).product::<u64>() as usize;
            if cols % ty.block() != 0 {
                return Err(format!("tensor {name}: columnas {cols} no multiplo del bloque"));
            }
            let data = gguf.tensor_data(ti);
            Ok(W { ptr: data.as_ptr(), ty, cols, rows, row_bytes: ty.row_bytes(cols), stride: ty.row_bytes(cols) })
        };
        let vecf = |name: &str| -> Result<Vec<f32>> {
            let w = t(name)?;
            let mut out = vec![0f32; w.cols * w.rows];
            let all = unsafe { std::slice::from_raw_parts(w.ptr, w.bytes()) };
            quant::dequant_row(w.ty, all, &mut out);
            Ok(out)
        };
        let opt = |name: &str| -> Option<Vec<f32>> {
            if gguf.tensors.contains_key(name) { vecf(name).ok() } else { None }
        };

        let tok_embd = t("token_embd.weight")?;
        let vocab = tok_embd.rows;
        let output = if gguf.tensors.contains_key("output.weight") { t("output.weight")? } else { tok_embd };
        let output_norm = vecf("output_norm.weight")?;
        let rope_freqs = opt("rope_freqs.weight");

        let qwen35 = arch == "qwen35";
        let ssm_cfg = if qwen35 {
            Some(SsmCfg {
                conv_k: req("ssm.conv_kernel")?,
                nk: req("ssm.group_count")?,
                nv: req("ssm.time_step_rank")?,
                dk: req("ssm.state_size")?,
                dv: req("ssm.inner_size")? / req("ssm.time_step_rank")?,
            })
        } else {
            None
        };
        let mut layers = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let p = |s: &str| format!("blk.{l}.{s}");
            if qwen35 && gguf.tensors.contains_key(&p("attn_qkv.weight")) {
                // capa recurrente: los campos de atencion apuntan a pesos validos pero no se usan
                let wqkv = t(&p("attn_qkv.weight"))?;
                let sc = ssm_cfg.as_ref().unwrap();
                let conv = vecf(&p("ssm_conv1d.weight"))?;
                if conv.len() != sc.channels() * sc.conv_k {
                    return Err(format!("ssm_conv1d de tamano inesperado en la capa {l}"));
                }
                let wout = t(&p("ssm_out.weight"))?;
                layers.push(Layer {
                    attn_norm: vecf(&p("attn_norm.weight"))?,
                    wq: wqkv,
                    wk: wqkv,
                    wv: wqkv,
                    wo: wout,
                    bq: None,
                    bk: None,
                    bv: None,
                    q_norm: None,
                    k_norm: None,
                    post_attn_norm: None,
                    // en Qwen3.5 "post_attention_norm" es la norma previa al FFN
                    ffn_norm: vecf(&p("post_attention_norm.weight"))?,
                    w_gate: t(&p("ffn_gate.weight"))?,
                    w_up: t(&p("ffn_up.weight"))?,
                    w_down: t(&p("ffn_down.weight"))?,
                    post_ffn_norm: None,
                    ssm: Some(SsmLayer {
                        wqkv,
                        wz: t(&p("attn_gate.weight"))?,
                        w_alpha: t(&p("ssm_alpha.weight"))?,
                        w_beta: t(&p("ssm_beta.weight"))?,
                        conv,
                        dt_bias: vecf(&p("ssm_dt.bias"))?,
                        a: vecf(&p("ssm_a"))?,
                        norm: vecf(&p("ssm_norm.weight"))?,
                        wout,
                    }),
                });
                continue;
            }
            if gguf.tensors.contains_key(&p("attn_qkv.weight")) {
                return Err("modelos con QKV fusionado aun no soportados".into());
            }
            let (ffn_norm, post_attn_norm) = if qwen35 {
                (vecf(&p("post_attention_norm.weight"))?, None)
            } else {
                (vecf(&p("ffn_norm.weight"))?, opt(&p("post_attention_norm.weight")))
            };
            layers.push(Layer {
                attn_norm: vecf(&p("attn_norm.weight"))?,
                wq: t(&p("attn_q.weight"))?,
                wk: t(&p("attn_k.weight"))?,
                wv: t(&p("attn_v.weight"))?,
                wo: t(&p("attn_output.weight"))?,
                bq: opt(&p("attn_q.bias")),
                bk: opt(&p("attn_k.bias")),
                bv: opt(&p("attn_v.bias")),
                q_norm: opt(&p("attn_q_norm.weight")),
                k_norm: opt(&p("attn_k_norm.weight")),
                post_attn_norm,
                ffn_norm,
                w_gate: t(&p("ffn_gate.weight"))?,
                w_up: t(&p("ffn_up.weight"))?,
                w_down: t(&p("ffn_down.weight"))?,
                post_ffn_norm: opt(&p("post_ffw_norm.weight")),
                ssm: None,
            });
        }
        let first_attn = layers.iter().position(|l| l.ssm.is_none()).ok_or("el modelo no tiene capas de atencion")?;
        let q_dim = layers[first_attn].wq.rows / if qwen35 { 2 } else { 1 };
        let head_dim = if q_dim % n_head == 0 { q_dim / n_head } else { head_dim };
        let mut kv_slot = Vec::with_capacity(n_layer);
        let mut n_kv_layers = 0;
        for l in &layers {
            kv_slot.push(n_kv_layers);
            if l.ssm.is_none() {
                n_kv_layers += 1;
            }
        }
        let cfg = Config {
            arch: arch.clone(),
            n_layer,
            dim,
            n_head,
            n_kv,
            head_dim,
            ffn,
            vocab,
            eps,
            rope_base,
            rope_base_swa,
            rope_scale,
            n_rot: n_rot.min(head_dim),
            rope_neox,
            ctx_train,
            act: if gemma { Act::GeluTanh } else { Act::Silu },
            emb_scale: if gemma { (dim as f32).sqrt() } else { 1.0 },
            swa_window,
            swa_pattern,
            attn_softcap,
            final_softcap,
            attn_scale: 1.0 / (head_dim as f32).sqrt(),
            q_gate: qwen35,
            ssm: ssm_cfg,
            kv_slot,
            n_kv_layers,
        };
        Ok(Model { cfg, gguf, tok_embd, output, output_norm, rope_freqs, layers })
    }

    pub fn weights_bytes(&self) -> usize {
        let mut s = self.tok_embd.bytes();
        if self.output.ptr != self.tok_embd.ptr {
            s += self.output.bytes();
        }
        for l in &self.layers {
            for w in [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down] {
                s += w.bytes();
            }
        }
        s
    }

    pub fn quant_summary(&self) -> String {
        let mut m: std::collections::BTreeMap<&str, usize> = Default::default();
        for l in &self.layers {
            for w in [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down] {
                *m.entry(w.ty.name()).or_default() += 1;
            }
        }
        *m.entry(self.output.ty.name()).or_default() += 1;
        m.iter().map(|(k, v)| format!("{k}x{v}")).collect::<Vec<_>>().join(" ")
    }
}


// ------------------------------------------------------------ perfil ----
/// Perfilador interno por fases (CERBERUS_PROFILE=1).
pub mod prof {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;
    pub const NAMES: [&str; 8] = ["cuantizar", "qkv", "atencion", "wo", "gate+up", "down", "norm/rope", "logits"];
    pub static T: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
    pub fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("CERBERUS_PROFILE").is_ok())
    }
    #[inline]
    pub fn add(i: usize, t0: Option<std::time::Instant>) -> Option<std::time::Instant> {
        if let Some(t) = t0 {
            T[i].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if on() { Some(std::time::Instant::now()) } else { None }
    }
    pub fn report() {
        if !on() {
            return;
        }
        let tot: u64 = T.iter().map(|t| t.load(Ordering::Relaxed)).sum();
        eprintln!("[perfil] total {:.1} ms", tot as f64 / 1e6);
        for (i, n) in NAMES.iter().enumerate() {
            let v = T[i].swap(0, Ordering::Relaxed);
            eprintln!("  {:<10} {:>9.1} ms  {:>5.1}%", n, v as f64 / 1e6, 100.0 * v as f64 / tot.max(1) as f64);
        }
    }
}

// ------------------------------------------------------------- estado ----

pub const MAX_BATCH: usize = 256;
const ROWS_PER_CHUNK: usize = 16;
const ATT_TB: usize = 4;
/// Filas de logits reservadas (verificacion especulativa: 1 + borrador).
pub const LOGIT_ROWS: usize = 16;

/// Activaciones cuantizadas para B tokens, en los dos formatos que usan los kernels:
/// Q8_0 (escala por 32) y Q8_K (escala por 256 + sumas por 16).
struct Acts {
    q0: Vec<i8>,
    d0: Vec<f32>,
    s0: Vec<i32>,
    qk: Vec<i8>,
    dk: Vec<f32>,
    bk: Vec<i32>,
    n: usize,
}

impl Acts {
    fn new(max_n: usize) -> Acts {
        let cap = max_n * MAX_BATCH;
        Acts {
            q0: vec![0; cap],
            d0: vec![0.0; cap / QK],
            s0: vec![0; cap / QK],
            qk: vec![0; cap],
            dk: vec![0.0; cap / QK_K + MAX_BATCH],
            bk: vec![0; cap / 16],
            n: 0,
        }
    }

    /// Cuantiza B filas de `x` (en paralelo) en los formatos que necesitan `ws`.
    fn quantize(&mut self, pool: &Pool, ws: &[&W], x: &[f32], b: usize, n: usize) {
        self.n = n;
        let need_k = n % QK_K == 0 && ws.iter().any(|w| kernels::uses_q8k(w.ty));
        let need_0 = ws.iter().any(|w| !w.ty.is_float() && !(need_k && kernels::uses_q8k(w.ty)));
        let p = (
            SyncPtr(self.q0.as_mut_ptr()),
            SyncPtr(self.d0.as_mut_ptr()),
            SyncPtr(self.s0.as_mut_ptr()),
            SyncPtr(self.qk.as_mut_ptr()),
            SyncPtr(self.dk.as_mut_ptr()),
            SyncPtr(self.bk.as_mut_ptr()),
        );
        let job = |t: usize| unsafe {
            let xr = &x[t * n..(t + 1) * n];
            if need_0 {
                let nb = n / QK;
                quant::quantize_row_q8(xr, p.0.slice(t * n, n), p.1.slice(t * nb, nb), p.2.slice(t * nb, nb));
            }
            if need_k {
                let nb = n / QK_K;
                kernels::quantize_row_q8k(xr, p.3.slice(t * n, n), p.4.slice(t * nb, nb), p.5.slice(t * nb * 16, nb * 16));
            }
        };
        if b == 1 {
            job(0);
        } else {
            pool.run(|tid, nth| {
                let mut t = tid;
                while t < b {
                    job(t);
                    t += nth;
                }
            });
        }
    }

    fn batch<'a>(&'a self, x: &'a [f32]) -> ActBatch<'a> {
        ActBatch { n: self.n, q0: &self.q0, d0: &self.d0, s0: &self.s0, qk: &self.qk, dk: &self.dk, bk: &self.bk, f: x }
    }
}

/// CERBERUS_REF=1: matmul de referencia exacto en f32 (para depurar precision).
fn ref_mode() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("CERBERUS_REF").is_ok())
}

/// Multiplica varias matrices por la misma entrada en un unico despacho paralelo.
/// Trabajo repartido dinamicamente en bloques de filas; dentro de cada bloque se
/// recorren grupos de 4 tokens para que pesos (L1) y activaciones se reutilicen.
fn matmul_multi(pool: &Pool, jobs: &[(&W, SyncPtr<f32>)], acts: &Acts, x: &[f32], b: usize) {
    let mut starts = Vec::with_capacity(jobs.len() + 1);
    let mut total = 0usize;
    for (w, _) in jobs {
        starts.push(total);
        total += w.rows.div_ceil(ROWS_PER_CHUNK);
    }
    starts.push(total);
    let ab = acts.batch(x);
    let counter = AtomicUsize::new(0);
    pool.run(|_, _| loop {
        let c = counter.fetch_add(1, Ordering::Relaxed);
        if c >= total {
            break;
        }
        let mut j = 0;
        while starts[j + 1] <= c {
            j += 1;
        }
        let (w, out) = jobs[j];
        let r0 = (c - starts[j]) * ROWS_PER_CHUNK;
        let r1 = (r0 + ROWS_PER_CHUNK).min(w.rows);
        if ref_mode() {
            // Referencia exacta en f32 (depuracion): pesos decuantizados x activacion sin cuantizar.
            let mut wf = vec![0f32; w.cols];
            for r in r0..r1 {
                quant::dequant_row(w.ty, w.row(r), &mut wf);
                for t in 0..b {
                    unsafe { out.write(t * w.rows + r, quant::dot_f32(&wf, &x[t * w.cols..(t + 1) * w.cols])) };
                }
            }
            continue;
        }
        let mut t = 0;
        while t < b {
            let nt = (b - t).min(kernels::NT_MAX);
            for r in r0..r1 {
                let mut o = [0f32; kernels::NT_MAX];
                kernels::dot_multi(w.ty, w.row(r), &ab, t, nt, &mut o);
                for k in 0..nt {
                    unsafe { out.write((t + k) * w.rows + r, o[k]) };
                }
            }
            t += nt;
        }
    });
}

fn rmsnorm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let k = 1.0 / (ss + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * k * w[i];
    }
}

fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let k = 1.0 / (ss + eps).sqrt();
    for i in 0..x.len() {
        x[i] *= k * w[i];
    }
}

#[inline]
fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub struct State {
    pub ctx: usize,
    k_cache: Vec<u16>,
    v_cache: Vec<u16>,
    x: Vec<f32>,
    xb: Vec<f32>,
    xb2: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    att: Vec<f32>,
    acts: Acts,
    pub logits: Vec<f32>,
    inv_freq: Vec<f32>,
    inv_freq_swa: Vec<f32>,
    /// Q con compuerta intercalada (Qwen3.5) y la compuerta separada
    qg: Vec<f32>,
    gate: Vec<f32>,
    /// capas recurrentes: proyecciones, estado del conv y matriz de estado por capa
    ssm_qkv: Vec<f32>,
    ssm_z: Vec<f32>,
    ssm_a: Vec<f32>,
    ssm_b: Vec<f32>,
    ssm_o: Vec<f32>,
    conv_state: Vec<Vec<f32>>,
    ssm_state: Vec<Vec<f32>>,
    /// Qwen3.5: FFN y logits en la GPU (la atencion y Gated DeltaNet siguen en la CPU).
    pub qgpu: Option<crate::gpu::QwenGpu>,
}

impl State {
    pub fn new(m: &Model, ctx: usize, threads: usize) -> State {
        let c = &m.cfg;
        let kv_len = c.n_kv_layers * c.n_kv * ctx * c.head_dim;
        let qd = c.n_head * c.head_dim;
        let kvd = c.n_kv * c.head_dim;
        let ssm_in = c.ssm.as_ref().map(|s| s.d_inner()).unwrap_or(0);
        let maxn = c.dim.max(c.ffn).max(qd).max(ssm_in);
        let (sc_ch, sc_in, sc_nv, conv_len, st_len) = match &c.ssm {
            Some(s) => (s.channels(), s.d_inner(), s.nv, s.channels() * (s.conv_k - 1), s.nv * s.dk * s.dv),
            None => (0, 0, 0, 0, 0),
        };
        let rec = |len: usize| -> Vec<Vec<f32>> { m.layers.iter().map(|l| if l.ssm.is_some() { vec![0f32; len] } else { Vec::new() }).collect() };
        let mk_freq = |base: f32, ff: Option<&Vec<f32>>| -> Vec<f32> {
            (0..c.n_rot / 2)
                .map(|i| {
                    let mut f = base.powf(-2.0 * i as f32 / c.n_rot as f32);
                    if let Some(ff) = ff {
                        f /= ff[i];
                    }
                    f
                })
                .collect()
        };
        State {
            ctx,
            k_cache: vec![0; kv_len],
            v_cache: vec![0; kv_len],
            x: vec![0.0; MAX_BATCH * c.dim],
            xb: vec![0.0; MAX_BATCH * maxn],
            xb2: vec![0.0; MAX_BATCH * maxn],
            q: vec![0.0; MAX_BATCH * qd],
            k: vec![0.0; MAX_BATCH * kvd],
            v: vec![0.0; MAX_BATCH * kvd],
            hb: vec![0.0; MAX_BATCH * c.ffn],
            hb2: vec![0.0; MAX_BATCH * c.ffn],
            att: vec![0.0; threads * ATT_TB * (m.cfg.n_head / m.cfg.n_kv) * ctx],
            acts: Acts::new(maxn),
            logits: vec![0.0; c.vocab * LOGIT_ROWS],
            inv_freq: mk_freq(c.rope_base, m.rope_freqs.as_ref()),
            inv_freq_swa: mk_freq(c.rope_base_swa, None),
            qg: if c.q_gate { vec![0.0; MAX_BATCH * 2 * qd] } else { Vec::new() },
            gate: if c.q_gate { vec![0.0; MAX_BATCH * qd] } else { Vec::new() },
            ssm_qkv: vec![0.0; MAX_BATCH * sc_ch],
            ssm_z: vec![0.0; MAX_BATCH * sc_in],
            ssm_a: vec![0.0; MAX_BATCH * sc_nv],
            ssm_b: vec![0.0; MAX_BATCH * sc_nv],
            ssm_o: vec![0.0; MAX_BATCH * sc_in],
            conv_state: rec(conv_len),
            ssm_state: rec(st_len),
            qgpu: None,
        }
    }

    /// Copia del estado recurrente (para volver a un punto anterior de la secuencia).
    pub fn snapshot_recurrent(&self) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        (self.conv_state.clone(), self.ssm_state.clone())
    }
    pub fn restore_recurrent(&mut self, s: &(Vec<Vec<f32>>, Vec<Vec<f32>>)) {
        self.conv_state.clone_from(&s.0);
        self.ssm_state.clone_from(&s.1);
    }

    /// Pone a cero el estado de las capas recurrentes (nueva secuencia).
    pub fn reset_recurrent(&mut self) {
        self.conv_state.iter_mut().chain(self.ssm_state.iter_mut()).for_each(|v| v.iter_mut().for_each(|x| *x = 0.0));
    }

    pub fn kv_bytes(&self) -> usize {
        (self.k_cache.len() + self.v_cache.len()) * 2
    }
}

fn rope(v: &mut [f32], n_heads: usize, hd: usize, n_rot: usize, neox: bool, cs: &[(f32, f32)]) {
    for h in 0..n_heads {
        let x = &mut v[h * hd..(h + 1) * hd];
        if neox {
            let half = n_rot / 2;
            for i in 0..half {
                let (c, s) = cs[i];
                let (a, b) = (x[i], x[i + half]);
                x[i] = a * c - b * s;
                x[i + half] = a * s + b * c;
            }
        } else {
            for i in 0..n_rot / 2 {
                let (c, s) = cs[i];
                let (a, b) = (x[2 * i], x[2 * i + 1]);
                x[2 * i] = a * c - b * s;
                x[2 * i + 1] = a * s + b * c;
            }
        }
    }
}

impl Model {
    /// Procesa `tokens` empezando en la posicion `pos0`. Si `logits` es verdadero,
    /// deja en `st.logits` la distribucion del ultimo token.
    pub fn forward(&self, pool: &Pool, st: &mut State, tokens: &[u32], pos0: usize, logits: bool) {
        let mut done = 0;
        while done < tokens.len() {
            let b = (tokens.len() - done).min(MAX_BATCH);
            let last = done + b == tokens.len();
            let mode = if logits && last { 1 } else { 0 };
            self.forward_batch(pool, st, &tokens[done..done + b], pos0 + done, mode);
            done += b;
        }
    }

    /// Como `forward`, pero deja los logits de TODOS los tokens (fila i en
    /// `st.logits[i*vocab..]`). Se usa para verificar borradores especulativos.
    pub fn forward_all_logits(&self, pool: &Pool, st: &mut State, tokens: &[u32], pos0: usize) {
        assert!(tokens.len() <= LOGIT_ROWS);
        self.forward_batch(pool, st, tokens, pos0, 2);
    }

    /// `want_logits`: 0 = ninguno, 1 = ultimo token, 2 = todos.
    fn forward_batch(&self, pool: &Pool, st: &mut State, tokens: &[u32], pos0: usize, want_logits: u8) {
        let c = &self.cfg;
        let b = tokens.len();
        let dim = c.dim;
        let hd = c.head_dim;
        let qd = c.n_head * hd;
        let kvd = c.n_kv * hd;
        let ffn = c.ffn;
        assert!(pos0 + b <= st.ctx, "contexto lleno");
        if pos0 == 0 && c.ssm.is_some() {
            st.reset_recurrent();
        }

        // Embeddings
        for (t, &tok) in tokens.iter().enumerate() {
            let tok = (tok as usize).min(self.tok_embd.rows - 1);
            let xr = &mut st.x[t * dim..(t + 1) * dim];
            quant::dequant_row(self.tok_embd.ty, self.tok_embd.row(tok), xr);
            if c.emb_scale != 1.0 {
                for v in xr.iter_mut() {
                    *v *= c.emb_scale;
                }
            }
        }

        let mut cs_all = vec![(0f32, 0f32); b * (c.n_rot / 2)];
        let mut cs_all_swa = cs_all.clone();
        for t in 0..b {
            let p = (pos0 + t) as f32;
            for i in 0..c.n_rot / 2 {
                let th = p * st.inv_freq[i] * c.rope_scale;
                cs_all[t * (c.n_rot / 2) + i] = (th.cos(), th.sin());
                let th2 = p * st.inv_freq_swa[i];
                cs_all_swa[t * (c.n_rot / 2) + i] = (th2.cos(), th2.sin());
            }
        }

        // Operaciones por token en paralelo (solo compensa con varios tokens).
        let par = |n: usize, f: &(dyn Fn(usize) + Sync)| {
            if n < 2 {
                (0..n).for_each(f)
            } else {
                pool.run(|tid, nth| {
                    let mut i = tid;
                    while i < n {
                        f(i);
                        i += nth;
                    }
                })
            }
        };
        let px = SyncPtr(st.x.as_mut_ptr());
        let pxb = SyncPtr(st.xb.as_mut_ptr());
        let pq = SyncPtr(st.q.as_mut_ptr());
        let pk = SyncPtr(st.k.as_mut_ptr());
        let pv = SyncPtr(st.v.as_mut_ptr());
        let pkc = SyncPtr(st.k_cache.as_mut_ptr());
        let pvc = SyncPtr(st.v_cache.as_mut_ptr());
        let phb = SyncPtr(st.hb.as_mut_ptr());
        let phb2 = SyncPtr(st.hb2.as_mut_ptr());
        let ctx = st.ctx;

        let mut pt = prof::add(6, None);
        for (l, ly) in self.layers.iter().enumerate() {
            let swa = c.is_swa(l);
            // ---- atencion ----
            if l == 0 {
                par(b, &|t| unsafe { rmsnorm(pxb.slice(t * dim, dim), px.slice(t * dim, dim), &ly.attn_norm, c.eps) });
            }
            pt = prof::add(6, pt);
            if let Some(sl) = &ly.ssm {
                self.ssm_layer(pool, st, l, sl, b);
                pt = prof::add(2, pt);
            } else {
            st.acts.quantize(pool, &[&ly.wq, &ly.wk, &ly.wv], &st.xb, b, dim);
            pt = prof::add(0, pt);
            let q_dst = if c.q_gate { SyncPtr(st.qg.as_mut_ptr()) } else { SyncPtr(st.q.as_mut_ptr()) };
            matmul_multi(
                pool,
                &[
                    (&ly.wq, q_dst),
                    (&ly.wk, SyncPtr(st.k.as_mut_ptr())),
                    (&ly.wv, SyncPtr(st.v.as_mut_ptr())),
                ],
                &st.acts,
                &st.xb,
                b,
            );
            pt = prof::add(1, pt);
            let cs_sel = if swa { &cs_all_swa } else { &cs_all };
            let kl = c.kv_slot[l];
            let pqg = SyncPtr(st.qg.as_mut_ptr());
            let pgate = SyncPtr(st.gate.as_mut_ptr());
            par(b, &|t| {
                let (q, k, v) = unsafe { (pq.slice(t * qd, qd), pk.slice(t * kvd, kvd), pv.slice(t * kvd, kvd)) };
                if c.q_gate {
                    // [q_h | gate_h] intercalados por cabeza
                    let (qg, gt) = unsafe { (pqg.slice(t * 2 * qd, 2 * qd), pgate.slice(t * qd, qd)) };
                    for h in 0..c.n_head {
                        q[h * hd..(h + 1) * hd].copy_from_slice(&qg[2 * h * hd..(2 * h + 1) * hd]);
                        gt[h * hd..(h + 1) * hd].copy_from_slice(&qg[(2 * h + 1) * hd..(2 * h + 2) * hd]);
                    }
                }
                if let Some(bq) = &ly.bq {
                    q.iter_mut().zip(bq).for_each(|(a, b)| *a += b);
                }
                if let Some(bk) = &ly.bk {
                    k.iter_mut().zip(bk).for_each(|(a, b)| *a += b);
                }
                if let Some(bv) = &ly.bv {
                    v.iter_mut().zip(bv).for_each(|(a, b)| *a += b);
                }
                if let Some(qn) = &ly.q_norm {
                    for h in 0..c.n_head {
                        rmsnorm_inplace(&mut q[h * hd..(h + 1) * hd], qn, c.eps);
                    }
                }
                if let Some(kn) = &ly.k_norm {
                    for h in 0..c.n_kv {
                        rmsnorm_inplace(&mut k[h * hd..(h + 1) * hd], kn, c.eps);
                    }
                }
                let cs = &cs_sel[t * (c.n_rot / 2)..(t + 1) * (c.n_rot / 2)];
                rope(q, c.n_head, hd, c.n_rot, c.rope_neox, cs);
                rope(k, c.n_kv, hd, c.n_rot, c.rope_neox, cs);
                // escribir en la cache KV (f16)
                let pos = pos0 + t;
                for h in 0..c.n_kv {
                    let off = ((kl * c.n_kv + h) * ctx + pos) * hd;
                    unsafe {
                        quant::store_f16(pkc.slice(off, hd), &k[h * hd..(h + 1) * hd]);
                        quant::store_f16(pvc.slice(off, hd), &v[h * hd..(h + 1) * hd]);
                    }
                }
            });

            pt = prof::add(6, pt);
            // Atencion GQA en bloques: cada tarea toma ATT_TB tokens x las cabezas que
            // comparten una cabeza KV; cada fila K/V se convierte de f16 una sola vez
            // y se reutiliza para todas esas consultas.
            {
                let group = c.n_head / c.n_kv;
                let n_tb = b.div_ceil(ATT_TB);
                let items = n_tb * c.n_kv;
                let counter = AtomicUsize::new(0);
                let out = SyncPtr(st.xb2.as_mut_ptr());
                let att = SyncPtr(st.att.as_mut_ptr());
                let q_all = &st.q;
                let kc = &st.k_cache;
                let vc = &st.v_cache;
                let att_stride = ATT_TB * group * ctx;
                pool.run(|tid, _| {
                    let mut kf = vec![0f32; hd];
                    loop {
                        let it = counter.fetch_add(1, Ordering::Relaxed);
                        if it >= items {
                            break;
                        }
                        let tbi = it / c.n_kv;
                        let kvh = it % c.n_kv;
                        let t_lo = tbi * ATT_TB;
                        let t_hi = (t_lo + ATT_TB).min(b);
                        let nq = (t_hi - t_lo) * group;
                        let start_of = |pos: usize| if swa && c.swa_window > 0 && pos + 1 > c.swa_window { pos + 1 - c.swa_window } else { 0 };
                        let p_lo = start_of(pos0 + t_lo);
                        let p_hi = pos0 + t_hi - 1;
                        let base = (kl * c.n_kv + kvh) * ctx;
                        let sc = unsafe { att.slice(tid * att_stride, nq * ctx) };
                        let qv = |qi: usize| {
                            let t = t_lo + qi / group;
                            let h = kvh * group + qi % group;
                            (t, &q_all[t * qd + h * hd..t * qd + (h + 1) * hd])
                        };
                        // puntuaciones: 8 consultas por pasada sobre cada fila K
                        for q0 in (0..nq).step_by(8) {
                            let q8: [&[f32]; 8] = std::array::from_fn(|j| qv((q0 + j).min(nq - 1)).1);
                            let mut s8 = [0f32; 8];
                            for p in p_lo..=p_hi {
                                quant::f16_row_to_f32(&kc[(base + p) * hd..(base + p + 1) * hd], &mut kf);
                                quant::dot8_f32(&q8, &kf, &mut s8);
                                for j in 0..8.min(nq - q0) {
                                    let qi = q0 + j;
                                    let pos = pos0 + t_lo + qi / group;
                                    if p > pos || p < start_of(pos) {
                                        continue;
                                    }
                                    let mut s = s8[j] * c.attn_scale;
                                    if c.attn_softcap > 0.0 {
                                        s = c.attn_softcap * (s / c.attn_softcap).tanh();
                                    }
                                    sc[qi * ctx + p] = s;
                                }
                            }
                        }
                        // softmax por consulta (fuera de su rango causal/ventana el peso es 0)
                        for qi in 0..nq {
                            let (t, _) = qv(qi);
                            let pos = pos0 + t;
                            let st0 = start_of(pos);
                            let row = &mut sc[qi * ctx..(qi + 1) * ctx];
                            let r = &mut row[st0..pos + 1];
                            let mx = r.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
                            let sum = quant::exp_sub_sum(r, mx);
                            let inv = 1.0 / sum;
                            r.iter_mut().for_each(|v| *v *= inv);
                            row[p_lo..st0].iter_mut().for_each(|v| *v = 0.0);
                            row[pos + 1..p_hi + 1].iter_mut().for_each(|v| *v = 0.0);
                        }
                        // suma ponderada de V: 8 consultas a la vez con la salida en registros
                        let np = p_hi + 1 - p_lo;
                        let vrows = &vc[(base + p_lo) * hd..(base + p_hi + 1) * hd];
                        let mut pad = vec![0f32; 8 * hd]; // salidas de relleno (descartadas)
                        for q0 in (0..nq).step_by(8) {
                            let w8: [&[f32]; 8] = std::array::from_fn(|j| {
                                let qi = (q0 + j).min(nq - 1);
                                &sc[qi * ctx + p_lo..qi * ctx + p_hi + 1]
                            });
                            let padp = SyncPtr(pad.as_mut_ptr());
                            let outs_init = |j: usize| -> &mut [f32] {
                                let qi = q0 + j;
                                let o = if qi < nq {
                                    let t = t_lo + qi / group;
                                    let h = kvh * group + qi % group;
                                    unsafe { out.slice(t * qd + h * hd, hd) }
                                } else {
                                    unsafe { padp.slice(j * hd, hd) }
                                };
                                o.iter_mut().for_each(|v| *v = 0.0);
                                o
                            };
                            let mut outs: [&mut [f32]; 8] = std::array::from_fn(outs_init);
                            quant::wsum8_f16(&mut outs, &w8, vrows, hd, np);
                        }
                    }
                });
            }

            pt = prof::add(2, pt);
            if c.q_gate {
                let (pxb2, pgate) = (SyncPtr(st.xb2.as_mut_ptr()), SyncPtr(st.gate.as_mut_ptr()));
                par(b, &|t| {
                    let (o, g) = unsafe { (pxb2.slice(t * qd, qd), pgate.slice(t * qd, qd)) };
                    o.iter_mut().zip(g.iter()).for_each(|(a, g)| *a *= 1.0 / (1.0 + (-*g).exp()));
                });
            }
            st.acts.quantize(pool, &[&ly.wo], &st.xb2, b, qd);
            pt = prof::add(0, pt);
            matmul_multi(pool, &[(&ly.wo, SyncPtr(st.xb.as_mut_ptr()))], &st.acts, &st.xb2, b);
            pt = prof::add(3, pt);
            }
            // residual + norma del FFN, fusionados
            par(b, &|t| {
                let (o, x) = unsafe { (pxb.slice(t * dim, dim), px.slice(t * dim, dim)) };
                if let Some(pn) = &ly.post_attn_norm {
                    rmsnorm_inplace(o, pn, c.eps);
                }
                x.iter_mut().zip(o.iter()).for_each(|(a, b)| *a += b);
                rmsnorm(o, x, &ly.ffn_norm, c.eps);
            });

            // ---- FFN ----
            pt = prof::add(6, pt);
            let xn_ptr = st.xb.as_ptr();
            let ffn_out = st.xb.as_mut_ptr();
            if let Some(qg) = st.qgpu.as_mut() {
                // GPU y CPU calculan sus filas de la misma FFN a la vez.
                if let Err(e) = qg.ffn(self, pool, l, xn_ptr, ffn_out, b) {
                    eprintln!("[cerberus] error de GPU: {e}");
                    std::process::exit(1);
                }
            } else {
                st.acts.quantize(pool, &[&ly.w_gate, &ly.w_up], &st.xb, b, dim);
                pt = prof::add(0, pt);
                matmul_multi(
                    pool,
                    &[(&ly.w_gate, SyncPtr(st.hb.as_mut_ptr())), (&ly.w_up, SyncPtr(st.hb2.as_mut_ptr()))],
                    &st.acts,
                    &st.xb,
                    b,
                );
                pt = prof::add(4, pt);
                par(b, &|t| {
                    let (g, u) = unsafe { (phb.slice(t * ffn, ffn), phb2.slice(t * ffn, ffn)) };
                    match c.act {
                        Act::Silu => g.iter_mut().zip(u.iter()).for_each(|(a, b)| *a = silu(*a) * b),
                        Act::GeluTanh => g.iter_mut().zip(u.iter()).for_each(|(a, b)| *a = gelu_tanh(*a) * b),
                    }
                });
                pt = prof::add(6, pt);
                st.acts.quantize(pool, &[&ly.w_down], &st.hb, b, ffn);
                pt = prof::add(0, pt);
                matmul_multi(pool, &[(&ly.w_down, SyncPtr(st.xb.as_mut_ptr()))], &st.acts, &st.hb, b);
            }
            pt = prof::add(5, pt);
            // residual + norma de atencion de la siguiente capa, fusionados
            let next_norm = self.layers.get(l + 1).map(|n| &n.attn_norm);
            par(b, &|t| {
                let (o, x) = unsafe { (pxb.slice(t * dim, dim), px.slice(t * dim, dim)) };
                if let Some(pn) = &ly.post_ffn_norm {
                    rmsnorm_inplace(o, pn, c.eps);
                }
                x.iter_mut().zip(o.iter()).for_each(|(a, b)| *a += b);
                if let Some(nn) = next_norm {
                    rmsnorm(o, x, nn, c.eps);
                }
            });
        }

        pt = prof::add(6, pt);
        if want_logits > 0 {
            let (t0, nrow) = if want_logits == 2 { (0, b) } else { (b - 1, 1) };
            let mut xn = vec![0f32; dim * nrow];
            for r in 0..nrow {
                let t = t0 + r;
                rmsnorm(&mut xn[r * dim..(r + 1) * dim], &st.x[t * dim..(t + 1) * dim], &self.output_norm, c.eps);
            }
            st.acts.quantize(pool, &[&self.output], &xn, nrow, dim);
            if let Some(qg) = st.qgpu.as_mut() {
                if let Err(e) = qg.logits(self, pool, &xn, nrow, &mut st.logits) {
                    eprintln!("[cerberus] error de GPU: {e}");
                    std::process::exit(1);
                }
            } else {
                matmul_multi(pool, &[(&self.output, SyncPtr(st.logits.as_mut_ptr()))], &st.acts, &xn, nrow);
            }
            if c.final_softcap > 0.0 {
                for v in st.logits[..nrow * c.vocab].iter_mut() {
                    *v = c.final_softcap * (*v / c.final_softcap).tanh();
                }
            }
        }
        prof::add(7, pt);
    }
}

impl Model {
    /// Capa Gated DeltaNet (Qwen3.5): entrada normalizada en `st.xb` (b x dim), salida en `st.xb`.
    /// Referencia: llama.cpp qwen35 + ggml gated_delta_net.
    fn ssm_layer(&self, pool: &Pool, st: &mut State, l: usize, sl: &SsmLayer, b: usize) {
        let c = &self.cfg;
        let sc = c.ssm.as_ref().unwrap();
        let (dim, ch, din, nv, nk, dk, dv, kc) = (c.dim, sc.channels(), sc.d_inner(), sc.nv, sc.nk, sc.dk, sc.dv, sc.conv_k);
        let gpu_ssm = st.qgpu.as_ref().map(|q| q.has_ssm(l)).unwrap_or(false);
        if gpu_ssm {
            let (pq, pz, pa, pb) = (
                st.ssm_qkv.as_mut_ptr(),
                st.ssm_z.as_mut_ptr(),
                st.ssm_a.as_mut_ptr(),
                st.ssm_b.as_mut_ptr(),
            );
            let xn = st.xb.as_ptr();
            if let Err(e) = st.qgpu.as_mut().unwrap().ssm_proj(l, xn, b, pq, pz, pa, pb) {
                eprintln!("[cerberus] error de GPU: {e}");
                std::process::exit(1);
            }
        } else {
            st.acts.quantize(pool, &[&sl.wqkv, &sl.wz, &sl.w_alpha, &sl.w_beta], &st.xb, b, dim);
            matmul_multi(
                pool,
                &[
                    (&sl.wqkv, SyncPtr(st.ssm_qkv.as_mut_ptr())),
                    (&sl.wz, SyncPtr(st.ssm_z.as_mut_ptr())),
                    (&sl.w_alpha, SyncPtr(st.ssm_a.as_mut_ptr())),
                    (&sl.w_beta, SyncPtr(st.ssm_b.as_mut_ptr())),
                ],
                &st.acts,
                &st.xb,
                b,
            );
        }
        // conv1d causal (ventana de kc) + SiLU, por canal; el estado guarda las kc-1 entradas previas
        {
            let pq = SyncPtr(st.ssm_qkv.as_mut_ptr());
            let pcs = SyncPtr(st.conv_state[l].as_mut_ptr());
            let conv = &sl.conv;
            let job = |c0: usize, c1: usize| {
                let mut win = vec![0f32; kc - 1 + b];
                for chn in c0..c1 {
                    let cs = unsafe { pcs.slice(chn * (kc - 1), kc - 1) };
                    win[..kc - 1].copy_from_slice(cs);
                    for t in 0..b {
                        win[kc - 1 + t] = unsafe { pq.slice(t * ch + chn, 1)[0] };
                    }
                    let w = &conv[chn * kc..(chn + 1) * kc];
                    for t in 0..b {
                        let mut acc = 0f32;
                        for i in 0..kc {
                            acc += win[t + i] * w[i];
                        }
                        unsafe { pq.slice(t * ch + chn, 1)[0] = silu(acc) };
                    }
                    cs.copy_from_slice(&win[b..b + kc - 1]);
                }
            };
            if b * ch < 32768 {
                job(0, ch);
            } else {
                pool.run(|tid, nth| {
                    let per = ch.div_ceil(nth);
                    job((tid * per).min(ch), ((tid + 1) * per).min(ch));
                });
            }
        }
        // recurrencia por cabeza de V (independientes): las cabezas se reparten entre hilos
        {
            let pq = SyncPtr(st.ssm_qkv.as_mut_ptr());
            let pz = SyncPtr(st.ssm_z.as_mut_ptr());
            let po = SyncPtr(st.ssm_o.as_mut_ptr());
            let pst = SyncPtr(st.ssm_state[l].as_mut_ptr());
            let (alpha, beta) = (&st.ssm_a, &st.ssm_b);
            let eps = c.eps;
            let scale = 1.0 / (dk as f32).sqrt();
            pool.run(|tid, nth| {
                let mut qn = vec![0f32; dk];
                let mut kn = vec![0f32; dk];
                let mut delta = vec![0f32; dv];
                let mut h = tid;
                while h < nv {
                    let kh = h % nk;
                    // M[j][i] = S[i][j]: fila j (dv filas de dk)
                    let m = unsafe { pst.slice(h * dk * dv, dk * dv) };
                    for t in 0..b {
                        let row = unsafe { pq.slice(t * ch, ch) };
                        let l2 = |src: &[f32], dst: &mut [f32]| {
                            let ss: f32 = src.iter().map(|v| v * v).sum();
                            let k = 1.0 / (ss + eps).sqrt();
                            dst.iter_mut().zip(src).for_each(|(d, s)| *d = s * k);
                        };
                        l2(&row[kh * dk..(kh + 1) * dk], &mut qn);
                        l2(&row[nk * dk + kh * dk..nk * dk + (kh + 1) * dk], &mut kn);
                        let v = &row[2 * nk * dk + h * dv..2 * nk * dk + (h + 1) * dv];
                        let a = alpha[t * nv + h] + sl.dt_bias[h];
                        let sp = if a > 20.0 { a } else { a.exp().ln_1p() };
                        let decay = (sp * sl.a[h]).exp();
                        let bt = 1.0 / (1.0 + (-beta[t * nv + h]).exp());
                        // S <- decay*S; delta = (v - S^T k) * beta; S += k delta^T; o = S^T q
                        // (decay fusionado: S^T k = decay * (S_prev^T k))
                        let o = unsafe { po.slice(t * din + h * dv, dv) };
                        for j in 0..dv {
                            let r = &mut m[j * dk..(j + 1) * dk];
                            let d = (v[j] - decay * quant::dot_f32(r, &kn)) * bt;
                            delta[j] = d;
                            for i in 0..dk {
                                r[i] = r[i] * decay + d * kn[i];
                            }
                            o[j] = quant::dot_f32(r, &qn) * scale;
                        }
                        // norma RMS con peso + compuerta SiLU(z)
                        let z = unsafe { pz.slice(t * din + h * dv, dv) };
                        rmsnorm_inplace(o, &sl.norm, eps);
                        o.iter_mut().zip(z.iter()).for_each(|(a, zz)| *a *= silu(*zz));
                    }
                    h += nth;
                }
            });
        }
        if gpu_ssm {
            let (xo, out) = (st.ssm_o.as_ptr(), st.xb.as_mut_ptr());
            if let Err(e) = st.qgpu.as_mut().unwrap().ssm_out(l, xo, b, out) {
                eprintln!("[cerberus] error de GPU: {e}");
                std::process::exit(1);
            }
        } else {
            st.acts.quantize(pool, &[&sl.wout], &st.ssm_o, b, din);
            matmul_multi(pool, &[(&sl.wout, SyncPtr(st.xb.as_mut_ptr()))], &st.acts, &st.ssm_o, b);
        }
    }
}

// ------------------------------------------------- partes para la CPU ----
// Usadas por el backend heterogeneo: la GPU calcula una fraccion de cada FFN y
// de los logits, y la CPU calcula el resto AL MISMO TIEMPO sobre la RAM.

/// Memoria de trabajo de la CPU para las partes que le tocan.
pub struct CpuPart {
    acts: Acts,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    pub out: Vec<f32>,
}

impl CpuPart {
    pub fn new(m: &Model, max_b: usize, logit_floats: usize) -> CpuPart {
        let c = &m.cfg;
        let maxn = c.dim.max(c.ffn);
        CpuPart {
            acts: Acts::new(maxn),
            hb: vec![0.0; max_b * c.ffn],
            hb2: vec![0.0; max_b * c.ffn],
            out: vec![0.0; (max_b * c.dim).max(logit_floats)],
        }
    }
}

impl Model {
    /// Fila de embedding de un token (con el escalado de Gemma).
    pub fn embed(&self, tok: u32, out: &mut [f32]) {
        let tok = (tok as usize).min(self.tok_embd.rows - 1);
        quant::dequant_row(self.tok_embd.ty, self.tok_embd.row(tok), out);
        if self.cfg.emb_scale != 1.0 {
            out.iter_mut().for_each(|v| *v *= self.cfg.emb_scale);
        }
    }

    /// Frecuencias RoPE (global y de ventana deslizante), igual que `State::new`.
    pub fn rope_inv_freq(&self) -> (Vec<f32>, Vec<f32>) {
        let c = &self.cfg;
        let mk = |base: f32, ff: Option<&Vec<f32>>| -> Vec<f32> {
            (0..c.n_rot / 2)
                .map(|i| {
                    let mut f = base.powf(-2.0 * i as f32 / c.n_rot as f32);
                    if let Some(ff) = ff {
                        f /= ff[i];
                    }
                    f
                })
                .collect()
        };
        (mk(c.rope_base, self.rope_freqs.as_ref()), mk(c.rope_base_swa, None))
    }

    /// FFN parcial: filas [g, ffn) de gate/up y columnas [g, ffn) de down.
    /// `xn`: entrada normalizada [b][dim]. Resultado en `cp.out[..b*dim]`.
    pub fn ffn_part(&self, pool: &Pool, cp: &mut CpuPart, l: usize, xn: &[f32], b: usize, g: usize) {
        let c = &self.cfg;
        let ly = &self.layers[l];
        let n = c.ffn - g;
        let gate = ly.w_gate.rows_range(g, c.ffn);
        let up = ly.w_up.rows_range(g, c.ffn);
        let down = ly.w_down.cols_range(g, c.ffn);
        cp.acts.quantize(pool, &[&gate, &up], xn, b, c.dim);
        matmul_multi(pool, &[(&gate, SyncPtr(cp.hb.as_mut_ptr())), (&up, SyncPtr(cp.hb2.as_mut_ptr()))], &cp.acts, xn, b);
        let act = c.act;
        for (a, u) in cp.hb[..b * n].iter_mut().zip(&cp.hb2[..b * n]) {
            *a = match act {
                Act::Silu => silu(*a) * u,
                Act::GeluTanh => gelu_tanh(*a) * u,
            };
        }
        cp.acts.quantize(pool, &[&down], &cp.hb, b, n);
        matmul_multi(pool, &[(&down, SyncPtr(cp.out.as_mut_ptr()))], &cp.acts, &cp.hb, b);
    }

    /// Logits de las filas de vocabulario [r0, vocab) para `nrow` entradas normalizadas.
    /// Escribe en `dst[row*vocab + r]` (con el softcap final si existe).
    pub fn logits_part(&self, pool: &Pool, cp: &mut CpuPart, xn: &[f32], nrow: usize, r0: usize, dst: &mut [f32]) {
        let c = &self.cfg;
        let w = self.output.rows_range(r0, c.vocab);
        let n = c.vocab - r0;
        cp.acts.quantize(pool, &[&w], xn, nrow, c.dim);
        matmul_multi(pool, &[(&w, SyncPtr(cp.out.as_mut_ptr()))], &cp.acts, xn, nrow);
        for r in 0..nrow {
            dst[r * c.vocab + r0..(r + 1) * c.vocab].copy_from_slice(&cp.out[r * n..(r + 1) * n]);
        }
    }
}

impl State {
    /// Estado minimo (solo logits) cuando el modelo corre en la GPU.
    pub fn new_light(m: &Model, ctx: usize) -> State {
        let c = &m.cfg;
        State {
            ctx,
            k_cache: vec![],
            v_cache: vec![],
            x: vec![],
            xb: vec![],
            xb2: vec![],
            q: vec![],
            k: vec![],
            v: vec![],
            hb: vec![],
            hb2: vec![],
            att: vec![],
            acts: Acts::new(0),
            logits: vec![0.0; c.vocab * LOGIT_ROWS],
            inv_freq: vec![],
            inv_freq_swa: vec![],
            qg: vec![],
            gate: vec![],
            ssm_qkv: vec![],
            ssm_z: vec![],
            ssm_a: vec![],
            ssm_b: vec![],
            ssm_o: vec![],
            conv_state: vec![],
            ssm_state: vec![],
            qgpu: None,
        }
    }
}
