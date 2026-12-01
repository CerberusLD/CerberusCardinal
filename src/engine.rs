//! Motor: une modelo + tokenizador + pool de hilos + cache KV con reutilizacion
//! de prefijo (en un chat solo se procesa el texto nuevo de cada turno).

use crate::chat::Template;
use crate::gguf::Result;
use crate::model::{Model, State, LOGIT_ROWS};
use crate::pool::Pool;
use crate::sampler::{Sampler, SamplerCfg};
use crate::tokenizer::{StreamDecoder, Tokenizer};
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct EngineOpts {
    pub threads: usize,
    pub ctx: usize,
    pub mlock: bool,
    pub prefault: bool,
    pub verbose: bool,
    pub spec_draft: usize,
    /// Usar la GPU si hay una NVIDIA disponible.
    pub gpu: bool,
    /// Fraccion maxima de FFN/logits en la GPU (None = todo lo que quepa).
    pub gpu_frac: Option<f32>,
}

pub struct Engine {
    pub model: Model,
    pub tok: Tokenizer,
    pub pool: Pool,
    pub st: State,
    pub template: Template,
    /// La plantilla usa llamadas `<function=...><parameter=...>` (Qwen3.5, Qwen3-Coder).
    pub xml_tools: bool,
    /// El razonamiento esta desactivado salvo que se pida (`enable_thinking`, Qwen3.5).
    pub think_opt_in: bool,
    pub name: String,
    pub load_ms: f64,
    /// Longitud maxima del borrador especulativo (0 = desactivado).
    pub spec_draft: usize,
    cache: Vec<u32>,
    pub gpu: Option<crate::gpu::Gpu>,
    /// Progreso en vivo de la generacion (para barras de estado en otros hilos).
    pub live: std::sync::Arc<Live>,
    /// Modelos recurrentes: estado guardado en la posicion `.0` (unos tokens antes del
    /// final del ultimo prompt), para reutilizar la conversacion aunque la plantilla
    /// reescriba el final del turno anterior.
    snap: Option<(usize, (Vec<Vec<f32>>, Vec<Vec<f32>>))>,
    /// Qwen3.5: acelerar FFN/logits en la GPU (se crea en la primera peticion).
    use_qgpu: bool,
    verbose: bool,
    gpu_frac: Option<f32>,
}

/// Contadores atomicos del progreso de `generate`, legibles desde otro hilo.
#[derive(Default)]
pub struct Live {
    /// 0 = inactivo, 1 = procesando el prompt, 2 = generando
    pub phase: std::sync::atomic::AtomicU8,
    pub prompt_tokens: std::sync::atomic::AtomicUsize,
    pub cached_tokens: std::sync::atomic::AtomicUsize,
    pub gen_tokens: std::sync::atomic::AtomicUsize,
    /// tokens en la cache KV (contexto usado)
    pub ctx_used: std::sync::atomic::AtomicUsize,
    /// microsegundos desde `t0` en que empezo la fase actual
    pub phase_start_us: std::sync::atomic::AtomicU64,
    pub prompt_us: std::sync::atomic::AtomicU64,
    pub t0: std::sync::OnceLock<Instant>,
}

impl Live {
    pub fn now_us(&self) -> u64 {
        self.t0.get_or_init(Instant::now).elapsed().as_micros() as u64
    }
    fn set_phase(&self, ph: u8) {
        use std::sync::atomic::Ordering::Relaxed;
        self.phase_start_us.store(self.now_us(), Relaxed);
        self.phase.store(ph, Relaxed);
    }
}

#[derive(Clone, Debug, Default)]
pub struct GenStats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub prompt_ms: f64,
    /// tiempo de repartir la VRAM para esta peticion (equivale a la carga de Ollama)
    pub prepare_ms: f64,
    pub gen_tokens: usize,
    pub gen_ms: f64,
    pub stop_reason: &'static str,
    pub tokens: Vec<u32>,
    pub drafted: usize,
    pub accepted: usize,
}

impl GenStats {
    pub fn prompt_tps(&self) -> f64 {
        let n = (self.prompt_tokens - self.cached_tokens) as f64;
        if self.prompt_ms > 0.0 { n * 1000.0 / self.prompt_ms } else { 0.0 }
    }
    pub fn gen_tps(&self) -> f64 {
        if self.gen_ms > 0.0 { self.gen_tokens as f64 * 1000.0 / self.gen_ms } else { 0.0 }
    }
}

pub struct GenRequest {
    pub prompt: Vec<u32>,
    pub max_tokens: usize,
    pub sampler: SamplerCfg,
    pub stop: Vec<String>,
}

pub fn default_threads() -> usize {
    crate::sys::physical_core_cpus().len().max(1)
}

impl Engine {
    pub fn load(path: &Path, name: &str, o: &EngineOpts) -> Result<Engine> {
        let t0 = Instant::now();
        let model = Model::load(path)?;
        model.gguf.mmap.advise_load();
        if o.mlock && !model.gguf.mmap.lock() {
            eprintln!("[aviso] mlock fallo (sube `ulimit -l`); se continua sin fijar memoria");
        }
        if o.prefault {
            let _ = model.gguf.mmap.prefault();
        }
        model.gguf.mmap.advise_random();
        let tok = Tokenizer::from_gguf(&model.gguf)?;
        let tpl_src = model.gguf.get_str("tokenizer.chat_template").unwrap_or("");
        let template = Template::detect(Some(tpl_src).filter(|t| !t.is_empty()), &model.cfg.arch);
        let xml_tools = tpl_src.contains("<function=");
        let think_opt_in = tpl_src.contains("enable_thinking is true");
        let ctx = o.ctx.clamp(64, model.cfg.ctx_train.max(64));
        let cores = crate::sys::physical_core_cpus();
        let threads = o.threads.max(1);
        // Fijamos hilos a nucleos fisicos distintos cuando caben; si se piden mas, se dejan libres.
        // Orden de fijacion: primero un hilo por nucleo fisico, luego los hermanos HT.
        let mut order = cores.clone();
        for c in 0..crate::sys::logical_cpus() {
            if !order.contains(&c) {
                order.push(c);
            }
        }
        let pin = if threads <= order.len() { Some(order[..threads].to_vec()) } else { None };
        let pool = Pool::new(threads, pin);
        let mut gpu = None;
        let recurrent = model.cfg.ssm.is_some();
        let use_qgpu = o.gpu && recurrent;
        if use_qgpu && o.verbose {
            eprintln!("[cerberus] {}: FFN y logits en la GPU; atencion y capas Gated DeltaNet en la CPU", model.cfg.arch);
        }
        if o.gpu && !recurrent {
            // por defecto ~10% de la FFN queda en la CPU: su ancho de banda de RAM se suma al de la GPU al generar
            let go = crate::gpu::GpuOpts { frac: o.gpu_frac.or(Some(0.9)), reserve_mb: 160, verbose: o.verbose };
            match crate::gpu::Gpu::new(&model, ctx, &go) {
                Ok(g) => gpu = Some(g),
                Err(e) => {
                    if o.verbose {
                        eprintln!("[cerberus] GPU no disponible, se usa solo la CPU: {e}");
                    }
                }
            }
        }
        let st = if gpu.is_some() { State::new_light(&model, ctx) } else { State::new(&model, ctx, threads) };
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let e = Engine { model, tok, pool, st, template, xml_tools, think_opt_in, name: name.to_string(), load_ms, spec_draft: if recurrent { 0 } else { o.spec_draft }, cache: Vec::new(),
            live: Default::default(), snap: None, gpu, use_qgpu, verbose: o.verbose, gpu_frac: o.gpu_frac };
        if o.verbose {
            e.print_info();
        }
        Ok(e)
    }

    pub fn print_info(&self) {
        let c = &self.model.cfg;
        eprintln!(
            "[cerberus] modelo: {} | arch={} capas={} dim={} cabezas={}/{} hd={} ffn={} vocab={}",
            self.name, c.arch, c.n_layer, c.dim, c.n_head, c.n_kv, c.head_dim, c.ffn, c.vocab
        );
        eprintln!(
            "[cerberus] pesos: {:.2} GiB ({}) | cache KV f16: {:.0} MiB (ctx {}) | plantilla: {}",
            self.model.weights_bytes() as f64 / (1u64 << 30) as f64,
            self.model.quant_summary(),
            self.st.kv_bytes() as f64 / (1u64 << 20) as f64,
            self.st.ctx,
            self.template.name()
        );
        eprintln!(
            "[cerberus] hilos: {} | CPU: {} | carga: {:.0} ms",
            self.pool.threads(),
            crate::sys::cpu_features(),
            self.load_ms
        );
        if let Some(g) = &self.gpu {
            eprintln!("[cerberus] {}", g.summary());
        }
        if let Some(q) = &self.st.qgpu {
            eprintln!("[cerberus] {}", q.summary());
        }
    }

    /// ¿Usa (o usara en la primera peticion) la GPU?
    pub fn uses_gpu(&self) -> bool {
        self.gpu.is_some() || self.use_qgpu || self.st.qgpu.is_some()
    }

    /// Ejecuta el modelo (GPU+CPU o solo CPU). `mode`: 1 = logits del ultimo token, 2 = de todos.
    pub fn fwd(&mut self, tokens: &[u32], pos: usize, mode: u8) {
        match &mut self.gpu {
            Some(g) => {
                if let Err(e) = g.forward(&self.model, &self.pool, tokens, pos, mode, &mut self.st.logits) {
                    eprintln!("[cerberus] error de GPU: {e}");
                    std::process::exit(1);
                }
            }
            None => {
                if mode == 2 {
                    self.model.forward_all_logits(&self.pool, &mut self.st, tokens, pos)
                } else {
                    self.model.forward(&self.pool, &mut self.st, tokens, pos, mode != 0)
                }
            }
        }
    }

    /// Reserva cache KV (y reparte pesos en VRAM) para `need` tokens. Devuelve ms.
    pub fn prepare(&mut self, need: usize) -> f64 {
        let need = need.min(self.st.ctx);
        let t0 = Instant::now();
        if self.use_qgpu && self.st.qgpu.is_none() {
            let qo = crate::gpu::GpuOpts { frac: self.gpu_frac, reserve_mb: 96, verbose: self.verbose };
            match crate::gpu::QwenGpu::new(&self.model, &qo) {
                Ok(q) => {
                    if self.verbose {
                        eprintln!("[cerberus] {}", q.summary());
                    }
                    self.st.qgpu = Some(q);
                }
                Err(e) => {
                    if self.verbose {
                        eprintln!("[cerberus] GPU no disponible para Qwen3.5, se usa solo la CPU: {e}");
                    }
                    self.use_qgpu = false;
                }
            }
        }
        let mut ms = t0.elapsed().as_secs_f64() * 1000.0;
        match &mut self.gpu {
            Some(g) => ms += g.prepare(&self.model, need).unwrap_or_else(|e| {
                eprintln!("[cerberus] error de GPU: {e}");
                std::process::exit(1);
            }),
            None => {}
        }
        ms
    }

    pub fn reset(&mut self) {
        self.cache.clear();
        self.snap = None;
    }

    #[allow(dead_code)]
    pub fn ctx(&self) -> usize {
        self.st.ctx
    }

    /// Evalua tokens sin generar (calentamiento / benchmarks).
    pub fn eval(&mut self, tokens: &[u32], pos: usize) {
        self.fwd(tokens, pos, 1);
        self.cache.truncate(pos);
        self.cache.extend_from_slice(tokens);
    }

    /// Registra un token generado: lo agrega a la cache, lo decodifica, aplica
    /// cadenas de parada y limites. Devuelve Some(motivo) si hay que detenerse.
    fn push_token(
        &mut self,
        tok: u32,
        stats: &mut GenStats,
        em: &mut Emitter,
        on_text: &mut dyn FnMut(&str) -> bool,
        max_tokens: usize,
    ) -> Option<&'static str> {
        if self.tok.is_eog(tok) {
            return Some("eog");
        }
        stats.gen_tokens += 1;
        stats.tokens.push(tok);
        self.cache.push(tok);
        self.live.gen_tokens.store(stats.gen_tokens, std::sync::atomic::Ordering::Relaxed);
        self.live.ctx_used.store(self.cache.len(), std::sync::atomic::Ordering::Relaxed);
        em.pending += &em.dec.push(&self.tok, tok);
        let mut stop_hit = false;
        if !em.stop.is_empty() {
            if let Some(p) = em.stop.iter().filter_map(|s| em.pending.find(s.as_str())).min() {
                em.pending.truncate(p);
                stop_hit = true;
            }
        }
        // retener texto que podria ser el inicio de una cadena de parada
        let emit_upto = if stop_hit {
            em.pending.len()
        } else {
            let mut hold = 0;
            for s in em.stop {
                for k in (1..s.len()).rev() {
                    if s.is_char_boundary(k) && em.pending.ends_with(&s[..k]) {
                        hold = hold.max(k);
                        break;
                    }
                }
            }
            em.pending.len() - hold
        };
        if emit_upto > 0 {
            let out: String = em.pending.drain(..emit_upto).collect();
            if !on_text(&out) {
                return Some("cancel");
            }
        }
        if stop_hit {
            return Some("stop");
        }
        if stats.gen_tokens >= max_tokens {
            return Some("length");
        }
        None
    }

    #[allow(unused_assignments)]
    pub fn generate(&mut self, mut req: GenRequest, on_text: &mut dyn FnMut(&str) -> bool) -> GenStats {
        let ctx = self.st.ctx;
        let mut stats = GenStats { stop_reason: "stop", ..Default::default() };
        if req.prompt.is_empty() {
            if let Some(b) = self.tok.bos {
                req.prompt.push(b);
            } else {
                stats.stop_reason = "error";
                return stats;
            }
        }
        if req.prompt.len() >= ctx - 1 {
            let keep = ctx / 2;
            eprintln!("[aviso] prompt de {} tokens excede el contexto ({ctx}); se conservan los ultimos {keep}", req.prompt.len());
            req.prompt = req.prompt[req.prompt.len() - keep..].to_vec();
        }
        // Reutilizacion de prefijo de la cache KV
        let mut lcp = self.cache.iter().zip(req.prompt.iter()).take_while(|(a, b)| a == b).count();
        if lcp == req.prompt.len() {
            lcp -= 1; // necesitamos logits del ultimo token
        }
        // El estado recurrente (Gated DeltaNet) no se puede rebobinar: solo se reutiliza
        // si el prompt continua exactamente lo ya procesado; si no, se recalcula desde 0.
        let recurrent = self.model.cfg.ssm.is_some();
        if recurrent && lcp != self.cache.len() {
            lcp = match &self.snap {
                Some((sp, s)) if *sp <= lcp && *sp > 0 => {
                    let sp = *sp;
                    self.st.restore_recurrent(s);
                    sp
                }
                _ => 0,
            };
        }
        stats.prompt_tokens = req.prompt.len();
        stats.cached_tokens = lcp;
        {
            use std::sync::atomic::Ordering::Relaxed;
            self.live.prompt_tokens.store(req.prompt.len(), Relaxed);
            self.live.cached_tokens.store(lcp, Relaxed);
            self.live.gen_tokens.store(0, Relaxed);
            self.live.ctx_used.store(lcp, Relaxed);
            self.live.set_phase(1);
        }
        // Repartir la VRAM para el contexto que va a usar esta peticion antes de
        // procesar el prompt (Ollama reserva su contexto entero al cargar).
        let gen_budget = if req.max_tokens == 0 { 512 } else { req.max_tokens };
        stats.prepare_ms = self.prepare(req.prompt.len() + gen_budget);
        let t0 = Instant::now();
        const SNAP_BACK: usize = 12;
        let n = req.prompt.len();
        if recurrent && n > lcp + SNAP_BACK {
            let cut = n - SNAP_BACK;
            let a = req.prompt[lcp..cut].to_vec();
            self.fwd(&a, lcp, 0);
            self.snap = Some((cut, self.st.snapshot_recurrent()));
            let b = req.prompt[cut..].to_vec();
            self.fwd(&b, cut, 1);
        } else {
            let pr = req.prompt[lcp..].to_vec();
            self.fwd(&pr, lcp, 1);
        }
        self.cache = req.prompt.clone();
        stats.prompt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.live.prompt_us.store((stats.prompt_ms * 1000.0) as u64, std::sync::atomic::Ordering::Relaxed);
        self.live.ctx_used.store(self.cache.len(), std::sync::atomic::Ordering::Relaxed);
        self.live.set_phase(2);

        let mut sampler = Sampler::new(req.sampler.clone());
        let mut em = Emitter { dec: StreamDecoder::default(), pending: String::new(), stop: &req.stop };
        let max_tokens = if req.max_tokens == 0 { usize::MAX } else { req.max_tokens };
        let vocab = self.model.cfg.vocab;
        let t1 = Instant::now();
        let mut unevaluated = false;
        let mut row = 0usize; // fila de st.logits con la distribucion del proximo token
        let mut carry: Option<u32> = None; // token ya muestreado durante la verificacion
        // Tasa de aceptacion estimada en linea; con ella se elige la longitud de
        // borrador que maximiza tokens esperados / costo de verificacion.
        let mut acc_rate = 0.5f32;
        // Costo medido en linea: tiempo de un paso normal y costo extra por token de borrador.
        let mut t_step = 0f32;
        let mut cost = SPEC_COST;
        'gen: loop {
            let tok = match carry.take() {
                Some(t) => t,
                None => sampler.sample(&mut self.st.logits[row * vocab..(row + 1) * vocab], &self.cache),
            };
            match self.push_token(tok, &mut stats, &mut em, on_text, max_tokens) {
                Some(reason) => {
                    unevaluated = reason != "eog";
                    stats.stop_reason = if reason == "eog" { "stop" } else { reason };
                    break;
                }
                None => unevaluated = true,
            }
            let pos = self.cache.len() - 1;
            if pos + 1 >= ctx {
                stats.stop_reason = "length";
                break;
            }
            // --- decodificacion especulativa por busqueda de n-gramas en el contexto ---
            let room = (ctx - 1 - pos).min(max_tokens.saturating_sub(stats.gen_tokens));
            let k = best_draft_len(acc_rate, self.spec_draft.min(room).min(LOGIT_ROWS - 1), cost);
            let draft = if k > 0 { find_draft(&self.cache, k) } else { Vec::new() };
            if draft.is_empty() {
                acc_rate += 0.01 * (0.5 - acc_rate); // sin borrador: volver lentamente al valor a priori
                let ts = Instant::now();
                self.fwd(&[tok], pos, 1);
                let dt = ts.elapsed().as_secs_f32();
                t_step = if t_step == 0.0 { dt } else { 0.9 * t_step + 0.1 * dt };
                unevaluated = false;
                row = 0;
                continue;
            }
            let mut batch = Vec::with_capacity(draft.len() + 1);
            batch.push(tok);
            batch.extend_from_slice(&draft);
            let ts = Instant::now();
            self.fwd(&batch, pos, 2);
            if t_step > 0.0 {
                let c = ((ts.elapsed().as_secs_f32() / t_step) - 1.0).max(0.02) / draft.len() as f32;
                cost = 0.8 * cost + 0.2 * c;
            }
            unevaluated = false;
            stats.drafted += draft.len();
            let mut accepted = 0;
            for (i, &d) in draft.iter().enumerate() {
                // Muestrear de la distribucion real del modelo; aceptar el borrador solo
                // si coincide. Esto preserva exactamente la distribucion de salida.
                let x = sampler.sample(&mut self.st.logits[i * vocab..(i + 1) * vocab], &self.cache);
                if x != d {
                    carry = Some(x);
                    break;
                }
                accepted += 1;
                stats.accepted += 1;
                if let Some(reason) = self.push_token(x, &mut stats, &mut em, on_text, max_tokens) {
                    // el token aceptado ya tiene su KV escrito
                    stats.stop_reason = if reason == "eog" { "stop" } else { reason };
                    unevaluated = false;
                    break 'gen;
                }
            }
            let examined = (accepted + 1).min(draft.len());
            acc_rate = 0.75 * acc_rate + 0.25 * (accepted as f32 / examined as f32);
            if accepted == draft.len() {
                row = draft.len();
            }
        }
        if !em.pending.is_empty() && stats.stop_reason != "cancel" {
            on_text(&em.pending);
        }
        // El ultimo token muestreado no se evaluo: sacarlo de la cache para que
        // la siguiente peticion lo procese si coincide.
        if unevaluated {
            self.cache.pop();
        }
        stats.gen_ms = t1.elapsed().as_secs_f64() * 1000.0;
        self.live.set_phase(0);
        stats
    }
}

struct Emitter<'a> {
    dec: StreamDecoder,
    pending: String,
    stop: &'a [String],
}

/// Busca la ultima aparicion previa del sufijo actual (n-grama de 4..2 tokens)
/// y propone como borrador los tokens que lo siguieron entonces.
fn find_draft(hist: &[u32], max: usize) -> Vec<u32> {
    let n = hist.len();
    if max == 0 || n < 3 {
        return Vec::new();
    }
    for ng in (2..=4usize).rev() {
        if n <= ng {
            continue;
        }
        let suf = &hist[n - ng..];
        // recorrer hacia atras para encontrar la aparicion mas reciente
        let mut i = n - ng;
        while i > 0 {
            i -= 1;
            if &hist[i..i + ng] == suf {
                let s = i + ng;
                let e = (s + max).min(n);
                if e > s {
                    return hist[s..e].to_vec();
                }
            }
        }
    }
    Vec::new()
}

/// Costo relativo de verificar cada token extra de borrador frente a un paso normal.
const SPEC_COST: f32 = 0.25;

/// Longitud k que maximiza (1 + a + ... + a^k) / (1 + c*k).
fn best_draft_len(a: f32, kmax: usize, c: f32) -> usize {
    let mut best = (1.0f32, 0usize);
    let mut e = 1.0f32;
    let mut ap = 1.0f32;
    for k in 1..=kmax {
        ap *= a;
        e += ap;
        let v = e / (1.0 + c * k as f32);
        if v > best.0 * 1.04 {
            best = (v, k);
        }
    }
    best.1
}
