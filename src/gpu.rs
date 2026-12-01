//! Backend GPU heterogeneo: GPU y CPU calculan la MISMA capa al mismo tiempo.
//!
//! Los motores actuales reparten el modelo por capas (las primeras N en la GPU y
//! el resto en la CPU), asi que durante cada token un dispositivo espera al otro y
//! el tiempo total es la SUMA de ambos. Aqui cada FFN (y la matriz de salida) se
//! corta por neuronas: la GPU calcula una fraccion desde la VRAM mientras la CPU
//! calcula el resto desde la RAM, y el tiempo es el MAXIMO de ambos: los dos
//! anchos de banda de memoria se suman.
//!
//! La sincronizacion no pasa por el driver: la GPU escribe la activacion
//! normalizada en memoria del host fijada y levanta una bandera; la CPU la ve,
//! calcula su parte, la escribe y levanta otra bandera que un kernel de la GPU
//! espera leyendo por PCIe (unos microsegundos, sin cuStreamSynchronize por capa).
//! Toda la secuencia de kernels del token se encola por adelantado.

use crate::cuda::{Arg, Cuda, DevPtr, Function};
use crate::model::{Act, CpuPart, Model, W, LOGIT_ROWS};
use crate::pool::Pool;
use crate::ptx::{self, Glu, ResidSpec, Seg, Ty};
use crate::quant::{self, GType};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

/// Tokens maximos por pasada en la GPU.
/// Tokens por lote de prompt. Lotes grandes amortizan los pesos transmitidos
/// por PCIe y dan mas bloques a las matrices estrechas (CERBERUS_GB).
pub fn gb() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("CERBERUS_GB").ok().and_then(|v| v.parse().ok()).map(|v: usize| (v / 128).max(1) * 128).unwrap_or(256))
}
/// Filas extra en los buffers de entrada (los kernels leen en grupos de NT tokens).
const PAD: usize = 8;
const NTS: [usize; 4] = [1, 2, 4, 8];
/// Filas por warp segun NT (reutilizacion de activaciones entre filas).
fn rs() -> [usize; 4] {
    match std::env::var("CERBERUS_R").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(r) => [r, r, r.min(2), r.min(2)],
        None => [4, 4, 2, 2],
    }
}

/// Un matvec compilado en sus tres variantes de tokens por pasada.
/// Maximo de partes de claves de la atencion de generacion.
const ASPLIT_MAX: usize = 16;

/// Maximo de parciales de split-K por salida (yb/ob se reservan con ese tamano).
const SPLIT_MAX: usize = 4;

/// Cuantas partes de K usar para que un GEMM con pocas filas llene las 5 SM:
/// se apunta a ~60 bloques, con trozos multiplos de 32 columnas y >= 256.
fn ksplit(blocks: usize, cols: usize) -> usize {
    if std::env::var("CERBERUS_NO_SPLIT").is_ok() {
        return 1;
    }
    let mut s = (60 / blocks.max(1)).clamp(1, SPLIT_MAX);
    while s > 1 && (cols % (32 * s) != 0 || cols / s < 256) {
        s -= 1;
    }
    s
}

#[derive(Clone, Copy)]
struct Mv {
    f: [Function; 4],
    r: [usize; 4],
    w: [usize; 4],
    gemm: Option<Function>,
    /// variante de 128 tokens por mosaico (lotes de mas de 64 tokens)
    gemmb: Option<Function>,
    gemm_rows: usize,
    gemmb_rows: usize,
    gemmb_tt: usize,
}

/// Tokens por mosaico del GEMM de lotes grandes.
fn big_tt(segs: &[Seg], glu: bool) -> usize {
    if big_rows(segs) == ptx::G3_ROWS && glu { 64 } else { 128 }
}

/// Filas por mosaico del GEMM para lotes grandes: 128 si todas las matrices lo permiten.
fn big_rows(segs: &[Seg]) -> usize {
    if std::env::var("CERBERUS_G2").is_err() && segs.iter().all(|s| s.rows % ptx::G3_ROWS == 0) { ptx::G3_ROWS } else { 64 }
}

/// GEMM para lotes de mas de 64 tokens.
fn big_gemm(name: &str, segs: &[Seg], glu: Option<Glu>) -> String {
    if big_rows(segs) == ptx::G3_ROWS {
        ptx::gemm3(name, segs, glu, if glu.is_some() { 4 } else { 8 })
    } else {
        ptx::gemm2(name, segs, glu, 8)
    }
}


impl Mv {
    /// (kernel, filas por bloque, hilos por bloque)
    fn pick(&self, b: usize) -> (Function, usize, u32) {
        let (f, r, w, _) = self.pick4(b);
        (f, r, w)
    }
    /// Igual que `pick`, indicando ademas si es el GEMM por mosaicos.
    /// El cuarto valor son los tokens por mosaico si es GEMM (0 si es matvec).
    fn pick4(&self, b: usize) -> (Function, usize, u32, usize) {
        let i = match b {
            1 => 0,
            2 => 1,
            3 | 4 => 2,
            _ => 3,
        };
        if let (true, Some(g)) = (b > 64 && std::env::var("CERBERUS_NO_BIG").is_err(), self.gemmb) {
            return (g, self.gemmb_rows, 256, self.gemmb_tt);
        }
        if let (true, Some(g)) = (b > 8, self.gemm) {
            return (g, self.gemm_rows, 256, ptx::TT);
        }
        (self.f[i], self.r[i] * self.w[i], (self.w[i] * 32) as u32, 0)
    }
}

#[derive(Clone, Copy)]
struct GT {
    q: DevPtr,
    s: DevPtr,
    ty: Ty,
    rows: usize,
    cols: usize,
}

fn tensor_bytes(ty: Ty, rows: usize, cols: usize) -> (usize, usize) {
    let nb = cols / ty.block();
    (rows * nb * ty.qb(), rows * nb * ty.sb())
}

fn al(n: usize) -> usize {
    n.div_ceil(256) * 256
}

struct Arena {
    base: DevPtr,
    size: usize,
    off: usize,
}

impl Arena {
    fn take(&mut self, n: usize) -> DevPtr {
        let o = self.off;
        self.off += al(n);
        assert!(self.off <= self.size, "arena de VRAM desbordada");
        self.base + o as u64
    }
}

struct GLayer {
    q: GT,
    k: GT,
    v: GT,
    o: GT,
    gate: GT,
    up: GT,
    down: GT,
    attn_norm: DevPtr,
    ffn_norm: DevPtr,
    q_norm: DevPtr,
    k_norm: DevPtr,
    post_attn: DevPtr,
    post_ffn: DevPtr,
    bq: DevPtr,
    bk: DevPtr,
    bv: DevPtr,
    window: u32,
    f_qkv: Mv,
    f_wo: Mv,
    f_glu: Mv,
    f_down: Mv,
    f_mid: Function,
    f_end: [Function; 2], // [sin salida al host, con salida al host]
}

#[derive(Clone)]
pub struct GpuOpts {
    /// Fraccion maxima de FFN/salida en la GPU (None = todo lo que quepa).
    pub frac: Option<f32>,
    pub reserve_mb: usize,
    pub verbose: bool,
}

/// Perfilador por tipo de kernel (CERBERUS_PROFILE=1): eventos CUDA alrededor de cada lanzamiento.
struct Prof {
    on: bool,
    evs: std::cell::RefCell<Vec<(&'static str, crate::cuda::Event, crate::cuda::Event)>>,
    pool: std::cell::RefCell<Vec<crate::cuda::Event>>,
    acc: std::cell::RefCell<std::collections::BTreeMap<&'static str, (f64, usize)>>,
}

pub struct GpuRunner {
    /// filas de los buferes de activaciones (gb() + relleno)
    rows: usize,
    prof: Prof,
    pub cu: Cuda,
    layers: Vec<GLayer>,
    out: GT,
    output_norm: DevPtr,
    f_out: Mv,
    f_rope: Function,
    f_attn_t: Option<Function>,
    f_attn_dec: Function,
    f_attn_merge: Function,
    f_attn_unrot: Function,
    /// estados parciales de atencion (generacion) y estado entre pasadas (lotes)
    aparts: DevPtr,
    astate: DevPtr,
    f_norm0: Function,
    // buffers de la GPU
    x: DevPtr,
    xn: DevPtr,
    qb: DevPtr,
    kb: DevPtr,
    vb: DevPtr,
    att: DevPtr,
    ob: DevPtr,
    hb: DevPtr,
    yb: DevPtr,
    logits: DevPtr,
    cs: DevPtr,
    kc: DevPtr,
    vc: DevPtr,
    cnt: DevPtr,
    // memoria del host fijada (cero copias)
    hemb: *mut f32,
    hcs: *mut f32,
    hx: (*mut f32, DevPtr),
    /// logits por candidatos (copia Q4_0 en la GPU)
    apx: bool,
    hy: (*mut f32, DevPtr),
    hflag: (*mut u32, DevPtr),
    hlog: *mut f32,
    // reparto
    pub g: usize,
    pub gv: usize,
    seq: u32,
    cpu: CpuPart,
    xtmp: Vec<f32>,
    inv_freq: Vec<f32>,
    inv_freq_swa: Vec<f32>,
    ctx: usize,
    /// cache KV en RAM para las posiciones >= ctx (memoria fijada y mapeada)
    hkv: HostKv,
    pub vram_mb: usize,
    pub summary: String,
    // lotes: la parte "de la CPU" del FFN se envia por PCIe a la GPU
    stream: Option<Streamer>,
}

/// Cache KV en RAM (posiciones [ctx, ctx + cap)): [capa][cabeza KV][cap][hd] f16.
/// La GPU escribe ahi directamente (memoria mapeada). En lotes, cada capa copia
/// esas claves por PCIe a un bufer de paso doble y la atencion las recorre en
/// pasadas con estado; al generar, la CPU calcula esa parte de la atencion.
struct HostKv {
    cap: usize,
    k: (*mut u16, DevPtr),
    v: (*mut u16, DevPtr),
    sub: usize,
    stage: [(DevPtr, DevPtr); 2],
    ev_rope: crate::cuda::Event,
    ev_cp: [crate::cuda::Event; 2],
    ev_use: [crate::cuda::Event; 2],
    ev_q: crate::cuda::Event,
    hq: (*mut f32, DevPtr),
    hpart: (*mut f32, DevPtr),
}

/// Claves por copia al bufer de paso (~8 MiB por K o V).
fn kv_sub(c: &crate::model::Config) -> usize {
    ((8 << 20) / (c.n_kv * ptx::kv_row(c.head_dim))).clamp(512, 8192) / 32 * 32
}

/// Parte de FFN que no cabe en VRAM, reempaquetada en memoria fijada del host y
/// enviada por PCIe a un bufer doble mientras la GPU calcula la capa anterior.
struct Streamer {
    host: *mut u8,
    stage: [DevPtr; 2],
    layers: Vec<(usize, usize, [u64; 6])>, // (desplazamiento, tamano, offsets q/s de gate, up, down)
    ev_copied: [crate::cuda::Event; 2],
    ev_used: [crate::cuda::Event; 2],
    f_glu: Vec<Function>,
    f_down: Vec<Function>,
    f_glu_b: Vec<Function>,
    f_down_b: Vec<Function>,
    gate_ty: Vec<(Ty, Ty, Ty)>,
    /// (filas por bloque, tokens por mosaico) de glu/down: GEMM normal y de lotes grandes
    geom: [(usize, usize); 4],
}

impl Streamer {
    fn big(b: usize) -> bool {
        b > 64 && std::env::var("CERBERUS_NO_BIG").is_err()
    }
    fn glu_fn(&self, l: usize, b: usize) -> Function {
        if Self::big(b) { self.f_glu_b[l] } else { self.f_glu[l] }
    }
    fn down_fn(&self, l: usize, b: usize) -> Function {
        if Self::big(b) { self.f_down_b[l] } else { self.f_down[l] }
    }
    fn glu_geom(&self, b: usize) -> (usize, usize) {
        if Self::big(b) { self.geom[2] } else { self.geom[0] }
    }
    fn down_geom(&self, b: usize) -> (usize, usize) {
        if Self::big(b) { self.geom[3] } else { self.geom[1] }
    }
}

unsafe impl Send for GpuRunner {}

fn ty_of(w: &W) -> Result<Ty, String> {
    Ty::from_gtype(w.ty).ok_or_else(|| format!("tipo {} aun no soportado en GPU", w.ty.name()))
}

impl GpuRunner {
    /// Valida que la arquitectura y los tipos de tensor esten soportados en GPU.
    pub fn check(m: &Model) -> Result<(), String> {
        let c = &m.cfg;
        let hd = c.head_dim;
        if hd % 32 != 0 || hd > 256 || ![64, 128, 256].contains(&hd) {
            return Err(format!("head_dim {hd} no soportado en GPU"));
        }
        if c.rope_neox && (c.n_rot / 2) % 32 != 0 {
            return Err("RoPE parcial no soportado en GPU".into());
        }
        if ptx::at_geom(c.head_dim, c.n_head / c.n_kv).0 % (c.n_head / c.n_kv) != 0 {
            return Err(format!("{} cabezas por cabeza KV no soportadas en GPU", c.n_head / c.n_kv));
        }
        if c.dim % 8 != 0 || c.ffn % 256 != 0 {
            return Err("dimensiones no soportadas en GPU".into());
        }
        for ly in &m.layers {
            for w in [&ly.wq, &ly.wk, &ly.wv, &ly.wo, &ly.w_gate, &ly.w_up, &ly.w_down] {
                ty_of(w)?;
            }
        }
        ty_of(&m.output)?;
        Ok(())
    }

    /// `ctx`: capacidad de la cache KV reservada en VRAM (puede crecer despues).
    pub fn new(m: &Model, ctx: usize, hcap: usize, o: &GpuOpts) -> Result<GpuRunner, String> {
        let c = &m.cfg;
        let cu = Cuda::load()?;
        Self::check(m)?;
        let (hd, l_n) = (c.head_dim, c.n_layer);
        let qd = c.n_head * hd;
        let kvd = c.n_kv * hd;

        let (free, total) = cu.mem_info();
        let p = plan_x(m, ctx, hcap, free, o, true)?;
        let (g, gv, kv_bytes, wbytes, stage_sz) = (p.g, p.gv, p.kv_bytes, p.wbytes, p.stage);
        let rows = gb() + PAD;

        // ---------------- subida de pesos ----------------
        let t0 = Instant::now();
        let base = cu.alloc(wbytes)?;
        let mut ar = Arena { base, size: wbytes, off: 0 };
        let mut qv: Vec<u8> = Vec::new();
        let mut sv: Vec<u8> = Vec::new();
        let mut upload = |cu: &Cuda, ar: &mut Arena, w: &W, r1: usize, c1: usize| -> Result<GT, String> {
            let ty = ty_of(w)?;
            qv.clear();
            sv.clear();
            ptx::repack(ty, &|r| w.row(r), 0, r1, 0, c1 / ty.block(), &mut qv, &mut sv);
            let q = ar.take(qv.len());
            cu.htod(q, &qv)?;
            let s = if sv.is_empty() { q } else { ar.take(sv.len()) };
            if !sv.is_empty() {
                cu.htod(s, &sv)?;
            }
            Ok(GT { q, s, ty, rows: r1, cols: c1 })
        };
        let up_f = |cu: &Cuda, ar: &mut Arena, v: Option<&Vec<f32>>| -> Result<DevPtr, String> {
            match v {
                None => Ok(0),
                Some(v) => {
                    let p = ar.take(v.len() * 4);
                    cu.htod(p, unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) })?;
                    Ok(p)
                }
            }
        };
        let mut glayers_raw = Vec::with_capacity(l_n);
        for (l, ly) in m.layers.iter().enumerate() {
            let q = upload(&cu, &mut ar, &ly.wq, ly.wq.rows, ly.wq.cols)?;
            let k = upload(&cu, &mut ar, &ly.wk, ly.wk.rows, ly.wk.cols)?;
            let v = upload(&cu, &mut ar, &ly.wv, ly.wv.rows, ly.wv.cols)?;
            let o_ = upload(&cu, &mut ar, &ly.wo, ly.wo.rows, ly.wo.cols)?;
            let gate = upload(&cu, &mut ar, &ly.w_gate, g, c.dim)?;
            let upw = upload(&cu, &mut ar, &ly.w_up, g, c.dim)?;
            let down = upload(&cu, &mut ar, &ly.w_down, c.dim, g)?;
            let norms = [
                up_f(&cu, &mut ar, Some(&ly.attn_norm))?,
                up_f(&cu, &mut ar, Some(&ly.ffn_norm))?,
                up_f(&cu, &mut ar, ly.q_norm.as_ref())?,
                up_f(&cu, &mut ar, ly.k_norm.as_ref())?,
                up_f(&cu, &mut ar, ly.post_attn_norm.as_ref())?,
                up_f(&cu, &mut ar, ly.post_ffn_norm.as_ref())?,
                up_f(&cu, &mut ar, ly.bq.as_ref())?,
                up_f(&cu, &mut ar, ly.bk.as_ref())?,
                up_f(&cu, &mut ar, ly.bv.as_ref())?,
            ];
            let window = if c.is_swa(l) { c.swa_window as u32 } else { 0 };
            glayers_raw.push((q, k, v, o_, gate, upw, down, norms, window));
        }
        let apx = apx_on(m);
        let out = if apx {
            let buf = requant_q4_0(&m.output, gv);
            let rb = GType::Q4_0.row_bytes(c.dim);
            let w = W { ptr: buf.as_ptr(), ty: GType::Q4_0, cols: c.dim, rows: gv, row_bytes: rb, stride: rb };
            upload(&cu, &mut ar, &w, gv, c.dim)?
        } else {
            upload(&cu, &mut ar, &m.output, gv, c.dim)?
        };
        // parte de FFN fuera de la VRAM, reempaquetada en memoria fijada (para lotes)
        let mut sh_layers = vec![];
        let mut sh_host: *mut u8 = std::ptr::null_mut();
        if g < c.ffn && stage_sz > 0 {
            let mut parts: Vec<Vec<u8>> = vec![];
            let mut total = 0usize;
            for ly in &m.layers {
                let mut blob: Vec<u8> = vec![];
                let mut offs = [0u64; 6];
                for (i, (w, rows, b0, b1, r0)) in [
                    (&ly.w_gate, c.ffn, 0, c.dim / ty_of(&ly.w_gate)?.block(), g),
                    (&ly.w_up, c.ffn, 0, c.dim / ty_of(&ly.w_up)?.block(), g),
                    (&ly.w_down, c.dim, g / ty_of(&ly.w_down)?.block(), c.ffn / ty_of(&ly.w_down)?.block(), 0),
                ]
                .into_iter()
                .enumerate()
                {
                    let ty = ty_of(w)?;
                    let (mut q, mut sv2) = (vec![], vec![]);
                    ptx::repack(ty, &|r| w.row(r), r0, rows, b0, b1, &mut q, &mut sv2);
                    offs[2 * i] = blob.len() as u64;
                    blob.extend_from_slice(&q);
                    blob.resize(al(blob.len()), 0);
                    offs[2 * i + 1] = blob.len() as u64;
                    blob.extend_from_slice(&sv2);
                    blob.resize(al(blob.len()), 0);
                }
                assert!(blob.len() <= stage_sz, "bufer de paso pequeno");
                sh_layers.push((total, blob.len(), offs));
                total += al(blob.len());
                parts.push(blob);
            }
            let (h, _) = cu.host_alloc(total)?;
            for (p, (off, _, _)) in parts.iter().zip(&sh_layers) {
                unsafe { std::ptr::copy_nonoverlapping(p.as_ptr(), h.add(*off), p.len()) };
            }
            sh_host = h;
        }
        let output_norm = up_f(&cu, &mut ar, Some(&m.output_norm))?;
        let upload_ms = t0.elapsed().as_millis();

        // ---------------- buffers ----------------
        let fbuf = |n: usize| -> Result<DevPtr, String> { cu.alloc(n * 4) };
        let x = fbuf(rows * c.dim)?;
        let xn = fbuf(rows * c.dim)?;
        let qb = fbuf(rows * qd)?;
        let kb = fbuf(rows * kvd)?;
        let vb = fbuf(rows * kvd)?;
        let att = fbuf(rows * qd)?;
        let ob = fbuf(SPLIT_MAX * rows * c.dim)?;
        let hb = fbuf(rows * c.ffn)?;
        let yb = fbuf(SPLIT_MAX * rows * c.dim)?;
        let logits = fbuf(LOGIT_ROWS * c.vocab)?;
        // puntuaciones de la atencion clasica: con la atencion por mosaicos solo se usa con b < 8
        let aparts = fbuf(8 * c.n_head * (ASPLIT_MAX + 1) * (hd + 2))?;
        let astate = fbuf(gb() * c.n_head * (hd + 2))?;
        let hkv = {
            let sub = kv_sub(c);
            let (stage, kv) = if hcap > 0 {
                let sb = c.n_kv * sub * ptx::kv_row(hd);
                let st = [(cu.alloc(sb)?, cu.alloc(sb)?), (cu.alloc(sb)?, cu.alloc(sb)?)];
                let n = l_n * c.n_kv * hcap * ptx::kv_row(hd);
                let (kh, kd) = cu.host_alloc(n)?;
                let (vh, vd) = cu.host_alloc(n)?;
                (st, ((kh as *mut u16, kd), (vh as *mut u16, vd)))
            } else {
                ([(0, 0), (0, 0)], ((std::ptr::null_mut(), 0), (std::ptr::null_mut(), 0)))
            };
            let hq = cu.host_alloc(8 * qd * 4)?;
            let hpart = cu.host_alloc(8 * c.n_head * (hd + 2) * 4)?;
            HostKv {
                cap: hcap,
                k: kv.0,
                v: kv.1,
                sub,
                stage,
                ev_rope: cu.event(),
                ev_cp: [cu.event(), cu.event()],
                ev_use: [cu.event(), cu.event()],
                ev_q: cu.event(),
                hq: (hq.0 as *mut f32, hq.1),
                hpart: (hpart.0 as *mut f32, hpart.1),
            }
        };
        let cs = fbuf(2 * gb() * c.n_rot)?;
        let kc = cu.alloc(kv_bytes / 2)?;
        let vc = cu.alloc(kv_bytes / 2)?;
        let cnt = cu.alloc(256)?;
        cu.memset(cnt, 0, 256)?;
        for p in [x, xn, qb, kb, vb, att, ob, hb, yb] {
            let _ = p;
        }
        cu.memset(xn, 0, rows * c.dim * 4)?;
        cu.memset(att, 0, rows * qd * 4)?;
        cu.memset(hb, 0, rows * c.ffn * 4)?;
        let hemb = cu.host_alloc(gb() * c.dim * 4)?.0 as *mut f32;
        let hcs = cu.host_alloc(2 * gb() * c.n_rot * 4)?.0 as *mut f32;
        let hx = cu.host_alloc(gb() * c.dim * 4)?;
        let hy = cu.host_alloc(gb() * c.dim * 4)?;
        let hflag = cu.host_alloc(256)?;
        let hlog = cu.host_alloc(LOGIT_ROWS * c.vocab * 4)?.0 as *mut f32;

        // ---------------- kernels ----------------
        let mut srcs: HashMap<String, String> = HashMap::new();
        let seg = |t: &GT, xstride: usize, ostride: usize| Seg { ty: t.ty, rows: t.rows, cols: t.cols, xstride, ostride };
        let tn = |t: Ty| format!("{t:?}");
        let use_gemm = std::env::var("CERBERUS_NO_GEMM").is_err();
        let mv = |srcs: &mut HashMap<String, String>, base: String, segs: Vec<Seg>, glu: Option<Glu>| -> ([String; 4], [usize; 4], [usize; 4], Option<String>, usize, usize, usize) {
            let gbr = big_rows(&segs);
            if use_gemm && segs.iter().all(|s| s.rows % 64 == 0 && s.cols % 32 == 0) {
                let nb = format!("{base}_gemmb");
                srcs.entry(nb.clone()).or_insert_with(|| big_gemm(&nb, &segs, glu));
            }
            let gemm = use_gemm && segs.iter().all(|s| s.rows % 64 == 0 && s.cols % 32 == 0);
            let gname = if gemm {
                let name = format!("{base}_gemm");
                srcs.entry(name.clone()).or_insert_with(|| ptx::gemm(&name, &segs, glu));
                Some(name)
            } else {
                None
            };
            let names = std::array::from_fn(|i| {
                let name = format!("{base}_n{}", NTS[i]);
                srcs.entry(name.clone()).or_insert_with(|| ptx::matvec(&name, &segs, glu, NTS[i], rs()[i]));
                name
            });
            let gr = 32 * ptx::gemm_ri(if glu.is_some() { &segs[..1] } else { &segs });
            (names, std::array::from_fn(|i| ptx::rows_per_warp(&segs, rs()[i])), std::array::from_fn(|i| ptx::warps_per_block(&segs, NTS[i])), gname, gr, gbr, big_tt(&segs, glu.is_some()))
        };
        let act = match c.act {
            Act::Silu => Glu::Silu,
            Act::GeluTanh => Glu::Gelu,
        };
        let mut lnames = vec![];
        for (q, k, v, o_, gate, upw, down, norms, _) in &glayers_raw {
            let n_qkv = mv(&mut srcs, format!("qkv_{}_{}_{}", tn(q.ty), tn(k.ty), tn(v.ty)), vec![seg(q, c.dim, qd), seg(k, c.dim, kvd), seg(v, c.dim, kvd)], None);
            let n_wo = mv(&mut srcs, format!("wo_{}", tn(o_.ty)), vec![seg(o_, qd, c.dim)], None);
            let n_glu = mv(&mut srcs, format!("glu_{}_{}", tn(gate.ty), tn(upw.ty)), vec![seg(gate, c.dim, g), seg(upw, c.dim, g)], Some(act));
            let n_down = mv(&mut srcs, format!("down_{}", tn(down.ty)), vec![seg(down, g, c.dim)], None);
            let has_post_attn = norms[4] != 0;
            let has_post_ffn = norms[5] != 0;
            let share = g < c.ffn;
            let mid = format!("mid_{}{}", has_post_attn as u8, share as u8);
            srcs.entry(mid.clone()).or_insert_with(|| {
                ptx::resid(&mid, &ResidSpec { dim: c.dim, eps: c.eps, has_inp: true, has_hinp: false, has_pnorm: has_post_attn, has_hout: share })
            });
            let ends: [String; 2] = std::array::from_fn(|ho| {
                let n = format!("end_{}{}{}", share as u8, has_post_ffn as u8, ho);
                srcs.entry(n.clone()).or_insert_with(|| {
                    ptx::resid(&n, &ResidSpec { dim: c.dim, eps: c.eps, has_inp: true, has_hinp: share, has_pnorm: has_post_ffn, has_hout: ho == 1 })
                });
                n
            });
            lnames.push((n_qkv, n_wo, n_glu, n_down, mid, ends));
        }
        let n_out = mv(&mut srcs, format!("out_{}", tn(out.ty)), vec![seg(&out, c.dim, gv)], None);
        let mut sh_names = vec![];
        if !sh_layers.is_empty() {
            let n = c.ffn - g;
            for ly in &m.layers {
                let (tg, tu, td) = (ty_of(&ly.w_gate)?, ty_of(&ly.w_up)?, ty_of(&ly.w_down)?);
                let sg = |t: Ty, rows, cols, xs, os| Seg { ty: t, rows, cols, xstride: xs, ostride: os };
                let ng = format!("sglu_{}_{}", tn(tg), tn(tu));
                srcs.entry(ng.clone()).or_insert_with(|| ptx::gemm(&ng, &[sg(tg, n, c.dim, c.dim, n), sg(tu, n, c.dim, c.dim, n)], Some(act)));
                srcs.entry(format!("{ng}b")).or_insert_with(|| big_gemm(&format!("{ng}b"), &[sg(tg, n, c.dim, c.dim, n), sg(tu, n, c.dim, c.dim, n)], Some(act)));
                let nd = format!("sdown_{}", tn(td));
                srcs.entry(nd.clone()).or_insert_with(|| ptx::gemm(&nd, &[sg(td, c.dim, n, n, c.dim)], None));
                srcs.entry(format!("{nd}b")).or_insert_with(|| big_gemm(&format!("{nd}b"), &[sg(td, c.dim, n, n, c.dim)], None));
                sh_names.push((ng, nd, (tg, tu, td)));
            }
        }
        srcs.insert("norm0".into(), ptx::resid("norm0", &ResidSpec { dim: c.dim, eps: c.eps, has_inp: false, has_hinp: false, has_pnorm: false, has_hout: false }));
        let l0 = &m.layers[0];
        srcs.insert(
            "rope".into(),
            ptx::rope(
                "rope",
                &ptx::RopeSpec {
                    n_head: c.n_head,
                    n_kv: c.n_kv,
                    hd,
                    ctx,
                    eps: c.eps,
                    neox: c.rope_neox,
                    n_rot: c.n_rot,
                    qnorm: l0.q_norm.is_some(),
                    knorm: l0.k_norm.is_some(),
                    bias: l0.bq.is_some(),
                },
            ),
        );
        let aspec = ptx::AttnSpec { n_head: c.n_head, n_kv: c.n_kv, hd, ctx, scale: c.attn_scale, softcap: c.attn_softcap };
        let at_src = if ptx::at_geom(hd, c.n_head / c.n_kv).2 { ptx::attention_tile2("attn_t", &aspec) } else { ptx::attention_tile("attn_t", &aspec) };
        srcs.insert("attn_t".into(), at_src);
        srcs.insert("attn_dec".into(), ptx::attn_dec("attn_dec", &aspec));
        srcs.insert("attn_merge".into(), ptx::attn_merge("attn_merge", &aspec));
        srcs.insert("attn_unrot".into(), ptx::attn_unrot("attn_unrot", &aspec));
        let t1 = Instant::now();
        let mut names: Vec<&String> = srcs.keys().collect();
        names.sort();
        let module_src = ptx::module(&names.iter().map(|n| srcs[*n].clone()).collect::<Vec<_>>());
        if std::env::var("CERBERUS_DUMP_PTX").is_ok() {
            let _ = std::fs::write("/tmp/cerberus.ptx", &module_src);
        }
        // un modulo por kernel, cada uno con su cache en disco
        let mut fns: HashMap<String, Function> = HashMap::new();
        for n in &names {
            let module = cu.load_ptx_cached(&ptx::module(&[srcs[*n].clone()]))?;
            fns.insert((*n).clone(), cu.function(module, n)?);
        }
        let jit_ms = t1.elapsed().as_millis();
        if crate::model::prof::on() {
            let mut ks: Vec<_> = fns.iter().collect();
            ks.sort_by_key(|(n, _)| (*n).clone());
            for (n, f) in ks {
                let (r, l) = cu.func_info(*f);
                eprintln!("[kernel] {n:<28} regs {r:>3} spill {l}");
            }
        }
        let f3 = |a: &([String; 4], [usize; 4], [usize; 4], Option<String>, usize, usize, usize)| -> Mv {
            Mv { f: std::array::from_fn(|i| fns[&a.0[i]]), r: a.1, w: a.2, gemm: a.3.as_ref().map(|n| fns[n]), gemmb: a.3.as_ref().map(|n| fns[&format!("{n}b")]), gemm_rows: a.4, gemmb_rows: a.5, gemmb_tt: a.6 }
        };

        let mut layers = Vec::with_capacity(l_n);
        for ((q, k, v, o_, gate, upw, down, nm, window), (n_qkv, n_wo, n_glu, n_down, mid, ends)) in glayers_raw.into_iter().zip(lnames.iter()) {
            layers.push(GLayer {
                q,
                k,
                v,
                o: o_,
                gate,
                up: upw,
                down,
                attn_norm: nm[0],
                ffn_norm: nm[1],
                q_norm: nm[2],
                k_norm: nm[3],
                post_attn: nm[4],
                post_ffn: nm[5],
                bq: nm[6],
                bk: nm[7],
                bv: nm[8],
                window,
                f_qkv: f3(n_qkv),
                f_wo: f3(n_wo),
                f_glu: f3(n_glu),
                f_down: f3(n_down),
                f_mid: fns[mid],
                f_end: [fns[&ends[0]], fns[&ends[1]]],
            });
        }
        let (inv_freq, inv_freq_swa) = m.rope_inv_freq();
        let (free2, _) = cu.mem_info();
        let vram_mb = (free.saturating_sub(free2)) >> 20;
        let ffn_pct = 100.0 * g as f64 / c.ffn as f64;
        let out_pct = 100.0 * gv as f64 / c.vocab as f64;
        let summary = format!(
            "GPU {} ({} SM, cc {}.{}) | VRAM usada {} MiB de {} | KV en VRAM para {ctx} tok{} | FFN en GPU {:.0}% / CPU {:.0}% | logits GPU {:.0}% | subida {} ms, JIT {} ms",
            cu.name,
            cu.sm_count,
            cu.cc.0,
            cu.cc.1,
            vram_mb,
            total >> 20,
            if hcap > 0 { format!(" + RAM para {hcap} tok") } else { String::new() },
            ffn_pct,
            100.0 - ffn_pct,
            out_pct,
            upload_ms,
            jit_ms
        );
        let cpu = CpuPart::new(m, gb(), LOGIT_ROWS * (c.vocab - gv));
        let stream = if sh_layers.is_empty() {
            None
        } else {
            Some(Streamer {
                host: sh_host,
                stage: [cu.alloc(stage_sz)?, cu.alloc(stage_sz)?],
                layers: sh_layers,
                ev_copied: [cu.event(), cu.event()],
                ev_used: [cu.event(), cu.event()],
                f_glu: sh_names.iter().map(|n| fns[&n.0]).collect(),
                f_down: sh_names.iter().map(|n| fns[&n.1]).collect(),
                f_glu_b: sh_names.iter().map(|n| fns[&format!("{}b", n.0)]).collect(),
                f_down_b: sh_names.iter().map(|n| fns[&format!("{}b", n.1)]).collect(),
                gate_ty: sh_names.iter().map(|n| n.2).collect(),
                geom: {
                    let n = c.ffn - g;
                    let sg = |rows, cols| Seg { ty: Ty::Q8_0, rows, cols, xstride: 0, ostride: 0 };
                    let (gs, ds) = ([sg(n, c.dim)], [sg(c.dim, n)]);
                    [(64, ptx::TT), (64, ptx::TT), (big_rows(&gs), big_tt(&gs, true)), (big_rows(&ds), big_tt(&ds, false))]
                },
            })
        };
        Ok(GpuRunner {
            prof: Prof { on: crate::model::prof::on(), evs: Default::default(), pool: Default::default(), acc: Default::default() },
            f_out: f3(&n_out),
            f_rope: fns["rope"],
            rows,
            f_attn_t: fns.get("attn_t").copied(),
            f_attn_dec: fns["attn_dec"],
            f_attn_merge: fns["attn_merge"],
            f_attn_unrot: fns["attn_unrot"],
            aparts,
            astate,
            hkv,
            f_norm0: fns["norm0"],
            cu,
            layers,
            out,
            output_norm,
            x,
            xn,
            qb,
            kb,
            vb,
            att,
            ob,
            hb,
            yb,
            logits,
            cs,
            kc,
            vc,
            cnt,
            hemb,
            hcs,
            hx: (hx.0 as *mut f32, hx.1),
            apx,
            hy: (hy.0 as *mut f32, hy.1),
            hflag: (hflag.0 as *mut u32, hflag.1),
            hlog,
            g,
            gv,
            seq: 0,
            cpu,
            xtmp: vec![0.0; gb() * c.dim],
            inv_freq,
            inv_freq_swa,
            ctx,
            vram_mb,
            summary,
            stream,
        })
    }

    fn launch(&self, kind: &'static str, f: Function, grid: (u32, u32), block: u32, args: &[Arg]) -> Result<(), String> {
        if !self.prof.on {
            return self.cu.launch(f, grid, block, args);
        }
        let mut pool = self.prof.pool.borrow_mut();
        let a = pool.pop().unwrap_or_else(|| self.cu.event());
        let b = pool.pop().unwrap_or_else(|| self.cu.event());
        self.cu.record(a);
        self.cu.launch(f, grid, block, args)?;
        self.cu.record(b);
        self.prof.evs.borrow_mut().push((kind, a, b));
        Ok(())
    }

    fn prof_collect(&self) {
        if !self.prof.on {
            return;
        }
        let evs: Vec<_> = self.prof.evs.borrow_mut().drain(..).collect();
        let mut acc = self.prof.acc.borrow_mut();
        for (k, a, b) in evs {
            let ms = self.cu.elapsed_ms(a, b) as f64;
            let e = acc.entry(k).or_insert((0.0, 0));
            e.0 += ms;
            e.1 += 1;
            self.prof.pool.borrow_mut().extend([a, b]);
        }
    }

    pub fn prof_report(&self) {
        if !self.prof.on {
            return;
        }
        let mut acc = self.prof.acc.borrow_mut();
        let tot: f64 = acc.values().map(|v| v.0).sum();
        eprintln!("[perfil GPU] total kernels {:.1} ms", tot);
        for (k, (ms, n)) in acc.iter() {
            eprintln!("  {:<8} {:>8.2} ms {:>5.1}%  ({} lanz., {:.1} us c/u)", k, ms, 100.0 * ms / tot.max(1e-9), n, 1000.0 * ms / *n as f64);
        }
        acc.clear();
    }

    fn flag(&self, i: usize) -> &AtomicU32 {
        unsafe { &*(self.hflag.0.add(i * 16) as *const AtomicU32) }
    }
    fn flag_dev(&self, i: usize) -> DevPtr {
        self.hflag.1 + (i * 64) as u64
    }

    fn wait_flag(&self, i: usize, seq: u32) -> Result<(), String> {
        let f = self.flag(i);
        let t0 = Instant::now();
        let mut n = 0u32;
        while f.load(Ordering::Acquire) < seq {
            std::hint::spin_loop();
            n = n.wrapping_add(1);
            if n % 4096 == 0 && t0.elapsed().as_secs() > 5 {
                return Err("la GPU no respondio (tiempo agotado)".into());
            }
        }
        Ok(())
    }

    /// Ejecuta `tokens` desde `pos0`. `want`: 0 = sin logits, 1 = ultimo, 2 = todos.
    pub fn forward(&mut self, m: &Model, pool: &Pool, tokens: &[u32], pos0: usize, want: u8, logits: &mut [f32]) -> Result<(), String> {
        self.cu.bind_thread();
        let mut done = 0;
        while done < tokens.len() {
            let b = (tokens.len() - done).min(gb());
            let last = done + b == tokens.len();
            self.chunk(m, pool, &tokens[done..done + b], pos0 + done, if last { want } else { 0 }, logits)?;
            done += b;
        }
        Ok(())
    }

    /// Atencion de la capa: por mosaicos para lotes, por partes de claves (+ combinacion)
    /// para pocos tokens. Las claves en RAM (posiciones >= ctx) se recorren en pasadas
    /// sobre copias por PCIe (lotes) o las calcula la CPU en paralelo (generacion).
    #[allow(clippy::too_many_arguments)]
    fn launch_attn(&self, m: &Model, pool: &Pool, l: usize, window: u32, b: usize, pos0: usize, kc: DevPtr, vc: DevPtr) -> Result<(), String> {
        use Arg::U64 as P;
        use Arg::U32 as U;
        let c = &m.cfg;
        let hd = c.head_dim;
        let khi = pos0 + b;
        let cg = self.ctx;
        let hk = &self.hkv;
        let host = hk.cap > 0 && khi > cg;
        // primera clave que puede ver algun token del lote
        let klo = if window > 0 && pos0 + 1 > window as usize { pos0 + 1 - window as usize } else { 0 };
        if host {
            self.cu.record(hk.ev_rope);
        }
        if let (Some(f), true) = (self.f_attn_t, b > 8) {
            let (at_r, at_th, _) = ptx::at_geom(hd, c.n_head / c.n_kv);
            let gy = (b * (c.n_head / c.n_kv)).div_ceil(at_r) as u32;
            // pasadas: (k, v, kbase, kstr, klo, khi, bufer de paso)
            let mut passes: Vec<(DevPtr, DevPtr, usize, usize, usize, usize, Option<usize>)> = vec![];
            if !host || klo < cg {
                passes.push((kc, vc, 0, cg, 0, khi.min(cg), None));
            }
            if host {
                let mut a = cg.max(klo / 32 * 32).max(cg);
                let mut i = 0;
                while a < khi {
                    let n = hk.sub.min(khi - a);
                    passes.push((hk.stage[i % 2].0, hk.stage[i % 2].1, a, hk.sub, a, a + n, Some(i % 2)));
                    a += n;
                    i += 1;
                }
            }
            let np = passes.len();
            for (pi, &(kp, vp, kbase, kstr, plo, phi, stg)) in passes.iter().enumerate() {
                if let Some(si) = stg {
                    // copia de las claves [plo, phi) de cada cabeza KV al bufer de paso
                    self.cu.wait_event(hk.ev_rope, true);
                    self.cu.wait_event(hk.ev_use[si], true);
                    let row = ptx::kv_row(hd);
                    for kvh in 0..c.n_kv {
                        let src = ((l * c.n_kv + kvh) * hk.cap + (plo - cg)) * row;
                        let dst = (kvh * hk.sub * row) as u64;
                        self.cu.htod_async2(kp + dst, unsafe { (hk.k.0 as *const u8).add(src) }, (phi - plo) * row)?;
                        self.cu.htod_async2(vp + dst, unsafe { (hk.v.0 as *const u8).add(src) }, (phi - plo) * row)?;
                    }
                    self.cu.record2(hk.ev_cp[si]);
                    self.cu.wait_event(hk.ev_cp[si], false);
                }
                let flags = (pi == 0) as u32 | (((pi + 1 == np) as u32) << 1);
                self.launch(
                    "attn",
                    f,
                    (c.n_kv as u32, gy),
                    at_th,
                    &[P(self.qb), P(kp), P(vp), P(self.att), U(pos0 as u32), U(window), U(b as u32), U(kbase as u32), U(kstr as u32), U(plo as u32), U(phi as u32), P(self.astate), U(flags)],
                )?;
                if let Some(si) = stg {
                    self.cu.record(hk.ev_use[si]);
                }
            }
            return Ok(());
        }
        if host {
            // q (tras RoPE) a la RAM para la parte de la CPU
            self.cu.dtoh_async(hk.hq.0 as *mut u8, self.qb, b * c.n_head * hd * 4)?;
            self.cu.record(hk.ev_q);
        }
        let dhi = khi.min(cg);
        let mut ns = 0;
        if klo < dhi {
            let keys = dhi - klo;
            ns = keys.div_ceil(256).clamp(1, ASPLIT_MAX);
            let span = keys.div_ceil(ns).div_ceil(32) * 32;
            self.launch(
                "attn",
                self.f_attn_dec,
                ((c.n_kv * ns) as u32, b as u32),
                128,
                &[P(self.qb), P(kc), P(vc), P(self.aparts), U(pos0 as u32), U(window), U(0), U(cg as u32), U(klo as u32), U(dhi as u32), U(span as u32), U(ns as u32)],
            )?;
        }
        let mut hpart = 0;
        if host {
            // la CPU espera a q (en RAM), calcula su parte mientras la GPU hace la suya
            self.cu.event_wait(hk.ev_q)?;
            self.host_attn(m, pool, l, b, pos0, window as usize);
            hpart = hk.hpart.1;
        }
        self.launch("attn", self.f_attn_merge, (c.n_head as u32, b as u32), hd as u32, &[P(self.aparts), P(hpart), P(self.att), U(ns as u32)])
    }

    /// Parte de la atencion sobre la cache KV en RAM (posiciones >= ctx), en la CPU:
    /// escribe el estado parcial (O sin normalizar, m, l) por (token, cabeza). Las
    /// claves se reparten entre los hilos en tramos (cada tramo da su propio estado
    /// parcial, que se combinan al final); cada fila K/V se lee una vez para las g
    /// cabezas q que la comparten.
    fn host_attn(&self, m: &Model, pool: &Pool, l: usize, b: usize, pos0: usize, window: usize) {
        let c = &m.cfg;
        let hd = c.head_dim;
        let g = c.n_head / c.n_kv;
        let qd = c.n_head * hd;
        let hk = &self.hkv;
        let cg = self.ctx;
        let q = unsafe { std::slice::from_raw_parts(hk.hq.0, b * qd) };
        let rb = ptx::kv_row(hd);
        let kall = unsafe { std::slice::from_raw_parts(hk.k.0 as *const u8, c.n_layer * c.n_kv * hk.cap * rb) };
        let vall = unsafe { std::slice::from_raw_parts(hk.v.0 as *const u8, c.n_layer * c.n_kv * hk.cap * rb) };
        let hcap = hk.cap;
        let range = |t: usize| -> (usize, usize) {
            let pos = pos0 + t;
            let start = if window > 0 && pos + 1 > window { pos + 1 - window } else { 0 };
            (start.max(cg), pos + 1)
        };
        // tramos de claves por (token, cabeza KV) para ocupar todos los hilos
        let nt = pool.threads();
        let ns = (2 * nt).div_ceil(b * c.n_kv).max(1);
        let items = b * c.n_kv * ns;
        let st = g * (hd + 2);
        let mut scratch = vec![0f32; items * st];
        let sp = crate::pool::SyncPtr(scratch.as_mut_ptr());
        let counter = std::sync::atomic::AtomicUsize::new(0);
        pool.run(|_, _| {
            let mut qs = vec![0f32; g * hd];
            let mut rowf = vec![0f32; hd];
            let mut sc: Vec<f32> = vec![];
            loop {
                let it = counter.fetch_add(1, Ordering::Relaxed);
                if it >= items {
                    break;
                }
                let (t, kvh, si) = (it / (c.n_kv * ns), (it / ns) % c.n_kv, it % ns);
                let (lo0, hi0) = range(t);
                let out = unsafe { sp.slice(it * st, st) };
                for j in 0..g {
                    out[j * (hd + 2) + hd] = -1e30;
                }
                if lo0 >= hi0 {
                    continue;
                }
                let per = (hi0 - lo0).div_ceil(ns);
                let lo = lo0 + si * per;
                let hi = (lo + per).min(hi0);
                if lo >= hi {
                    continue;
                }
                let n = hi - lo;
                for j in 0..g {
                    let h = kvh * g + j;
                    for d in 0..hd {
                        qs[j * hd + d] = q[t * qd + h * hd + d] * c.attn_scale;
                    }
                }
                sc.resize(g * n, 0.0);
                let base = (l * c.n_kv + kvh) * hcap + (lo - cg); // fila de la clave lo
                for i in 0..n {
                    let kr = &kall[(base + i) * rb..(base + i + 1) * rb];
                    crate::quant::kv8_to_f32(kr, hd, &mut rowf);
                    for j in 0..g {
                        let mut v = crate::quant::dot_f32(&rowf, &qs[j * hd..(j + 1) * hd]);
                        if c.attn_softcap > 0.0 {
                            v = c.attn_softcap * (v / c.attn_softcap).tanh();
                        }
                        sc[j * n + i] = v;
                    }
                }
                for j in 0..g {
                    let r = &mut sc[j * n..(j + 1) * n];
                    let mx = r.iter().fold(f32::NEG_INFINITY, |a, &v| a.max(v));
                    let ls = crate::quant::exp_sub_sum(r, mx);
                    out[j * (hd + 2) + hd] = mx;
                    out[j * (hd + 2) + hd + 1] = ls;
                }
                for i in 0..n {
                    let vr = &vall[(base + i) * rb..(base + i + 1) * rb];
                    crate::quant::kv8_to_f32(vr, hd, &mut rowf);
                    for j in 0..g {
                        crate::quant::axpy_f32(&mut out[j * (hd + 2)..j * (hd + 2) + hd], sc[j * n + i], &rowf);
                    }
                }
            }
        });
        // combinar los tramos de cada (token, cabeza)
        let hp = unsafe { std::slice::from_raw_parts_mut(hk.hpart.0, b * c.n_head * (hd + 2)) };
        for t in 0..b {
            for kvh in 0..c.n_kv {
                for j in 0..g {
                    let h = kvh * g + j;
                    let o = &mut hp[(t * c.n_head + h) * (hd + 2)..(t * c.n_head + h + 1) * (hd + 2)];
                    let part = |si: usize| &scratch[((t * c.n_kv + kvh) * ns + si) * st + j * (hd + 2)..][..hd + 2];
                    let mm = (0..ns).map(|si| part(si)[hd]).fold(-1e30f32, f32::max);
                    o.iter_mut().for_each(|v| *v = 0.0);
                    o[hd] = mm;
                    for si in 0..ns {
                        let p = part(si);
                        if p[hd] <= -1e29 {
                            continue;
                        }
                        let e = (p[hd] - mm).exp();
                        o[hd + 1] += p[hd + 1] * e;
                        crate::quant::axpy_f32(&mut o[..hd], e, &p[..hd]);
                    }
                }
            }
        }
    }

    /// Partes de split-K del `down` de la capa l para un lote de b tokens.
    fn split_down(&self, l: usize, b: usize) -> usize {
        let ly = &self.layers[l];
        let (_, r, _, tt) = ly.f_down.pick4(b);
        if tt > 0 { ksplit(b.div_ceil(tt) * ly.down.rows / r, ly.down.cols) } else { 1 }
    }

    /// Partes de split-K del `down` transmitido por PCIe.
    fn split_stream(&self, c: &crate::model::Config, b: usize) -> usize {
        match &self.stream {
            Some(st) => {
                let (r, tt) = st.down_geom(b);
                ksplit(b.div_ceil(tt) * c.dim / r, c.ffn - self.g)
            }
            None => 1,
        }
    }

    /// Lotes grandes con parte de FFN fuera de la VRAM: se transmite por PCIe.
    fn streaming(&self, b: usize) -> bool {
        b > 16 && self.stream.is_some()
    }

    /// Encola la capa hasta `down` (sin el residual final).
    fn launch_layer(&self, m: &Model, pool: &Pool, l: usize, b: usize, pos0: usize, seq_x: u32) -> Result<(), String> {
        let c = &m.cfg;
        let ly = &self.layers[l];
        let stm = if self.streaming(b) { self.stream.as_ref() } else { None };
        if let Some(st) = stm {
            // copia de la parte de esta capa en la cola secundaria (se solapa con la atencion)
            let i = l % 2;
            let (off, sz, _) = st.layers[l];
            self.cu.wait_event(st.ev_used[i], true);
            self.cu.htod_async2(st.stage[i], unsafe { st.host.add(off) }, sz)?;
            self.cu.record2(st.ev_copied[i]);
        }
        let nb = Arg::U32(b as u32);
        let hd = c.head_dim;
        let kv_layer = (l * c.n_kv * self.ctx * ptx::kv_row(hd)) as u64;
        let (kc, vc) = (self.kc + kv_layer, self.vc + kv_layer);
        let hoff = (l * c.n_kv * self.hkv.cap * ptx::kv_row(hd)) as u64;
        let rows_qkv = ly.q.rows + ly.k.rows + ly.v.rows;

        let grid = |rows: usize, rpb: usize| (rows.div_ceil(rpb) as u32, 1u32);
        // GEMM: eje y = mosaico de tokens * partes de K
        let gy = |tt: usize, s: usize| if tt > 0 { (b.div_ceil(tt) * s) as u32 } else { 1 };
        use Arg::U64 as P;
        let (f, r, w, gm) = ly.f_qkv.pick4(b);
        self.launch(
            "qkv",
            f,
            (grid(rows_qkv, r).0, gy(gm, 1)),
            w,
            &[P(ly.q.q), P(ly.q.s), P(self.qb), P(ly.k.q), P(ly.k.s), P(self.kb), P(ly.v.q), P(ly.v.s), P(self.vb), P(self.xn), Arg::U32(b as u32), Arg::U32(c.dim as u32), Arg::U32(0), Arg::U32(1)],
        )?;
        let half = c.n_rot / 2;
        let cs = self.cs + if ly.window > 0 { (gb() * half * 8) as u64 } else { 0 };
        self.launch(
            "rope",
            self.f_rope,
            (b as u32, 1),
            256,
            &[P(self.qb), P(self.kb), P(self.vb), P(kc), P(vc), P(ly.q_norm), P(ly.k_norm), P(ly.bq), P(ly.bk), P(ly.bv), P(cs), Arg::U32(pos0 as u32), P(self.hkv.k.1 + hoff), P(self.hkv.v.1 + hoff), Arg::U32(self.hkv.cap as u32)],
        )?;
        self.launch_attn(m, pool, l, ly.window, b, pos0, kc, vc)?;
        if ptx::v_rot() {
            self.launch("attn", self.f_attn_unrot, (c.n_head as u32, b as u32), 32, &[Arg::U64(self.att)])?;
        }
        let (f, r, w, gm) = ly.f_wo.pick4(b);
        let s_o = if gm > 0 { ksplit(b.div_ceil(gm) * ly.o.rows / r, ly.o.cols) } else { 1 };
        let pst = (self.rows * c.dim * 4) as u32;
        self.launch("wo", f, (grid(ly.o.rows, r).0, gy(gm, s_o)), w, &[P(ly.o.q), P(ly.o.s), P(self.ob), P(self.att), Arg::U32(b as u32), Arg::U32((ly.o.cols / s_o) as u32), Arg::U32(pst), Arg::U32(s_o as u32)])?;
        let share = self.g < c.ffn;
        self.launch(
            "mid",
            ly.f_mid,
            (b as u32, 1),
            256,
            &[
                P(self.ob),
                P(0),
                P(self.x),
                P(ly.post_attn),
                P(ly.ffn_norm),
                P(self.xn),
                P(if share { self.hx.1 } else { 0 }),
                P(self.cnt),
                P(0),
                P(self.flag_dev(0)),
                Arg::U32(0),
                Arg::U32(seq_x),
                Arg::U32(b as u32),
                Arg::U32(s_o as u32),
                Arg::U32(1),
                Arg::U32((self.rows * c.dim) as u32),
            ],
        )?;
        let (f, r, w, gm) = ly.f_glu.pick4(b);
        self.launch("gate+up", f, (grid(self.g, r).0, gy(gm, 1)), w, &[P(ly.gate.q), P(ly.gate.s), P(self.hb), P(ly.up.q), P(ly.up.s), P(self.xn), Arg::U32(b as u32), Arg::U32(c.dim as u32), Arg::U32(0), Arg::U32(1)])?;
        let (f, r, w, gm) = ly.f_down.pick4(b);
        let s_d = self.split_down(l, b);
        self.launch("down", f, (grid(ly.down.rows, r).0, gy(gm, s_d)), w, &[P(ly.down.q), P(ly.down.s), P(self.yb), P(self.hb), nb, Arg::U32((ly.down.cols / s_d) as u32), Arg::U32(pst), Arg::U32(s_d as u32)])?;
        if let Some(st) = stm {
            let i = l % 2;
            let (_, _, o) = st.layers[l];
            let base = st.stage[i];
            let n = c.ffn - self.g;
            self.cu.wait_event(st.ev_copied[i], false);
            self.launch(
                "flujo-ffn",
                st.glu_fn(l, b),
                {
                    let (r, tt) = st.glu_geom(b);
                    ((n / r) as u32, b.div_ceil(tt) as u32)
                },
                256,
                &[P(base + o[0]), P(base + o[1]), P(self.hb), P(base + o[2]), P(base + o[3]), P(self.xn), Arg::U32(b as u32), Arg::U32(c.dim as u32), Arg::U32(0), Arg::U32(1)],
            )?;
            let s_s = self.split_stream(c, b);
            let (dr, dtt) = st.down_geom(b);
            let nblk = c.dim / dr;
            self.launch("flujo-ffn", st.down_fn(l, b), (nblk as u32, (b.div_ceil(dtt) * s_s) as u32), 256, &[P(base + o[4]), P(base + o[5]), P(self.ob), P(self.hb), Arg::U32(b as u32), Arg::U32((n / s_s) as u32), Arg::U32(pst), Arg::U32(s_s as u32)])?;
            self.cu.record(st.ev_used[i]);
            let _ = &st.gate_ty;
        }
        Ok(())
    }

    /// Residual + norma final de la capa (suma la parte de la CPU si existe).
    fn launch_end(&self, m: &Model, l: usize, b: usize, seq_y: u32, seq_o: u32, hout_last: bool) -> Result<(), String> {
        let c = &m.cfg;
        let ly = &self.layers[l];
        let share = self.g < c.ffn;
        let stm = if self.streaming(b) { self.stream.as_ref() } else { None };
        use Arg::U64 as P;
        let last = l + 1 == self.layers.len();
        let next_norm = if last { self.output_norm } else { self.layers[l + 1].attn_norm };
        let ho = last && hout_last;
        self.launch(
            "end",
            ly.f_end[ho as usize],
            (b as u32, 1),
            256,
            &[
                P(self.yb),
                P(if stm.is_some() { self.ob } else if share { self.hy.1 } else { 0 }),
                P(self.x),
                P(ly.post_ffn),
                P(next_norm),
                P(self.xn),
                P(if ho { self.hx.1 } else { 0 }),
                P(self.cnt),
                P(self.flag_dev(1)),
                P(self.flag_dev(0)),
                Arg::U32(if stm.is_some() { 0 } else { seq_y }),
                Arg::U32(seq_o),
                Arg::U32(b as u32),
                Arg::U32(self.split_down(l, b) as u32),
                Arg::U32(if stm.is_some() { self.split_stream(c, b) as u32 } else { 1 }),
                Arg::U32((self.rows * c.dim) as u32),
            ],
        )?;
        Ok(())
    }

    fn cpu_ffn(&mut self, m: &Model, pool: &Pool, l: usize, b: usize, seq_x: u32, seq_y: u32) -> Result<(), String> {
        let dim = m.cfg.dim;
        self.wait_flag(0, seq_x)?;
        unsafe { std::ptr::copy_nonoverlapping(self.hx.0, self.xtmp.as_mut_ptr(), b * dim) };
        m.ffn_part(pool, &mut self.cpu, l, &self.xtmp[..b * dim], b, self.g);
        unsafe { std::ptr::copy_nonoverlapping(self.cpu.out.as_ptr(), self.hy.0, b * dim) };
        self.flag(1).store(seq_y, Ordering::Release);
        Ok(())
    }

    fn chunk(&mut self, m: &Model, pool: &Pool, tokens: &[u32], pos0: usize, want: u8, logits: &mut [f32]) -> Result<(), String> {
        let c = &m.cfg;
        let b = tokens.len();
        let dim = c.dim;
        assert!(pos0 + b <= self.ctx + self.hkv.cap, "contexto lleno");
        // embeddings y tablas RoPE en memoria fijada
        let hemb = unsafe { std::slice::from_raw_parts_mut(self.hemb, gb() * dim) };
        for (t, &tok) in tokens.iter().enumerate() {
            m.embed(tok, &mut hemb[t * dim..(t + 1) * dim]);
        }
        let half = c.n_rot / 2;
        let hcs = unsafe { std::slice::from_raw_parts_mut(self.hcs, 2 * gb() * half * 2) };
        for t in 0..b {
            let p = (pos0 + t) as f32;
            for i in 0..half {
                let th = p * self.inv_freq[i] * c.rope_scale;
                hcs[(t * half + i) * 2] = th.cos();
                hcs[(t * half + i) * 2 + 1] = th.sin();
                let th2 = p * self.inv_freq_swa[i];
                hcs[(gb() * half + t * half + i) * 2] = th2.cos();
                hcs[(gb() * half + t * half + i) * 2 + 1] = th2.sin();
            }
        }
        self.cu.htod_async(self.x, self.hemb as *const u8, b * dim * 4)?;
        self.cu.htod_async(self.cs, self.hcs as *const u8, 2 * gb() * half * 2 * 4)?;
        use Arg::U64 as P;
        self.launch(
            "norm0",
            self.f_norm0,
            (b as u32, 1),
            256,
            &[P(0), P(0), P(self.x), P(0), P(self.layers[0].attn_norm), P(self.xn), P(0), P(self.cnt), P(0), P(0), Arg::U32(0), Arg::U32(0), Arg::U32(b as u32), Arg::U32(1), Arg::U32(1), Arg::U32(0)],
        )?;
        let n_l = self.layers.len();
        let base = self.seq;
        let sx = |l: usize| base + 2 * l as u32 + 1;
        let sy = |l: usize| base + 2 * l as u32 + 2;
        let so = base + 2 * n_l as u32 + 1;
        self.seq = so + 1;
        let out_share = want > 0 && self.gv < c.vocab;
        let ffn_share = self.g < c.ffn;
        let cpu_part = ffn_share && !self.streaming(b);
        for l in 0..n_l {
            self.launch_layer(m, pool, l, b, pos0, sx(l))?;
            if cpu_part {
                // la CPU espera (en RAM) la entrada que publica la GPU, calcula su parte
                // mientras la GPU calcula la suya, y despues encola la suma
                self.cpu_ffn(m, pool, l, b, sx(l), sy(l))?;
            }
            self.launch_end(m, l, b, sy(l), so, out_share || (want > 0 && self.apx))?;
        }
        if want > 0 {
            let (t0, nrow) = if want == 2 { (0, b) } else { (b - 1, 1) };
            let v = c.vocab;
            let (f, r, w, gm) = self.f_out.pick4(nrow);
            self.launch(
                "logits",
                f,
                (self.gv.div_ceil(r) as u32, if gm > 0 { nrow.div_ceil(gm) as u32 } else { 1 }),
                w,
                &[P(self.out.q), P(self.out.s), P(self.logits), P(self.xn + (t0 * dim * 4) as u64), Arg::U32(nrow as u32), Arg::U32(dim as u32), Arg::U32(0), Arg::U32(1)],
            )?;
            for r in 0..nrow {
                self.cu.dtoh_async(unsafe { self.hlog.add(r * v) } as *mut u8, self.logits + (r * self.gv * 4) as u64, self.gv * 4)?;
            }
            if out_share {
                self.wait_flag(0, so)?;
                unsafe { std::ptr::copy_nonoverlapping(self.hx.0.add(t0 * dim), self.xtmp.as_mut_ptr(), nrow * dim) };
                let hl = unsafe { std::slice::from_raw_parts_mut(self.hlog, LOGIT_ROWS * v) };
                m.logits_part(pool, &mut self.cpu, &self.xtmp[..nrow * dim], nrow, self.gv, hl);
            }
            self.cu.sync()?;
            self.prof_collect();
            let hl = unsafe { std::slice::from_raw_parts(self.hlog, nrow * v) };
            logits[..nrow * v].copy_from_slice(hl);
            if self.apx {
                if !out_share {
                    unsafe { std::ptr::copy_nonoverlapping(self.hx.0.add(t0 * dim), self.xtmp.as_mut_ptr(), nrow * dim) };
                }
                for r in 0..nrow {
                    apx_refine(m, &mut logits[r * v..(r + 1) * v], &self.xtmp[r * dim..(r + 1) * dim], self.gv);
                }
            }
            if c.final_softcap > 0.0 {
                for x in logits[..nrow * v].iter_mut() {
                    *x = c.final_softcap * (*x / c.final_softcap).tanh();
                }
            }
        } else {
            self.cu.sync()?;
            self.prof_collect();
        }
        Ok(())
    }
}

// --------------------------------------------- Qwen3.5: FFN en la GPU ----
///
/// Qwen3.5 mezcla capas de atencion con capas recurrentes Gated DeltaNet, y su
/// atencion proyecta Q y la compuerta a la vez. Eso no encaja en el pipeline por
/// capas del backend general; aqui se acelera lo que domina el coste (la FFN y la
/// matriz de salida) y la atencion/SSM siguen en la CPU.
///
/// La GPU calcula las filas [0, g) de gate/up y las columnas [0, g) de down de
/// CADA capa mientras la CPU calcula el resto desde la RAM: mismo esquema
/// heterogeneo, con el tiempo de la FFN = maximo de ambos dispositivos.
#[derive(Clone, Copy)]
struct QGSsm {
    wqkv: GT,
    wz: GT,
    wa: GT,
    wb: GT,
    wout: GT,
    f_qz: Mv,
    f_ab: Mv,
    f_out: Mv,
}

#[derive(Clone, Copy)]
struct QGLayer {
    gate: GT,
    up: GT,
    down: GT,
    f_glu: Mv,
    f_down: Mv,
    ssm: Option<QGSsm>,
}

pub struct QwenGpu {
    cu: Cuda,
    dim: usize,
    g: usize,
    gv: usize,
    max_b: usize,
    layers: Vec<QGLayer>,
    out: GT,
    f_out: Mv,
    x: DevPtr,
    hb: DevPtr,
    y: DevPtr,
    logits: DevPtr,
    /// proyecciones Gated DeltaNet: salidas de qkv/z/alpha/beta en la GPU
    dq: DevPtr,
    dz: DevPtr,
    da: DevPtr,
    db: DevPtr,
    /// (canales qkv, dimension interna, cabezas de V) del SSM
    ssm_cfg: (usize, usize, usize),
    hx: (*mut f32, DevPtr),
    hy: (*mut f32, DevPtr),
    hlog: (*mut f32, DevPtr),
    cpu: CpuPart,
    apx: bool,
    pub summary: String,
}

unsafe impl Send for QwenGpu {}

/// Especificacion de un kernel matvec/GEMM antes de compilarlo.
struct MvSpec([String; 4], [usize; 4], [usize; 4], Option<String>, usize, usize, usize);

fn qwen_mv_spec(srcs: &mut HashMap<String, String>, base: String, segs: Vec<Seg>, glu: Option<Glu>) -> MvSpec {
    let use_gemm = std::env::var("CERBERUS_NO_GEMM").is_err();
    let gbr = big_rows(&segs);
    if use_gemm && segs.iter().all(|s| s.rows % 64 == 0 && s.cols % 32 == 0) {
        let nb = format!("{base}_gemmb");
        let segs2 = segs.clone();
        srcs.entry(nb.clone()).or_insert_with(|| big_gemm(&nb, &segs2, glu));
    }
    let gemm = use_gemm && segs.iter().all(|s| s.rows % 64 == 0 && s.cols % 32 == 0);
    let gname = if gemm {
        let name = format!("{base}_gemm");
        let segs2 = segs.clone();
        srcs.entry(name.clone()).or_insert_with(|| ptx::gemm(&name, &segs2, glu));
        Some(name)
    } else {
        None
    };
    let names: [String; 4] = std::array::from_fn(|i| {
        let name = format!("{base}_n{}", NTS[i]);
        let segs2 = segs.clone();
        srcs.entry(name.clone()).or_insert_with(|| ptx::matvec(&name, &segs2, glu, NTS[i], rs()[i]));
        name
    });
    let gr = 32 * ptx::gemm_ri(if glu.is_some() { &segs[..1] } else { &segs });
    let tt = big_tt(&segs, glu.is_some());
    MvSpec(names, std::array::from_fn(|i| ptx::rows_per_warp(&segs, rs()[i])), std::array::from_fn(|i| ptx::warps_per_block(&segs, NTS[i])), gname, gr, gbr, tt)
}

fn qwen_mv(s: &MvSpec, fns: &HashMap<String, Function>) -> Mv {
    Mv {
        f: std::array::from_fn(|i| fns[&s.0[i]]),
        r: s.1,
        w: s.2,
        gemm: s.3.as_ref().map(|n| fns[n]),
        gemmb: s.3.as_ref().map(|n| fns[&format!("{n}b")]),
        gemm_rows: s.4,
        gemmb_rows: s.5,
        gemmb_tt: s.6,
    }
}

struct QPlan {
    g: usize,
    gv: usize,
    wbytes: usize,
    ssm: bool,
}

fn qwen_plan(m: &Model, free: usize, o: &GpuOpts) -> Result<QPlan, String> {
    let c = &m.cfg;
    let tb = |w: &W, rows: usize, cols: usize| -> usize {
        // tipos no soportados en GPU no deben colapsar el plan: se valida con ty_of antes
        let ty = Ty::from_gtype(w.ty).unwrap_or(Ty::F16);
        let (a, b) = tensor_bytes(ty, rows, cols);
        al(a) + al(b)
    };
    let ffn_bytes = |g: usize| -> usize {
        m.layers.iter().map(|ly| tb(&ly.w_gate, g, c.dim) + tb(&ly.w_up, g, c.dim) + tb(&ly.w_down, c.dim, g)).sum()
    };
    let apx = apx_on(m);
    let out_bytes = |gv: usize| {
        if apx {
            let (a, b) = tensor_bytes(Ty::Q4_0, gv, c.dim);
            al(a) + al(b)
        } else {
            tb(&m.output, gv, c.dim)
        }
    };
    let ssm_bytes = match &c.ssm {
        Some(sc) => {
            let (ch, din, nv) = (sc.channels(), sc.d_inner(), sc.nv);
            m.layers
                .iter()
                .filter(|ly| ly.ssm.is_some())
                .map(|ly| {
                    let s = ly.ssm.as_ref().unwrap();
                    tb(&s.wqkv, ch, c.dim) + tb(&s.wz, din, c.dim) + tb(&s.w_alpha, nv, c.dim) + tb(&s.w_beta, nv, c.dim) + tb(&s.wout, c.dim, din)
                })
                .sum()
        }
        None => 0,
    };
    let max_b = crate::model::MAX_BATCH;
    // buffers de activaciones y copias fijas del host
    // la entrada de ssm_out (d_inner) puede ser mayor que dim (Qwen3.5 4B: 4096 frente a 2560)
    let xw = c.dim.max(c.ssm.as_ref().map(|s| s.d_inner()).unwrap_or(0));
    let fixed = (2 * max_b * xw + max_b * c.ffn + SPLIT_MAX * max_b * c.dim + 2 * LOGIT_ROWS * c.vocab) * 4 + 8192;
    let budget = free as i64 - (o.reserve_mb << 20) as i64 - fixed as i64;
    let ssm = ssm_bytes > 0 && budget >= (ffn_bytes(256) + out_bytes(256) + ssm_bytes) as i64;
    let sx = if ssm { ssm_bytes } else { 0 };
    let full = ffn_bytes(c.ffn) + out_bytes(c.vocab) + sx;
    let min_need = ffn_bytes(256) + out_bytes(256) + sx;
    if budget < min_need as i64 {
        return Err(format!(
            "VRAM insuficiente para Qwen3.5: libre {} MiB, reserva {} MiB, hace falta ~{} MiB",
            free >> 20,
            o.reserve_mb,
            min_need >> 20
        ));
    }
    let mut phi = (budget as f64 / full as f64).min(1.0);
    if let Some(f) = o.frac {
        phi = phi.min(f as f64);
    }
    let (mut g, mut gv);
    loop {
        g = (((c.ffn as f64 * phi) / 256.0).floor() as usize * 256).clamp(256, c.ffn);
        gv = if phi >= 1.0 { c.vocab } else { (((c.vocab as f64 * phi) / 256.0).floor() as usize * 256).clamp(256, c.vocab) };
        if (ffn_bytes(g) + out_bytes(gv) + sx) as i64 <= budget || phi < 0.05 {
            break;
        }
        phi -= 0.01;
    }
    let wbytes = ffn_bytes(g) + out_bytes(gv) + sx + 64 * 256;
    Ok(QPlan { g, gv, wbytes, ssm })
}

impl QwenGpu {
    pub fn new(m: &Model, o: &GpuOpts) -> Result<QwenGpu, String> {
        let c = &m.cfg;
        let cu = Cuda::load()?;
        let (free, total) = cu.mem_info();
        let p = qwen_plan(m, free, o)?;
        let (g, gv, ssm_on) = (p.g, p.gv, p.ssm);
        let apx = apx_on(m);
        let dim = c.dim;
        let (ssm_ch, ssm_din, ssm_nv) = match &c.ssm {
            Some(s) => (s.channels(), s.d_inner(), s.nv),
            None => (0, 0, 0),
        };
        let max_b = crate::model::MAX_BATCH;
        for ly in &m.layers {
            for w in [&ly.w_gate, &ly.w_up, &ly.w_down] {
                ty_of(w)?;
            }
        }
        ty_of(&m.output)?;
        let t0 = Instant::now();
        let base = cu.alloc(p.wbytes)?;
        let mut ar = Arena { base, size: p.wbytes, off: 0 };
        let mut qv: Vec<u8> = Vec::new();
        let mut sv: Vec<u8> = Vec::new();
        let mut upload = |cu: &Cuda, ar: &mut Arena, w: &W, rows: usize, cols: usize| -> Result<GT, String> {
            let ty = ty_of(w)?;
            qv.clear();
            sv.clear();
            ptx::repack(ty, &|r| w.row(r), 0, rows, 0, cols / ty.block(), &mut qv, &mut sv);
            let q = ar.take(qv.len());
            cu.htod(q, &qv)?;
            let s = if sv.is_empty() { q } else { ar.take(sv.len()) };
            if !sv.is_empty() {
                cu.htod(s, &sv)?;
            }
            Ok(GT { q, s, ty, rows, cols })
        };
        let mut raw = Vec::with_capacity(m.layers.len());
        let mut sraw = Vec::with_capacity(m.layers.len());
        for ly in &m.layers {
            let gate = upload(&cu, &mut ar, &ly.w_gate, g, dim)?;
            let up = upload(&cu, &mut ar, &ly.w_up, g, dim)?;
            let down = upload(&cu, &mut ar, &ly.w_down, dim, g)?;
            raw.push((gate, up, down));
            let s = if ssm_on {
                ly.ssm.as_ref().map(|s| -> Result<_, String> {
                    Ok((
                        upload(&cu, &mut ar, &s.wqkv, ssm_ch, dim)?,
                        upload(&cu, &mut ar, &s.wz, ssm_din, dim)?,
                        upload(&cu, &mut ar, &s.w_alpha, ssm_nv, dim)?,
                        upload(&cu, &mut ar, &s.w_beta, ssm_nv, dim)?,
                        upload(&cu, &mut ar, &s.wout, dim, ssm_din)?,
                    ))
                })
            } else {
                None
            };
            sraw.push(s.transpose()?);
        }
        let out = if apx {
            let buf = requant_q4_0(&m.output, gv);
            let rb = GType::Q4_0.row_bytes(dim);
            let w = W { ptr: buf.as_ptr(), ty: GType::Q4_0, cols: dim, rows: gv, row_bytes: rb, stride: rb };
            upload(&cu, &mut ar, &w, gv, dim)?
        } else {
            upload(&cu, &mut ar, &m.output, gv, dim)?
        };
        let upload_ms = t0.elapsed().as_millis();

        let mut srcs: HashMap<String, String> = HashMap::new();
        let act = match c.act {
            Act::Silu => Glu::Silu,
            Act::GeluTanh => Glu::Gelu,
        };
        let mut specs = Vec::with_capacity(raw.len());
        for (gate, up, down) in &raw {
            let sg = |t: &GT| Seg { ty: t.ty, rows: t.rows, cols: t.cols, xstride: dim, ostride: g };
            let sd = |t: &GT| Seg { ty: t.ty, rows: t.rows, cols: t.cols, xstride: g, ostride: dim };
            let n1 = format!("qglu_{}_{}", gate.ty as u8, up.ty as u8);
            let n2 = format!("qdown_{}", down.ty as u8);
            let a = qwen_mv_spec(&mut srcs, n1, vec![sg(gate), sg(up)], Some(act));
            let b = qwen_mv_spec(&mut srcs, n2, vec![sd(down)], None);
            specs.push((a, b));
        }
        let mut sspecs = Vec::with_capacity(sraw.len());
        for s in &sraw {
            let sp = match s {
                Some((wqkv, wz, wa, wb, wout)) => {
                    let sa = |t: &GT, rows: usize| Seg { ty: t.ty, rows: t.rows, cols: t.cols, xstride: dim, ostride: rows };
                    let n1 = format!("qssmqz_{}_{}", wqkv.ty as u8, wz.ty as u8);
                    let qz = qwen_mv_spec(&mut srcs, n1, vec![sa(wqkv, ssm_ch), sa(wz, ssm_din)], None);
                    let n2 = format!("qssmab_{}_{}", wa.ty as u8, wb.ty as u8);
                    let ab = qwen_mv_spec(&mut srcs, n2, vec![sa(wa, ssm_nv), sa(wb, ssm_nv)], None);
                    let n3 = format!("qssmout_{}", wout.ty as u8);
                    let o = qwen_mv_spec(
                        &mut srcs,
                        n3,
                        vec![Seg { ty: wout.ty, rows: wout.rows, cols: wout.cols, xstride: ssm_din, ostride: dim }],
                        None,
                    );
                    Some((qz, ab, o))
                }
                None => None,
            };
            sspecs.push(sp);
        }
        let n_out = {
            format!("qout_{}", out.ty as u8)
        };
        let out_spec = qwen_mv_spec(&mut srcs, n_out, vec![Seg { ty: out.ty, rows: out.rows, cols: out.cols, xstride: dim, ostride: gv }], None);

        let mut names: Vec<&String> = srcs.keys().collect();
        names.sort();
        let t1 = Instant::now();
        let mut fns: HashMap<String, Function> = HashMap::new();
        for n in &names {
            let module = cu.load_ptx_cached(&ptx::module(&[srcs[*n].clone()]))?;
            fns.insert((*n).clone(), cu.function(module, n)?);
        }
        let jit_ms = t1.elapsed().as_millis();
        let mut layers = Vec::with_capacity(raw.len());
        for (((gate, up, down), (a, b)), (s, ss)) in raw.into_iter().zip(&specs).zip(sraw.into_iter().zip(&sspecs)) {
            let ssm = match (s, ss) {
                (Some((wqkv, wz, wa, wb, wout)), Some((qz, ab, o))) => Some(QGSsm {
                    wqkv,
                    wz,
                    wa,
                    wb,
                    wout,
                    f_qz: qwen_mv(qz, &fns),
                    f_ab: qwen_mv(ab, &fns),
                    f_out: qwen_mv(o, &fns),
                }),
                _ => None,
            };
            layers.push(QGLayer { gate, up, down, f_glu: qwen_mv(a, &fns), f_down: qwen_mv(b, &fns), ssm });
        }
        let f_out = qwen_mv(&out_spec, &fns);

        let fbuf = |n: usize| -> Result<DevPtr, String> { cu.alloc(n * 4) };
        // entrada compartida por FFN/logits (dim) y ssm_out (d_inner): el mayor de ambos
        let xw = dim.max(ssm_din);
        let x = fbuf(max_b * xw)?;
        let hb = fbuf(max_b * g)?;
        let y = fbuf(SPLIT_MAX * max_b * dim)?;
        let logits = fbuf(LOGIT_ROWS * gv)?;
        let dq = fbuf((max_b * ssm_ch).max(1))?;
        let dz = fbuf((max_b * ssm_din).max(1))?;
        let da = fbuf((max_b * ssm_nv).max(1))?;
        let db = fbuf((max_b * ssm_nv).max(1))?;
        let hx = cu.host_alloc(max_b * xw * 4)?;
        let hy = cu.host_alloc(max_b * dim * 4)?;
        let hlog = cu.host_alloc(LOGIT_ROWS * gv * 4)?;
        let cpu = CpuPart::new(m, max_b, LOGIT_ROWS * (c.vocab - gv));
        let (free2, _) = cu.mem_info();
        let vram_mb = (free.saturating_sub(free2)) >> 20;
        let summary = format!(
            "GPU {} ({} SM, cc {}.{}) para Qwen3.5 | VRAM usada {} MiB de {} | FFN en GPU {:.0}% / CPU {:.0}% | logits GPU {:.0}% | subida {} ms, JIT {} ms",
            cu.name,
            cu.sm_count,
            cu.cc.0,
            cu.cc.1,
            vram_mb,
            total >> 20,
            100.0 * g as f64 / c.ffn as f64,
            100.0 - 100.0 * g as f64 / c.ffn as f64,
            100.0 * gv as f64 / c.vocab as f64,
            upload_ms,
            jit_ms
        );
        let summary = format!(
            "{} | {}",
            summary,
            if ssm_on { "proyecciones Gated DeltaNet en GPU; recurrencia y atencion en CPU" } else { "atencion y Gated DeltaNet en CPU" }
        );
        Ok(QwenGpu {
            cu,
            dim,
            g,
            gv,
            max_b,
            layers,
            out,
            f_out,
            x,
            hb,
            y,
            logits,
            dq,
            dz,
            da,
            db,
            ssm_cfg: (ssm_ch, ssm_din, ssm_nv),
            hx: (hx.0 as *mut f32, hx.1),
            hy: (hy.0 as *mut f32, hy.1),
            hlog: (hlog.0 as *mut f32, hlog.1),
            cpu,
            apx,
            summary,
        })
    }

    pub fn summary(&self) -> &str {
        &self.summary
    }

    pub fn has_ssm(&self, l: usize) -> bool {
        self.layers.get(l).map(|q| q.ssm.is_some()).unwrap_or(false)
    }

    /// FFN de la capa `l`: filas [0, g) en la GPU y [g, ffn) en la CPU, a la vez.
    /// `xn` y `out` pueden ser el mismo búfer (se lee antes de escribir la salida).
    pub fn ffn(&mut self, m: &Model, pool: &Pool, l: usize, xn: *const f32, out: *mut f32, b: usize) -> Result<(), String> {
        if b > self.max_b {
            return Err(format!("lote de {b} tokens mayor que el maximo {}", self.max_b));
        }
        self.cu.bind_thread();
        let dim = self.dim;
        let c = &m.cfg;
        unsafe { std::ptr::copy_nonoverlapping(xn, self.hx.0, b * dim) };
        self.cu.htod_async(self.x, self.hx.0 as *const u8, b * dim * 4)?;
        let ql = &self.layers[l];
        use Arg::U32 as U;
        use Arg::U64 as P;
        let (f, r, w, gm) = ql.f_glu.pick4(b);
        self.cu.launch(
            f,
            (self.g.div_ceil(r) as u32, if gm > 0 { b.div_ceil(gm) as u32 } else { 1 }),
            w,
            &[P(ql.gate.q), P(ql.gate.s), P(self.hb), P(ql.up.q), P(ql.up.s), P(self.x), U(b as u32), U(dim as u32), U(0), U(1)],
        )?;
        let (f, r, w, gm) = ql.f_down.pick4(b);
        let s_d = if gm > 0 { ksplit(b.div_ceil(gm) * dim / r, self.g) } else { 1 };
        let pst = (self.max_b * dim * 4) as u32;
        self.cu.launch(
            f,
            (dim.div_ceil(r) as u32, if gm > 0 { (b.div_ceil(gm) * s_d) as u32 } else { 1 }),
            w,
            &[P(ql.down.q), P(ql.down.s), P(self.y), P(self.hb), U(b as u32), U((self.g / s_d) as u32), U(pst), U(s_d as u32)],
        )?;
        self.cu.dtoh_async(self.hy.0 as *mut u8, self.y, b * dim * 4)?;
        // mientras la GPU calcula su parte, la CPU calcula las neuronas restantes
        if self.g < c.ffn {
            let x = unsafe { std::slice::from_raw_parts(xn, b * dim) };
            m.ffn_part(pool, &mut self.cpu, l, x, b, self.g);
        }
        self.cu.sync()?;
        let hy = unsafe { std::slice::from_raw_parts(self.hy.0, b * dim) };
        let o = unsafe { std::slice::from_raw_parts_mut(out, b * dim) };
        if self.g < c.ffn {
            for i in 0..b * dim {
                o[i] = hy[i] + self.cpu.out[i];
            }
        } else {
            for i in 0..b * dim {
                o[i] = hy[i];
            }
        }
        Ok(())
    }

    /// Proyecciones de una capa Gated DeltaNet en la GPU: qkv, z, alpha y beta.
    /// La conv1d causal y la recurrencia (secuenciales y pequenas) quedan en la CPU.
    #[allow(clippy::too_many_arguments)]
    pub fn ssm_proj(&mut self, l: usize, xn: *const f32, b: usize, qkv: *mut f32, z: *mut f32, alpha: *mut f32, beta: *mut f32) -> Result<(), String> {
        let s = match &self.layers[l].ssm {
            Some(s) => *s,
            None => return Ok(()),
        };
        let dim = self.dim;
        let (ch, din, nv) = (self.ssm_ch(), self.ssm_din(), self.ssm_nv());
        self.cu.bind_thread();
        unsafe { std::ptr::copy_nonoverlapping(xn, self.hx.0, b * dim) };
        self.cu.htod_async(self.x, self.hx.0 as *const u8, b * dim * 4)?;
        use Arg::U32 as U;
        use Arg::U64 as P;
        let (f, r, w, gm) = s.f_qz.pick4(b);
        self.cu.launch(
            f,
            ((ch + din).div_ceil(r) as u32, if gm > 0 { b.div_ceil(gm) as u32 } else { 1 }),
            w,
            &[P(s.wqkv.q), P(s.wqkv.s), P(self.dq), P(s.wz.q), P(s.wz.s), P(self.dz), P(self.x), U(b as u32), U(dim as u32), U(0), U(1)],
        )?;
        let (f, r, w, _) = s.f_ab.pick4(b);
        self.cu.launch(
            f,
            ((2 * nv).div_ceil(r) as u32, 1),
            w,
            &[P(s.wa.q), P(s.wa.s), P(self.da), P(s.wb.q), P(s.wb.s), P(self.db), P(self.x), U(b as u32), U(dim as u32), U(0), U(1)],
        )?;
        self.cu.dtoh_async(qkv as *mut u8, self.dq, b * ch * 4)?;
        self.cu.dtoh_async(z as *mut u8, self.dz, b * din * 4)?;
        self.cu.dtoh_async(alpha as *mut u8, self.da, b * nv * 4)?;
        self.cu.dtoh_async(beta as *mut u8, self.db, b * nv * 4)?;
        self.cu.sync()
    }

    /// Proyeccion de salida (ssm_out) de una capa recurrente, en la GPU.
    pub fn ssm_out(&mut self, l: usize, xo: *const f32, b: usize, out: *mut f32) -> Result<(), String> {
        let s = match &self.layers[l].ssm {
            Some(s) => *s,
            None => return Ok(()),
        };
        let (dim, din) = (self.dim, self.ssm_din());
        self.cu.bind_thread();
        unsafe { std::ptr::copy_nonoverlapping(xo, self.hx.0, b * din) };
        self.cu.htod_async(self.x, self.hx.0 as *const u8, b * din * 4)?;
        use Arg::U32 as U;
        use Arg::U64 as P;
        let (f, r, w, gm) = s.f_out.pick4(b);
        self.cu.launch(
            f,
            (dim.div_ceil(r) as u32, if gm > 0 { b.div_ceil(gm) as u32 } else { 1 }),
            w,
            &[P(s.wout.q), P(s.wout.s), P(self.y), P(self.x), U(b as u32), U(din as u32), U(0), U(1)],
        )?;
        self.cu.dtoh_async(out as *mut u8, self.y, b * dim * 4)?;
        self.cu.sync()
    }

    fn ssm_ch(&self) -> usize {
        self.ssm_cfg.0
    }
    fn ssm_din(&self) -> usize {
        self.ssm_cfg.1
    }
    fn ssm_nv(&self) -> usize {
        self.ssm_cfg.2
    }


    pub fn logits(&mut self, m: &Model, pool: &Pool, xn: &[f32], nrow: usize, dst: &mut [f32]) -> Result<(), String> {
        let dim = self.dim;
        let v = m.cfg.vocab;
        if nrow > LOGIT_ROWS {
            return Err("demasiadas filas de logits".into());
        }
        self.cu.bind_thread();
        unsafe { std::ptr::copy_nonoverlapping(xn.as_ptr(), self.hx.0, nrow * dim) };
        self.cu.htod_async(self.x, self.hx.0 as *const u8, nrow * dim * 4)?;
        use Arg::U32 as U;
        use Arg::U64 as P;
        let (f, r, w, gm) = self.f_out.pick4(nrow);
        self.cu.launch(
            f,
            (self.gv.div_ceil(r) as u32, if gm > 0 { nrow.div_ceil(gm) as u32 } else { 1 }),
            w,
            &[P(self.out.q), P(self.out.s), P(self.logits), P(self.x), U(nrow as u32), U(dim as u32), U(0), U(1)],
        )?;
        self.cu.dtoh_async(self.hlog.0 as *mut u8, self.logits, nrow * self.gv * 4)?;
        if self.gv < v {
            m.logits_part(pool, &mut self.cpu, xn, nrow, self.gv, dst);
        }
        self.cu.sync()?;
        let hl = unsafe { std::slice::from_raw_parts(self.hlog.0, nrow * self.gv) };
        for r in 0..nrow {
            dst[r * v..r * v + self.gv].copy_from_slice(&hl[r * self.gv..(r + 1) * self.gv]);
        }
        if self.apx {
            for r in 0..nrow {
                apx_refine(m, &mut dst[r * v..(r + 1) * v], &xn[r * dim..(r + 1) * dim], self.gv);
            }
        }
        Ok(())
    }
}

pub struct Plan {
    pub g: usize,
    pub gv: usize,
    pub kv_bytes: usize,
    pub wbytes: usize,
    /// bytes de un bufer de paso (parte CPU de una capa) para lotes por PCIe
    pub stage: usize,
}

fn streaming_enabled() -> bool {
    std::env::var("CERBERUS_NO_STREAM").is_err()
}

/// Bytes (alineados) de las columnas [c0, c1) de `rows` filas reempaquetadas.
fn tb_cols(w: &W, rows: usize, c0: usize, c1: usize) -> usize {
    let ty = Ty::from_gtype(w.ty).unwrap_or(Ty::F16);
    let _ = c0;
    let (a, b) = tensor_bytes(ty, rows, c1 - c0);
    al(a) + al(b)
}

/// Logits por candidatos: en la GPU va una copia Q4_0 de la matriz de salida (la mitad
/// de bytes que Q8_0) que da logits aproximados de todo el vocabulario; la CPU recalcula
/// exactos, con la matriz original, los APX_C mejores candidatos (los unicos que importan
/// para muestrear con top-k / top-p o decidir el maximo). CERBERUS_NO_APX lo desactiva.
pub fn apx_on(m: &Model) -> bool {
    std::env::var("CERBERUS_NO_APX").is_err() && matches!(m.output.ty, GType::Q8_0 | GType::Q6_K | GType::F16)
}

fn apx_c() -> usize {
    std::env::var("CERBERUS_APX_C").ok().and_then(|v| v.parse().ok()).unwrap_or(128)
}

/// Bloque Q8_0 (32 int8 + escala) -> Q4_0 sin pasar por f32 por elemento.
#[inline(always)]
fn q8_to_q4_block(src: &[u8], dst: &mut [u8]) {
    let d8 = quant::f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
    let q = &src[2..34];
    let mut mx = 0i32;
    for &b in q {
        let v = b as i8 as i32;
        if v.abs() > mx.abs() {
            mx = v;
        }
    }
    let d = d8 * mx as f32 / -8.0;
    dst[..2].copy_from_slice(&quant::f32_to_f16(d).to_le_bytes());
    let id = if mx != 0 { -8.0 / mx as f32 } else { 0.0 };
    for j in 0..16 {
        let a = ((q[j] as i8 as f32 * id + 8.5) as i32).clamp(0, 15) as u8;
        let b = ((q[j + 16] as i8 as f32 * id + 8.5) as i32).clamp(0, 15) as u8;
        dst[2 + j] = a | (b << 4);
    }
}

/// Recuantiza las primeras `rows` filas de una matriz a Q4_0 (formato GGML) en paralelo.
fn requant_q4_0(w: &W, rows: usize) -> Vec<u8> {
    let rb = GType::Q4_0.row_bytes(w.cols);
    let mut out = vec![0u8; rb * rows];
    // available_parallelism respeta la mascara del hilo principal (fijado a un nucleo)
    let nt = crate::sys::logical_cpus().max(1);
    let per = rows.div_ceil(nt);
    std::thread::scope(|sc| {
        for (ci, chunk) in out.chunks_mut(per * rb).enumerate() {
            sc.spawn(move || {
                // el hilo principal esta fijado a un nucleo y los hilos heredan la mascara
                crate::sys::pin_current_thread(ci % nt);
                let mut f = vec![0f32; w.cols];
                for (i, dst) in chunk.chunks_mut(rb).enumerate() {
                    if w.ty == GType::Q8_0 {
                        let src = w.row(ci * per + i);
                        for (b, blk) in dst.chunks_mut(18).enumerate() {
                            q8_to_q4_block(&src[b * 34..b * 34 + 34], blk);
                        }
                        continue;
                    }
                    quant::dequant_row(w.ty, w.row(ci * per + i), &mut f);
                    for (b, blk) in dst.chunks_mut(18).enumerate() {
                        let x = &f[b * 32..b * 32 + 32];
                        let mut mx = 0f32;
                        for &v in x {
                            if v.abs() > mx.abs() {
                                mx = v;
                            }
                        }
                        let d = mx / -8.0;
                        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                        blk[..2].copy_from_slice(&quant::f32_to_f16(d).to_le_bytes());
                        for j in 0..16 {
                            let q0 = ((x[j] * id + 8.5) as i32).clamp(0, 15) as u8;
                            let q1 = ((x[j + 16] * id + 8.5) as i32).clamp(0, 15) as u8;
                            blk[2 + j] = q0 | (q1 << 4);
                        }
                    }
                }
            });
        }
    });
    out
}

/// Sustituye en `lg` (una fila de logits aproximados) los APX_C mayores por su valor exacto.
/// Solo compiten los que estan a menos de APX_M del maximo (el resto tiene probabilidad
/// < e^-APX_M y su valor exacto no cambia nada).
fn apx_refine(m: &Model, lg: &mut [f32], x: &[f32], n: usize) {
    let c = apx_c().min(n);
    // maximo por bloques de 8 (vectorizable) y maximo de cada bloque de 64
    let n64 = n / 64 * 64;
    let mut bm = vec![f32::NEG_INFINITY; n64 / 64];
    let mut m8 = [f32::NEG_INFINITY; 8];
    for (bi, blk) in lg[..n64].chunks_exact(64).enumerate() {
        let mut b8 = [f32::NEG_INFINITY; 8];
        for ch in blk.chunks_exact(8) {
            for j in 0..8 {
                b8[j] = if ch[j] > b8[j] { ch[j] } else { b8[j] };
            }
        }
        let mut bmx = b8[0];
        for j in 1..8 {
            bmx = if b8[j] > bmx { b8[j] } else { bmx };
            m8[j] = if b8[j] > m8[j] { b8[j] } else { m8[j] };
        }
        m8[0] = if b8[0] > m8[0] { b8[0] } else { m8[0] };
        bm[bi] = bmx;
    }
    let mut mx = m8.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    for &v in &lg[n64..n] {
        mx = mx.max(v);
    }
    let thr = mx - 16.0;
    let mut cand: Vec<(f32, u32)> = Vec::with_capacity(4 * c);
    for (bi, &b) in bm.iter().enumerate() {
        if b >= thr {
            for i in bi * 64..bi * 64 + 64 {
                if lg[i] >= thr {
                    cand.push((lg[i], i as u32));
                }
            }
        }
    }
    for i in n64..n {
        if lg[i] >= thr {
            cand.push((lg[i], i as u32));
        }
    }
    if cand.len() > c {
        cand.select_nth_unstable_by(c - 1, |a, b| b.0.partial_cmp(&a.0).unwrap());
        cand.truncate(c);
    }
    let mut f = vec![0f32; x.len()];
    for &(_, i) in &cand {
        quant::dequant_row(m.output.ty, m.output.row(i as usize), &mut f);
        lg[i as usize] = quant::dot_f32(&f, x);
    }
}

/// Reparto de VRAM: atencion completa en la GPU; de FFN y logits, la fraccion que quepa.
pub fn plan(m: &Model, ctx: usize, hcap: usize, free: usize, o: &GpuOpts) -> Result<Plan, String> {
    plan_x(m, ctx, hcap, free, o, false)
}

/// `apx_first`: repartir la VRAM sobrante dando prioridad a los logits aproximados (solo
/// para el reparto final; las decisiones de cache KV se toman con el reparto normal).
fn plan_x(m: &Model, ctx: usize, hcap: usize, free: usize, o: &GpuOpts, apx_first: bool) -> Result<Plan, String> {
    let c = &m.cfg;
    let (hd, l_n) = (c.head_dim, c.n_layer);
    let qd = c.n_head * hd;
    let kvd = c.n_kv * hd;
    // ---------------- plan de VRAM ----------------
    let tb = |w: &W, rows: usize, cols: usize| -> usize {
        let ty = Ty::from_gtype(w.ty).unwrap_or(Ty::F16);
        let (a, b) = tensor_bytes(ty, rows, cols);
        al(a) + al(b)
    };
    let attn_total: usize = m.layers.iter().map(|ly| tb(&ly.wq, ly.wq.rows, ly.wq.cols) + tb(&ly.wk, ly.wk.rows, ly.wk.cols) + tb(&ly.wv, ly.wv.rows, ly.wv.cols) + tb(&ly.wo, ly.wo.rows, ly.wo.cols)).sum();
    let ffn_bytes = |g: usize| -> usize {
        m.layers.iter().map(|ly| tb(&ly.w_gate, g, c.dim) + tb(&ly.w_up, g, c.dim) + tb(&ly.w_down, c.dim, g)).sum()
    };
    let apx = apx_on(m);
    let out_bytes = |gv: usize| {
        if apx {
            let (a, b) = tensor_bytes(Ty::Q4_0, gv, c.dim);
            al(a) + al(b)
        } else {
            tb(&m.output, gv, c.dim)
        }
    };
    let stage_bytes = |g: usize| -> usize {
        if g >= c.ffn || !streaming_enabled() {
            return 0;
        }
        let n = c.ffn - g;
        m.layers.iter().map(|ly| tb(&ly.w_gate, n, c.dim) + tb(&ly.w_up, n, c.dim) + tb_cols(&ly.w_down, c.dim, g, c.ffn)).max().unwrap_or(0)
    };
    let norms = l_n * (6 * c.dim + 2 * hd + 3 * kvd.max(qd)) * 4 + c.dim * 4;
    let kv_bytes = 2 * l_n * c.n_kv * ctx * ptx::kv_row(hd);
    let rows = gb() + PAD;
    let acts = rows * 4 * (5 * c.dim + 2 * qd + 2 * kvd + c.ffn) + 3 * SPLIT_MAX * rows * c.dim * 4 + LOGIT_ROWS * c.vocab * 4 + 4 * gb() * c.n_rot * 4 + 4096;
    let reserve = o.reserve_mb << 20;
    let hstage = if hcap > 0 { 4 * c.n_kv * kv_sub(c) * ptx::kv_row(hd) } else { 0 };
    let fixed = kv_bytes + acts + norms + hstage + 16 * 256;
    let budget = free as i64 - reserve as i64 - fixed as i64 - attn_total as i64;
    let full = ffn_bytes(c.ffn) + out_bytes(c.vocab);
    // minimo real: 256 filas de FFN, 128 de logits y los bufferes de envio por PCIe
    let min_need = ffn_bytes(256) + out_bytes(128) + 2 * stage_bytes(256);
    if budget < min_need.min(full) as i64 {
        return Err(format!(
            "VRAM insuficiente: libre {} MiB, fijo {} MiB (KV {} MiB), atencion {} MiB",
            free >> 20,
            fixed >> 20,
            kv_bytes >> 20,
            attn_total >> 20
        ));
    }
    let mut phi = (budget as f64 / full as f64).min(1.0);
    if let Some(f) = o.frac {
        phi = phi.min(f as f64);
    }
    // ajustar para que el tamano real quepa (redondeos)
    let (mut g, mut gv);
    // Si la VRAM no alcanza (modelo mas grande que la GPU) y los logits van como copia
    // Q4_0, conviene ponerlos enteros primero: cada byte de VRAM que ocupan le ahorra a la
    // CPU ~1.5-1.9 bytes de la matriz exacta (Q6_K/Q8_0), mientras que la FFN pesa igual
    // en la GPU que en la CPU.
    let vram_limited = (budget as f64) < full as f64 * o.frac.map(|f| f as f64).unwrap_or(1.0);
    if apx_first && apx && vram_limited && std::env::var("CERBERUS_NO_APX_FIRST").is_err() {
        let min_f = (ffn_bytes(256) + 2 * stage_bytes(256)) as i64;
        // todas las filas de logits que quepan dejando el minimo de FFN
        let mut gv_ = c.vocab;
        while gv_ > 16384 && out_bytes(gv_) as i64 + min_f > budget {
            gv_ = (gv_ - 1) / 16384 * 16384;
        }
        let rest = budget - out_bytes(gv_) as i64;
        if rest >= min_f {
            gv = gv_;
            let mut phi_g = (rest as f64 / ffn_bytes(c.ffn) as f64).min(1.0);
            loop {
                g = (((c.ffn as f64 * phi_g) / 256.0).floor() as usize * 256).clamp(256, c.ffn);
                if (ffn_bytes(g) + 2 * stage_bytes(g)) as i64 <= rest || g == 256 {
                    break;
                }
                phi_g -= 0.01;
            }
            let wbytes = attn_total + ffn_bytes(g) + out_bytes(gv) + norms + 64 * 256;
            return Ok(Plan { g, gv, kv_bytes, wbytes, stage: stage_bytes(g) });
        }
    }
    loop {
        // pasos gruesos: el PTX generado se repite entre ejecuciones y el JIT queda en cache
        let gq = 256;
        g = (((c.ffn as f64 * phi) / gq as f64).floor() as usize * gq).clamp(256, c.ffn);
        gv = if phi >= 1.0 { c.vocab } else { (((c.vocab as f64 * phi) / 16384.0).floor() as usize * 16384).clamp(128, c.vocab) };
        if (ffn_bytes(g) + out_bytes(gv) + 2 * stage_bytes(g)) as i64 <= budget || phi < 0.05 {
            break;
        }
        phi -= 0.01;
    }
    let wbytes = attn_total + ffn_bytes(g) + out_bytes(gv) + norms + 64 * 256;
    Ok(Plan { g, gv, kv_bytes, wbytes, stage: stage_bytes(g) })
}

/// Backend GPU con VRAM elastica: la cache KV se reserva para el contexto que
/// realmente se usa y se duplica al crecer la conversacion. Mientras el contexto
/// es corto, esa VRAM la ocupan pesos (mas trabajo en la GPU); al crecer, los
/// pesos ceden espacio y la CPU calcula esa parte desde la RAM. La cache KV se
/// conserva en cada cambio: nunca se reprocesa el prompt.
pub struct Gpu {
    r: Option<GpuRunner>,
    max_ctx: usize,
    opts: GpuOpts,
}

impl Gpu {
    /// Comprueba que el modelo y la GPU sirven, pero no sube nada todavia: la VRAM
    /// se reparte una sola vez cuando se conoce el tamano de la primera peticion.
    pub fn new(m: &Model, max_ctx: usize, o: &GpuOpts) -> Result<Gpu, String> {
        GpuRunner::check(m)?;
        Cuda::load()?;
        Ok(Gpu { r: None, max_ctx, opts: o.clone() })
    }

    /// Asegura capacidad de cache KV para `need` tokens. La primera vez sube los
    /// pesos con el reparto adecuado para ese contexto; despues solo crece.
    pub fn prepare(&mut self, m: &Model, need: usize) -> Result<f64, String> {
        let need = need.clamp(1, self.max_ctx);
        let t0 = Instant::now();
        if self.r.is_none() {
            let free = Cuda::load()?.mem_info().0;
            let all_in = plan(m, self.max_ctx, 0, free, &self.opts).map(|p| p.g == m.cfg.ffn && p.gv == m.cfg.vocab).unwrap_or(false);
            let (cg, hcap) = if all_in { (self.max_ctx, 0) } else { self.layout(m, need, free, None)? };
            let r = GpuRunner::new(m, cg, hcap, &self.opts)?;
            if self.opts.verbose {
                eprintln!("[cerberus] {}", r.summary);
            }
            self.r = Some(r);
        } else if need > self.runner().ctx + self.runner().hkv.cap {
            self.grow(m, need)?;
        } else {
            return Ok(0.0);
        }
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    /// Reparto de la cache KV para `need` posiciones: toda en VRAM si cabe dejando
    /// al menos 1/4 del FFN en la GPU; si no, el mayor prefijo que cabe en VRAM y el
    /// resto en RAM. `cur` = reparto actual (la parte en VRAM nunca se reduce).
    fn layout(&self, m: &Model, need: usize, free: usize, cur: Option<(usize, usize)>) -> Result<(usize, usize), String> {
        let first = std::env::var("CERBERUS_KV0").ok().and_then(|v| v.parse().ok()).unwrap_or(1024usize);
        // se prefiere dejar al menos 1/4 de la FFN en la GPU; con modelos que no caben
        // (mas pesos que VRAM) basta con que el plan sea posible
        let pref = (m.cfg.ffn / 4).max(256);
        let min_g = if plan(m, first, 1, free, &self.opts).map(|p| p.g >= pref).unwrap_or(false) { pref } else { 256 };
        let fits = |cap: usize, hcap: usize| plan(m, cap, hcap, free, &self.opts).map(|p| p.g >= min_g).unwrap_or(false);
        let cap = need.next_power_of_two().max(first).min(self.max_ctx);
        let (old_c, old_h) = cur.unwrap_or((0, 0));
        let forced = std::env::var("CERBERUS_KV_DEV").ok().and_then(|v| v.parse::<usize>().ok());
        if old_h == 0 && forced.is_none() && fits(cap, 0) {
            return Ok((cap, 0));
        }
        let mut cg = if old_h > 0 { old_c } else { old_c.max(first.min(cap)) };
        if old_h == 0 {
            if let Some(f) = forced {
                cg = f.max(old_c).min(cap);
            } else {
                let mut c = cg.max(1024);
                while c * 2 < cap && fits(c * 2, 1) {
                    c *= 2;
                }
                if !fits(c, 1) && old_c == 0 {
                    return Err("VRAM insuficiente incluso para 1024 posiciones de cache KV".into());
                }
                cg = c.max(old_c);
            }
        }
        if need <= cg {
            return Ok((cg, 0));
        }
        let hcap = (need - cg).next_power_of_two().max(1024).max(old_h).min(self.max_ctx - cg);
        Ok((cg, hcap))
    }

    pub fn runner(&self) -> &GpuRunner {
        self.r.as_ref().unwrap()
    }

    pub fn summary(&self) -> &str {
        match &self.r {
            Some(r) => &r.summary,
            None => "GPU lista: los pesos se reparten al llegar la primera peticion",
        }
    }

    pub fn prof_report(&self) {
        if let Some(r) = &self.r {
            r.prof_report()
        }
    }

    pub fn forward(&mut self, m: &Model, pool: &Pool, tokens: &[u32], pos0: usize, want: u8, logits: &mut [f32]) -> Result<(), String> {
        self.prepare(m, pos0 + tokens.len())?;
        self.r.as_mut().unwrap().forward(m, pool, tokens, pos0, want, logits)
    }

    fn grow(&mut self, m: &Model, need: usize) -> Result<(), String> {
        let c = &m.cfg;
        let r = self.r.take().unwrap();
        let (old, old_h) = (r.ctx, r.hkv.cap);
        let t0 = Instant::now();
        // guardar la cache KV (VRAM y RAM)
        let row = old * ptx::kv_row(c.head_dim);
        let n = c.n_layer * c.n_kv * row;
        let mut kv = vec![0u8; 2 * n];
        r.cu.bind_thread();
        r.cu.sync()?;
        r.cu.dtoh(&mut kv[..n], r.kc)?;
        r.cu.dtoh(&mut kv[n..], r.vc)?;
        let hrow = old_h * ptx::kv_row(c.head_dim) / 2; // u16 por (capa, cabeza)
        let hn = c.n_layer * c.n_kv * hrow;
        let (hk_old, hv_old): (Vec<u16>, Vec<u16>) = if old_h > 0 {
            unsafe { (std::slice::from_raw_parts(r.hkv.k.0, hn).to_vec(), std::slice::from_raw_parts(r.hkv.v.0, hn).to_vec()) }
        } else {
            (vec![], vec![])
        };
        // liberar y reconstruir (los pesos se reparten de nuevo)
        drop(r);
        let free = Cuda::load()?.mem_info().0;
        let (cg, hcap) = self.layout(m, need, free, Some((old, old_h)))?;
        let r = GpuRunner::new(m, cg, hcap, &self.opts)?;
        let new_row = (cg * ptx::kv_row(c.head_dim)) as u64;
        for i in 0..c.n_layer * c.n_kv {
            r.cu.htod(r.kc + i as u64 * new_row, &kv[i * row..(i + 1) * row])?;
            r.cu.htod(r.vc + i as u64 * new_row, &kv[n + i * row..n + (i + 1) * row])?;
        }
        if old_h > 0 {
            let nrow = hcap * ptx::kv_row(c.head_dim) / 2;
            for i in 0..c.n_layer * c.n_kv {
                unsafe {
                    std::ptr::copy_nonoverlapping(hk_old.as_ptr().add(i * hrow), r.hkv.k.0.add(i * nrow), hrow);
                    std::ptr::copy_nonoverlapping(hv_old.as_ptr().add(i * hrow), r.hkv.v.0.add(i * nrow), hrow);
                }
            }
        }
        if self.opts.verbose {
            eprintln!("\n[cerberus] contexto {} -> {} tokens: VRAM rebalanceada en {} ms | {}", old + old_h, cg + hcap, t0.elapsed().as_millis(), r.summary);
        }
        self.r = Some(r);
        Ok(())
    }
}

// --------------------------------------------- prueba de kernels por tipo ----

/// `cardinal gputest`: compara matvec/GEMM de la GPU con la referencia de la CPU
/// para cada tipo de cuantizacion con datos aleatorios (b = 1, 2, 4, 8, 16, 100).
pub fn kernel_selftest() -> Result<(), String> {
    let cu = Cuda::load()?;
    let (rows, cols) = (128usize, 1024usize);
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut ok_all = true;
    for gty in [GType::Q4_K, GType::Q5_K, GType::Q6_K, GType::Q8_0, GType::Q4_0, GType::Q5_0] {
        let ty = Ty::from_gtype(gty).ok_or("tipo sin GPU")?;
        let rb = gty.row_bytes(cols);
        let bb = gty.row_bytes(gty.block());
        let mut data = vec![0u8; rows * rb];
        data.iter_mut().for_each(|b| *b = rnd() as u8);
        // escalas f16 pequenas y finitas
        let d_off: &[usize] = match gty {
            GType::Q4_K | GType::Q5_K => &[0, 2],
            GType::Q6_K => &[208],
            _ => &[0],
        };
        for blk in data.chunks_mut(bb) {
            for &o in d_off {
                let v = quant::f32_to_f16(0.001 + (rnd() % 1000) as f32 * 1e-5);
                blk[o..o + 2].copy_from_slice(&v.to_le_bytes());
            }
        }
        let mut wf = vec![0f32; rows * cols];
        for r in 0..rows {
            quant::dequant_row(gty, &data[r * rb..(r + 1) * rb], &mut wf[r * cols..(r + 1) * cols]);
        }
        let (mut q, mut s) = (Vec::new(), Vec::new());
        let nb = cols / ty.block();
        ptx::repack(ty, &|r| &data[r * rb..(r + 1) * rb], 0, rows, 0, nb, &mut q, &mut s);
        let dq = cu.alloc(q.len().max(16))?;
        cu.htod(dq, &q)?;
        let ds = cu.alloc(s.len().max(16))?;
        if !s.is_empty() {
            cu.htod(ds, &s)?;
        }
        let segs = vec![Seg { ty, rows, cols, xstride: cols, ostride: rows }];
        let mut srcs = HashMap::new();
        let spec = qwen_mv_spec(&mut srcs, format!("selftest_{}", ty as u8), segs, None);
        let mut fns = HashMap::new();
        for (n, src) in &srcs {
            let m = cu.load_ptx_cached(&ptx::module(&[src.clone()]))?;
            fns.insert(n.clone(), cu.function(m, n)?);
        }
        let mv = qwen_mv(&spec, &fns);
        let maxb = 100usize;
        let dx = cu.alloc((maxb + PAD) * cols * 4)?;
        let dy = cu.alloc((maxb + PAD) * rows * 4)?;
        let x: Vec<f32> = (0..(maxb + PAD) * cols).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
        cu.htod(dx, unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) })?;
        let mut line = format!("{:<5}", gty.name());
        for b in [1usize, 2, 4, 8, 16, 100] {
            let (f, r, w, gm) = mv.pick4(b);
            cu.launch(
                f,
                (rows.div_ceil(r) as u32, if gm > 0 { b.div_ceil(gm) as u32 } else { 1 }),
                w,
                &[Arg::U64(dq), Arg::U64(ds), Arg::U64(dy), Arg::U64(dx), Arg::U32(b as u32), Arg::U32(cols as u32), Arg::U32(0), Arg::U32(1)],
            )?;
            cu.sync()?;
            let mut y = vec![0f32; b * rows];
            cu.dtoh(unsafe { std::slice::from_raw_parts_mut(y.as_mut_ptr() as *mut u8, y.len() * 4) }, dy)?;
            let mut err = 0f32;
            let mut mag = 0f32;
            for t in 0..b {
                for r in 0..rows {
                    let want = quant::dot_f32(&wf[r * cols..(r + 1) * cols], &x[t * cols..(t + 1) * cols]);
                    err = err.max((y[t * rows + r] - want).abs());
                    mag = mag.max(want.abs());
                }
            }
            let rel = err / mag.max(1e-9);
            let ok = rel < 1e-3;
            ok_all &= ok;
            line += &format!("  b={b}: {}{:.1e}", if ok { "" } else { "FALLO " }, rel);
        }
        println!("{line}");
    }
    if ok_all { Ok(()) } else { Err("algun kernel no coincide con la CPU".into()) }
}
