//! Generador de kernels PTX en tiempo de carga.
//!
//! En lugar de distribuir binarios de GPU precompilados (o depender de nvcc), cada
//! kernel se escribe como texto PTX especializado para el modelo concreto: las
//! dimensiones, tipos de cuantizacion y numero de tokens por pasada quedan como
//! constantes, y el compilador JIT del driver (`libnvidia-ptxjitcompiler`) genera el
//! codigo maquina exacto para la GPU instalada.
//!
//! Decuantizacion sin conversiones enteras: un byte `q` se coloca en la mantisa
//! de 0x4B000000 (=2^23) con `prmt`, de modo que el float resultante vale 2^23+q
//! exactamente; restar (2^23+offset) da el valor del peso. Asi se evita la
//! conversion int->float, que en Maxwell es 4 veces mas lenta que una suma.

use std::fmt::Write;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ty {
    Q4K,
    /// Q5_K: como Q4_K (mismas escalas/minimos de 6 bits) + 1 bit alto por peso
    Q5K,
    Q6K,
    Q8_0,
    Q4_0,
    Q5_0,
    F16,
}

impl Ty {
    pub fn from_gtype(t: crate::quant::GType) -> Option<Ty> {
        use crate::quant::GType as G;
        Some(match t {
            G::Q4_K => Ty::Q4K,
            G::Q5_K => Ty::Q5K,
            G::Q6_K => Ty::Q6K,
            G::Q8_0 => Ty::Q8_0,
            G::Q4_0 => Ty::Q4_0,
            G::Q5_0 => Ty::Q5_0,
            G::F16 => Ty::F16,
            _ => return None,
        })
    }
    /// Pesos por bloque de origen (granularidad de corte por columnas).
    pub fn block(self) -> usize {
        match self {
            Ty::Q4K | Ty::Q5K | Ty::Q6K => 256,
            Ty::F16 => 8,
            _ => 32,
        }
    }
    /// Bytes de cuantos (region q) por bloque.
    pub fn qb(self) -> usize {
        match self {
            Ty::Q4K => 128,
            // 128 B de nibbles + 32 B de bits altos reempaquetados (8 B por item)
            Ty::Q5K => 160,
            Ty::Q6K => 192,
            Ty::Q8_0 => 32,
            Ty::Q4_0 => 16,
            Ty::Q5_0 => 20,
            Ty::F16 => 16,
        }
    }
    /// Bytes de escalas (region s) por bloque.
    pub fn sb(self) -> usize {
        match self {
            Ty::Q4K | Ty::Q5K => 16,
            Ty::Q6K => 20,
            Ty::F16 => 0,
            _ => 2,
        }
    }
    /// Unidades de trabajo por fila (cada hilo de un warp toma una por vuelta).
    pub fn items(self, cols: usize) -> usize {
        match self {
            Ty::Q4K | Ty::Q5K | Ty::Q6K => cols / 256 * 4,
            Ty::F16 => cols / 8,
            _ => cols / 32 * 4,
        }
    }
}

/// Reempaqueta filas GGML [r0,r1) x bloques [b0,b1) en las regiones (q, s) de la GPU.
pub fn repack<'a>(ty: Ty, src_row: &dyn Fn(usize) -> &'a [u8], r0: usize, r1: usize, b0: usize, b1: usize, q: &mut Vec<u8>, s: &mut Vec<u8>) {
    let gb = match ty {
        Ty::Q4K => 144,
        Ty::Q5K => 176,
        Ty::Q6K => 210,
        Ty::Q8_0 => 34,
        Ty::Q4_0 => 18,
        Ty::Q5_0 => 22,
        Ty::F16 => 16,
    };
    for r in r0..r1 {
        let row = src_row(r);
        for b in b0..b1 {
            let blk = &row[b * gb..(b + 1) * gb];
            match ty {
                Ty::Q4K | Ty::Q5K => {
                    // d, dmin + escalas/minimos de 6 bits reordenados: 3 bytes por item
                    // de 64 pesos [sc(2j) | sc(2j+1) | m(2j) | m(2j+1)]
                    s.extend_from_slice(&blk[0..4]);
                    let sc = &blk[4..16];
                    for j in 0..4 {
                        let (s0, m0) = crate::quant::scale_min_k4(2 * j, sc);
                        let (s1, m1) = crate::quant::scale_min_k4(2 * j + 1, sc);
                        let v = s0 as u32 | (s1 as u32) << 6 | (m0 as u32) << 12 | (m1 as u32) << 18;
                        s.extend_from_slice(&v.to_le_bytes()[..3]);
                    }
                    if ty == Ty::Q4K {
                        q.extend_from_slice(&blk[16..144]);
                    } else {
                        // Q5_K: [d dmin | sc 12 | qh 32 | qs 128]. Nibbles tal cual y, por item j
                        // (64 pesos: grupo g=0 nibble bajo, g=1 alto), dos palabras de bits altos:
                        // palabra wi/4, bit 8b + 2(wi%4) + g = bit alto del peso l = 4wi + b del grupo g.
                        q.extend_from_slice(&blk[48..176]);
                        let qh = &blk[16..48];
                        for j in 0..4 {
                            let mut hw = [0u32; 2];
                            for wi in 0..8 {
                                for g in 0..2 {
                                    for b in 0..4 {
                                        let l = 4 * wi + b;
                                        let bit = (qh[l] >> (2 * j + g)) & 1;
                                        hw[wi / 4] |= (bit as u32) << (8 * b + 2 * (wi % 4) + g);
                                    }
                                }
                            }
                            q.extend_from_slice(&hw[0].to_le_bytes());
                            q.extend_from_slice(&hw[1].to_le_bytes());
                        }
                    }
                }
                Ty::Q6K => {
                    q.extend_from_slice(&blk[0..192]);
                    s.extend_from_slice(&blk[192..210]);
                    s.extend_from_slice(&[0, 0]);
                }
                Ty::Q5_0 => {
                    s.extend_from_slice(&blk[0..2]);
                    let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                    let mut r = 0u32;
                    for b in 0..4 {
                        for c in 0..8 {
                            let (qq, half) = (c / 2, c % 2);
                            let bit = (qh >> (half * 16 + 4 * qq + b)) & 1;
                            r |= bit << (8 * b + c);
                        }
                    }
                    q.extend_from_slice(&r.to_le_bytes());
                    q.extend_from_slice(&blk[6..22]);
                }
                Ty::Q8_0 | Ty::Q4_0 => {
                    s.extend_from_slice(&blk[0..2]);
                    q.extend_from_slice(&blk[2..]);
                }
                Ty::F16 => q.extend_from_slice(blk),
            }
        }
    }
}

// ------------------------------------------------------------ constructor ----

pub struct K {
    name: String,
    params: Vec<String>,
    body: String,
    n: [usize; 5],
    lbl: usize,
    shared: Vec<String>,
    maxnreg: Option<usize>,
}

macro_rules! em {
    ($k:expr, $($t:tt)*) => {{ let s = format!($($t)*); $k.e(&s); }};
}

pub fn fimm(v: f32) -> String {
    format!("0f{:08X}", v.to_bits())
}

impl K {
    pub fn new(name: &str) -> K {
        K { name: name.into(), params: vec![], body: String::new(), n: [0; 5], lbl: 0, shared: vec![], maxnreg: None }
    }
    fn param(&mut self, n: &str, ty: &str) {
        self.params.push(format!(".param .{ty} {n}"));
    }
    fn e(&mut self, s: &str) {
        if s.ends_with(':') {
            let _ = writeln!(self.body, "{s}");
        } else {
            let _ = writeln!(self.body, "\t{s};");
        }
    }
    fn r(&mut self) -> String {
        self.n[0] += 1;
        format!("%r{}", self.n[0])
    }
    fn f(&mut self) -> String {
        self.n[1] += 1;
        format!("%f{}", self.n[1])
    }
    fn rd(&mut self) -> String {
        self.n[2] += 1;
        format!("%rd{}", self.n[2])
    }
    fn p(&mut self) -> String {
        self.n[3] += 1;
        format!("%p{}", self.n[3])
    }
    fn h(&mut self) -> String {
        self.n[4] += 1;
        format!("%h{}", self.n[4])
    }
    fn l(&mut self) -> String {
        self.lbl += 1;
        format!("L{}", self.lbl)
    }
    fn place(&mut self, l: &str) {
        let _ = writeln!(self.body, "{l}:");
    }
    fn shared(&mut self, decl: &str) {
        self.shared.push(decl.into());
    }
    fn finish(self) -> String {
        let mut s = String::new();
        let mr = self.maxnreg.map(|n| format!(".maxnreg {n}\n")).unwrap_or_default();
        let _ = writeln!(s, ".visible .entry {}(\n\t{}\n)\n{mr}{{", self.name, self.params.join(",\n\t"));
        let _ = writeln!(s, "\t.reg .pred %p<{}>;", self.n[3] + 1);
        let _ = writeln!(s, "\t.reg .b32 %r<{}>;", self.n[0] + 1);
        let _ = writeln!(s, "\t.reg .f32 %f<{}>;", self.n[1] + 1);
        let _ = writeln!(s, "\t.reg .b64 %rd<{}>;", self.n[2] + 1);
        let _ = writeln!(s, "\t.reg .b16 %h<{}>;", self.n[4] + 1);
        for d in &self.shared {
            let _ = writeln!(s, "\t{d};");
        }
        s += &self.body;
        s += "\tret;\n}\n";
        s
    }

    // ---- utilidades ----
    fn gptr(&mut self, name: &str) -> String {
        let a = self.rd();
        em!(self, "ld.param.u64 {a}, [{name}]");
        let b = self.rd();
        em!(self, "cvta.to.global.u64 {b}, {a}");
        b
    }
    fn pu32(&mut self, name: &str) -> String {
        let a = self.r();
        em!(self, "ld.param.u32 {a}, [{name}]");
        a
    }
    fn imm(&mut self, v: u32) -> String {
        let a = self.r();
        em!(self, "mov.u32 {a}, {v}");
        a
    }
    fn fconst(&mut self, v: f32) -> String {
        let a = self.f();
        em!(self, "mov.f32 {a}, {}", fimm(v));
        a
    }
    /// base + idx*scale (idx u32) -> u64
    fn addr(&mut self, base: &str, idx: &str, scale: usize) -> String {
        let w = self.rd();
        em!(self, "mul.wide.u32 {w}, {idx}, {scale}");
        let a = self.rd();
        em!(self, "add.s64 {a}, {base}, {w}");
        a
    }
    fn tid(&mut self) -> String {
        let a = self.r();
        em!(self, "mov.u32 {a}, %tid.x");
        a
    }
    fn ctaid(&mut self, d: &str) -> String {
        let a = self.r();
        em!(self, "mov.u32 {a}, %ctaid.{d}");
        a
    }
    fn warp_bfly(&mut self, v: &str, op: &str) -> String {
        let mut cur = v.to_string();
        for s in [16, 8, 4, 2, 1] {
            let t = self.f();
            em!(self, "shfl.sync.bfly.b32 {t}, {cur}, {s}, 31, 0xffffffff");
            let n = self.f();
            em!(self, "{op}.f32 {n}, {cur}, {t}");
            cur = n;
        }
        cur
    }
    fn warp_down_sum(&mut self, v: &str) -> String {
        let mut cur = v.to_string();
        for s in [16, 8, 4, 2, 1] {
            let t = self.f();
            em!(self, "shfl.sync.down.b32 {t}, {cur}, {s}, 31, 0xffffffff");
            let n = self.f();
            em!(self, "add.f32 {n}, {cur}, {t}");
            cur = n;
        }
        cur
    }
    /// Reduccion de bloque (todos los hilos reciben el resultado). Requiere `red` compartido.
    fn block_reduce(&mut self, v: &str, op: &str, nw: usize, lane: &str, warp: &str) -> String {
        let ws = self.warp_bfly(v, op);
        let p = self.p();
        em!(self, "setp.eq.u32 {p}, {lane}, 0");
        let sa = self.r();
        em!(self, "mov.u32 {sa}, red");
        let o = self.r();
        em!(self, "shl.b32 {o}, {warp}, 2");
        let a = self.r();
        em!(self, "add.u32 {a}, {sa}, {o}");
        em!(self, "@{p} st.shared.f32 [{a}], {ws}");
        em!(self, "bar.sync 0");
        let mut acc = self.f();
        em!(self, "ld.shared.f32 {acc}, [red]");
        for i in 1..nw {
            let t = self.f();
            em!(self, "ld.shared.f32 {t}, [red+{}]", i * 4);
            let n = self.f();
            em!(self, "{op}.f32 {n}, {acc}, {t}");
            acc = n;
        }
        em!(self, "bar.sync 0");
        acc
    }
    /// exp(x) con ex2.approx
    fn exp(&mut self, x: &str) -> String {
        let t = self.f();
        em!(self, "mul.f32 {t}, {x}, {}", fimm(std::f32::consts::LOG2_E));
        let e = self.f();
        em!(self, "ex2.approx.ftz.f32 {e}, {t}");
        e
    }
    fn tanh(&mut self, x: &str) -> String {
        // tanh(z) = 1 - 2/(exp(2z)+1), saturando para |z| grande
        let c = self.f();
        em!(self, "min.f32 {c}, {x}, {}", fimm(15.0));
        let c2 = self.f();
        em!(self, "max.f32 {c2}, {c}, {}", fimm(-15.0));
        let z2 = self.f();
        em!(self, "add.f32 {z2}, {c2}, {c2}");
        let e = self.exp(&z2);
        let d = self.f();
        em!(self, "add.f32 {d}, {e}, {}", fimm(1.0));
        let r = self.f();
        em!(self, "rcp.approx.ftz.f32 {r}, {d}");
        let o = self.f();
        em!(self, "fma.rn.f32 {o}, {r}, {}, {}", fimm(-2.0), fimm(1.0));
        o
    }
    /// 1/sqrt(ss/n + eps) con precision completa (igual que la CPU)
    fn inv_rms(&mut self, ss: &str, n: usize, eps: f32) -> String {
        let m = self.f();
        em!(self, "mul.f32 {m}, {ss}, {}", fimm(1.0 / n as f32));
        let a = self.f();
        em!(self, "add.f32 {a}, {m}, {}", fimm(eps));
        let s = self.f();
        em!(self, "sqrt.rn.f32 {s}, {a}");
        let k = self.f();
        em!(self, "rcp.rn.f32 {k}, {s}");
        k
    }
    fn f16_to_f32(&mut self, h: &str) -> String {
        let f = self.f();
        em!(self, "cvt.f32.f16 {f}, {h}");
        f
    }
    /// Divide un registro de 32 bits en dos halfs -> dos f32 (bajo, alto)
    fn unpack_h2(&mut self, r: &str) -> (String, String) {
        let (a, b) = (self.h(), self.h());
        em!(self, "mov.b32 {{{a}, {b}}}, {r}");
        (self.f16_to_f32(&a), self.f16_to_f32(&b))
    }
}

// ------------------------------------------------------------- matvec ----

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Glu {
    Silu,
    Gelu,
}

#[derive(Clone, Debug)]
pub struct Seg {
    pub ty: Ty,
    pub rows: usize,
    pub cols: usize,
    pub xstride: usize,
    pub ostride: usize,
}

/// Como obtener 4 pesos consecutivos a partir de los registros cargados de una fila.
#[derive(Clone, Copy)]
enum Src {
    /// ((w >> shr) & mask) ^ xor: 4 bytes -> magic -> menos `sub`
    Bytes { w: usize, shr: u32, mask: u32, xor: u32, sub: f32 },
    /// Q6_K: combinacion ql/qh numero `kk` de la palabra `wi`
    Q6 { kk: usize, wi: usize },
    /// 2 palabras = 4 halfs
    Half { w: usize },
}

struct Run {
    group: usize,
    off: usize,
    src: Src,
}

/// Estructura estatica de una unidad de trabajo de cada tipo.
fn layout(ty: Ty) -> (usize, Vec<Run>, bool) {
    const M: f32 = 8388608.0;
    let b = |w, shr, mask, xor, sub| Src::Bytes { w, shr, mask, xor, sub };
    match ty {
        Ty::Q4K => {
            let mut r = vec![];
            for g in 0..2 {
                for wi in 0..8 {
                    r.push(Run { group: g, off: 4 * wi, src: b(wi, 4 * g as u32, 0x0F0F0F0F, 0, M) });
                }
            }
            (2, r, true)
        }
        Ty::Q5K => {
            // palabras ya combinadas (5 bits por byte): g*8 + wi
            let mut r = vec![];
            for g in 0..2 {
                for wi in 0..8 {
                    r.push(Run { group: g, off: 4 * wi, src: b(g * 8 + wi, 0, !0, 0, M) });
                }
            }
            (2, r, true)
        }
        Ty::Q6K => {
            let mut r = vec![];
            for kk in 0..4 {
                for wi in 0..4 {
                    r.push(Run { group: kk, off: 4 * wi, src: Src::Q6 { kk, wi } });
                }
            }
            (4, r, false)
        }
        Ty::Q8_0 => (1, (0..2).map(|wi| Run { group: 0, off: 4 * wi, src: b(wi, 0, !0, 0x80808080, M + 128.0) }).collect(), false),
        Ty::Q4_0 => (
            1,
            vec![Run { group: 0, off: 0, src: b(0, 0, 0x0F0F0F0F, 0, M + 8.0) }, Run { group: 0, off: 16, src: b(0, 4, 0x0F0F0F0F, 0, M + 8.0) }],
            false,
        ),
        Ty::Q5_0 => (1, vec![Run { group: 0, off: 0, src: b(0, 0, !0, 0, M + 16.0) }, Run { group: 0, off: 16, src: b(1, 0, !0, 0, M + 16.0) }], false),
        Ty::F16 => (1, vec![Run { group: 0, off: 0, src: Src::Half { w: 0 } }, Run { group: 0, off: 4, src: Src::Half { w: 2 } }], false),
    }
}

struct RowData {
    words: Vec<String>,
    scale: Vec<Option<String>>,
    negmin: Vec<Option<String>>,
}

fn ld_v4(k: &mut K, addr: &str, off: usize) -> Vec<String> {
    let r: Vec<String> = (0..4).map(|_| k.r()).collect();
    em!(k, "ld.global.nc.v4.u32 {{{}, {}, {}, {}}}, [{addr}+{off}]", r[0], r[1], r[2], r[3]);
    r
}

/// Valores comunes a todas las filas de un item (se calculan una sola vez).
struct Setup {
    cb: Vec<String>,  // columna base de cada grupo (u32)
    qoff: String,     // desplazamiento en la region q (u64)
    qoff2: String,    // segundo desplazamiento q (Q6_K: qh; Q5_0: qs)
    soff: String,     // desplazamiento en la region s (u64)
    aux: Vec<String>, // valores propios del tipo
    pred: String,
}

fn wide(k: &mut K, v: &str, mul: usize) -> String {
    let w = k.rd();
    em!(k, "mul.wide.u32 {w}, {v}, {mul}");
    w
}

fn item_setup(k: &mut K, ty: Ty, it: &str) -> Setup {
    let none = String::new();
    match ty {
        Ty::Q4K => {
            let c = k.r();
            em!(k, "shl.b32 {c}, {it}, 6");
            let c2 = k.r();
            em!(k, "add.u32 {c2}, {c}, 32");
            let sb = k.r();
            em!(k, "shr.u32 {sb}, {it}, 2");
            let j = k.r();
            em!(k, "and.b32 {j}, {it}, 3");
            let qoff = wide(k, it, 32);
            let soff = wide(k, &sb, 16);
            // selector prmt de los 3 bytes de escalas del item: base = 3j (j<2) o 3j-4
            let p = k.p();
            em!(k, "setp.ge.u32 {p}, {j}, 2");
            let b3 = k.r();
            em!(k, "mul.lo.u32 {b3}, {j}, 3");
            let b4 = k.r();
            em!(k, "sub.u32 {b4}, {b3}, 4");
            let base = k.r();
            em!(k, "selp.b32 {base}, {b4}, {b3}, {p}");
            let sel = k.r();
            em!(k, "mad.lo.u32 {sel}, {base}, 0x111, 0x210");
            Setup { cb: vec![c, c2], qoff: qoff.clone(), qoff2: qoff, soff, aux: vec![sel], pred: p }
        }
        Ty::Q5K => {
            let c = k.r();
            em!(k, "shl.b32 {c}, {it}, 6");
            let c2 = k.r();
            em!(k, "add.u32 {c2}, {c}, 32");
            let sb = k.r();
            em!(k, "shr.u32 {sb}, {it}, 2");
            let j = k.r();
            em!(k, "and.b32 {j}, {it}, 3");
            // nibbles en sb*160 + 32j = 32(it + sb); bits altos en sb*160 + 128 + 8j
            let t = k.r();
            em!(k, "add.u32 {t}, {it}, {sb}");
            let qoff = wide(k, &t, 32);
            let hq = k.r();
            em!(k, "mad.lo.u32 {hq}, {j}, 8, 128");
            let hq2 = k.r();
            em!(k, "mad.lo.u32 {hq2}, {sb}, 160, {hq}");
            let qoff2 = wide(k, &hq2, 1);
            let soff = wide(k, &sb, 16);
            let p = k.p();
            em!(k, "setp.ge.u32 {p}, {j}, 2");
            let b3 = k.r();
            em!(k, "mul.lo.u32 {b3}, {j}, 3");
            let b4 = k.r();
            em!(k, "sub.u32 {b4}, {b3}, 4");
            let base = k.r();
            em!(k, "selp.b32 {base}, {b4}, {b3}, {p}");
            let sel = k.r();
            em!(k, "mad.lo.u32 {sel}, {base}, 0x111, 0x210");
            Setup { cb: vec![c, c2], qoff, qoff2, soff, aux: vec![sel], pred: p }
        }
        Ty::Q6K => {
            let sb = k.r();
            em!(k, "shr.u32 {sb}, {it}, 2");
            let h = k.r();
            em!(k, "bfe.u32 {h}, {it}, 1, 1");
            let lq = k.r();
            em!(k, "and.b32 {lq}, {it}, 1");
            let a = k.r();
            em!(k, "shl.b32 {a}, {sb}, 8");
            let b = k.r();
            em!(k, "mad.lo.u32 {b}, {h}, 128, {a}");
            let c = k.r();
            em!(k, "mad.lo.u32 {c}, {lq}, 16, {b}");
            let cb = (0..4)
                .map(|kk| {
                    let r = k.r();
                    em!(k, "add.u32 {r}, {c}, {}", 32 * kk);
                    r
                })
                .collect();
            let sbq = k.r();
            em!(k, "mul.lo.u32 {sbq}, {sb}, 192");
            let o2 = k.r();
            em!(k, "shl.b32 {o2}, {lq}, 4");
            let oa = k.r();
            em!(k, "mad.lo.u32 {oa}, {h}, 64, {o2}");
            let qa = k.r();
            em!(k, "add.u32 {qa}, {sbq}, {oa}");
            let oh = k.r();
            em!(k, "mad.lo.u32 {oh}, {h}, 32, {o2}");
            let qh = k.r();
            em!(k, "add.u32 {qh}, {sbq}, {oh}");
            let qoff = wide(k, &qa, 1);
            let qoff2 = wide(k, &qh, 1);
            let sbs = k.r();
            em!(k, "mul.lo.u32 {sbs}, {sb}, 20");
            let sw = k.r();
            em!(k, "mad.lo.u32 {sw}, {h}, 8, {sbs}");
            let soff = wide(k, &sw, 1);
            let doff = wide(k, &sbs, 1);
            let sel_a = k.r();
            em!(k, "add.u32 {sel_a}, {lq}, 0x7440");
            let sel_b = k.r();
            em!(k, "add.u32 {sel_b}, {lq}, 0x7442");
            Setup { cb, qoff, qoff2, soff, aux: vec![sel_a, sel_b, doff.clone()], pred: none }
        }
        Ty::Q8_0 | Ty::F16 => {
            let c = k.r();
            em!(k, "shl.b32 {c}, {it}, 3");
            let blk = k.r();
            em!(k, "shr.u32 {blk}, {it}, 2");
            let qoff = wide(k, it, if ty == Ty::Q8_0 { 8 } else { 16 });
            let soff = wide(k, &blk, 2);
            Setup { cb: vec![c], qoff: qoff.clone(), qoff2: qoff, soff, aux: vec![], pred: none }
        }
        Ty::Q4_0 | Ty::Q5_0 => {
            let blk = k.r();
            em!(k, "shr.u32 {blk}, {it}, 2");
            let qq = k.r();
            em!(k, "and.b32 {qq}, {it}, 3");
            let a = k.r();
            em!(k, "shl.b32 {a}, {blk}, 5");
            let c = k.r();
            em!(k, "mad.lo.u32 {c}, {qq}, 4, {a}");
            let soff = wide(k, &blk, 2);
            if ty == Ty::Q4_0 {
                let qoff = wide(k, it, 4);
                Setup { cb: vec![c], qoff: qoff.clone(), qoff2: qoff, soff, aux: vec![], pred: none }
            } else {
                let b20 = k.r();
                em!(k, "mul.lo.u32 {b20}, {blk}, 20");
                let qoff = wide(k, &b20, 1);
                let q2 = k.r();
                em!(k, "mad.lo.u32 {q2}, {qq}, 4, {b20}");
                let qoff2 = wide(k, &q2, 1);
                let s_lo = k.r();
                em!(k, "shl.b32 {s_lo}, {qq}, 1");
                let s_hi = k.r();
                em!(k, "add.u32 {s_hi}, {s_lo}, 1");
                Setup { cb: vec![c], qoff, qoff2, soff, aux: vec![s_lo, s_hi], pred: none }
            }
        }
    }
}

fn add64(k: &mut K, a: &str, b: &str) -> String {
    let r = k.rd();
    em!(k, "add.s64 {r}, {a}, {b}");
    r
}

/// Entero sin signo pequeno -> f32 con el truco magic (sin conversion I2F).
fn small_u2f(k: &mut K, v: &str, magic: &str) -> String {
    let o = k.r();
    em!(k, "or.b32 {o}, {v}, {magic}");
    let f = k.f();
    em!(k, "mov.b32 {f}, {o}");
    let r = k.f();
    em!(k, "add.f32 {r}, {f}, {}", fimm(-8388608.0));
    r
}

/// Escalas y minimos (ya multiplicados por d / -dmin) de los 2 grupos de un item Q4_K/Q5_K.
fn k4_scales(k: &mut K, su: &Setup, sa: &str, magic: &str) -> (Vec<Option<String>>, Vec<Option<String>>) {
    let s = ld_v4(k, sa, 0);
    let (d, dmin) = k.unpack_h2(&s[0]);
    // escalas reempaquetadas: 24 bits por item [sc_a|sc_b|m_a|m_b] de 6 bits
    let a = k.r();
    em!(k, "selp.b32 {a}, {}, {}, {}", s[2], s[1], su.pred);
    let b = k.r();
    em!(k, "selp.b32 {b}, {}, {}, {}", s[3], s[2], su.pred);
    let v = k.r();
    em!(k, "prmt.b32 {v}, {a}, {b}, {}", su.aux[0]);
    let fld = |k: &mut K, pos: u32| -> String {
        let e = k.r();
        em!(k, "bfe.u32 {e}, {v}, {pos}, 6");
        small_u2f(k, &e, magic)
    };
    let (sa_, sb_, ma, mb) = (fld(k, 0), fld(k, 6), fld(k, 12), fld(k, 18));
    let nd = k.f();
    em!(k, "neg.f32 {nd}, {dmin}");
    let mk = |k: &mut K, x: &str, y: &str| -> String {
        let r = k.f();
        em!(k, "mul.f32 {r}, {x}, {y}");
        r
    };
    (vec![Some(mk(k, &d, &sa_)), Some(mk(k, &d, &sb_))], vec![Some(mk(k, &nd, &ma)), Some(mk(k, &nd, &mb))])
}

/// Carga las palabras de cuantos y calcula las escalas de una fila para el item.
fn load_row(k: &mut K, ty: Ty, su: &Setup, qrow: &str, srow: &str, magic: &str) -> RowData {
    match ty {
        Ty::Q4K => {
            let qa = add64(k, qrow, &su.qoff);
            let sa = add64(k, srow, &su.soff);
            let (o0, o1) = if exp_mode() == 7 { (0, 512) } else { (0, 16) };
            let qa = if exp_mode() == 7 {
                // experimento (datos erroneos): mitades de 16 B entrelazadas por warp
                let h = k.rd();
                em!(k, "shr.u64 {h}, {}, 1", su.qoff);
                add64(k, qrow, &h)
            } else {
                qa
            };
            let mut words = ld_v4(k, &qa, o0);
            words.extend(ld_v4(k, &qa, o1));
            let (scale, negmin) = k4_scales(k, su, &sa, magic);
            RowData { words, scale, negmin }
        }
        Ty::Q5K => {
            let qa = add64(k, qrow, &su.qoff);
            let mut w = ld_v4(k, &qa, 0);
            w.extend(ld_v4(k, &qa, 16));
            let ha = add64(k, qrow, &su.qoff2);
            let (h0, h1) = (k.r(), k.r());
            em!(k, "ld.global.nc.v2.u32 {{{h0}, {h1}}}, [{ha}]");
            let hw = [h0, h1];
            let mut words = Vec::with_capacity(16);
            for g in 0..2u32 {
                for wi in 0..8usize {
                    let lo = k.r();
                    if g == 0 {
                        em!(k, "and.b32 {lo}, {}, 0x0F0F0F0F", w[wi]);
                    } else {
                        let t = k.r();
                        em!(k, "shr.u32 {t}, {}, 4", w[wi]);
                        em!(k, "and.b32 {lo}, {t}, 0x0F0F0F0F");
                    }
                    // bit 8b + sh -> bit 8b + 4 (sin desbordar el byte 3)
                    let sh = 2 * (wi as u32 % 4) + g;
                    let hs = k.r();
                    match sh {
                        0..=3 => em!(k, "shl.b32 {hs}, {}, {}", hw[wi / 4], 4 - sh),
                        4 => em!(k, "mov.b32 {hs}, {}", hw[wi / 4]),
                        _ => em!(k, "shr.u32 {hs}, {}, {}", hw[wi / 4], sh - 4),
                    }
                    let hm = k.r();
                    em!(k, "and.b32 {hm}, {hs}, 0x10101010");
                    let v = k.r();
                    em!(k, "or.b32 {v}, {lo}, {hm}");
                    words.push(v);
                }
            }
            let sa = add64(k, srow, &su.soff);
            let (scale, negmin) = k4_scales(k, su, &sa, magic);
            RowData { words, scale, negmin }
        }
        Ty::Q6K => {
            let qa = add64(k, qrow, &su.qoff);
            let qh = add64(k, qrow, &su.qoff2);
            let mut words = ld_v4(k, &qa, 0);
            words.extend(ld_v4(k, &qa, 32));
            words.extend(ld_v4(k, &qh, 128));
            let sa = add64(k, srow, &su.soff);
            let da = add64(k, srow, &su.aux[2]);
            let (sw0, sw1) = (k.r(), k.r());
            em!(k, "ld.global.nc.u32 {sw0}, [{sa}]");
            em!(k, "ld.global.nc.u32 {sw1}, [{sa}+4]");
            let dh = k.h();
            em!(k, "ld.global.nc.b16 {dh}, [{da}+16]");
            let d = k.f16_to_f32(&dh);
            let x0 = k.r();
            em!(k, "xor.b32 {x0}, {sw0}, 0x80808080");
            let x1 = k.r();
            em!(k, "xor.b32 {x1}, {sw1}, 0x80808080");
            let scale = (0..4)
                .map(|kk| {
                    let word = if kk < 2 { &x0 } else { &x1 };
                    let sel = &su.aux[kk % 2];
                    let r = k.r();
                    em!(k, "prmt.b32 {r}, {word}, {magic}, {sel}");
                    let f = k.f();
                    em!(k, "mov.b32 {f}, {r}");
                    let sc = k.f();
                    em!(k, "add.f32 {sc}, {f}, {}", fimm(-8388608.0 - 128.0));
                    let ds = k.f();
                    em!(k, "mul.f32 {ds}, {d}, {sc}");
                    Some(ds)
                })
                .collect();
            RowData { words, scale, negmin: vec![None; 4] }
        }
        Ty::Q8_0 | Ty::Q4_0 | Ty::Q5_0 => {
            let sa = add64(k, srow, &su.soff);
            let dh = k.h();
            em!(k, "ld.global.nc.b16 {dh}, [{sa}]");
            let d = k.f16_to_f32(&dh);
            let words = match ty {
                Ty::Q8_0 => {
                    let qa = add64(k, qrow, &su.qoff);
                    let (w0, w1) = (k.r(), k.r());
                    em!(k, "ld.global.nc.v2.u32 {{{w0}, {w1}}}, [{qa}]");
                    vec![w0, w1]
                }
                Ty::Q4_0 => {
                    let qa = add64(k, qrow, &su.qoff);
                    let w = k.r();
                    em!(k, "ld.global.nc.u32 {w}, [{qa}]");
                    vec![w]
                }
                _ => {
                    // qh reempaquetado: bit (8b + 2qq + mitad) = bit alto del peso (mitad*16 + 4qq + b)
                    let qa0 = add64(k, qrow, &su.qoff);
                    let qh = k.r();
                    em!(k, "ld.global.nc.u32 {qh}, [{qa0}]");
                    let qa = add64(k, qrow, &su.qoff2);
                    let w = k.r();
                    em!(k, "ld.global.nc.u32 {w}, [{qa}+4]");
                    let hb = |k: &mut K, sh: &str| -> String {
                        let s = k.r();
                        em!(k, "shr.u32 {s}, {qh}, {sh}");
                        let a = k.r();
                        em!(k, "and.b32 {a}, {s}, 0x01010101");
                        let o = k.r();
                        em!(k, "shl.b32 {o}, {a}, 4");
                        o
                    };
                    let hb_lo = hb(k, &su.aux[0]);
                    let hb_hi = hb(k, &su.aux[1]);
                    let lo = k.r();
                    em!(k, "and.b32 {lo}, {w}, 0x0F0F0F0F");
                    let vlo = k.r();
                    em!(k, "or.b32 {vlo}, {lo}, {hb_lo}");
                    let s4 = k.r();
                    em!(k, "shr.u32 {s4}, {w}, 4");
                    let hi = k.r();
                    em!(k, "and.b32 {hi}, {s4}, 0x0F0F0F0F");
                    let vhi = k.r();
                    em!(k, "or.b32 {vhi}, {hi}, {hb_hi}");
                    vec![vlo, vhi]
                }
            };
            RowData { words, scale: vec![Some(d)], negmin: vec![None] }
        }
        Ty::F16 => {
            let qa = add64(k, qrow, &su.qoff);
            RowData { words: ld_v4(k, &qa, 0), scale: vec![None], negmin: vec![None] }
        }
    }
}

fn exp_mode() -> u32 {
    std::env::var("CERBERUS_EXP").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// Truco "magic 2^15": el cuanto (< 128) va al byte 2 de un float con exponente 2^15,
/// f = 32768 + 256 q; la resta del desplazamiento sale del bucle interno y se aplica
/// una vez por grupo con la suma de x (1 instruccion menos por peso en el matvec).
pub fn m15_on() -> bool {
    std::env::var("CERBERUS_NO_M15").is_err()
}

/// Desplazamiento (q - off) que resta cada tipo; None si el tipo no admite el truco m15.
fn m15_off(ty: Ty) -> Option<f32> {
    match ty {
        Ty::Q4K | Ty::Q5K => Some(0.0),
        Ty::Q4_0 => Some(8.0),
        Ty::Q5_0 => Some(16.0),
        Ty::Q6K => Some(32.0),
        _ => None,
    }
}

fn run_weights(k: &mut K, rd: &RowData, src: Src, magic: &str, m15: Option<&str>) -> Vec<String> {
    if exp_mode() == 1 {
        // experimento: sin decuantizar (palabra cruda como float)
        if let Src::Bytes { w, .. } = src {
            return (0..4).map(|_| { let f = k.f(); em!(k, "mov.b32 {f}, {}", rd.words[w]); f }).collect();
        }
    }
    let bytes = |k: &mut K, v: &str, sub: f32| -> Vec<String> {
        if let Some(m) = m15 {
            return (0..4u32)
                .map(|b| {
                    let r = k.r();
                    em!(k, "prmt.b32 {r}, {v}, {m}, {}", 0x7054 + (b << 8));
                    let f = k.f();
                    em!(k, "mov.b32 {f}, {r}");
                    f
                })
                .collect();
        }
        (0..4u32)
            .map(|b| {
                let r = k.r();
                if b == 0 {
                    em!(k, "lop3.b32 {r}, {v}, 0xFF, {magic}, 0xEA");
                } else {
                    em!(k, "prmt.b32 {r}, {v}, {magic}, {}", 0x7440 + b);
                }
                let f = k.f();
                em!(k, "mov.b32 {f}, {r}");
                let o = k.f();
                em!(k, "add.f32 {o}, {f}, {}", fimm(-sub));
                o
            })
            .collect()
    };
    match src {
        Src::Bytes { w, shr, mask, xor, sub } => {
            let mut v = rd.words[w].clone();
            if shr > 0 {
                let t = k.r();
                em!(k, "shr.u32 {t}, {v}, {shr}");
                v = t;
            }
            if mask != !0 {
                let t = k.r();
                em!(k, "and.b32 {t}, {v}, {mask}");
                v = t;
            }
            if xor != 0 {
                let t = k.r();
                em!(k, "xor.b32 {t}, {v}, {xor}");
                v = t;
            }
            bytes(k, &v, sub)
        }
        Src::Q6 { kk, wi } => {
            let (a, b, h) = (&rd.words[wi], &rd.words[4 + wi], &rd.words[8 + wi]);
            let (q, qshr, hshift): (&String, u32, i32) = match kk {
                0 => (a, 0, 4),
                1 => (b, 0, 2),
                2 => (a, 4, 0),
                _ => (b, 4, -2),
            };
            let qs = if qshr > 0 {
                let t = k.r();
                em!(k, "shr.u32 {t}, {q}, 4");
                t
            } else {
                q.clone()
            };
            let hh = k.r();
            match hshift {
                0 => em!(k, "mov.b32 {hh}, {h}"),
                s if s > 0 => em!(k, "shl.b32 {hh}, {h}, {s}"),
                s => em!(k, "shr.u32 {hh}, {h}, {}", -s),
            }
            // (qs & 0x0F0F0F0F) | (hh & 0x30303030) con un solo lop3
            let v = k.r();
            em!(k, "and.b32 {v}, {qs}, 0x0F0F0F0F");
            let hm = k.r();
            em!(k, "and.b32 {hm}, {hh}, 0x30303030");
            let o = k.r();
            em!(k, "or.b32 {o}, {v}, {hm}");
            bytes(k, &o, 8388608.0 + 32.0)
        }
        Src::Half { w } => {
            let (a0, a1) = k.unpack_h2(&rd.words[w]);
            let (a2, a3) = k.unpack_h2(&rd.words[w + 1]);
            vec![a0, a1, a2, a3]
        }
    }
}

/// Multiplicacion matriz-vector(es) cuantizada.
///
/// Cada warp procesa R filas a la vez: los hilos recorren las unidades de trabajo
/// de la fila, y cada valor de activacion leido se reutiliza contra las R filas
/// (y contra gate+up en modo GLU), lo que divide el trafico de la cache L1 entre R.
/// Los pesos se decuantizan de forma perezosa en grupos de 4 columnas para no
/// agotar registros. `segs`: varias matrices con la misma entrada en un solo
/// lanzamiento (p. ej. Q,K,V). Con `glu`, segs = [gate, up] y la salida es act(gate)*up.
/// Con un solo token, la activacion se copia a memoria compartida (con un desfase de
/// 4 floats cada 64 para que las lecturas vectoriales no choquen en los bancos).
pub fn uses_smem(segs: &[Seg], nt: usize) -> bool {
    nt == 1 && std::env::var("CERBERUS_SMEM").is_ok() && smem_floats(segs[0].cols) * 4 <= 40 * 1024
}

fn smem_floats(cols: usize) -> usize {
    cols + cols / 64 * 4 + 4
}

/// Warps por bloque segun el modo.
pub fn warps_per_block(segs: &[Seg], nt: usize) -> usize {
    if uses_smem(segs, nt) { 8 } else { 4 }
}

pub fn matvec(name: &str, segs: &[Seg], glu: Option<Glu>, nt: usize, r_want: usize) -> String {
    let mut rr = r_want;
    while segs.iter().any(|s| s.rows % rr != 0) {
        rr /= 2;
    }
    let smem = uses_smem(segs, nt);
    let wpb = warps_per_block(segs, nt);
    let mut k = K::new(name);
    if smem {
        k.shared(&format!(".shared .align 16 .b8 xs[{}]", smem_floats(segs[0].cols) * 4));
    }
    for i in 0..segs.len() {
        k.param(&format!("wq{i}"), "u64");
        k.param(&format!("ws{i}"), "u64");
        if glu.is_none() || i == 0 {
            k.param(&format!("out{i}"), "u64");
        }
    }
    k.param("x", "u64");
    k.param("nb", "u32");
    let tid = k.tid();
    let cta = k.ctaid("x");
    let lane = k.r();
    em!(k, "and.b32 {lane}, {tid}, 31");
    let w4 = k.r();
    em!(k, "shr.u32 {w4}, {tid}, 5");
    let warp = k.r();
    em!(k, "mad.lo.u32 {warp}, {cta}, {wpb}, {w4}");
    let row_all = k.r();
    em!(k, "mul.lo.u32 {row_all}, {warp}, {rr}");
    let nb = k.pu32("nb");
    let x = k.gptr("x");
    let xsb = k.r();
    if smem {
        // copia de la activacion (token 0) a memoria compartida con desfase
        em!(k, "mov.u32 {xsb}, xs");
        let c4 = k.r();
        em!(k, "mov.u32 {c4}, {tid}");
        let lp = k.l();
        let dn = k.l();
        k.place(&lp);
        let pc = k.p();
        em!(k, "setp.ge.u32 {pc}, {c4}, {}", segs[0].cols / 4);
        em!(k, "@{pc} bra {dn}");
        let ga = k.addr(&x, &c4, 16);
        let v: Vec<String> = (0..4).map(|_| k.f()).collect();
        em!(k, "ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{ga}]", v[0], v[1], v[2], v[3]);
        let c = k.r();
        em!(k, "shl.b32 {c}, {c4}, 2");
        let sh = k.r();
        em!(k, "shr.u32 {sh}, {c}, 6");
        let sk = k.r();
        em!(k, "mad.lo.u32 {sk}, {sh}, 4, {c}");
        let sa = k.r();
        em!(k, "mad.lo.u32 {sa}, {sk}, 4, {xsb}");
        em!(k, "st.shared.v4.f32 [{sa}], {{{}, {}, {}, {}}}", v[0], v[1], v[2], v[3]);
        em!(k, "add.u32 {c4}, {c4}, {}", wpb * 32);
        em!(k, "bra.uni {lp}");
        k.place(&dn);
        em!(k, "bar.sync 0");
    }
    let magic = k.imm(0x4B000000);
    let magic15 = k.imm(0x47000000);
    let wq: Vec<String> = (0..segs.len()).map(|i| k.gptr(&format!("wq{i}"))).collect();
    let ws: Vec<String> = (0..segs.len()).map(|i| k.gptr(&format!("ws{i}"))).collect();
    let outs: Vec<String> = (0..segs.len()).filter(|&i| glu.is_none() || i == 0).map(|i| k.gptr(&format!("out{i}"))).collect();
    let end = k.l();

    let plans: Vec<Vec<usize>> = if glu.is_some() { vec![vec![0, 1]] } else { (0..segs.len()).map(|i| vec![i]).collect() };
    let mut row_off = 0usize;
    for (pi, plan) in plans.iter().enumerate() {
        let s0 = &segs[plan[0]];
        let next = k.l();
        let row = k.r();
        em!(k, "sub.u32 {row}, {row_all}, {row_off}");
        let pr = k.p();
        em!(k, "setp.ge.u32 {pr}, {row}, {}", s0.rows);
        em!(k, "@{pr} bra {next}");
        // punteros de cada fila (segmento, r)
        let ptrs: Vec<Vec<(String, String)>> = plan
            .iter()
            .map(|&si| {
                let sg = &segs[si];
                let nblk = sg.cols / sg.ty.block();
                (0..rr)
                    .map(|r| {
                        let rw = k.r();
                        em!(k, "add.u32 {rw}, {row}, {r}");
                        let qr = k.addr(&wq[si], &rw, nblk * sg.ty.qb());
                        let sr = if sg.ty.sb() > 0 { k.addr(&ws[si], &rw, nblk * sg.ty.sb()) } else { qr.clone() };
                        (qr, sr)
                    })
                    .collect()
            })
            .collect();
        let tg = k.r();
        em!(k, "mov.u32 {tg}, 0");
        let tg_loop = k.l();
        k.place(&tg_loop);
        let xt: Vec<String> = (0..nt)
            .map(|j| {
                let t = k.r();
                em!(k, "add.u32 {t}, {tg}, {j}");
                k.addr(&x, &t, s0.xstride * 4)
            })
            .collect();
        // acumuladores [segmento del plan][fila][token]
        let acc: Vec<Vec<Vec<String>>> = plan.iter().map(|_| (0..rr).map(|_| (0..nt).map(|_| k.fconst(0.0)).collect()).collect()).collect();
        // segmentos del plan agrupados por tipo: los del mismo tipo comparten el bucle
        let mut by_ty: Vec<(Ty, Vec<usize>)> = vec![];
        for (pj, &si) in plan.iter().enumerate() {
            let t = segs[si].ty;
            match by_ty.iter_mut().find(|(tt, _)| *tt == t) {
                Some(e) => e.1.push(pj),
                None => by_ty.push((t, vec![pj])),
            }
        }
        for (ty, pjs) in &by_ty {
            let cols = segs[plan[pjs[0]]].cols;
            let it = k.r();
            em!(k, "mov.u32 {it}, {lane}");
            let il = k.l();
            let idone = k.l();
            k.place(&il);
            let pi_ = k.p();
            em!(k, "setp.ge.u32 {pi_}, {it}, {}", ty.items(cols));
            em!(k, "@{pi_} bra {idone}");
            let su = item_setup(&mut k, *ty, &it);
            let cb = su.cb.clone();
            let rows_data: Vec<Vec<RowData>> = pjs.iter().map(|&pj| (0..rr).map(|r| load_row(&mut k, *ty, &su, &ptrs[pj][r].0, &ptrs[pj][r].1, &magic)).collect()).collect();
            let (ngroups, runs, has_min) = layout(*ty);
            let moff = if m15_on() { m15_off(*ty) } else { None };
            let m15r = moff.map(|_| magic15.as_str());
            for gi in 0..ngroups {
                let xa: Vec<String> = if smem {
                    let sh = k.r();
                    em!(k, "shr.u32 {sh}, {}, 6", cb[gi]);
                    let sk = k.r();
                    em!(k, "mad.lo.u32 {sk}, {sh}, 4, {}", cb[gi]);
                    let sa = k.r();
                    em!(k, "mad.lo.u32 {sa}, {sk}, 4, {xsb}");
                    vec![sa]
                } else {
                    let c64 = k.rd();
                    em!(k, "mul.wide.u32 {c64}, {}, 4", cb[gi]);
                    xt.iter()
                        .map(|xtj| {
                            let a = k.rd();
                            em!(k, "add.s64 {a}, {xtj}, {c64}");
                            a
                        })
                        .collect()
                };
                let xld = if smem { "ld.shared.v4.f32" } else { "ld.global.nc.v4.f32" };
                let mut inner: Vec<Vec<Vec<Option<String>>>> = pjs.iter().map(|_| vec![vec![None; nt]; rr]).collect();
                let mut sx: Vec<Option<String>> = vec![None; nt];
                for run in runs.iter().filter(|r| r.group == gi) {
                    let ws: Vec<Vec<Vec<String>>> = rows_data.iter().map(|rds| rds.iter().map(|rd| run_weights(&mut k, rd, run.src, &magic, m15r)).collect()).collect();
                    for j in 0..nt {
                        let xv: Vec<String> = (0..4).map(|_| k.f()).collect();
                        em!(k, "{xld} {{{}, {}, {}, {}}}, [{}+{}]", xv[0], xv[1], xv[2], xv[3], xa[j], run.off * 4);
                        for (a, wrow) in ws.iter().enumerate() {
                            for (r, w) in wrow.iter().enumerate() {
                                for q in 0..4 {
                                    let n = k.f();
                                    match &inner[a][r][j] {
                                        None => em!(k, "mul.f32 {n}, {}, {}", w[q], xv[q]),
                                        Some(i) => em!(k, "fma.rn.f32 {n}, {}, {}, {i}", w[q], xv[q]),
                                    }
                                    inner[a][r][j] = Some(n);
                                }
                            }
                        }
                        if has_min || moff.is_some() {
                            for q in 0..4 {
                                let n = k.f();
                                match &sx[j] {
                                    None => em!(k, "mov.f32 {n}, {}", xv[q]),
                                    Some(p) => em!(k, "add.f32 {n}, {p}, {}", xv[q]),
                                }
                                sx[j] = Some(n);
                            }
                        }
                    }
                }
                for (a, &pj) in pjs.iter().enumerate() {
                    for r in 0..rr {
                        let rd = &rows_data[a][r];
                        if let Some(off) = moff {
                            // sum (q-off) x = inner/256 - (128+off) sum x
                            let sc = rd.scale[gi].clone().unwrap();
                            let s256 = k.f();
                            em!(k, "mul.f32 {s256}, {sc}, {}", fimm(1.0 / 256.0));
                            let c = k.f();
                            em!(k, "mul.f32 {c}, {sc}, {}", fimm(-(128.0 + off)));
                            if let Some(nm) = &rd.negmin[gi] {
                                em!(k, "add.f32 {c}, {c}, {nm}");
                            }
                            for j in 0..nt {
                                let inn = inner[a][r][j].clone().unwrap();
                                let ac = &acc[pj][r][j];
                                em!(k, "fma.rn.f32 {ac}, {s256}, {inn}, {ac}");
                                em!(k, "fma.rn.f32 {ac}, {c}, {}, {ac}", sx[j].clone().unwrap());
                            }
                            continue;
                        }
                        for j in 0..nt {
                            let inn = inner[a][r][j].clone().unwrap();
                            let ac = &acc[pj][r][j];
                            match &rd.scale[gi] {
                                Some(s) => em!(k, "fma.rn.f32 {ac}, {s}, {inn}, {ac}"),
                                None => em!(k, "add.f32 {ac}, {ac}, {inn}"),
                            }
                            if let (Some(nm), Some(sxj)) = (&rd.negmin[gi], &sx[j]) {
                                em!(k, "fma.rn.f32 {ac}, {nm}, {sxj}, {ac}");
                            }
                        }
                    }
                }
            }
            em!(k, "add.u32 {it}, {it}, 32");
            em!(k, "bra.uni {il}");
            k.place(&idone);
        }
        let sums: Vec<Vec<Vec<String>>> = acc.iter().map(|a| a.iter().map(|r| r.iter().map(|v| k.warp_down_sum(v)).collect()).collect()).collect();
        // escritura (hilo 0 del warp)
        let skip = k.l();
        let pl = k.p();
        em!(k, "setp.ne.u32 {pl}, {lane}, 0");
        em!(k, "@{pl} bra {skip}");
        for j in 0..nt {
            let t = k.r();
            em!(k, "add.u32 {t}, {tg}, {j}");
            let pv = k.p();
            em!(k, "setp.lt.u32 {pv}, {t}, {nb}");
            for r in 0..rr {
                let val = match glu {
                    None => sums[0][r][j].clone(),
                    Some(act) => {
                        let g = sums[0][r][j].clone();
                        let u = &sums[1][r][j];
                        let a = match act {
                            Glu::Silu => {
                                let ng = k.f();
                                em!(k, "neg.f32 {ng}, {g}");
                                let e = k.exp(&ng);
                                let d = k.f();
                                em!(k, "add.f32 {d}, {e}, {}", fimm(1.0));
                                let s = k.f();
                                em!(k, "div.rn.f32 {s}, {g}, {d}");
                                s
                            }
                            Glu::Gelu => {
                                let g3 = k.f();
                                em!(k, "mul.f32 {g3}, {g}, {g}");
                                let g3b = k.f();
                                em!(k, "mul.f32 {g3b}, {g3}, {g}");
                                let inn = k.f();
                                em!(k, "fma.rn.f32 {inn}, {g3b}, {}, {g}", fimm(0.044715));
                                let z = k.f();
                                em!(k, "mul.f32 {z}, {inn}, {}", fimm(0.797_884_6));
                                let th = k.tanh(&z);
                                let o = k.f();
                                em!(k, "add.f32 {o}, {th}, {}", fimm(1.0));
                                let hg = k.f();
                                em!(k, "mul.f32 {hg}, {g}, {}", fimm(0.5));
                                let r = k.f();
                                em!(k, "mul.f32 {r}, {hg}, {o}");
                                r
                            }
                        };
                        let v = k.f();
                        em!(k, "mul.f32 {v}, {a}, {u}");
                        v
                    }
                };
                let rw = k.r();
                em!(k, "add.u32 {rw}, {row}, {r}");
                let oi = k.r();
                em!(k, "mad.lo.u32 {oi}, {t}, {}, {rw}", s0.ostride);
                let oa = k.addr(&outs[if glu.is_some() { 0 } else { pi }], &oi, 4);
                em!(k, "@{pv} st.global.f32 [{oa}], {val}");
            }
        }
        k.place(&skip);
        em!(k, "add.u32 {tg}, {tg}, {nt}");
        let pm = k.p();
        em!(k, "setp.lt.u32 {pm}, {tg}, {nb}");
        em!(k, "@{pm} bra.uni {tg_loop}");
        em!(k, "bra.uni {end}");
        k.place(&next);
        row_off += s0.rows;
    }
    k.place(&end);
    k.finish()
}

/// Filas por warp que usa `matvec` (debe coincidir con la cuadricula de lanzamiento).
pub fn rows_per_warp(segs: &[Seg], r_want: usize) -> usize {
    let mut rr = r_want;
    while segs.iter().any(|s| s.rows % rr != 0) {
        rr /= 2;
    }
    rr
}


// --------------------------------------------------------------- GEMM ----
// Lotes de tokens (procesamiento del prompt y verificacion especulativa): cada
// bloque decuantiza UNA vez un mosaico de 64 filas x 32 columnas en memoria
// compartida y lo multiplica contra hasta 32 tokens (registros 2x4 por hilo).

const TS: usize = 36; // paso de fila en memoria compartida (32 + 4 de desfase)
/// Tokens por hilo y tokens por mosaico del GEMM.
const TJ: usize = 8;
pub const TT: usize = 8 * TJ;

fn bytes_f(k: &mut K, v: &str, magic: &str, sub: f32) -> Vec<String> {
    (0..4u32)
        .map(|b| {
            let r = k.r();
            em!(k, "prmt.b32 {r}, {v}, {magic}, {}", 0x7440 + b);
            let f = k.f();
            em!(k, "mov.b32 {f}, {r}");
            let o = k.f();
            em!(k, "add.f32 {o}, {f}, {}", fimm(-sub));
            o
        })
        .collect()
}

/// 8 pesos consecutivos (columna c0, multiplo de 8) de una fila, ya escalados.
fn deq8(k: &mut K, ty: Ty, qrow: &str, srow: &str, c0: &str, magic: &str) -> Vec<String> {
    const M: f32 = 8388608.0;
    let scale_all = |k: &mut K, v: Vec<String>, s: &str| -> Vec<String> {
        v.into_iter()
            .map(|x| {
                let o = k.f();
                em!(k, "mul.f32 {o}, {x}, {s}");
                o
            })
            .collect()
    };
    let ld2 = |k: &mut K, a: &str| -> (String, String) {
        let (x, y) = (k.r(), k.r());
        em!(k, "ld.global.nc.v2.u32 {{{x}, {y}}}, [{a}]");
        (x, y)
    };
    let and_sh = |k: &mut K, w: &str, sh: &str, m: u32| -> String {
        let t = k.r();
        em!(k, "shr.u32 {t}, {w}, {sh}");
        let a = k.r();
        em!(k, "and.b32 {a}, {t}, {m}");
        a
    };
    match ty {
        Ty::Q4K | Ty::Q5K => {
            let q5 = ty == Ty::Q5K;
            let sb = k.r();
            em!(k, "shr.u32 {sb}, {c0}, 8");
            let cs = k.r();
            em!(k, "and.b32 {cs}, {c0}, 255");
            let j = k.r();
            em!(k, "shr.u32 {j}, {cs}, 6");
            let u = k.r();
            em!(k, "bfe.u32 {u}, {cs}, 5, 1");
            let o = k.r();
            em!(k, "and.b32 {o}, {cs}, 31");
            let qo = k.r();
            em!(k, "mad.lo.u32 {qo}, {sb}, {}, {o}", if q5 { 160 } else { 128 });
            let qo2 = k.r();
            em!(k, "mad.lo.u32 {qo2}, {j}, 32, {qo}");
            let qa = k.addr(qrow, &qo2, 1);
            let (w0, w1) = ld2(k, &qa);
            let sh = k.r();
            em!(k, "shl.b32 {sh}, {u}, 2");
            let mut n0 = and_sh(k, &w0, &sh, 0x0F0F0F0F);
            let mut n1 = and_sh(k, &w1, &sh, 0x0F0F0F0F);
            if q5 {
                // bits altos: palabra o/16 del item j; para el peso wi = o/4 (+1), desplazamiento 2(wi%4) + u
                let hq = k.r();
                em!(k, "mad.lo.u32 {hq}, {sb}, 160, 128");
                let hq2 = k.r();
                em!(k, "mad.lo.u32 {hq2}, {j}, 8, {hq}");
                let hw = k.r();
                em!(k, "shr.u32 {hw}, {o}, 4");
                let hq3 = k.r();
                em!(k, "mad.lo.u32 {hq3}, {hw}, 4, {hq2}");
                let ha = k.addr(qrow, &hq3, 1);
                let h = k.r();
                em!(k, "ld.global.nc.u32 {h}, [{ha}]");
                // (o/4) % 4 = (o >> 2) & 3 -> desplazamiento base 2*((o>>2)&3) + u
                let wm = k.r();
                em!(k, "bfe.u32 {wm}, {o}, 2, 2");
                let s0 = k.r();
                em!(k, "mad.lo.u32 {s0}, {wm}, 2, {u}");
                let s1 = k.r();
                em!(k, "add.u32 {s1}, {s0}, 2");
                for (n, sh_) in [(&mut n0, &s0), (&mut n1, &s1)] {
                    let hb = and_sh(k, &h, sh_, 0x01010101);
                    let h4 = k.r();
                    em!(k, "shl.b32 {h4}, {hb}, 4");
                    let v = k.r();
                    em!(k, "or.b32 {v}, {n}, {h4}");
                    *n = v;
                }
            }
            let sa = k.addr(srow, &sb, 16);
            let s: Vec<String> = (0..4).map(|_| k.r()).collect();
            em!(k, "ld.global.nc.v4.u32 {{{}, {}, {}, {}}}, [{sa}]", s[0], s[1], s[2], s[3]);
            let (d, dmin) = k.unpack_h2(&s[0]);
            let p = k.p();
            em!(k, "setp.ge.u32 {p}, {j}, 2");
            let b3 = k.r();
            em!(k, "mul.lo.u32 {b3}, {j}, 3");
            let b4 = k.r();
            em!(k, "sub.u32 {b4}, {b3}, 4");
            let base = k.r();
            em!(k, "selp.b32 {base}, {b4}, {b3}, {p}");
            let sel = k.r();
            em!(k, "mad.lo.u32 {sel}, {base}, 0x111, 0x210");
            let a = k.r();
            em!(k, "selp.b32 {a}, {}, {}, {p}", s[2], s[1]);
            let b = k.r();
            em!(k, "selp.b32 {b}, {}, {}, {p}", s[3], s[2]);
            let v = k.r();
            em!(k, "prmt.b32 {v}, {a}, {b}, {sel}");
            let ps = k.r();
            em!(k, "mul.lo.u32 {ps}, {u}, 6");
            let pm = k.r();
            em!(k, "add.u32 {pm}, {ps}, 12");
            let sc = k.r();
            em!(k, "bfe.u32 {sc}, {v}, {ps}, 6");
            let m = k.r();
            em!(k, "bfe.u32 {m}, {v}, {pm}, 6");
            let scf = k.f();
            em!(k, "cvt.rn.f32.u32 {scf}, {sc}");
            let mf = k.f();
            em!(k, "cvt.rn.f32.u32 {mf}, {m}");
            let ds = k.f();
            em!(k, "mul.f32 {ds}, {d}, {scf}");
            let dm = k.f();
            em!(k, "mul.f32 {dm}, {dmin}, {mf}");
            let ndm = k.f();
            em!(k, "neg.f32 {ndm}, {dm}");
            let mut out = bytes_f(k, &n0, magic, M);
            out.extend(bytes_f(k, &n1, magic, M));
            out.into_iter()
                .map(|x| {
                    let o = k.f();
                    em!(k, "fma.rn.f32 {o}, {x}, {ds}, {ndm}");
                    o
                })
                .collect()
        }
        Ty::Q6K => {
            let sb = k.r();
            em!(k, "shr.u32 {sb}, {c0}, 8");
            let cs = k.r();
            em!(k, "and.b32 {cs}, {c0}, 255");
            let h = k.r();
            em!(k, "shr.u32 {h}, {cs}, 7");
            let kk = k.r();
            em!(k, "bfe.u32 {kk}, {cs}, 5, 2");
            let l = k.r();
            em!(k, "and.b32 {l}, {cs}, 31");
            let base = k.r();
            em!(k, "mul.lo.u32 {base}, {sb}, 192");
            let b1 = k.r();
            em!(k, "mad.lo.u32 {b1}, {h}, 64, {base}");
            let b2 = k.r();
            em!(k, "add.u32 {b2}, {b1}, {l}");
            let k1 = k.r();
            em!(k, "and.b32 {k1}, {kk}, 1");
            let b3 = k.r();
            em!(k, "mad.lo.u32 {b3}, {k1}, 32, {b2}");
            let qa = k.addr(qrow, &b3, 1);
            let (w0, w1) = ld2(k, &qa);
            let hb = k.r();
            em!(k, "mad.lo.u32 {hb}, {h}, 32, {base}");
            let hb2 = k.r();
            em!(k, "add.u32 {hb2}, {hb}, {l}");
            em!(k, "add.u32 {hb2}, {hb2}, 128");
            let ha = k.addr(qrow, &hb2, 1);
            let (h0, h1) = ld2(k, &ha);
            let k2 = k.r();
            em!(k, "shr.u32 {k2}, {kk}, 1");
            let qs = k.r();
            em!(k, "shl.b32 {qs}, {k2}, 2");
            let hs = k.r();
            em!(k, "shl.b32 {hs}, {kk}, 1");
            let comb = |k: &mut K, w: &str, hw: &str| -> String {
                let n = and_sh(k, w, &qs, 0x0F0F0F0F);
                let hh = and_sh(k, hw, &hs, 0x03030303);
                let hh4 = k.r();
                em!(k, "shl.b32 {hh4}, {hh}, 4");
                let v = k.r();
                em!(k, "or.b32 {v}, {n}, {hh4}");
                v
            };
            let v0 = comb(k, &w0, &h0);
            let v1 = comb(k, &w1, &h1);
            let mut out = bytes_f(k, &v0, magic, M + 32.0);
            out.extend(bytes_f(k, &v1, magic, M + 32.0));
            let sbs = k.r();
            em!(k, "mul.lo.u32 {sbs}, {sb}, 20");
            let si = k.r();
            em!(k, "shr.u32 {si}, {l}, 4");
            let si2 = k.r();
            em!(k, "mad.lo.u32 {si2}, {h}, 8, {si}");
            let si3 = k.r();
            em!(k, "mad.lo.u32 {si3}, {kk}, 2, {si2}");
            let si4 = k.r();
            em!(k, "add.u32 {si4}, {si3}, {sbs}");
            let sa = k.addr(srow, &si4, 1);
            let scr = k.r();
            em!(k, "ld.global.nc.s8 {scr}, [{sa}]");
            let da = k.addr(srow, &sbs, 1);
            let dh = k.h();
            em!(k, "ld.global.nc.b16 {dh}, [{da}+16]");
            let d = k.f16_to_f32(&dh);
            let scf = k.f();
            em!(k, "cvt.rn.f32.s32 {scf}, {scr}");
            let ds = k.f();
            em!(k, "mul.f32 {ds}, {d}, {scf}");
            scale_all(k, out, &ds)
        }
        Ty::Q8_0 | Ty::Q4_0 | Ty::Q5_0 => {
            let blk = k.r();
            em!(k, "shr.u32 {blk}, {c0}, 5");
            let o = k.r();
            em!(k, "and.b32 {o}, {c0}, 31");
            let sa = k.addr(srow, &blk, 2);
            let dh = k.h();
            em!(k, "ld.global.nc.b16 {dh}, [{sa}]");
            let d = k.f16_to_f32(&dh);
            let out = match ty {
                Ty::Q8_0 => {
                    let qo = k.r();
                    em!(k, "mad.lo.u32 {qo}, {blk}, 32, {o}");
                    let qa = k.addr(qrow, &qo, 1);
                    let (w0, w1) = ld2(k, &qa);
                    let x0 = k.r();
                    em!(k, "xor.b32 {x0}, {w0}, 0x80808080");
                    let x1 = k.r();
                    em!(k, "xor.b32 {x1}, {w1}, 0x80808080");
                    let mut v = bytes_f(k, &x0, magic, M + 128.0);
                    v.extend(bytes_f(k, &x1, magic, M + 128.0));
                    v
                }
                Ty::Q4_0 => {
                    let o15 = k.r();
                    em!(k, "and.b32 {o15}, {o}, 15");
                    let qo = k.r();
                    em!(k, "mad.lo.u32 {qo}, {blk}, 16, {o15}");
                    let qa = k.addr(qrow, &qo, 1);
                    let (w0, w1) = ld2(k, &qa);
                    let hf = k.r();
                    em!(k, "shr.u32 {hf}, {o}, 4");
                    let sh = k.r();
                    em!(k, "shl.b32 {sh}, {hf}, 2");
                    let n0 = and_sh(k, &w0, &sh, 0x0F0F0F0F);
                    let n1 = and_sh(k, &w1, &sh, 0x0F0F0F0F);
                    let mut v = bytes_f(k, &n0, magic, M + 8.0);
                    v.extend(bytes_f(k, &n1, magic, M + 8.0));
                    v
                }
                _ => {
                    let o15 = k.r();
                    em!(k, "and.b32 {o15}, {o}, 15");
                    let b20 = k.r();
                    em!(k, "mul.lo.u32 {b20}, {blk}, 20");
                    let qha = k.addr(qrow, &b20, 1);
                    let qh = k.r();
                    em!(k, "ld.global.nc.u32 {qh}, [{qha}]");
                    let qo = k.r();
                    em!(k, "add.u32 {qo}, {b20}, {o15}");
                    let qa = k.addr(qrow, &qo, 1);
                    let (w0, w1) = (k.r(), k.r());
                    em!(k, "ld.global.nc.u32 {w0}, [{qa}+4]");
                    em!(k, "ld.global.nc.u32 {w1}, [{qa}+8]");
                    let hf = k.r();
                    em!(k, "shr.u32 {hf}, {o}, 4");
                    let sh = k.r();
                    em!(k, "shl.b32 {sh}, {hf}, 2");
                    let qq0 = k.r();
                    em!(k, "shr.u32 {qq0}, {o15}, 2");
                    let mut v = vec![];
                    for (i, w) in [w0, w1].iter().enumerate() {
                        let n = and_sh(k, w, &sh, 0x0F0F0F0F);
                        let s1 = k.r();
                        em!(k, "mad.lo.u32 {s1}, {qq0}, 2, {hf}");
                        let s2 = k.r();
                        em!(k, "add.u32 {s2}, {s1}, {}", 2 * i);
                        let hb = and_sh(k, &qh, &s2, 0x01010101);
                        let hb4 = k.r();
                        em!(k, "shl.b32 {hb4}, {hb}, 4");
                        let vv = k.r();
                        em!(k, "or.b32 {vv}, {n}, {hb4}");
                        v.extend(bytes_f(k, &vv, magic, M + 16.0));
                    }
                    v
                }
            };
            scale_all(k, out, &d)
        }
        Ty::F16 => {
            let qa = k.addr(qrow, c0, 2);
            let w: Vec<String> = (0..4).map(|_| k.r()).collect();
            em!(k, "ld.global.nc.v4.u32 {{{}, {}, {}, {}}}, [{qa}]", w[0], w[1], w[2], w[3]);
            let mut out = vec![];
            for x in &w {
                let (a, b) = k.unpack_h2(x);
                out.push(a);
                out.push(b);
            }
            out
        }
    }
}

/// Filas por hilo del GEMM: 4 (mosaico de 128 filas) si hay suficientes bloques, si no 2.
pub fn gemm_ri(segs: &[Seg]) -> usize {
    let tot: usize = segs.iter().map(|s| s.rows).sum();
    let _ = tot;
    2
}

/// GEMM de lotes pequenos (9-64 tokens): mosaico de 64 filas, 4 tokens por hilo.
pub fn gemm(name: &str, segs: &[Seg], glu: Option<Glu>) -> String {
    gemm2(name, segs, glu, 4)
}

/// Separa un fragmento PTX sin saltos en (A) las cargas globales con todo lo que
/// necesitan para calcular sus direcciones y (B) el resto. Asi las cargas de la
/// siguiente rebanada se emiten antes del calculo de la actual (precarga) y la
/// decodificacion despues, sin reescribir cada decodificador.
fn split_loads(text: &str) -> (String, String) {
    fn regs(s: &str) -> Vec<String> {
        let b = s.as_bytes();
        let mut out = vec![];
        let mut i = 0;
        while i < b.len() {
            if b[i] == b'%' {
                let st = i;
                i += 1;
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                    i += 1;
                }
                out.push(s[st..i].to_string());
            } else {
                i += 1;
            }
        }
        out
    }
    let lines: Vec<&str> = text.lines().collect();
    let mut in_a = vec![false; lines.len()];
    let mut need: std::collections::HashSet<String> = Default::default();
    for (i, l) in lines.iter().enumerate().rev() {
        let t = l.trim();
        let (pred, body) = if t.starts_with('@') { t.split_once(' ').map(|(p, b)| (Some(p), b)).unwrap() } else { (None, t) };
        let op = body.split_whitespace().next().unwrap_or("");
        let is_load = op.starts_with("ld.global") || op.starts_with("ld.param");
        let (dests, srcs): (Vec<String>, Vec<String>) = if is_load {
            let (d, a) = body.split_once('[').unwrap();
            (regs(d), regs(a))
        } else if op.starts_with("st.") || op.starts_with("bar") {
            (vec![], regs(body))
        } else {
            let rs = regs(body);
            if body.contains('{') && body.find('{') < body.find(',') {
                // mov.b32 {%h1, %h2}, %r3: los registros entre llaves son destinos
                let (d, a) = body.split_once('}').unwrap();
                (regs(d), regs(a))
            } else if rs.is_empty() {
                (vec![], vec![])
            } else {
                (vec![rs[0].clone()], rs[1..].to_vec())
            }
        };
        let take = is_load || dests.iter().any(|d| need.contains(d));
        if take {
            in_a[i] = true;
            for r in srcs {
                need.insert(r);
            }
            if let Some(p) = pred {
                need.insert(p.trim_start_matches('@').to_string());
            }
        }
    }
    let (mut a, mut b) = (String::new(), String::new());
    for (i, l) in lines.iter().enumerate() {
        let o = if in_a[i] { &mut a } else { &mut b };
        o.push_str(l);
        o.push('\n');
    }
    (a, b)
}


/// GEMM 64 filas x 64 tokens, 256 hilos, cada hilo 4 filas x 4 tokens.
/// Mosaicos en compartida en orden k-mayor (As[k][fila], Bs[k][token]) para que
/// cada paso k sea 2 lecturas de 128 bits (con difusion dentro del warp) por 16 FMA.
/// Los pesos de la siguiente rebanada de K se cargan de la memoria global a
/// registros mientras se calcula la actual (oculta la latencia).
/// `tj` tokens por hilo (4 -> mosaico de 64 tokens, 8 -> 128 tokens).
pub fn gemm2(name: &str, segs: &[Seg], glu: Option<Glu>, tj: usize) -> String {
    gemm_cfg(name, segs, glu, 4, tj, 32)
}

/// Mosaico de 128 filas (8 filas x `tj` tokens por hilo, K en pasos de 16): las
/// activaciones se releen la mitad de veces y hay 16 FMA por lectura compartida.
pub fn gemm3(name: &str, segs: &[Seg], glu: Option<Glu>, tj: usize) -> String {
    gemm_cfg(name, segs, glu, 8, tj, 16)
}

/// Filas de mosaico que necesita `gemm3`.
pub const G3_ROWS: usize = 128;

/// GEMM por mosaicos: 256 hilos (16 x 16), cada hilo `ri` filas x `tj` tokens
/// (en grupos de 4 separados 64: lecturas compartidas de 128 bits sin conflictos).
/// Mosaicos en compartida en orden k-mayor (As[k][fila], Bs[k][token]). Las
/// cargas globales de la siguiente rebanada de K se emiten antes del calculo
/// de la actual (precarga) y su decodificacion despues.
fn gemm_cfg(name: &str, segs: &[Seg], glu: Option<Glu>, ri: usize, tj: usize, ks: usize) -> String {
    let tr = 16 * ri; // filas por mosaico
    let tt = 16 * tj; // tokens por mosaico
    let as_ = tr + 4;
    let bs = tt + 4;
    assert_eq!(tr * ks / 8, 256);
    let kx = tt * ks / 256; // columnas de X por hilo en la carga
    let mut k = K::new(name);
    if ri * tj >= 64 {
        // 2 bloques por SM (256 hilos x 128 registros)
        k.maxnreg = std::env::var("CERBERUS_MAXNREG").ok().and_then(|v| v.parse().ok()).or(Some(128)).filter(|&n| n > 0);
    }
    for i in 0..segs.len() {
        k.param(&format!("wq{i}"), "u64");
        k.param(&format!("ws{i}"), "u64");
        if glu.is_none() || i == 0 {
            k.param(&format!("out{i}"), "u64");
        }
    }
    k.param("x", "u64");
    k.param("nb", "u32");
    k.param("kspan", "u32");
    k.param("pstride", "u32");
    k.param("nsplit", "u32");
    let nw = if glu.is_some() { 2 } else { 1 };
    k.shared(&format!(".shared .align 16 .b8 wt[{}]", nw * ks * as_ * 4));
    k.shared(&format!(".shared .align 16 .b8 xt[{}]", ks * bs * 4));
    let tid = k.tid();
    let cta = k.ctaid("x");
    let cyy = k.ctaid("y");
    let lane = k.r();
    em!(k, "and.b32 {lane}, {tid}, 31");
    let warp = k.r();
    em!(k, "shr.u32 {warp}, {tid}, 5");
    let nb = k.pu32("nb");
    // eje y = mosaico de tokens * nsplit + parte de K
    let nsplit = k.pu32("nsplit");
    let cy = k.r();
    em!(k, "rem.u32 {cy}, {cyy}, {nsplit}");
    let ttile = k.r();
    em!(k, "div.u32 {ttile}, {cyy}, {nsplit}");
    let tbase = k.r();
    em!(k, "mul.lo.u32 {tbase}, {ttile}, {tt}");
    let x0 = k.gptr("x");
    let x = k.addr(&x0, &tbase, segs[0].xstride * 4);
    let kspan = k.pu32("kspan");
    let pstride = k.pu32("pstride");
    let magic = k.imm(0x4B000000);
    let wq: Vec<String> = (0..segs.len()).map(|i| k.gptr(&format!("wq{i}"))).collect();
    let ws: Vec<String> = (0..segs.len()).map(|i| k.gptr(&format!("ws{i}"))).collect();
    let poff = k.rd();
    em!(k, "mul.wide.u32 {poff}, {cy}, {pstride}");
    let outs: Vec<String> = (0..segs.len())
        .filter(|&i| glu.is_none() || i == 0)
        .map(|i| {
            let o = k.gptr(&format!("out{i}"));
            let o2 = k.rd();
            em!(k, "add.s64 {o2}, {o}, {poff}");
            o2
        })
        .collect();
    let row_all = k.r();
    em!(k, "mul.lo.u32 {row_all}, {cta}, {tr}");
    let (wtb, xtb) = (k.r(), k.r());
    em!(k, "mov.u32 {wtb}, wt");
    em!(k, "mov.u32 {xtb}, xt");
    // carga de pesos: fila tid % tr, trozo de 8 columnas k (tid / tr)
    let lr = k.r();
    em!(k, "and.b32 {lr}, {tid}, {}", tr - 1);
    let lk = k.r();
    em!(k, "shr.u32 {lk}, {tid}, {}", tr.trailing_zeros());
    let lk8 = k.r();
    em!(k, "shl.b32 {lk8}, {lk}, 3");
    let wst = k.r(); // (lk*8*as + lr)*4
    em!(k, "mad.lo.u32 {wst}, {lk8}, {as_}, {lr}");
    em!(k, "shl.b32 {wst}, {wst}, 2");
    em!(k, "add.u32 {wst}, {wst}, {wtb}");
    // carga de X: token tid % tt, trozo de kx columnas (tid / tt)
    let xr = k.r();
    em!(k, "and.b32 {xr}, {tid}, {}", tt - 1);
    let xk = k.r();
    em!(k, "shr.u32 {xk}, {tid}, {}", tt.trailing_zeros());
    let xkc = k.r();
    em!(k, "mul.lo.u32 {xkc}, {xk}, {kx}");
    let xst = k.r(); // (xkc*bs + xr)*4
    em!(k, "mad.lo.u32 {xst}, {xkc}, {bs}, {xr}");
    em!(k, "shl.b32 {xst}, {xst}, 2");
    em!(k, "add.u32 {xst}, {xst}, {xtb}");
    // calculo: tx (grupo de 4 tokens), ty (grupo de 4 filas); por warp 8 tx x 4 ty
    let tx = k.r();
    em!(k, "and.b32 {tx}, {lane}, 7");
    let wb = k.r();
    em!(k, "and.b32 {wb}, {warp}, 1");
    em!(k, "mad.lo.u32 {tx}, {wb}, 8, {tx}");
    let ty = k.r();
    em!(k, "shr.u32 {ty}, {lane}, 3");
    let wh = k.r();
    em!(k, "shr.u32 {wh}, {warp}, 1");
    em!(k, "mad.lo.u32 {ty}, {wh}, 4, {ty}");
    let ard = k.r();
    em!(k, "shl.b32 {ard}, {ty}, 4");
    em!(k, "add.u32 {ard}, {ard}, {wtb}");
    let brd = k.r();
    em!(k, "shl.b32 {brd}, {tx}, 4");
    em!(k, "add.u32 {brd}, {brd}, {xtb}");
    let end = k.l();
    let plans: Vec<Vec<usize>> = if glu.is_some() { vec![vec![0, 1]] } else { (0..segs.len()).map(|i| vec![i]).collect() };
    let mut row_off = 0;
    for (pi, plan) in plans.iter().enumerate() {
        let s0 = &segs[plan[0]];
        assert!(s0.rows % tr == 0 && s0.cols % 32 == 0);
        let next = k.l();
        let row0 = k.r();
        em!(k, "sub.u32 {row0}, {row_all}, {row_off}");
        let pr = k.p();
        em!(k, "setp.ge.u32 {pr}, {row0}, {}", s0.rows);
        em!(k, "@{pr} bra {next}");
        let rp: Vec<(String, String)> = plan
            .iter()
            .map(|&si| {
                let sg = &segs[si];
                let nblk = sg.cols / sg.ty.block();
                let r = k.r();
                em!(k, "add.u32 {r}, {row0}, {lr}");
                let qr = k.addr(&wq[si], &r, nblk * sg.ty.qb());
                let sr = if sg.ty.sb() > 0 { k.addr(&ws[si], &r, nblk * sg.ty.sb()) } else { qr.clone() };
                (qr, sr)
            })
            .collect();
        let xrow = k.addr(&x, &xr, s0.xstride * 4);
        let acc: Vec<Vec<Vec<String>>> = plan.iter().map(|_| (0..ri).map(|_| (0..tj).map(|_| k.fconst(0.0)).collect()).collect()).collect();
        let k0 = k.r();
        em!(k, "mul.lo.u32 {k0}, {cy}, {kspan}");
        let kend = k.r();
        em!(k, "add.u32 {kend}, {k0}, {kspan}");
        let klast = k.r();
        em!(k, "sub.u32 {klast}, {kend}, {ks}");
        // Emite la carga+decodificacion+guardado de la rebanada que empieza en kv y
        // la devuelve separada en (cargas, resto).
        let step = |k: &mut K, kv: &str| -> (String, String) {
            let st = k.body.len();
            let xc = k.r();
            em!(k, "add.u32 {xc}, {kv}, {lk8}");
            let xcx = k.r();
            em!(k, "add.u32 {xcx}, {kv}, {xkc}");
            let xa = k.addr(&xrow, &xcx, 4);
            let mut xv: Vec<String> = vec![];
            for h in 0..kx / 4 {
                let v: Vec<String> = (0..4).map(|_| k.f()).collect();
                em!(k, "ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{xa}+{}]", v[0], v[1], v[2], v[3], h * 16);
                xv.extend(v);
            }
            let wv: Vec<Vec<String>> = plan.iter().enumerate().map(|(pj, &si)| deq8(k, segs[si].ty, &rp[pj].0, &rp[pj].1, &xc, &magic)).collect();
            for j in 0..kx {
                em!(k, "st.shared.f32 [{xst}+{}], {}", j * bs * 4, xv[j]);
            }
            for (pj, w) in wv.iter().enumerate() {
                for j in 0..8 {
                    em!(k, "st.shared.f32 [{wst}+{}], {}", (pj * ks * as_ + j * as_) * 4, w[j]);
                }
            }
            let text = k.body.split_off(st);
            split_loads(&text)
        };
        // prologo: primera rebanada
        let (a0, b0) = step(&mut k, &k0);
        k.body.push_str(&a0);
        k.body.push_str(&b0);
        em!(k, "bar.sync 0");
        let kl = k.l();
        k.place(&kl);
        // cargas de la siguiente rebanada (acotada a la ultima: sin lecturas fuera)
        let kn = k.r();
        em!(k, "add.u32 {kn}, {k0}, {ks}");
        let knl = k.r();
        em!(k, "min.u32 {knl}, {kn}, {klast}");
        let (an, bn) = step(&mut k, &knl);
        k.body.push_str(&an);
        for kk in 0..ks {
            let mut b: Vec<String> = vec![];
            for h in 0..tj / 4 {
                let v: Vec<String> = (0..4).map(|_| k.f()).collect();
                em!(k, "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{brd}+{}]", v[0], v[1], v[2], v[3], (kk * bs + 64 * h) * 4);
                b.extend(v);
            }
            for pj in 0..plan.len() {
                let mut a: Vec<String> = vec![];
                for h in 0..ri / 4 {
                    let v: Vec<String> = (0..4).map(|_| k.f()).collect();
                    em!(k, "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{ard}+{}]", v[0], v[1], v[2], v[3], (pj * ks * as_ + kk * as_ + 64 * h) * 4);
                    a.extend(v);
                }
                for i in 0..ri {
                    for j in 0..tj {
                        let c = &acc[pj][i][j];
                        em!(k, "fma.rn.f32 {c}, {}, {}, {c}", a[i], b[j]);
                    }
                }
            }
        }
        em!(k, "bar.sync 0");
        // decodificacion y guardado de la siguiente rebanada
        k.body.push_str(&bn);
        em!(k, "bar.sync 0");
        em!(k, "mov.u32 {k0}, {kn}");
        let pk = k.p();
        em!(k, "setp.lt.u32 {pk}, {k0}, {kend}");
        em!(k, "@{pk} bra.uni {kl}");
        // escritura: token tx*4+j (+64), filas ty*4.. (+64) contiguas de 4 en 4
        for j in 0..tj {
            let t = k.r();
            em!(k, "mad.lo.u32 {t}, {tx}, 4, {}", (j % 4) + 64 * (j / 4));
            em!(k, "add.u32 {t}, {t}, {tbase}");
            let pv = k.p();
            em!(k, "setp.lt.u32 {pv}, {t}, {nb}");
            for h in 0..ri / 4 {
                let vals: Vec<String> = (0..4)
                    .map(|i4| {
                        let i = 4 * h + i4;
                        match glu {
                            None => acc[0][i][j].clone(),
                            Some(act) => {
                                let g = acc[0][i][j].clone();
                                let u = acc[1][i][j].clone();
                                let a = act_fn(&mut k, act, &g);
                                let v = k.f();
                                em!(k, "mul.f32 {v}, {a}, {u}");
                                v
                            }
                        }
                    })
                    .collect();
                let rb = k.r();
                em!(k, "mad.lo.u32 {rb}, {ty}, 4, {row0}");
                em!(k, "add.u32 {rb}, {rb}, {}", 64 * h);
                let oi = k.r();
                em!(k, "mad.lo.u32 {oi}, {t}, {}, {rb}", s0.ostride);
                let oa = k.addr(&outs[if glu.is_some() { 0 } else { pi }], &oi, 4);
                if s0.ostride % 4 == 0 {
                    em!(k, "@{pv} st.global.v4.f32 [{oa}], {{{}, {}, {}, {}}}", vals[0], vals[1], vals[2], vals[3]);
                } else {
                    for i in 0..4 {
                        em!(k, "@{pv} st.global.f32 [{oa}+{}], {}", i * 4, vals[i]);
                    }
                }
            }
        }
        em!(k, "bra.uni {end}");
        k.place(&next);
        row_off += s0.rows;
    }
    k.place(&end);
    k.finish()
}

fn act_fn(k: &mut K, act: Glu, g: &str) -> String {
    match act {
        Glu::Silu => {
            let ng = k.f();
            em!(k, "neg.f32 {ng}, {g}");
            let e = k.exp(&ng);
            let d = k.f();
            em!(k, "add.f32 {d}, {e}, {}", fimm(1.0));
            let s = k.f();
            em!(k, "div.rn.f32 {s}, {g}, {d}");
            s
        }
        Glu::Gelu => {
            let g3 = k.f();
            em!(k, "mul.f32 {g3}, {g}, {g}");
            let g3b = k.f();
            em!(k, "mul.f32 {g3b}, {g3}, {g}");
            let inn = k.f();
            em!(k, "fma.rn.f32 {inn}, {g3b}, {}, {g}", fimm(0.044715));
            let z = k.f();
            em!(k, "mul.f32 {z}, {inn}, {}", fimm(0.797_884_6));
            let th = k.tanh(&z);
            let o = k.f();
            em!(k, "add.f32 {o}, {th}, {}", fimm(1.0));
            let hg = k.f();
            em!(k, "mul.f32 {hg}, {g}, {}", fimm(0.5));
            let r = k.f();
            em!(k, "mul.f32 {r}, {hg}, {o}");
            r
        }
    }
}

// ------------------------------------------------------- normas/residual ----

pub struct ResidSpec {
    pub dim: usize,
    pub eps: f32,
    pub has_inp: bool,
    pub has_hinp: bool,
    pub has_pnorm: bool,
    pub has_hout: bool,
}

/// Por token (un bloque de 256 hilos): [espera parcial de la CPU] o = inp (+ hinp);
/// [o = rmsnorm(o)*pnorm]; x += o; xn = rmsnorm(x)*nnorm; [copia xn al host + senal].
pub fn resid(name: &str, s: &ResidSpec) -> String {
    let mut k = K::new(name);
    for p in ["inp", "hinp", "x", "pnorm", "nnorm", "xn", "hout", "cnt", "flag_in", "flag_out"] {
        k.param(p, "u64");
    }
    k.param("seq_in", "u32");
    k.param("seq_out", "u32");
    k.param("nb", "u32");
    // parciales de split-K: inp y hinp son sumas de nsp_* bloques separados por pst floats
    k.param("nsp_in", "u32");
    k.param("nsp_h", "u32");
    k.param("pst", "u32");
    k.shared(".shared .align 16 .b8 red[128]");
    let tid = k.tid();
    let t = k.ctaid("x");
    let lane = k.r();
    em!(k, "and.b32 {lane}, {tid}, 31");
    let warp = k.r();
    em!(k, "shr.u32 {warp}, {tid}, 5");
    let x = k.gptr("x");
    let nnorm = k.gptr("nnorm");
    let xn = k.gptr("xn");
    let dim = s.dim;
    let ne = dim.div_ceil(256);
    // (sin esperas dentro del kernel: la CPU lo encola solo cuando su parte ya esta escrita;
    // un kernel que gira esperando bloquearia la GPU compartida con el escritorio)
    let rowb = k.r();
    em!(k, "mul.lo.u32 {rowb}, {t}, {dim}");
    let idx: Vec<String> = (0..ne)
        .map(|e| {
            let i = k.r();
            em!(k, "add.u32 {i}, {tid}, {}", 256 * e);
            i
        })
        .collect();
    let gidx: Vec<String> = idx
        .iter()
        .map(|i| {
            let g = k.r();
            em!(k, "add.u32 {g}, {rowb}, {i}");
            g
        })
        .collect();
    let preds: Vec<Option<String>> = (0..ne)
        .map(|e| {
            if 256 * e + 256 <= dim {
                None
            } else {
                let p = k.p();
                em!(k, "setp.lt.u32 {p}, {tid}, {}", dim - 256 * e);
                Some(p)
            }
        })
        .collect();
    let ld = |k: &mut K, base: &str, i: &str, p: &Option<String>, vol: bool| -> String {
        let a = k.addr(base, i, 4);
        let v = k.f();
        em!(k, "mov.f32 {v}, 0f00000000");
        let pre = p.as_ref().map(|p| format!("@{p} ")).unwrap_or_default();
        let q = if vol { "ld.volatile.global.f32" } else { "ld.global.f32" };
        em!(k, "{pre}{q} {v}, [{a}]");
        v
    };
    let st = |k: &mut K, base: &str, i: &str, p: &Option<String>, v: &str| {
        let a = k.addr(base, i, 4);
        let pre = p.as_ref().map(|p| format!("@{p} ")).unwrap_or_default();
        em!(k, "{pre}st.global.f32 [{a}], {v}");
    };
    let mut xv: Vec<String> = (0..ne).map(|e| ld(&mut k, &x, &gidx[e], &preds[e], false)).collect();
    if s.has_inp {
        let inp = k.gptr("inp");
        let hinp = if s.has_hinp { Some(k.gptr("hinp")) } else { None };
        let pst = k.pu32("pst");
        // suma de nsp parciales (bucle en tiempo de ejecucion)
        let sum_parts = |k: &mut K, base: &str, nsp: &str, vol: bool| -> Vec<String> {
            let acc: Vec<String> = (0..ne).map(|e| ld(k, base, &gidx[e], &preds[e], vol)).collect();
            let sp = k.r();
            em!(k, "mov.u32 {sp}, 1");
            let off = k.r();
            em!(k, "mov.u32 {off}, {pst}");
            let lp = k.l();
            let dn = k.l();
            k.place(&lp);
            let pd = k.p();
            em!(k, "setp.ge.u32 {pd}, {sp}, {nsp}");
            em!(k, "@{pd} bra {dn}");
            for e in 0..ne {
                let gi = k.r();
                em!(k, "add.u32 {gi}, {}, {off}", gidx[e]);
                let v = ld(k, base, &gi, &preds[e], vol);
                em!(k, "add.f32 {}, {}, {v}", acc[e], acc[e]);
            }
            em!(k, "add.u32 {off}, {off}, {pst}");
            em!(k, "add.u32 {sp}, {sp}, 1");
            em!(k, "bra.uni {lp}");
            k.place(&dn);
            acc
        };
        let nsp_in = k.pu32("nsp_in");
        let mut ov = sum_parts(&mut k, &inp, &nsp_in, false);
        if let Some(h) = &hinp {
            let nsp_h = k.pu32("nsp_h");
            let hv = sum_parts(&mut k, h, &nsp_h, true);
            for e in 0..ne {
                let n = k.f();
                em!(k, "add.f32 {n}, {}, {}", ov[e], hv[e]);
                ov[e] = n;
            }
        }
        if s.has_pnorm {
            let pn = k.gptr("pnorm");
            let mut ss = k.fconst(0.0);
            for v in &ov {
                let n = k.f();
                em!(k, "fma.rn.f32 {n}, {v}, {v}, {ss}");
                ss = n;
            }
            let tot = k.block_reduce(&ss, "add", 8, &lane, &warp);
            let kk = k.inv_rms(&tot, dim, s.eps);
            for e in 0..ne {
                let w = ld(&mut k, &pn, &idx[e], &preds[e], false);
                let a = k.f();
                em!(k, "mul.f32 {a}, {}, {kk}", ov[e]);
                let b = k.f();
                em!(k, "mul.f32 {b}, {a}, {w}");
                ov[e] = b;
            }
        }
        for e in 0..ne {
            let n = k.f();
            em!(k, "add.f32 {n}, {}, {}", xv[e], ov[e]);
            xv[e] = n;
            st(&mut k, &x, &gidx[e], &preds[e], &xv[e]);
        }
    }
    let mut ss = k.fconst(0.0);
    for v in &xv {
        let n = k.f();
        em!(k, "fma.rn.f32 {n}, {v}, {v}, {ss}");
        ss = n;
    }
    let tot = k.block_reduce(&ss, "add", 8, &lane, &warp);
    let kk = k.inv_rms(&tot, dim, s.eps);
    let hout = if s.has_hout { Some(k.gptr("hout")) } else { None };
    for e in 0..ne {
        let w = ld(&mut k, &nnorm, &idx[e], &preds[e], false);
        let a = k.f();
        em!(k, "mul.f32 {a}, {}, {kk}", xv[e]);
        let b = k.f();
        em!(k, "mul.f32 {b}, {a}, {w}");
        st(&mut k, &xn, &gidx[e], &preds[e], &b);
        if let Some(h) = &hout {
            st(&mut k, h, &gidx[e], &preds[e], &b);
        }
    }
    if s.has_hout {
        // el ultimo bloque en terminar publica la senal para la CPU
        let cnt = k.gptr("cnt");
        let flag = k.gptr("flag_out");
        let seq = k.pu32("seq_out");
        let nb = k.pu32("nb");
        em!(k, "membar.sys");
        em!(k, "bar.sync 0");
        let done = k.l();
        let p0 = k.p();
        em!(k, "setp.ne.u32 {p0}, {tid}, 0");
        em!(k, "@{p0} bra {done}");
        let old = k.r();
        em!(k, "atom.global.add.u32 {old}, [{cnt}], 1");
        let last = k.r();
        em!(k, "sub.u32 {last}, {nb}, 1");
        let pl = k.p();
        em!(k, "setp.ne.u32 {pl}, {old}, {last}");
        em!(k, "@{pl} bra {done}");
        em!(k, "st.global.u32 [{cnt}], 0");
        em!(k, "membar.sys");
        em!(k, "st.volatile.global.u32 [{flag}], {seq}");
        k.place(&done);
    }
    k.finish()
}

// ---------------------------------------------------------- RoPE + KV ----

pub struct RopeSpec {
    pub n_head: usize,
    pub n_kv: usize,
    pub hd: usize,
    pub ctx: usize,
    pub eps: f32,
    pub neox: bool,
    pub n_rot: usize,
    pub qnorm: bool,
    pub knorm: bool,
    pub bias: bool,
}

/// Por token: sesgos, normas por cabeza (Qwen3/Gemma3), RoPE y escritura de K,V en la cache f16.
pub fn rope(name: &str, s: &RopeSpec) -> String {
    let mut k = K::new(name);
    for p in ["q", "kk", "v", "kc", "vc", "qnw", "knw", "bq", "bk", "bv", "cs"] {
        k.param(p, "u64");
    }
    k.param("pos0", "u32");
    // posiciones >= ctx van a la cache KV en RAM (memoria mapeada): [kvh][hstr][hd]
    k.param("hk", "u64");
    k.param("hv", "u64");
    k.param("hstr", "u32");
    let tid = k.tid();
    let t = k.ctaid("x");
    let lane = k.r();
    em!(k, "and.b32 {lane}, {tid}, 31");
    let warp = k.r();
    em!(k, "shr.u32 {warp}, {tid}, 5");
    let (q, kk, v, kc, vc, cs) = (k.gptr("q"), k.gptr("kk"), k.gptr("v"), k.gptr("kc"), k.gptr("vc"), k.gptr("cs"));
    let qnw = if s.qnorm { Some(k.gptr("qnw")) } else { None };
    let knw = if s.knorm { Some(k.gptr("knw")) } else { None };
    let (bq, bk, bv) = if s.bias { (Some(k.gptr("bq")), Some(k.gptr("bk")), Some(k.gptr("bv"))) } else { (None, None, None) };
    let pos0 = k.pu32("pos0");
    let pos = k.r();
    em!(k, "add.u32 {pos}, {pos0}, {t}");
    let hd = s.hd;
    let e_n = hd / 32;
    let qd = s.n_head * hd;
    let kvd = s.n_kv * hd;
    let half_rot = s.n_rot / 2;
    // indice del elemento e de este hilo
    let el: Vec<String> = (0..e_n)
        .map(|e| {
            let i = k.r();
            if s.neox {
                em!(k, "add.u32 {i}, {lane}, {}", 32 * e);
            } else {
                em!(k, "mad.lo.u32 {i}, {lane}, {e_n}, {e}");
            }
            i
        })
        .collect();
    let csrow = k.r();
    em!(k, "mul.lo.u32 {csrow}, {t}, {half_rot}");
    let hh = k.r();
    em!(k, "mov.u32 {hh}, {warp}");
    let lp = k.l();
    let done = k.l();
    k.place(&lp);
    let pd = k.p();
    em!(k, "setp.ge.u32 {pd}, {hh}, {}", s.n_head + s.n_kv);
    em!(k, "@{pd} bra {done}");
    let next = k.l();
    for is_q in [true, false] {
        let other = k.l();
        let pq = k.p();
        em!(k, "setp.lt.u32 {pq}, {hh}, {}", s.n_head);
        if is_q {
            em!(k, "@!{pq} bra {other}");
        }
        let head = k.r();
        if is_q {
            em!(k, "mov.u32 {head}, {hh}");
        } else {
            em!(k, "sub.u32 {head}, {hh}, {}", s.n_head);
        }
        let (buf, stride, bias, nw) = if is_q { (&q, qd, &bq, &qnw) } else { (&kk, kvd, &bk, &knw) };
        let off = k.r();
        em!(k, "mul.lo.u32 {off}, {head}, {hd}");
        let rb = k.r();
        em!(k, "mad.lo.u32 {rb}, {t}, {stride}, {off}");
        let gi: Vec<String> = el
            .iter()
            .map(|i| {
                let g = k.r();
                em!(k, "add.u32 {g}, {rb}, {i}");
                g
            })
            .collect();
        let mut vals: Vec<String> = gi
            .iter()
            .map(|g| {
                let a = k.addr(buf, g, 4);
                let f = k.f();
                em!(k, "ld.global.f32 {f}, [{a}]");
                f
            })
            .collect();
        if let Some(b) = bias {
            for e in 0..e_n {
                let bi = k.r();
                em!(k, "add.u32 {bi}, {off}, {}", el[e]);
                let a = k.addr(b, &bi, 4);
                let bf = k.f();
                em!(k, "ld.global.f32 {bf}, [{a}]");
                let n = k.f();
                em!(k, "add.f32 {n}, {}, {bf}", vals[e]);
                vals[e] = n;
            }
        }
        if let Some(w) = nw {
            let mut ss = k.fconst(0.0);
            for v in &vals {
                let n = k.f();
                em!(k, "fma.rn.f32 {n}, {v}, {v}, {ss}");
                ss = n;
            }
            let tot = k.warp_bfly(&ss, "add");
            let kn = k.inv_rms(&tot, hd, s.eps);
            for e in 0..e_n {
                let a = k.addr(w, &el[e], 4);
                let wf = k.f();
                em!(k, "ld.global.f32 {wf}, [{a}]");
                let m = k.f();
                em!(k, "mul.f32 {m}, {}, {kn}", vals[e]);
                let n = k.f();
                em!(k, "mul.f32 {n}, {m}, {wf}");
                vals[e] = n;
            }
        }
        // RoPE
        let rot = |k: &mut K, vals: &mut Vec<String>, a: usize, b: usize, j: &str, pred: Option<String>| {
            let ci = k.r();
            em!(k, "add.u32 {ci}, {csrow}, {j}");
            let ca = k.addr(&cs, &ci, 8);
            let (c, sn) = (k.f(), k.f());
            em!(k, "mov.f32 {c}, {}", fimm(1.0));
            em!(k, "mov.f32 {sn}, 0f00000000");
            let pre = pred.as_ref().map(|p| format!("@{p} ")).unwrap_or_default();
            em!(k, "{pre}ld.global.v2.f32 {{{c}, {sn}}}, [{ca}]");
            let (x0, x1) = (vals[a].clone(), vals[b].clone());
            let t1 = k.f();
            em!(k, "mul.rn.f32 {t1}, {x1}, {sn}");
            let n0 = k.f();
            em!(k, "mul.rn.f32 {n0}, {x0}, {c}");
            let n0b = k.f();
            em!(k, "sub.rn.f32 {n0b}, {n0}, {t1}");
            let t2 = k.f();
            em!(k, "mul.rn.f32 {t2}, {x1}, {c}");
            let t3 = k.f();
            em!(k, "mul.rn.f32 {t3}, {x0}, {sn}");
            let n1 = k.f();
            em!(k, "add.rn.f32 {n1}, {t3}, {t2}");
            vals[a] = n0b;
            vals[b] = n1;
        };
        if s.neox {
            assert!(half_rot % 32 == 0);
            let step = half_rot / 32;
            for e in 0..step {
                rot(&mut k, &mut vals, e, e + step, &el[e].clone(), None);
            }
        } else {
            for e in (0..e_n).step_by(2) {
                let j = k.r();
                em!(k, "shr.u32 {j}, {}, 1", el[e]);
                let pr = if s.n_rot < hd {
                    let p = k.p();
                    em!(k, "setp.lt.u32 {p}, {}, {}", el[e], s.n_rot);
                    Some(p)
                } else {
                    None
                };
                rot(&mut k, &mut vals, e, e + 1, &j, pr);
            }
        }
        // rotacion de Hadamard de q y K (misma para ambos: q.k no cambia) para que
        // los valores atipicos de K se repartan y la cache q8 pierda poca precision
        if kv_rot() {
            fwht(&mut k, &mut vals, &lane, hd);
        }
        if is_q {
            for e in 0..e_n {
                let a = k.addr(buf, &gi[e], 4);
                em!(k, "st.global.f32 [{a}], {}", vals[e]);
            }
        } else {
            // K y V a la cache KV q8 ([kvh][ctx] filas de kv_row(hd) bytes: hd int8 y
            // hd/32 escalas f16) dentro de la capa, o en la RAM si pos >= ctx
            let rowb = kv_row(hd);
            let ph = k.p();
            em!(k, "setp.ge.u32 {ph}, {pos}, {}", s.ctx);
            let cb = k.r();
            em!(k, "mad.lo.u32 {cb}, {head}, {}, {pos}", s.ctx);
            {
                let hstr = k.pu32("hstr");
                let cbh2 = k.r();
                em!(k, "mad.lo.u32 {cbh2}, {head}, {hstr}, {pos}");
                em!(k, "sub.u32 {cbh2}, {cbh2}, {}", s.ctx);
                em!(k, "selp.b32 {cb}, {cbh2}, {cb}, {ph}");
            }
            let (kc, vc) = {
                let (hk0, hv0) = (k.rd(), k.rd());
                em!(k, "ld.param.u64 {hk0}, [hk]");
                em!(k, "ld.param.u64 {hv0}, [hv]");
                let (a, b) = (k.rd(), k.rd());
                em!(k, "selp.b64 {a}, {hk0}, {kc}, {ph}");
                em!(k, "selp.b64 {b}, {hv0}, {vc}, {ph}");
                (a, b)
            };
            let krow = k.addr(&kc, &cb, rowb);
            let vrow = k.addr(&vc, &cb, rowb);
            // V (+ sesgo)
            let mut vv = vec![];
            for e in 0..e_n {
                let va = k.addr(&v, &gi[e], 4);
                let vf = k.f();
                em!(k, "ld.global.f32 {vf}, [{va}]");
                let vf2 = if let Some(b) = &bv {
                    let bi = k.r();
                    em!(k, "add.u32 {bi}, {off}, {}", el[e]);
                    let ba = k.addr(b, &bi, 4);
                    let bf = k.f();
                    em!(k, "ld.global.f32 {bf}, [{ba}]");
                    let n = k.f();
                    em!(k, "add.f32 {n}, {vf}, {bf}");
                    n
                } else {
                    vf
                };
                vv.push(vf2);
            }
            store_q8(&mut k, &krow, &vals, &el, s.neox, hd, &lane);
            if v_rot() {
                fwht(&mut k, &mut vv, &lane, hd);
            }
            store_q8(&mut k, &vrow, &vv, &el, s.neox, hd, &lane);
        }
        em!(k, "bra.uni {next}");
        k.place(&other);
    }
    k.place(&next);
    em!(k, "add.u32 {hh}, {hh}, 8");
    em!(k, "bra.uni {lp}");
    k.place(&done);
    k.finish()
}

/// Bytes por fila (token, cabeza KV) de la cache KV q8: hd int8 + hd/32 escalas f16,
/// redondeado a 16 para lecturas de 128 bits.
pub fn kv_row(hd: usize) -> usize {
    (hd + hd / 16).div_ceil(16) * 16
}


/// Rotacion de Hadamard de V en la cache (se deshace sobre la salida de la atencion).
pub fn v_rot() -> bool {
    std::env::var("CERBERUS_NO_VROT").is_err()
}

/// Deshace la rotacion de V sobre la salida de la atencion: un warp por vector de hd.
/// grid (n_head, b), 32 hilos.
pub fn attn_unrot(name: &str, s: &AttnSpec) -> String {
    let mut k = K::new(name);
    k.param("att", "u64");
    let hd = s.hd;
    let e_n = hd / 32;
    let lane = k.tid();
    let h = k.ctaid("x");
    let t = k.ctaid("y");
    let att = k.gptr("att");
    let base = k.r();
    em!(k, "mad.lo.u32 {base}, {t}, {}, {h}", s.n_head);
    em!(k, "mul.lo.u32 {base}, {base}, {hd}");
    em!(k, "mad.lo.u32 {base}, {lane}, {e_n}, {base}");
    let a = k.addr(&att, &base, 4);
    let mut v: Vec<String> = (0..e_n)
        .map(|e| {
            let f = k.f();
            em!(k, "ld.global.f32 {f}, [{a}+{}]", e * 4);
            f
        })
        .collect();
    fwht(&mut k, &mut v, &lane, hd);
    for e in 0..e_n {
        em!(k, "st.global.f32 [{a}+{}], {}", e * 4, v[e]);
    }
    k.finish()
}

/// Rotacion de Hadamard de q y K antes de cuantizar la cache KV (CERBERUS_NO_ROT la desactiva).
pub fn kv_rot() -> bool {
    std::env::var("CERBERUS_NO_ROT").is_err()
}

/// Transformada de Walsh-Hadamard normalizada de un vector de hd elementos repartido
/// en el warp (E = hd/32 por hilo): 5 etapas con shuffles + log2(E) en registros.
fn fwht(k: &mut K, vals: &mut [String], lane: &str, hd: usize) {
    let e_n = vals.len();
    for m in [1u32, 2, 4, 8, 16] {
        let bit = k.r();
        em!(k, "and.b32 {bit}, {lane}, {m}");
        let ph = k.p();
        em!(k, "setp.ne.u32 {ph}, {bit}, 0");
        for e in 0..e_n {
            let p = k.f();
            em!(k, "shfl.sync.bfly.b32 {p}, {}, {m}, 31, 0xffffffff", vals[e]);
            let (a, b) = (k.f(), k.f());
            em!(k, "add.f32 {a}, {}, {p}", vals[e]);
            em!(k, "sub.f32 {b}, {p}, {}", vals[e]);
            let n = k.f();
            em!(k, "selp.f32 {n}, {b}, {a}, {ph}");
            vals[e] = n;
        }
    }
    let mut st = 1;
    while st < e_n {
        for e in 0..e_n {
            if e & st == 0 {
                let (a, b) = (k.f(), k.f());
                em!(k, "add.f32 {a}, {}, {}", vals[e], vals[e + st]);
                em!(k, "sub.f32 {b}, {}, {}", vals[e], vals[e + st]);
                vals[e] = a;
                vals[e + st] = b;
            }
        }
        st *= 2;
    }
    let sc = 1.0 / (hd as f32).sqrt();
    for v in vals.iter_mut() {
        let n = k.f();
        em!(k, "mul.f32 {n}, {v}, {}", fimm(sc));
        *v = n;
    }
}

/// 4 int8 empaquetados en un u32 -> 4 f32 multiplicados por `d`.
fn i8x4_f32(k: &mut K, w: &str, magic: &str, d: &str) -> Vec<String> {
    let x = k.r();
    em!(k, "xor.b32 {x}, {w}, 0x80808080");
    bytes_f(k, &x, magic, 8388608.0 + 128.0)
        .into_iter()
        .map(|f| {
            let o = k.f();
            em!(k, "mul.f32 {o}, {f}, {d}");
            o
        })
        .collect()
}

/// Carga los E = hd/32 valores de V del hilo (dimensiones lane*E..) de la fila `row`
/// (bytes) de una cache q8, ya escalados.
fn load_v8(k: &mut K, row: &str, le: &str, hd: usize, magic: &str) -> Vec<String> {
    let e_n = hd / 32;
    let a = k.addr(row, le, 1);
    let words: Vec<String> = match e_n {
        2 => {
            let h = k.h();
            em!(k, "ld.global.nc.u16 {h}, [{a}]");
            let r = k.r();
            em!(k, "cvt.u32.u16 {r}, {h}");
            vec![r]
        }
        4 => {
            let r = k.r();
            em!(k, "ld.global.nc.u32 {r}, [{a}]");
            vec![r]
        }
        8 => {
            let (r0, r1) = (k.r(), k.r());
            em!(k, "ld.global.nc.v2.u32 {{{r0}, {r1}}}, [{a}]");
            vec![r0, r1]
        }
        n => panic!("hd no soportado ({n})"),
    };
    // escala del bloque (lane*E)/32
    let blk = k.r();
    em!(k, "shr.u32 {blk}, {le}, 5");
    let so = k.r();
    em!(k, "mad.lo.u32 {so}, {blk}, 2, {hd}");
    let sa = k.addr(row, &so, 1);
    let dh = k.h();
    em!(k, "ld.global.nc.b16 {dh}, [{sa}]");
    let d = k.f16_to_f32(&dh);
    let mut out = vec![];
    for w in &words {
        out.extend(i8x4_f32(k, w, magic, &d));
    }
    out.truncate(e_n);
    out
}

/// Cuantiza a q8 (bloques de 32 con escala f16 = max|x|/127) la fila que el warp
/// tiene repartida en `vals` (elemento el[e] de cada hilo) y la guarda en `row`.
fn store_q8(k: &mut K, row: &str, vals: &[String], el: &[String], neox: bool, hd: usize, lane: &str) {
    let e_n = vals.len();
    let absv: Vec<String> = vals
        .iter()
        .map(|v| {
            let a = k.f();
            em!(k, "abs.f32 {a}, {v}");
            a
        })
        .collect();
    // maximo por bloque de 32 y escala de cada elemento
    let mut scl: Vec<String> = vec![];
    let mut dsc: Vec<String> = vec![];
    if neox {
        // elemento lane + 32e: el bloque e lo forman los 32 hilos
        for e in 0..e_n {
            let mx = k.warp_bfly(&absv[e], "max");
            scl.push(mx);
        }
    } else {
        // elemento lane*E + e: el bloque lo forman 32/E hilos consecutivos
        let mut m = absv[0].clone();
        for a in &absv[1..] {
            let n = k.f();
            em!(k, "max.f32 {n}, {m}, {a}");
            m = n;
        }
        let gs = 32 / e_n;
        let mut off = 1;
        while off < gs {
            let t = k.f();
            em!(k, "shfl.sync.bfly.b32 {t}, {m}, {off}, 31, 0xffffffff");
            let n = k.f();
            em!(k, "max.f32 {n}, {m}, {t}");
            m = n;
            off *= 2;
        }
        for _ in 0..e_n {
            scl.push(m.clone());
        }
    }
    for e in 0..e_n {
        let d = k.f();
        em!(k, "mul.f32 {d}, {}, {}", scl[e], fimm(1.0 / 127.0));
        dsc.push(d);
    }
    let qs: Vec<String> = (0..e_n)
        .map(|e| {
            let inv = k.f();
            em!(k, "mov.f32 {inv}, 0f00000000");
            let pz = k.p();
            em!(k, "setp.gt.f32 {pz}, {}, 0f00000000", scl[e]);
            em!(k, "@{pz} div.rn.f32 {inv}, {}, {}", fimm(127.0), scl[e]);
            let x = k.f();
            em!(k, "mul.f32 {x}, {}, {inv}", vals[e]);
            let q = k.r();
            em!(k, "cvt.rni.s32.f32 {q}, {x}");
            em!(k, "max.s32 {q}, {q}, -127");
            em!(k, "min.s32 {q}, {q}, 127");
            q
        })
        .collect();
    if neox {
        for e in 0..e_n {
            let a = k.addr(row, &el[e], 1);
            em!(k, "st.global.u8 [{a}], {}", qs[e]);
            // escala del bloque e: la escribe el hilo 0
            let p0 = k.p();
            em!(k, "setp.eq.u32 {p0}, {lane}, 0");
            let h = k.h();
            em!(k, "cvt.rn.f16.f32 {h}, {}", dsc[e]);
            em!(k, "@{p0} st.global.b16 [{row}+{}], {h}", hd + 2 * e);
        }
    } else {
        // bytes contiguos del hilo: lane*E .. lane*E + E
        let mut words = vec![];
        for w in (0..e_n).step_by(4) {
            let r = k.r();
            em!(k, "and.b32 {r}, {}, 255", qs[w]);
            for j in 1..4.min(e_n - w) {
                let t = k.r();
                em!(k, "and.b32 {t}, {}, 255", qs[w + j]);
                em!(k, "shl.b32 {t}, {t}, {}", 8 * j);
                em!(k, "or.b32 {r}, {r}, {t}");
            }
            words.push(r);
        }
        let a = k.addr(row, &el[0], 1);
        match e_n {
            2 => {
                let h = k.h();
                em!(k, "cvt.u16.u32 {h}, {}", words[0]);
                em!(k, "st.global.u16 [{a}], {h}");
            }
            4 => em!(k, "st.global.u32 [{a}], {}", words[0]),
            8 => em!(k, "st.global.v2.u32 [{a}], {{{}, {}}}", words[0], words[1]),
            n => panic!("hd no soportado ({n})"),
        }
        let gs = 32 / e_n;
        let gl = k.r();
        em!(k, "and.b32 {gl}, {lane}, {}", gs - 1);
        let p0 = k.p();
        em!(k, "setp.eq.u32 {p0}, {gl}, 0");
        let blk = k.r();
        em!(k, "shr.u32 {blk}, {lane}, {}", gs.trailing_zeros());
        let so = k.r();
        em!(k, "mad.lo.u32 {so}, {blk}, 2, {hd}");
        let sa = k.addr(row, &so, 1);
        let h = k.h();
        em!(k, "cvt.rn.f16.f32 {h}, {}", dsc[0]);
        em!(k, "@{p0} st.global.b16 [{sa}], {h}");
    }
}

// ----------------------------------------------------------- atencion ----

pub struct AttnSpec {
    pub n_head: usize,
    pub n_kv: usize,
    pub hd: usize,
    pub ctx: usize,
    pub scale: f32,
    pub softcap: f32,
}

/// Filas (token x cabeza) por bloque de atencion en mosaico; 32 si cabe en compartida
pub fn at_rows(hd: usize) -> usize {
    let d = if hd <= 128 { 32 } else { 16 };
    std::env::var("CERBERUS_AT_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}
const AT_R: usize = 4;
const AT_TK: usize = 32;

/// Atencion por mosaicos para lotes (prompt): el bloque toma 16 filas
/// (token, cabeza) que comparten cabeza KV; cada mosaico de 32 claves se carga
/// UNA vez en memoria compartida y sirve a las 16 filas. Softmax en linea
/// (maximo corrido + reescalado), sin escribir puntuaciones en memoria global.
/// Puntuaciones: hilo = clave. Suma ponderada de V: hilo = dimensiones.
/// grid (n_kv, ceil(b*group/16)), 128 hilos.
pub fn attention_tile(name: &str, s: &AttnSpec) -> String {
    let mut k = K::new(name);
    for p in ["q", "kc", "vc", "out"] {
        k.param(p, "u64");
    }
    k.param("pos0", "u32");
    k.param("window", "u32");
    k.param("nb", "u32");
    // pasada sobre las claves [klo, khi) de un bufer cuya fila 0 es la posicion kbase
    // (kstr filas por cabeza KV); el estado (O, m, l) por fila continua entre pasadas
    k.param("kbase", "u32");
    k.param("kstr", "u32");
    k.param("klo", "u32");
    k.param("khi", "u32");
    k.param("stp", "u64");
    k.param("flags", "u32"); // bit0: primera pasada, bit1: ultima
    let hd = s.hd;
    let at_rows = at_rows(hd);
    let nth = at_rows / AT_R * 32;
    let e_n = hd / 32;
    let qd = s.n_head * hd;
    let group = s.n_head / s.n_kv;
    assert!(at_rows % group == 0);
    let tq = at_rows / group; // tokens por bloque
    let kh = hd.min(128); // dimensiones de K por carga (hd 256 se carga en dos mitades)
    let nh = hd / kh;
    k.shared(&format!(".shared .align 16 .b8 qs[{}]", at_rows * hd * 4));
    // mosaico f32 compartido: primero K (por mitades de kh dims), luego V
    let tst = kh + 4;
    k.shared(&format!(".shared .align 16 .b8 ks[{}]", AT_TK * tst * 4));
    k.shared(&format!(".shared .align 16 .b8 ps[{}]", at_rows * AT_TK * 4));
    let tid = k.tid();
    let kvh = k.ctaid("x");
    let by = k.ctaid("y");
    let lane = k.r();
    em!(k, "and.b32 {lane}, {tid}, 31");
    let warp = k.r();
    em!(k, "shr.u32 {warp}, {tid}, 5");
    let (q, kc, vc, out) = (k.gptr("q"), k.gptr("kc"), k.gptr("vc"), k.gptr("out"));
    let pos0 = k.pu32("pos0");
    let window = k.pu32("window");
    let nb = k.pu32("nb");
    let magic = k.imm(0x4B000000);
    let rowb = kv_row(hd);
    let (qsb, ksb, psb) = (k.r(), k.r(), k.r());
    em!(k, "mov.u32 {qsb}, qs");
    em!(k, "mov.u32 {ksb}, ks");
    em!(k, "mov.u32 {psb}, ps");
    let t0 = k.r();
    em!(k, "mul.lo.u32 {t0}, {by}, {tq}");
    // ultimo token valido del bloque
    let tlast = k.r();
    em!(k, "add.u32 {tlast}, {t0}, {}", tq - 1);
    let nb1 = k.r();
    em!(k, "sub.u32 {nb1}, {nb}, 1");
    em!(k, "min.u32 {tlast}, {tlast}, {nb1}");
    let kend = k.r();
    em!(k, "add.u32 {kend}, {pos0}, {tlast}");
    // inicio de ventana de una posicion
    let win_start = |k: &mut K, pos: &str| -> String {
        let st = k.r();
        em!(k, "mov.u32 {st}, 0");
        let pw = k.p();
        em!(k, "setp.ne.u32 {pw}, {window}, 0");
        let p1 = k.r();
        em!(k, "add.u32 {p1}, {pos}, 1");
        let pg = k.p();
        em!(k, "setp.gt.and.u32 {pg}, {p1}, {window}, {pw}");
        let d = k.r();
        em!(k, "sub.u32 {d}, {p1}, {window}");
        em!(k, "@{pg} mov.u32 {st}, {d}");
        st
    };
    let plo = k.r();
    em!(k, "add.u32 {plo}, {pos0}, {t0}");
    let kstart = win_start(&mut k, &plo);
    let kbase = k.pu32("kbase");
    let kstr = k.pu32("kstr");
    let klo = k.pu32("klo");
    let khi = k.pu32("khi");
    let flags = k.pu32("flags");
    let stp = k.gptr("stp");
    em!(k, "max.u32 {kstart}, {kstart}, {klo}");
    {
        let kh1 = k.r();
        em!(k, "sub.u32 {kh1}, {khi}, 1");
        em!(k, "min.u32 {kend}, {kend}, {kh1}");
    }
    // ---- q del bloque -> compartida (ya escalado) ----
    {
        let n4 = at_rows * hd / 4;
        let i = k.r();
        em!(k, "mov.u32 {i}, {tid}");
        let lp = k.l();
        let dn = k.l();
        k.place(&lp);
        let pd = k.p();
        em!(k, "setp.ge.u32 {pd}, {i}, {n4}");
        em!(k, "@{pd} bra {dn}");
        let row = k.r();
        em!(k, "shr.u32 {row}, {i}, {}", (hd / 4).trailing_zeros());
        let c4 = k.r();
        em!(k, "and.b32 {c4}, {i}, {}", hd / 4 - 1);
        let tl = k.r();
        em!(k, "div.u32 {tl}, {row}, {group}");
        let hh = k.r();
        em!(k, "rem.u32 {hh}, {row}, {group}");
        let t = k.r();
        em!(k, "add.u32 {t}, {t0}, {tl}");
        em!(k, "min.u32 {t}, {t}, {nb1}");
        let h = k.r();
        em!(k, "mad.lo.u32 {h}, {kvh}, {group}, {hh}");
        let gi = k.r();
        em!(k, "mul.lo.u32 {gi}, {t}, {qd}");
        em!(k, "mad.lo.u32 {gi}, {h}, {hd}, {gi}");
        em!(k, "mad.lo.u32 {gi}, {c4}, 4, {gi}");
        let ga = k.addr(&q, &gi, 4);
        let v: Vec<String> = (0..4).map(|_| k.f()).collect();
        em!(k, "ld.global.v4.f32 {{{}, {}, {}, {}}}, [{ga}]", v[0], v[1], v[2], v[3]);
        for x in &v {
            em!(k, "mul.f32 {x}, {x}, {}", fimm(s.scale));
        }
        let so = k.r();
        em!(k, "shl.b32 {so}, {i}, 4");
        em!(k, "add.u32 {so}, {so}, {qsb}");
        em!(k, "st.shared.v4.f32 [{so}], {{{}, {}, {}, {}}}", v[0], v[1], v[2], v[3]);
        em!(k, "add.u32 {i}, {i}, {nth}");
        em!(k, "bra.uni {lp}");
        k.place(&dn);
    }
    // ---- datos por fila del warp ----
    let mut pos_r = vec![];
    let mut st_r = vec![];
    let mut qrow = vec![];
    for r in 0..AT_R {
        let row = k.r();
        em!(k, "mad.lo.u32 {row}, {warp}, {AT_R}, {r}");
        let tl = k.r();
        em!(k, "div.u32 {tl}, {row}, {group}");
        let pr = k.r();
        em!(k, "add.u32 {pr}, {plo}, {tl}");
        let st = win_start(&mut k, &pr);
        let qa = k.r();
        em!(k, "mad.lo.u32 {qa}, {row}, {}, {qsb}", hd * 4);
        pos_r.push(pr);
        st_r.push(st);
        qrow.push(qa);
    }
    let kvrow = k.r(); // fila base de la cabeza KV en el bufer (menos kbase)
    em!(k, "mul.lo.u32 {kvrow}, {kvh}, {kstr}");
    em!(k, "sub.u32 {kvrow}, {kvrow}, {kbase}");
    let m: Vec<String> = (0..AT_R).map(|_| k.fconst(-1e30)).collect();
    let l: Vec<String> = (0..AT_R).map(|_| k.fconst(0.0)).collect();
    let o: Vec<Vec<String>> = (0..AT_R).map(|_| (0..e_n).map(|_| k.fconst(0.0)).collect()).collect();
    // dimensiones del hilo: d = h*kh + lane*eh + i (h < nh, i < eh)
    let eh = kh / 32;
    let doff = |e: usize| (e / eh) * kh + e % eh;
    let le0 = k.r();
    em!(k, "mul.lo.u32 {le0}, {lane}, {eh}");
    // direccion del estado de una fila del warp: ((t*n_head + h)*(hd+2))
    let st_addr = |k: &mut K, r: usize| -> String {
        let row = k.r();
        em!(k, "mad.lo.u32 {row}, {warp}, {AT_R}, {r}");
        let tl = k.r();
        em!(k, "div.u32 {tl}, {row}, {group}");
        let hh = k.r();
        em!(k, "rem.u32 {hh}, {row}, {group}");
        let t = k.r();
        em!(k, "add.u32 {t}, {t0}, {tl}");
        em!(k, "min.u32 {t}, {t}, {nb1}");
        let h = k.r();
        em!(k, "mad.lo.u32 {h}, {kvh}, {group}, {hh}");
        let ri = k.r();
        em!(k, "mad.lo.u32 {ri}, {t}, {}, {h}", s.n_head);
        let a = k.r();
        em!(k, "mul.lo.u32 {a}, {ri}, {}", hd + 2);
        k.addr(&stp, &a, 4)
    };
    {
        // continuar el estado de la pasada anterior
        let skip = k.l();
        let pf = k.p();
        let fb = k.r();
        em!(k, "and.b32 {fb}, {flags}, 1");
        em!(k, "setp.ne.u32 {pf}, {fb}, 0");
        em!(k, "@{pf} bra {skip}");
        let pl0 = k.p();
        em!(k, "setp.eq.u32 {pl0}, {lane}, 0");
        for r in 0..AT_R {
            let a = st_addr(&mut k, r);
            let ae = k.addr(&a, &le0, 4);
            for e in 0..e_n {
                em!(k, "ld.global.f32 {}, [{ae}+{}]", o[r][e], doff(e) * 4);
            }
            em!(k, "ld.global.f32 {}, [{a}+{}]", m[r], hd * 4);
            em!(k, "@{pl0} ld.global.f32 {}, [{a}+{}]", l[r], (hd + 1) * 4);
        }
        k.place(&skip);
    }
    // lectura del mosaico en las puntuaciones: fila del hilo (hilo = clave)
    let kread = k.r();
    em!(k, "mad.lo.u32 {kread}, {lane}, {}, {ksb}", tst * 4);
    // fila de P del warp
    let pw_base = k.r();
    em!(k, "mad.lo.u32 {pw_base}, {warp}, {}, {psb}", AT_R * AT_TK * 4);
    let pw_lane = k.r();
    em!(k, "mad.lo.u32 {pw_lane}, {lane}, 4, {pw_base}");
    // lectura de V en la suma: dimensiones lane*eh .. del mosaico
    let vread = k.r();
    em!(k, "mad.lo.u32 {vread}, {lane}, {}, {ksb}", eh * 4);
    em!(k, "bar.sync 0");
    let tb = k.r();
    em!(k, "mov.u32 {tb}, {kstart}");
    // canal de carga: los bytes q8 de la siguiente mitad (K0, K1.., V0, V1..) viajan
    // en registros mientras se calcula la actual (oculta la latencia global)
    let cpr = kh / 16; // trozos de 16 int8 por clave
    let nit = (AT_TK * cpr).div_ceil(nth);
    let raw: Vec<(Vec<String>, String)> = (0..nit).map(|_| ((0..4).map(|_| k.r()).collect(), k.h())).collect();
    let load_raw = |k: &mut K, src: &str, h: usize, base: &str| {
        for it in 0..nit {
            let i = k.r();
            em!(k, "add.u32 {i}, {tid}, {}", it * nth);
            let key = k.r();
            em!(k, "shr.u32 {key}, {i}, {}", cpr.trailing_zeros());
            let c = k.r();
            em!(k, "and.b32 {c}, {i}, {}", cpr - 1);
            let ka = k.r();
            em!(k, "add.u32 {ka}, {base}, {key}");
            em!(k, "min.u32 {ka}, {ka}, {kend}");
            em!(k, "add.u32 {ka}, {ka}, {kvrow}");
            let rowa = k.addr(src, &ka, rowb);
            let co = k.r();
            em!(k, "mad.lo.u32 {co}, {c}, 16, {}", h * kh);
            let ga = k.addr(&rowa, &co, 1);
            let w = &raw[it].0;
            em!(k, "ld.global.nc.v4.u32 {{{}, {}, {}, {}}}, [{ga}]", w[0], w[1], w[2], w[3]);
            let so_ = k.r();
            em!(k, "shr.u32 {so_}, {co}, 5");
            em!(k, "mad.lo.u32 {so_}, {so_}, 2, {hd}");
            let sa = k.addr(&rowa, &so_, 1);
            em!(k, "ld.global.nc.b16 {}, [{sa}]", raw[it].1);
        }
    };
    let store_raw = |k: &mut K| {
        for it in 0..nit {
            let i = k.r();
            em!(k, "add.u32 {i}, {tid}, {}", it * nth);
            let key = k.r();
            em!(k, "shr.u32 {key}, {i}, {}", cpr.trailing_zeros());
            let c = k.r();
            em!(k, "and.b32 {c}, {i}, {}", cpr - 1);
            let d = k.f16_to_f32(&raw[it].1);
            let so = k.r();
            em!(k, "mul.lo.u32 {so}, {key}, {}", tst * 4);
            em!(k, "mad.lo.u32 {so}, {c}, 64, {so}");
            em!(k, "add.u32 {so}, {so}, {ksb}");
            for (j, x) in raw[it].0.iter().enumerate() {
                let f = i8x4_f32(k, x, &magic, &d);
                em!(k, "st.shared.v4.f32 [{so}+{}], {{{}, {}, {}, {}}}", j * 16, f[0], f[1], f[2], f[3]);
            }
        }
    };
    let tbn = k.r();
    // fase: guardar la mitad actual, precargar la siguiente
    let phase = |k: &mut K, idx: usize| {
        em!(k, "bar.sync 0");
        store_raw(k);
        em!(k, "bar.sync 0");
        let nx = idx + 1;
        if nx < 2 * nh {
            let src = if nx < nh { &kc } else { &vc };
            load_raw(k, src, nx % nh, &tb);
        } else {
            em!(k, "add.u32 {tbn}, {tb}, {AT_TK}");
            load_raw(k, &kc, 0, &tbn);
        }
    };
    load_raw(&mut k, &kc, 0, &tb);
    let tl_ = k.l();
    let td = k.l();
    k.place(&tl_);
    let pt = k.p();
    em!(k, "setp.gt.u32 {pt}, {tb}, {kend}");
    em!(k, "@{pt} bra {td}");
    // ---- puntuaciones: hilo = clave ----
    let sc: Vec<String> = (0..AT_R).map(|_| k.fconst(0.0)).collect();
    for h in 0..nh {
        phase(&mut k, h);
        for d in (0..kh).step_by(4) {
            if exp_mode() == 11 {
                break;
            }
            let kv: Vec<String> = (0..4).map(|_| k.f()).collect();
            em!(k, "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{kread}+{}]", kv[0], kv[1], kv[2], kv[3], d * 4);
            for r in 0..AT_R {
                let qv: Vec<String> = (0..4).map(|_| k.f()).collect();
                em!(k, "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{}+{}]", qv[0], qv[1], qv[2], qv[3], qrow[r], (h * kh + d) * 4);
                for e in 0..4 {
                    em!(k, "fma.rn.f32 {}, {}, {}, {}", sc[r], qv[e], kv[e], sc[r]);
                }
            }
        }
    }
    let key = k.r();
    em!(k, "add.u32 {key}, {tb}, {lane}");
    let mut scale_r = vec![];
    for r in 0..AT_R {
        let mut sv = sc[r].clone();
        if s.softcap > 0.0 {
            let z = k.f();
            em!(k, "mul.f32 {z}, {sv}, {}", fimm(1.0 / s.softcap));
            let th = k.tanh(&z);
            let n = k.f();
            em!(k, "mul.f32 {n}, {th}, {}", fimm(s.softcap));
            sv = n;
        }
        let pv = k.p();
        em!(k, "setp.le.u32 {pv}, {key}, {}", pos_r[r]);
        let pv2 = k.p();
        em!(k, "setp.ge.and.u32 {pv2}, {key}, {}, {pv}", st_r[r]);
        let sm = k.f();
        em!(k, "selp.f32 {sm}, {sv}, 0fFF800000, {pv2}");
        let tmax = k.warp_bfly(&sm, "max");
        let mn = k.f();
        em!(k, "max.f32 {mn}, {}, {tmax}", m[r]);
        let dm = k.f();
        em!(k, "sub.f32 {dm}, {}, {mn}", m[r]);
        let scl = k.exp(&dm);
        em!(k, "mov.f32 {}, {mn}", m[r]);
        let ds = k.f();
        em!(k, "sub.f32 {ds}, {sv}, {mn}");
        let ex = k.exp(&ds);
        let pp = k.f();
        em!(k, "selp.f32 {pp}, {ex}, 0f00000000, {pv2}");
        em!(k, "fma.rn.f32 {}, {}, {scl}, {pp}", l[r], l[r]);
        em!(k, "st.shared.f32 [{pw_lane}+{}], {pp}", r * AT_TK * 4);
        scale_r.push(scl);
    }
    for r in 0..AT_R {
        for e in 0..e_n {
            em!(k, "mul.f32 {}, {}, {}", o[r][e], o[r][e], scale_r[r]);
        }
    }
    // ---- suma ponderada de V: hilo = dimensiones h*kh + lane*eh .. ----
    for h in 0..nh {
        phase(&mut k, nh + h);
        for kk0 in (0..AT_TK).step_by(4) {
            if exp_mode() == 12 {
                break;
            }
            let pr: Vec<Vec<String>> = (0..AT_R)
                .map(|r| {
                    let v: Vec<String> = (0..4).map(|_| k.f()).collect();
                    em!(k, "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{pw_base}+{}]", v[0], v[1], v[2], v[3], (r * AT_TK + kk0) * 4);
                    v
                })
                .collect();
            for j in 0..4 {
                let mut vf: Vec<String> = vec![];
                for c4 in (0..eh).step_by(4) {
                    let v: Vec<String> = (0..4).map(|_| k.f()).collect();
                    match eh - c4 {
                        1 => em!(k, "ld.shared.f32 {}, [{vread}+{}]", v[0], ((kk0 + j) * tst + c4) * 4),
                        2 | 3 => em!(k, "ld.shared.v2.f32 {{{}, {}}}, [{vread}+{}]", v[0], v[1], ((kk0 + j) * tst + c4) * 4),
                        _ => em!(k, "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{vread}+{}]", v[0], v[1], v[2], v[3], ((kk0 + j) * tst + c4) * 4),
                    }
                    vf.extend(v);
                }
                vf.truncate(eh);
                for r in 0..AT_R {
                    for i in 0..eh {
                        let e = h * eh + i;
                        em!(k, "fma.rn.f32 {}, {}, {}, {}", o[r][e], pr[r][j], vf[i], o[r][e]);
                    }
                }
            }
        }
    }
    em!(k, "add.u32 {tb}, {tb}, {AT_TK}");
    em!(k, "bra.uni {tl_}");
    k.place(&td);
    // ---- escritura: ultima pasada O / l; si no, guardar el estado ----
    let fl2 = k.r();
    em!(k, "and.b32 {fl2}, {flags}, 2");
    let plast = k.p();
    em!(k, "setp.ne.u32 {plast}, {fl2}, 0");
    let not_last = k.l();
    let fin = k.l();
    em!(k, "@!{plast} bra {not_last}");
    for r in 0..AT_R {
        let lt = k.warp_bfly(&l[r], "add");
        let inv = k.f();
        em!(k, "rcp.rn.f32 {inv}, {lt}");
        let row = k.r();
        em!(k, "mad.lo.u32 {row}, {warp}, {AT_R}, {r}");
        let tl = k.r();
        em!(k, "div.u32 {tl}, {row}, {group}");
        let hh = k.r();
        em!(k, "rem.u32 {hh}, {row}, {group}");
        let t = k.r();
        em!(k, "add.u32 {t}, {t0}, {tl}");
        let skip = k.l();
        let ps_ = k.p();
        em!(k, "setp.ge.u32 {ps_}, {t}, {nb}");
        em!(k, "@{ps_} bra {skip}");
        let h = k.r();
        em!(k, "mad.lo.u32 {h}, {kvh}, {group}, {hh}");
        let gi = k.r();
        em!(k, "mul.lo.u32 {gi}, {t}, {qd}");
        em!(k, "mad.lo.u32 {gi}, {h}, {hd}, {gi}");
        em!(k, "add.u32 {gi}, {gi}, {le0}");
        let ga = k.addr(&out, &gi, 4);
        let vals: Vec<String> = (0..e_n)
            .map(|e| {
                let v = k.f();
                em!(k, "mul.f32 {v}, {}, {inv}", o[r][e]);
                v
            })
            .collect();
        for h in 0..nh {
            for c in (0..eh).step_by(4) {
                let e = h * eh + c;
                let off = doff(e) * 4;
                match eh - c {
                    1 => em!(k, "st.global.f32 [{ga}+{}], {}", off, vals[e]),
                    2 | 3 => em!(k, "st.global.v2.f32 [{ga}+{}], {{{}, {}}}", off, vals[e], vals[e + 1]),
                    _ => em!(k, "st.global.v4.f32 [{ga}+{}], {{{}, {}, {}, {}}}", off, vals[e], vals[e + 1], vals[e + 2], vals[e + 3]),
                }
            }
        }
        k.place(&skip);
    }
    em!(k, "bra.uni {fin}");
    k.place(&not_last);
    {
        let pl0 = k.p();
        em!(k, "setp.eq.u32 {pl0}, {lane}, 0");
        for r in 0..AT_R {
            let lt = k.warp_bfly(&l[r], "add");
            let row = k.r();
            em!(k, "mad.lo.u32 {row}, {warp}, {AT_R}, {r}");
            let tl = k.r();
            em!(k, "div.u32 {tl}, {row}, {group}");
            let t = k.r();
            em!(k, "add.u32 {t}, {t0}, {tl}");
            let skip = k.l();
            let ps_ = k.p();
            em!(k, "setp.ge.u32 {ps_}, {t}, {nb}");
            em!(k, "@{ps_} bra {skip}");
            let a = st_addr(&mut k, r);
            let ae = k.addr(&a, &le0, 4);
            for e in 0..e_n {
                em!(k, "st.global.f32 [{ae}+{}], {}", doff(e) * 4, o[r][e]);
            }
            em!(k, "@{pl0} st.global.f32 [{a}+{}], {}", hd * 4, m[r]);
            em!(k, "@{pl0} st.global.f32 [{a}+{}], {lt}", (hd + 1) * 4);
            k.place(&skip);
        }
    }
    k.place(&fin);
    k.finish()
}

/// Geometria de la atencion de lotes: (filas por bloque, hilos, ¿mosaico 2D?)
pub fn at_geom(hd: usize, group: usize) -> (usize, u32, bool) {
    if at2_ok(hd, group) {
        (at2_rows(), 128, true)
    } else {
        let r = at_rows(hd);
        (r, (r / AT_R * 32) as u32, false)
    }
}

/// Filas por bloque de la atencion en mosaico 2D (attention_tile2): 32 o 64.
pub fn at2_rows() -> usize {
    std::env::var("CERBERUS_AT2_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(32)
}
/// ¿Usa la cabeza la atencion 2D? (hd multiplo de 64 hasta 128)
pub fn at2_ok(hd: usize, group: usize) -> bool {
    hd % 64 == 0 && hd <= 128 && at2_rows() % group == 0 && std::env::var("CERBERUS_AT1").is_err()
}

/// Atencion por mosaicos estilo GEMM para lotes largos: 32 filas (token, cabeza)
/// de una cabeza KV x 32 claves por mosaico, 128 hilos. Cada hilo calcula un
/// bloque de 4 filas x 2 claves de puntuaciones (Q y K traspuestos en compartida:
/// por dimension, 1 LDS.128 de q + 1 LDS.64 de K -> 8 FMA) y un bloque de 4 filas
/// x 4 dimensiones de O por cada mitad de 64 dimensiones (1 LDS.128 de P + 1 de V
/// -> 16 FMA). K y V se cargan en mitades de 64 dimensiones desde el KV q8 y se
/// convierten a f32 UNA vez; los bytes de la mitad siguiente viajan en registros
/// mientras se calcula la actual. Softmax en linea; estado multipasada igual que
/// attention_tile. grid (n_kv, ceil(b*group/32)), 128 hilos.
pub fn attention_tile2(name: &str, s: &AttnSpec) -> String {
    let mut k = K::new(name);
    for p in ["q", "kc", "vc", "out"] {
        k.param(p, "u64");
    }
    k.param("pos0", "u32");
    k.param("window", "u32");
    k.param("nb", "u32");
    k.param("kbase", "u32");
    k.param("kstr", "u32");
    k.param("klo", "u32");
    k.param("khi", "u32");
    k.param("stp", "u64");
    k.param("flags", "u32");
    let hd = s.hd;
    let rows = at2_rows();
    let nrg = rows / 4; // grupos de 4 filas
    let nkg = 128 / nrg; // hilos por fila
    let kpt = AT_TK / nkg; // claves por hilo (puntuaciones)
    let dpt = 64 / nkg; // dimensiones por hilo y mitad (suma de V)
    let tk = AT_TK;
    let qd = s.n_head * hd;
    let group = s.n_head / s.n_kv;
    assert!(at2_ok(hd, group) || std::env::var("CERBERUS_AT1").is_ok());
    let tq = rows / group;
    let kh = 64; // dimensiones por fase
    let nh = hd / kh;
    // pasos de fila de V y de P[clave][fila]; con 64 filas sin relleno (48 KB justos)
    let pad = if rows == 32 { 4 } else { 0 };
    let vst = kh + pad;
    let pst = rows + pad;
    k.shared(&format!(".shared .align 16 .b8 qs[{}]", hd * rows * 4));
    k.shared(&format!(".shared .align 16 .b8 ks[{}]", (kh * tk).max(tk * vst) * 4));
    k.shared(&format!(".shared .align 16 .b8 ps[{}]", tk * pst * 4));
    let tid = k.tid();
    let kvh = k.ctaid("x");
    let by = k.ctaid("y");
    let kg = k.r();
    em!(k, "and.b32 {kg}, {tid}, {}", nkg - 1);
    let rg = k.r();
    em!(k, "shr.u32 {rg}, {tid}, {}", nkg.trailing_zeros());
    let (q, kc, vc, out) = (k.gptr("q"), k.gptr("kc"), k.gptr("vc"), k.gptr("out"));
    let pos0 = k.pu32("pos0");
    let window = k.pu32("window");
    let nb = k.pu32("nb");
    let magic = k.imm(0x4B000000);
    let rowb = kv_row(hd);
    let (qsb, ksb, psb) = (k.r(), k.r(), k.r());
    em!(k, "mov.u32 {qsb}, qs");
    em!(k, "mov.u32 {ksb}, ks");
    em!(k, "mov.u32 {psb}, ps");
    let t0 = k.r();
    em!(k, "mul.lo.u32 {t0}, {by}, {tq}");
    let tlast = k.r();
    em!(k, "add.u32 {tlast}, {t0}, {}", tq - 1);
    let nb1 = k.r();
    em!(k, "sub.u32 {nb1}, {nb}, 1");
    em!(k, "min.u32 {tlast}, {tlast}, {nb1}");
    let kend = k.r();
    em!(k, "add.u32 {kend}, {pos0}, {tlast}");
    let win_start = |k: &mut K, pos: &str| -> String {
        let st = k.r();
        em!(k, "mov.u32 {st}, 0");
        let pw = k.p();
        em!(k, "setp.ne.u32 {pw}, {window}, 0");
        let p1 = k.r();
        em!(k, "add.u32 {p1}, {pos}, 1");
        let pg = k.p();
        em!(k, "setp.gt.and.u32 {pg}, {p1}, {window}, {pw}");
        let d = k.r();
        em!(k, "sub.u32 {d}, {p1}, {window}");
        em!(k, "@{pg} mov.u32 {st}, {d}");
        st
    };
    let plo = k.r();
    em!(k, "add.u32 {plo}, {pos0}, {t0}");
    let kstart = win_start(&mut k, &plo);
    let kbase = k.pu32("kbase");
    let kstr = k.pu32("kstr");
    let klo = k.pu32("klo");
    let khi = k.pu32("khi");
    let flags = k.pu32("flags");
    let stp = k.gptr("stp");
    em!(k, "max.u32 {kstart}, {kstart}, {klo}");
    {
        let kh1 = k.r();
        em!(k, "sub.u32 {kh1}, {khi}, 1");
        em!(k, "min.u32 {kend}, {kend}, {kh1}");
    }
    // (token, cabeza) de una fila del bloque
    let row_th = |k: &mut K, row: &str| -> (String, String) {
        let tl = k.r();
        em!(k, "div.u32 {tl}, {row}, {group}");
        let hh = k.r();
        em!(k, "rem.u32 {hh}, {row}, {group}");
        let t = k.r();
        em!(k, "add.u32 {t}, {t0}, {tl}");
        let h = k.r();
        em!(k, "mad.lo.u32 {h}, {kvh}, {group}, {hh}");
        (t, h)
    };
    // ---- q -> compartida traspuesta Qt[d][fila] (ya escalado) ----
    for it in 0..(rows * hd / 4).div_ceil(128) {
        let i = k.r();
        em!(k, "add.u32 {i}, {tid}, {}", it * 128);
        let row = k.r();
        em!(k, "and.b32 {row}, {i}, {}", rows - 1);
        let d4 = k.r();
        em!(k, "shr.u32 {d4}, {i}, {}", rows.trailing_zeros());
        let (t, h) = row_th(&mut k, &row);
        em!(k, "min.u32 {t}, {t}, {nb1}");
        let gi = k.r();
        em!(k, "mul.lo.u32 {gi}, {t}, {qd}");
        em!(k, "mad.lo.u32 {gi}, {h}, {hd}, {gi}");
        em!(k, "mad.lo.u32 {gi}, {d4}, 4, {gi}");
        let ga = k.addr(&q, &gi, 4);
        let v: Vec<String> = (0..4).map(|_| k.f()).collect();
        em!(k, "ld.global.v4.f32 {{{}, {}, {}, {}}}, [{ga}]", v[0], v[1], v[2], v[3]);
        let so = k.r();
        em!(k, "mad.lo.u32 {so}, {d4}, {}, {row}", 4 * rows);
        em!(k, "shl.b32 {so}, {so}, 2");
        em!(k, "add.u32 {so}, {so}, {qsb}");
        for (j, x) in v.iter().enumerate() {
            em!(k, "mul.f32 {x}, {x}, {}", fimm(s.scale));
            em!(k, "st.shared.f32 [{so}+{}], {x}", j * rows * 4);
        }
    }
    // ---- datos por fila del hilo (filas 4rg..4rg+3) ----
    let mut pos_r = vec![];
    let mut st_r = vec![];
    for r in 0..4 {
        let row = k.r();
        em!(k, "mad.lo.u32 {row}, {rg}, 4, {r}");
        let tl = k.r();
        em!(k, "div.u32 {tl}, {row}, {group}");
        let pr = k.r();
        em!(k, "add.u32 {pr}, {plo}, {tl}");
        let st = win_start(&mut k, &pr);
        pos_r.push(pr);
        st_r.push(st);
    }
    let kvrow = k.r();
    em!(k, "mul.lo.u32 {kvrow}, {kvh}, {kstr}");
    em!(k, "sub.u32 {kvrow}, {kvrow}, {kbase}");
    let m: Vec<String> = (0..4).map(|_| k.fconst(-1e30)).collect();
    let l: Vec<String> = (0..4).map(|_| k.fconst(0.0)).collect();
    // o[r][h*dpt + s*4 + i]: dimension h*64 + s*4*nkg + kg*4 + i
    let o: Vec<Vec<String>> = (0..4).map(|_| (0..dpt * nh).map(|_| k.fconst(0.0)).collect()).collect();
    let doff = |e: usize| (e / dpt) * kh + (e % dpt) / 4 * 4 * nkg + e % 4;
    let le0 = k.r();
    em!(k, "shl.b32 {le0}, {kg}, 2");
    let st_addr = |k: &mut K, r: usize| -> (String, String) {
        let row = k.r();
        em!(k, "mad.lo.u32 {row}, {rg}, 4, {r}");
        let (t, h) = row_th(k, &row);
        let tv = k.r();
        em!(k, "min.u32 {tv}, {t}, {nb1}");
        let ri = k.r();
        em!(k, "mad.lo.u32 {ri}, {tv}, {}, {h}", s.n_head);
        let a = k.r();
        em!(k, "mul.lo.u32 {a}, {ri}, {}", hd + 2);
        (k.addr(&stp, &a, 4), t)
    };
    let pk0 = k.p();
    em!(k, "setp.eq.u32 {pk0}, {kg}, 0");
    {
        let skip = k.l();
        let pf = k.p();
        let fb = k.r();
        em!(k, "and.b32 {fb}, {flags}, 1");
        em!(k, "setp.ne.u32 {pf}, {fb}, 0");
        em!(k, "@{pf} bra {skip}");
        for r in 0..4 {
            let (a, _) = st_addr(&mut k, r);
            let ae = k.addr(&a, &le0, 4);
            // fila de estado de hd+2 floats: solo alineada a 8 bytes
            for e in (0..dpt * nh).step_by(2) {
                em!(k, "ld.global.v2.f32 {{{}, {}}}, [{ae}+{}]", o[r][e], o[r][e + 1], doff(e) * 4);
            }
            em!(k, "ld.global.f32 {}, [{a}+{}]", m[r], hd * 4);
            em!(k, "@{pk0} ld.global.f32 {}, [{a}+{}]", l[r], (hd + 1) * 4);
        }
        k.place(&skip);
    }
    // direcciones de lectura en compartida
    let qread = k.r(); // Qt[d][4rg]
    em!(k, "mad.lo.u32 {qread}, {rg}, 16, {qsb}");
    let kread = k.r(); // Kt[d][kpt*kg]
    em!(k, "mad.lo.u32 {kread}, {kg}, {}, {ksb}", kpt * 4);
    let vread = k.r(); // V[clave][4kg]
    em!(k, "mad.lo.u32 {vread}, {kg}, 16, {ksb}");
    let pread = k.r(); // P[clave][4rg]
    em!(k, "mad.lo.u32 {pread}, {rg}, 16, {psb}");
    let tb = k.r();
    em!(k, "mov.u32 {tb}, {kstart}");
    // canal de carga: 32 claves x 64 dims = 128 trozos de 16 int8 (uno por hilo)
    // hilo -> (clave = tid % 32, trozo = tid / 32)
    let rw: Vec<String> = (0..4).map(|_| k.r()).collect();
    let rs = k.h();
    let lkey = k.r();
    em!(k, "and.b32 {lkey}, {tid}, 31");
    let lc = k.r();
    em!(k, "shr.u32 {lc}, {tid}, 5");
    let load_raw = |k: &mut K, src: &str, h: usize, base: &str| {
        let ka = k.r();
        em!(k, "add.u32 {ka}, {base}, {lkey}");
        em!(k, "min.u32 {ka}, {ka}, {kend}");
        em!(k, "add.u32 {ka}, {ka}, {kvrow}");
        let rowa = k.addr(src, &ka, rowb);
        let co = k.r();
        em!(k, "mad.lo.u32 {co}, {lc}, 16, {}", h * kh);
        let ga = k.addr(&rowa, &co, 1);
        em!(k, "ld.global.nc.v4.u32 {{{}, {}, {}, {}}}, [{ga}]", rw[0], rw[1], rw[2], rw[3]);
        let so_ = k.r();
        em!(k, "shr.u32 {so_}, {co}, 5");
        em!(k, "mad.lo.u32 {so_}, {so_}, 2, {hd}");
        let sa = k.addr(&rowa, &so_, 1);
        em!(k, "ld.global.nc.b16 {rs}, [{sa}]");
    };
    // K: traspuesto Kt[d][clave]; V: V[clave][d] (paso vst)
    let store_raw = |k: &mut K, is_k: bool| {
        let d = k.f16_to_f32(&rs);
        let f: Vec<String> = rw.iter().flat_map(|x| i8x4_f32(k, x, &magic, &d)).collect();
        if is_k {
            let so = k.r();
            em!(k, "mad.lo.u32 {so}, {lc}, {}, {lkey}", 16 * tk);
            em!(k, "shl.b32 {so}, {so}, 2");
            em!(k, "add.u32 {so}, {so}, {ksb}");
            for (j, x) in f.iter().enumerate() {
                em!(k, "st.shared.f32 [{so}+{}], {x}", j * tk * 4);
            }
        } else {
            let so = k.r();
            em!(k, "mul.lo.u32 {so}, {lkey}, {}", vst * 4);
            em!(k, "mad.lo.u32 {so}, {lc}, 64, {so}");
            em!(k, "add.u32 {so}, {so}, {ksb}");
            for j in 0..4 {
                em!(k, "st.shared.v4.f32 [{so}+{}], {{{}, {}, {}, {}}}", j * 16, f[4 * j], f[4 * j + 1], f[4 * j + 2], f[4 * j + 3]);
            }
        }
    };
    let tbn = k.r();
    let phase = |k: &mut K, idx: usize| {
        em!(k, "bar.sync 0");
        store_raw(k, idx < nh);
        em!(k, "bar.sync 0");
        let nx = idx + 1;
        if nx < 2 * nh {
            let src = if nx < nh { &kc } else { &vc };
            load_raw(k, src, nx % nh, &tb);
        } else {
            em!(k, "add.u32 {tbn}, {tb}, {tk}");
            load_raw(k, &kc, 0, &tbn);
        }
    };
    em!(k, "bar.sync 0");
    load_raw(&mut k, &kc, 0, &tb);
    let tl_ = k.l();
    let td = k.l();
    k.place(&tl_);
    let pt = k.p();
    em!(k, "setp.gt.u32 {pt}, {tb}, {kend}");
    em!(k, "@{pt} bra {td}");
    // ---- puntuaciones: sc[r][j] = q[fila 4rg+r] . K[clave tb+2kg+j] ----
    let sc: Vec<Vec<String>> = (0..4).map(|_| (0..kpt).map(|_| k.fconst(0.0)).collect()).collect();
    for h in 0..nh {
        phase(&mut k, h);
        for d in 0..kh {
            if exp_mode() == 11 {
                break;
            }
            let qv: Vec<String> = (0..4).map(|_| k.f()).collect();
            em!(k, "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{qread}+{}]", qv[0], qv[1], qv[2], qv[3], (h * kh + d) * rows * 4);
            let kv: Vec<String> = (0..kpt).map(|_| k.f()).collect();
            if kpt == 2 {
                em!(k, "ld.shared.v2.f32 {{{}, {}}}, [{kread}+{}]", kv[0], kv[1], d * tk * 4);
            } else {
                em!(k, "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{kread}+{}]", kv[0], kv[1], kv[2], kv[3], d * tk * 4);
            }
            for r in 0..4 {
                for j in 0..kpt {
                    em!(k, "fma.rn.f32 {}, {}, {}, {}", sc[r][j], qv[r], kv[j], sc[r][j]);
                }
            }
        }
    }
    // ---- softmax en linea por fila (16 hilos kg por fila) ----
    let key0 = k.r();
    em!(k, "mad.lo.u32 {key0}, {kg}, {kpt}, {tb}");
    let mut scale_r = vec![];
    let mut pp_r = vec![];
    for r in 0..4 {
        let mut sm = vec![];
        for j in 0..kpt {
            let mut sv = sc[r][j].clone();
            if s.softcap > 0.0 {
                let z = k.f();
                em!(k, "mul.f32 {z}, {sv}, {}", fimm(1.0 / s.softcap));
                let th = k.tanh(&z);
                let n = k.f();
                em!(k, "mul.f32 {n}, {th}, {}", fimm(s.softcap));
                sv = n;
            }
            let key = k.r();
            em!(k, "add.u32 {key}, {key0}, {j}");
            let pv = k.p();
            em!(k, "setp.le.u32 {pv}, {key}, {}", pos_r[r]);
            let pv2 = k.p();
            em!(k, "setp.ge.and.u32 {pv2}, {key}, {}, {pv}", st_r[r]);
            let x = k.f();
            em!(k, "selp.f32 {x}, {sv}, 0fFF800000, {pv2}");
            sm.push(x);
        }
        let mut mx = sm[0].clone();
        for x in &sm[1..] {
            let n = k.f();
            em!(k, "max.f32 {n}, {mx}, {x}");
            mx = n;
        }
        for sh in (0..nkg.trailing_zeros()).map(|i| 1 << i) {
            let t = k.f();
            em!(k, "shfl.sync.bfly.b32 {t}, {mx}, {sh}, 31, 0xffffffff");
            let n = k.f();
            em!(k, "max.f32 {n}, {mx}, {t}");
            mx = n;
        }
        let mn = k.f();
        em!(k, "max.f32 {mn}, {}, {mx}", m[r]);
        let dm = k.f();
        em!(k, "sub.f32 {dm}, {}, {mn}", m[r]);
        let scl = k.exp(&dm);
        em!(k, "mov.f32 {}, {mn}", m[r]);
        let mut pp = vec![];
        for j in 0..kpt {
            let ds = k.f();
            em!(k, "sub.f32 {ds}, {}, {mn}", sm[j]);
            let ex = k.exp(&ds); // exp(-inf) = 0 para claves enmascaradas
            pp.push(ex);
        }
        let mut ps2 = pp[0].clone();
        for x in &pp[1..] {
            let n = k.f();
            em!(k, "add.f32 {n}, {ps2}, {x}");
            ps2 = n;
        }
        em!(k, "fma.rn.f32 {}, {}, {scl}, {ps2}", l[r], l[r]);
        scale_r.push(scl);
        pp_r.push(pp);
    }
    // P[clave][fila]: claves 2kg+j, filas 4rg..4rg+3
    {
        let so = k.r();
        em!(k, "mul.lo.u32 {so}, {kg}, {}", kpt * pst * 4);
        em!(k, "mad.lo.u32 {so}, {rg}, 16, {so}");
        em!(k, "add.u32 {so}, {so}, {psb}");
        for j in 0..kpt {
            em!(k, "st.shared.v4.f32 [{so}+{}], {{{}, {}, {}, {}}}", j * pst * 4, pp_r[0][j], pp_r[1][j], pp_r[2][j], pp_r[3][j]);
        }
    }
    for r in 0..4 {
        for e in 0..dpt * nh {
            em!(k, "mul.f32 {}, {}, {}", o[r][e], o[r][e], scale_r[r]);
        }
    }
    // ---- O += P V por mitades de 64 dimensiones ----
    for h in 0..nh {
        phase(&mut k, nh + h); // la primera barrera tambien publica P
        for kk in 0..tk {
            if exp_mode() == 12 {
                break;
            }
            let p: Vec<String> = (0..4).map(|_| k.f()).collect();
            em!(k, "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{pread}+{}]", p[0], p[1], p[2], p[3], kk * pst * 4);
            for s4 in 0..dpt / 4 {
                let v: Vec<String> = (0..4).map(|_| k.f()).collect();
                em!(k, "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{vread}+{}]", v[0], v[1], v[2], v[3], (kk * vst + s4 * 4 * nkg) * 4);
                for r in 0..4 {
                    for i in 0..4 {
                        let e = h * dpt + s4 * 4 + i;
                        em!(k, "fma.rn.f32 {}, {}, {}, {}", o[r][e], p[r], v[i], o[r][e]);
                    }
                }
            }
        }
    }
    em!(k, "add.u32 {tb}, {tb}, {tk}");
    em!(k, "bra.uni {tl_}");
    k.place(&td);
    // ---- escritura ----
    let fl2 = k.r();
    em!(k, "and.b32 {fl2}, {flags}, 2");
    let plast = k.p();
    em!(k, "setp.ne.u32 {plast}, {fl2}, 0");
    // suma de l sobre los 16 hilos de la fila
    let lt: Vec<String> = (0..4)
        .map(|r| {
            let mut c = l[r].clone();
            for sh in (0..nkg.trailing_zeros()).map(|i| 1 << i) {
                let t = k.f();
                em!(k, "shfl.sync.bfly.b32 {t}, {c}, {sh}, 31, 0xffffffff");
                let n = k.f();
                em!(k, "add.f32 {n}, {c}, {t}");
                c = n;
            }
            c
        })
        .collect();
    let not_last = k.l();
    let fin = k.l();
    em!(k, "@!{plast} bra {not_last}");
    for r in 0..4 {
        let inv = k.f();
        em!(k, "rcp.rn.f32 {inv}, {}", lt[r]);
        let row = k.r();
        em!(k, "mad.lo.u32 {row}, {rg}, 4, {r}");
        let (t, h) = row_th(&mut k, &row);
        let skip = k.l();
        let ps_ = k.p();
        em!(k, "setp.ge.u32 {ps_}, {t}, {nb}");
        em!(k, "@{ps_} bra {skip}");
        let gi = k.r();
        em!(k, "mul.lo.u32 {gi}, {t}, {qd}");
        em!(k, "mad.lo.u32 {gi}, {h}, {hd}, {gi}");
        em!(k, "add.u32 {gi}, {gi}, {le0}");
        let ga = k.addr(&out, &gi, 4);
        for e0 in (0..dpt * nh).step_by(4) {
            let v: Vec<String> = (0..4)
                .map(|i| {
                    let x = k.f();
                    em!(k, "mul.f32 {x}, {}, {inv}", o[r][e0 + i]);
                    x
                })
                .collect();
            em!(k, "st.global.v4.f32 [{ga}+{}], {{{}, {}, {}, {}}}", doff(e0) * 4, v[0], v[1], v[2], v[3]);
        }
        k.place(&skip);
    }
    em!(k, "bra.uni {fin}");
    k.place(&not_last);
    for r in 0..4 {
        let (a, t) = st_addr(&mut k, r);
        let skip = k.l();
        let ps_ = k.p();
        em!(k, "setp.ge.u32 {ps_}, {t}, {nb}");
        em!(k, "@{ps_} bra {skip}");
        let ae = k.addr(&a, &le0, 4);
        for e in (0..dpt * nh).step_by(2) {
            em!(k, "st.global.v2.f32 [{ae}+{}], {{{}, {}}}", doff(e) * 4, o[r][e], o[r][e + 1]);
        }
        em!(k, "@{pk0} st.global.f32 [{a}+{}], {}", hd * 4, m[r]);
        em!(k, "@{pk0} st.global.f32 [{a}+{}], {}", (hd + 1) * 4, lt[r]);
        k.place(&skip);
    }
    k.place(&fin);
    k.finish()
}

/// Atencion para pocos tokens (generacion) dividida por rangos de claves
/// (flash-decoding): bloque = (cabeza KV, parte de claves, token). Las cabezas q
/// que comparten la cabeza KV se calculan juntas (cada fila K/V se lee una vez).
/// Puntuaciones con hilo = clave; suma de V con hilo = dimensiones. Escribe el
/// estado parcial (O sin normalizar, m, l) de cada parte; `attn_merge` combina.
/// grid (n_kv * nsplit, b), 128 hilos.
pub fn attn_dec(name: &str, s: &AttnSpec) -> String {
    let mut k = K::new(name);
    for p in ["q", "kc", "vc", "parts"] {
        k.param(p, "u64");
    }
    for p in ["pos0", "window", "kbase", "kstr", "klo", "khi", "span", "nsplit"] {
        k.param(p, "u32");
    }
    let hd = s.hd;
    let e_n = hd / 32;
    let qd = s.n_head * hd;
    let g = s.n_head / s.n_kv;
    let np2 = hd + 2;
    k.shared(&format!(".shared .align 16 .b8 qs[{}]", g * hd * 4));
    k.shared(&format!(".shared .align 16 .b8 ps[{}]", 4 * g * 32 * 4));
    k.shared(&format!(".shared .align 16 .b8 ws[{}]", 4 * g * np2 * 4));
    let tid = k.tid();
    let bx = k.ctaid("x");
    let t = k.ctaid("y");
    let lane = k.r();
    em!(k, "and.b32 {lane}, {tid}, 31");
    let warp = k.r();
    em!(k, "shr.u32 {warp}, {tid}, 5");
    let (q, kc, vc, parts) = (k.gptr("q"), k.gptr("kc"), k.gptr("vc"), k.gptr("parts"));
    let pos0 = k.pu32("pos0");
    let window = k.pu32("window");
    let kbase = k.pu32("kbase");
    let kstr = k.pu32("kstr");
    let klo = k.pu32("klo");
    let khi = k.pu32("khi");
    let span = k.pu32("span");
    let nsplit = k.pu32("nsplit");
    let kvh = k.r();
    em!(k, "div.u32 {kvh}, {bx}, {nsplit}");
    let sp = k.r();
    em!(k, "rem.u32 {sp}, {bx}, {nsplit}");
    let pos = k.r();
    em!(k, "add.u32 {pos}, {pos0}, {t}");
    // rango de claves: [lo, hi] = ventana/causal ∩ [klo, khi) ∩ parte
    let lo = k.r();
    em!(k, "mov.u32 {lo}, 0");
    {
        let pw = k.p();
        em!(k, "setp.ne.u32 {pw}, {window}, 0");
        let p1 = k.r();
        em!(k, "add.u32 {p1}, {pos}, 1");
        let pg = k.p();
        em!(k, "setp.gt.and.u32 {pg}, {p1}, {window}, {pw}");
        let d = k.r();
        em!(k, "sub.u32 {d}, {p1}, {window}");
        em!(k, "@{pg} mov.u32 {lo}, {d}");
    }
    let s0 = k.r();
    em!(k, "mad.lo.u32 {s0}, {sp}, {span}, {klo}");
    em!(k, "max.u32 {lo}, {lo}, {s0}");
    let hi = k.r(); // inclusivo
    em!(k, "add.u32 {hi}, {s0}, {span}");
    em!(k, "min.u32 {hi}, {hi}, {khi}");
    em!(k, "sub.u32 {hi}, {hi}, 1");
    em!(k, "min.u32 {hi}, {hi}, {pos}");
    let magic = k.imm(0x4B000000);
    let rowb = kv_row(hd);
    let (qsb, psb, wsb) = (k.r(), k.r(), k.r());
    em!(k, "mov.u32 {qsb}, qs");
    em!(k, "mov.u32 {psb}, ps");
    em!(k, "mov.u32 {wsb}, ws");
    // q de las g cabezas -> compartida (escalado)
    for i in (0..g * hd).step_by(128) {
        let skip = k.l();
        let ii = k.r();
        em!(k, "add.u32 {ii}, {tid}, {i}");
        let pd = k.p();
        em!(k, "setp.ge.u32 {pd}, {ii}, {}", g * hd);
        em!(k, "@{pd} bra {skip}");
        let gi = k.r();
        em!(k, "mad.lo.u32 {gi}, {t}, {qd}, {ii}");
        em!(k, "mad.lo.u32 {gi}, {kvh}, {}, {gi}", g * hd);
        let ga = k.addr(&q, &gi, 4);
        let v = k.f();
        em!(k, "ld.global.f32 {v}, [{ga}]");
        em!(k, "mul.f32 {v}, {v}, {}", fimm(s.scale));
        let so = k.r();
        em!(k, "shl.b32 {so}, {ii}, 2");
        em!(k, "add.u32 {so}, {so}, {qsb}");
        em!(k, "st.shared.f32 [{so}], {v}");
        k.place(&skip);
    }
    em!(k, "bar.sync 0");
    let kvrow = k.r();
    em!(k, "mul.lo.u32 {kvrow}, {kvh}, {kstr}");
    em!(k, "sub.u32 {kvrow}, {kvrow}, {kbase}");
    let m: Vec<String> = (0..g).map(|_| k.fconst(-1e30)).collect();
    let l: Vec<String> = (0..g).map(|_| k.fconst(0.0)).collect();
    let o: Vec<Vec<String>> = (0..g).map(|_| (0..e_n).map(|_| k.fconst(0.0)).collect()).collect();
    let le = k.r();
    em!(k, "mul.lo.u32 {le}, {lane}, {e_n}");
    let pwb = k.r();
    em!(k, "mad.lo.u32 {pwb}, {warp}, {}, {psb}", g * 32 * 4);
    let pwl = k.r();
    em!(k, "mad.lo.u32 {pwl}, {lane}, 4, {pwb}");
    // mosaicos de 32 claves repartidos entre los 4 warps
    let tb = k.r();
    em!(k, "mad.lo.u32 {tb}, {warp}, 32, {lo}");
    let lp = k.l();
    let dn = k.l();
    k.place(&lp);
    let pt = k.p();
    em!(k, "setp.gt.u32 {pt}, {tb}, {hi}");
    em!(k, "@{pt} bra {dn}");
    let key = k.r();
    em!(k, "add.u32 {key}, {tb}, {lane}");
    let kcl = k.r();
    em!(k, "min.u32 {kcl}, {key}, {hi}");
    let row = k.r();
    em!(k, "add.u32 {row}, {kvrow}, {kcl}");
    let ka = k.addr(&kc, &row, rowb);
    let sc: Vec<String> = (0..g).map(|_| k.fconst(0.0)).collect();
    for d0 in (0..hd).step_by(32) {
        // bloque de 32: 2 lecturas de 16 int8 y su escala
        let dh = k.h();
        em!(k, "ld.global.nc.b16 {dh}, [{ka}+{}]", hd + 2 * (d0 / 32));
        let dsc = k.f16_to_f32(&dh);
        for d16 in (0..32).step_by(16) {
            let w: Vec<String> = (0..4).map(|_| k.r()).collect();
            em!(k, "ld.global.nc.v4.u32 {{{}, {}, {}, {}}}, [{ka}+{}]", w[0], w[1], w[2], w[3], d0 + d16);
            let mut kf = vec![];
            for x in &w {
                kf.extend(i8x4_f32(&mut k, x, &magic, &dsc));
            }
            for gi in 0..g {
                for q4 in 0..4 {
                    let qv: Vec<String> = (0..4).map(|_| k.f()).collect();
                    em!(k, "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{qsb}+{}]", qv[0], qv[1], qv[2], qv[3], (gi * hd + d0 + d16 + 4 * q4) * 4);
                    for e in 0..4 {
                        em!(k, "fma.rn.f32 {}, {}, {}, {}", sc[gi], qv[e], kf[4 * q4 + e], sc[gi]);
                    }
                }
            }
        }
    }
    let pv = k.p();
    em!(k, "setp.le.u32 {pv}, {key}, {hi}");
    let mut scl = vec![];
    for gi in 0..g {
        let mut sv = sc[gi].clone();
        if s.softcap > 0.0 {
            let z = k.f();
            em!(k, "mul.f32 {z}, {sv}, {}", fimm(1.0 / s.softcap));
            let th = k.tanh(&z);
            let n = k.f();
            em!(k, "mul.f32 {n}, {th}, {}", fimm(s.softcap));
            sv = n;
        }
        let sm = k.f();
        em!(k, "selp.f32 {sm}, {sv}, 0fFF800000, {pv}");
        let tmax = k.warp_bfly(&sm, "max");
        let mn = k.f();
        em!(k, "max.f32 {mn}, {}, {tmax}", m[gi]);
        let dm = k.f();
        em!(k, "sub.f32 {dm}, {}, {mn}", m[gi]);
        let sc_ = k.exp(&dm);
        em!(k, "mov.f32 {}, {mn}", m[gi]);
        let ds = k.f();
        em!(k, "sub.f32 {ds}, {sv}, {mn}");
        let ex = k.exp(&ds);
        let pp = k.f();
        em!(k, "selp.f32 {pp}, {ex}, 0f00000000, {pv}");
        em!(k, "fma.rn.f32 {}, {}, {sc_}, {pp}", l[gi], l[gi]);
        em!(k, "st.shared.f32 [{pwl}+{}], {pp}", gi * 128);
        scl.push(sc_);
    }
    for gi in 0..g {
        for e in 0..e_n {
            em!(k, "mul.f32 {}, {}, {}", o[gi][e], o[gi][e], scl[gi]);
        }
    }
    em!(k, "bar.warp.sync 0xffffffff");
    // V: 32 claves del mosaico (filas fuera de rango tienen p = 0; se leen acotadas)
    for kk0 in (0..32).step_by(4) {
        let mut vv: Vec<Vec<String>> = vec![];
        for kk in kk0..kk0 + 4 {
            let kx = k.r();
            em!(k, "add.u32 {kx}, {tb}, {kk}");
            em!(k, "min.u32 {kx}, {kx}, {hi}");
            em!(k, "add.u32 {kx}, {kx}, {kvrow}");
            let rowa = k.addr(&vc, &kx, rowb);
            vv.push(load_v8(&mut k, &rowa, &le, hd, &magic));
        }
        let pr: Vec<Vec<String>> = (0..g)
            .map(|gi| {
                let v: Vec<String> = (0..4).map(|_| k.f()).collect();
                em!(k, "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{pwb}+{}]", v[0], v[1], v[2], v[3], (gi * 32 + kk0) * 4);
                v
            })
            .collect();
        for j in 0..4 {
            let vf = vv[j].clone();
            for gi in 0..g {
                for e in 0..e_n {
                    em!(k, "fma.rn.f32 {}, {}, {}, {}", o[gi][e], pr[gi][j], vf[e], o[gi][e]);
                }
            }
        }
    }
    em!(k, "bar.warp.sync 0xffffffff");
    em!(k, "add.u32 {tb}, {tb}, 128");
    em!(k, "bra.uni {lp}");
    k.place(&dn);
    // combinar los 4 warps: cada uno deja (O, m, l) en compartida
    let pl0 = k.p();
    em!(k, "setp.eq.u32 {pl0}, {lane}, 0");
    for gi in 0..g {
        let lt = k.warp_bfly(&l[gi], "add");
        let wb = k.r();
        em!(k, "mad.lo.u32 {wb}, {warp}, {}, {gi}", g);
        em!(k, "mul.lo.u32 {wb}, {wb}, {}", np2 * 4);
        em!(k, "add.u32 {wb}, {wb}, {wsb}");
        let we = k.r();
        em!(k, "mad.lo.u32 {we}, {le}, 4, {wb}");
        for e in 0..e_n {
            em!(k, "st.shared.f32 [{we}+{}], {}", e * 4, o[gi][e]);
        }
        em!(k, "@{pl0} st.shared.f32 [{wb}+{}], {}", hd * 4, m[gi]);
        em!(k, "@{pl0} st.shared.f32 [{wb}+{}], {lt}", (hd + 1) * 4);
    }
    em!(k, "bar.sync 0");
    // hilo -> (cabeza gi, dimension d); escribe la parte de este bloque
    for i in (0..g * hd).step_by(128) {
        let skip = k.l();
        let ii = k.r();
        em!(k, "add.u32 {ii}, {tid}, {i}");
        let pd = k.p();
        em!(k, "setp.ge.u32 {pd}, {ii}, {}", g * hd);
        em!(k, "@{pd} bra {skip}");
        let gi = k.r();
        em!(k, "div.u32 {gi}, {ii}, {hd}");
        let d = k.r();
        em!(k, "rem.u32 {d}, {ii}, {hd}");
        let mut ms = vec![];
        let mut ls = vec![];
        let mut os = vec![];
        for w in 0..4 {
            let wb = k.r();
            em!(k, "add.u32 {wb}, {gi}, {}", w * g);
            em!(k, "mul.lo.u32 {wb}, {wb}, {}", np2 * 4);
            em!(k, "add.u32 {wb}, {wb}, {wsb}");
            let (mv, lv, ov) = (k.f(), k.f(), k.f());
            em!(k, "ld.shared.f32 {mv}, [{wb}+{}]", hd * 4);
            em!(k, "ld.shared.f32 {lv}, [{wb}+{}]", (hd + 1) * 4);
            let d4 = k.r();
            em!(k, "shl.b32 {d4}, {d}, 2");
            em!(k, "add.u32 {d4}, {d4}, {wb}");
            em!(k, "ld.shared.f32 {ov}, [{d4}]");
            ms.push(mv);
            ls.push(lv);
            os.push(ov);
        }
        let mm = k.f();
        em!(k, "max.f32 {mm}, {}, {}", ms[0], ms[1]);
        em!(k, "max.f32 {mm}, {mm}, {}", ms[2]);
        em!(k, "max.f32 {mm}, {mm}, {}", ms[3]);
        let (lt, ot) = (k.fconst(0.0), k.fconst(0.0));
        for w in 0..4 {
            let dd = k.f();
            em!(k, "sub.f32 {dd}, {}, {mm}", ms[w]);
            let e = k.exp(&dd);
            em!(k, "fma.rn.f32 {lt}, {}, {e}, {lt}", ls[w]);
            em!(k, "fma.rn.f32 {ot}, {}, {e}, {ot}", os[w]);
        }
        // parts[((t*n_head + h)*nsplit + sp)*(hd+2)]
        let h = k.r();
        em!(k, "mad.lo.u32 {h}, {kvh}, {g}, {gi}");
        let pi = k.r();
        em!(k, "mad.lo.u32 {pi}, {t}, {}, {h}", s.n_head);
        em!(k, "mad.lo.u32 {pi}, {pi}, {nsplit}, {sp}");
        em!(k, "mul.lo.u32 {pi}, {pi}, {np2}");
        let pa = k.addr(&parts, &pi, 4);
        let da = k.addr(&pa, &d, 4);
        em!(k, "st.global.f32 [{da}], {ot}");
        let p0 = k.p();
        em!(k, "setp.eq.u32 {p0}, {d}, 0");
        em!(k, "@{p0} st.global.f32 [{pa}+{}], {mm}", hd * 4);
        em!(k, "@{p0} st.global.f32 [{pa}+{}], {lt}", (hd + 1) * 4);
        k.place(&skip);
    }
    k.finish()
}

/// Combina los estados parciales de atencion (partes de la GPU y, si existe,
/// la parte calculada por la CPU sobre la cache KV en RAM). grid (n_head, b), hd hilos.
pub fn attn_merge(name: &str, s: &AttnSpec) -> String {
    let mut k = K::new(name);
    for p in ["parts", "hpart", "out"] {
        k.param(p, "u64");
    }
    k.param("np", "u32");
    let hd = s.hd;
    let np2 = hd + 2;
    let d = k.tid();
    let h = k.ctaid("x");
    let t = k.ctaid("y");
    let (parts, out) = (k.gptr("parts"), k.gptr("out"));
    let hp0 = k.rd();
    em!(k, "ld.param.u64 {hp0}, [hpart]");
    let np = k.pu32("np");
    let ri = k.r();
    em!(k, "mad.lo.u32 {ri}, {t}, {}, {h}", s.n_head);
    let base = k.r();
    em!(k, "mul.lo.u32 {base}, {ri}, {np}");
    // maximo de todas las partes
    let mm = k.fconst(-1e30);
    let i = k.r();
    let lp = k.l();
    let dn = k.l();
    em!(k, "mov.u32 {i}, 0");
    k.place(&lp);
    let pd = k.p();
    em!(k, "setp.ge.u32 {pd}, {i}, {np}");
    em!(k, "@{pd} bra {dn}");
    let pi = k.r();
    em!(k, "add.u32 {pi}, {base}, {i}");
    em!(k, "mul.lo.u32 {pi}, {pi}, {np2}");
    let pa = k.addr(&parts, &pi, 4);
    let mv = k.f();
    em!(k, "ld.global.f32 {mv}, [{pa}+{}]", hd * 4);
    em!(k, "max.f32 {mm}, {mm}, {mv}");
    em!(k, "add.u32 {i}, {i}, 1");
    em!(k, "bra.uni {lp}");
    k.place(&dn);
    let has_h = k.p();
    em!(k, "setp.ne.u64 {has_h}, {hp0}, 0");
    let hrow = k.r();
    em!(k, "mul.lo.u32 {hrow}, {ri}, {np2}");
    let hp = k.rd();
    em!(k, "cvta.to.global.u64 {hp}, {hp0}");
    let ha = k.addr(&hp, &hrow, 4);
    let hm = k.fconst(-1e30);
    em!(k, "@{has_h} ld.volatile.global.f32 {hm}, [{ha}+{}]", hd * 4);
    em!(k, "max.f32 {mm}, {mm}, {hm}");
    // sumas
    let (lt, ot) = (k.fconst(0.0), k.fconst(0.0));
    em!(k, "mov.u32 {i}, 0");
    let lp2 = k.l();
    let dn2 = k.l();
    k.place(&lp2);
    let pd2 = k.p();
    em!(k, "setp.ge.u32 {pd2}, {i}, {np}");
    em!(k, "@{pd2} bra {dn2}");
    let pi2 = k.r();
    em!(k, "add.u32 {pi2}, {base}, {i}");
    em!(k, "mul.lo.u32 {pi2}, {pi2}, {np2}");
    let pa2 = k.addr(&parts, &pi2, 4);
    let (m2, l2) = (k.f(), k.f());
    em!(k, "ld.global.f32 {m2}, [{pa2}+{}]", hd * 4);
    em!(k, "ld.global.f32 {l2}, [{pa2}+{}]", (hd + 1) * 4);
    let da = k.addr(&pa2, &d, 4);
    let o2 = k.f();
    em!(k, "ld.global.f32 {o2}, [{da}]");
    let dd = k.f();
    em!(k, "sub.f32 {dd}, {m2}, {mm}");
    let e = k.exp(&dd);
    em!(k, "fma.rn.f32 {lt}, {l2}, {e}, {lt}");
    em!(k, "fma.rn.f32 {ot}, {o2}, {e}, {ot}");
    em!(k, "add.u32 {i}, {i}, 1");
    em!(k, "bra.uni {lp2}");
    k.place(&dn2);
    {
        let skip = k.l();
        em!(k, "@!{has_h} bra {skip}");
        let (l3, o3) = (k.f(), k.f());
        em!(k, "ld.volatile.global.f32 {l3}, [{ha}+{}]", (hd + 1) * 4);
        let hd_ = k.addr(&ha, &d, 4);
        em!(k, "ld.volatile.global.f32 {o3}, [{hd_}]");
        let dd = k.f();
        em!(k, "sub.f32 {dd}, {hm}, {mm}");
        let e = k.exp(&dd);
        em!(k, "fma.rn.f32 {lt}, {l3}, {e}, {lt}");
        em!(k, "fma.rn.f32 {ot}, {o3}, {e}, {ot}");
        k.place(&skip);
    }
    let r = k.f();
    em!(k, "div.rn.f32 {r}, {ot}, {lt}");
    let oi = k.r();
    em!(k, "mad.lo.u32 {oi}, {t}, {}, {d}", s.n_head * hd);
    em!(k, "mad.lo.u32 {oi}, {h}, {hd}, {oi}");
    let oa = k.addr(&out, &oi, 4);
    em!(k, "st.global.f32 [{oa}], {r}");
    k.finish()
}

pub fn module(kernels: &[String]) -> String {
    let mut s = String::from(".version 7.0\n.target sm_50\n.address_size 64\n\n");
    for k in kernels {
        s += k;
        s += "\n";
    }
    s
}
