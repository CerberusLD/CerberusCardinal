//! Kernels multi-token: desempaquetan cada bloque de pesos UNA vez y lo
//! multiplican contra hasta 4 tokens a la vez. Para los formatos K la activacion
//! usa Q8_K (una escala por 256 + sumas por 16), lo que permite acumular en
//! enteros todo el super-bloque y convertir a float una sola vez cada 256 valores.
//! Esto es lo que acelera el procesamiento del prompt (prefill).

use crate::quant::{self, ActRow, GType, QK, QK_K};

pub const NT_MAX: usize = 4;

pub struct ActBatch<'a> {
    pub n: usize,
    pub q0: &'a [i8],
    pub d0: &'a [f32],
    pub s0: &'a [i32],
    pub qk: &'a [i8],
    pub dk: &'a [f32],
    pub bk: &'a [i32],
    pub f: &'a [f32],
}

impl<'a> ActBatch<'a> {
    #[inline(always)]
    pub fn row0(&self, t: usize) -> ActRow<'a> {
        let n = self.n;
        let nb = n / QK;
        ActRow { qs: &self.q0[t * n..(t + 1) * n], d: &self.d0[t * nb..(t + 1) * nb], s: &self.s0[t * nb..(t + 1) * nb], f: &self.f[t * n..(t + 1) * n] }
    }
}

/// Cuantiza una fila a Q8_K: escala por 256 y sumas de cada grupo de 16.
pub fn quantize_row_q8k(x: &[f32], qs: &mut [i8], d: &mut [f32], bsums: &mut [i32]) {
    for b in 0..x.len() / QK_K {
        let xb = &x[b * QK_K..(b + 1) * QK_K];
        let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        d[b] = amax / 127.0;
        let qb = &mut qs[b * QK_K..(b + 1) * QK_K];
        for g in 0..16 {
            let mut s = 0i32;
            for j in 0..16 {
                let q = (xb[g * 16 + j] * id).round() as i32;
                qb[g * 16 + j] = q as i8;
                s += q;
            }
            bsums[b * 16 + g] = s;
        }
    }
}

/// ¿Este tipo usa activaciones Q8_K (y por tanto el kernel multi-token K)?
#[inline]
pub fn uses_q8k(ty: GType) -> bool {
    cfg!(all(target_arch = "x86_64", target_feature = "ssse3")) && matches!(ty, GType::Q4_K | GType::Q5_K | GType::Q6_K)
}

/// out[k] = fila · activacion(t0 + k), para k < nt (nt <= 4)
#[inline]
pub fn dot_multi(ty: GType, row: &[u8], ab: &ActBatch, t0: usize, nt: usize, out: &mut [f32; NT_MAX]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
    unsafe {
        macro_rules! disp {
            ($f:ident) => {
                match nt {
                    1 => x86::$f::<1>(row, ab, t0, out),
                    2 => x86::$f::<2>(row, ab, t0, out),
                    3 => x86::$f::<3>(row, ab, t0, out),
                    _ => x86::$f::<4>(row, ab, t0, out),
                }
            };
        }
        match ty {
            GType::Q4_K => return disp!(q4k),
            GType::Q5_K => return disp!(q5k),
            GType::Q6_K => return disp!(q6k),
            GType::Q8_0 => return disp!(q8_0),
            GType::Q4_0 => return disp!(q4_0),
            _ => {}
        }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx", target_feature = "f16c"))]
    unsafe {
        if ty == GType::F16 && ab.n % 8 == 0 {
            match nt {
                1 => f16avx::f16m::<1>(row, ab, t0, out),
                2 => f16avx::f16m::<2>(row, ab, t0, out),
                3 => f16avx::f16m::<3>(row, ab, t0, out),
                _ => f16avx::f16m::<4>(row, ab, t0, out),
            }
            return;
        }
    }
    for k in 0..nt {
        out[k] = quant::vec_dot(ty, row, &ab.row0(t0 + k));
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx", target_feature = "f16c"))]
mod f16avx {
    use super::*;
    use std::arch::x86_64::*;
    /// Pesos F16: se convierten 8 a la vez (F16C) y se reutilizan para NT tokens.
    #[inline(always)]
    pub unsafe fn f16m<const NT: usize>(w: &[u8], ab: &ActBatch, t0: usize, out: &mut [f32; NT_MAX]) {
        let n = ab.n;
        let wp = w.as_ptr();
        let xs: [*const f32; NT] = std::array::from_fn(|k| ab.f.as_ptr().add((t0 + k) * n));
        let mut acc = [_mm256_setzero_ps(); NT];
        let mut i = 0;
        while i < n {
            let wv = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i * 2) as *const __m128i));
            for k in 0..NT {
                acc[k] = _mm256_add_ps(acc[k], _mm256_mul_ps(wv, _mm256_loadu_ps(xs[k].add(i))));
            }
            i += 8;
        }
        for k in 0..NT {
            let v = acc[k];
            let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            let s = _mm_add_ss(s, _mm_movehdup_ps(s));
            out[k] = _mm_cvtss_f32(s);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
mod x86 {
    use super::*;
    use crate::quant::{f16_to_f32, rd16p, scale_min_k4};
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn ld(p: *const u8) -> __m128i {
        _mm_loadu_si128(p as *const __m128i)
    }
    #[inline(always)]
    unsafe fn hsum_i32(v: __m128i) -> i32 {
        let s = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0b01_00_11_10));
        _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01)))
    }
    #[inline(always)]
    unsafe fn hsum_ps(v: __m128) -> f32 {
        let sh = _mm_movehdup_ps(v);
        let s = _mm_add_ps(v, sh);
        let h = _mm_movehl_ps(sh, s);
        _mm_cvtss_f32(_mm_add_ss(s, h))
    }
    #[inline(always)]
    unsafe fn bases<const NT: usize>(q: &[i8], n: usize, t0: usize) -> [*const u8; NT] {
        std::array::from_fn(|k| q.as_ptr().add((t0 + k) * n) as *const u8)
    }

    #[inline(always)]
    pub unsafe fn q4k<const NT: usize>(w: &[u8], ab: &ActBatch, t0: usize, out: &mut [f32; NT_MAX]) {
        let n = ab.n;
        let nsb = n / QK_K;
        let m4 = _mm_set1_epi8(0x0F);
        let yb = bases::<NT>(ab.qk, n, t0);
        let mut acc = [0f32; NT];
        let wp = w.as_ptr();
        for i in 0..nsb {
            let b = wp.add(i * 144);
            let d = f16_to_f32(rd16p(b));
            let dmin = f16_to_f32(rd16p(b.add(2)));
            let scb = std::slice::from_raw_parts(b.add(4), 12);
            let mut sc = [0i16; 8];
            let mut mn = [0i32; 8];
            for j in 0..8 {
                let (s, m) = scale_min_k4(j, scb);
                sc[j] = s as i16;
                mn[j] = m as i32;
            }
            let q = b.add(16);
            let mut si = [_mm_setzero_si128(); NT];
            for j in 0..4 {
                let v0 = ld(q.add(32 * j));
                let v1 = ld(q.add(32 * j + 16));
                let l0 = _mm_and_si128(v0, m4);
                let l1 = _mm_and_si128(v1, m4);
                let h0 = _mm_and_si128(_mm_srli_epi16(v0, 4), m4);
                let h1 = _mm_and_si128(_mm_srli_epi16(v1, 4), m4);
                let sl = _mm_set1_epi16(sc[2 * j]);
                let sh = _mm_set1_epi16(sc[2 * j + 1]);
                for k in 0..NT {
                    let y = yb[k].add(i * QK_K + 64 * j);
                    let p = _mm_add_epi16(_mm_maddubs_epi16(l0, ld(y)), _mm_maddubs_epi16(l1, ld(y.add(16))));
                    let p2 = _mm_add_epi16(_mm_maddubs_epi16(h0, ld(y.add(32))), _mm_maddubs_epi16(h1, ld(y.add(48))));
                    si[k] = _mm_add_epi32(si[k], _mm_add_epi32(_mm_madd_epi16(p, sl), _mm_madd_epi16(p2, sh)));
                }
            }
            for k in 0..NT {
                let t = t0 + k;
                let dy = *ab.dk.get_unchecked(t * nsb + i);
                let bs = ab.bk.as_ptr().add((t * nsb + i) * 16);
                let mut ms = 0i32;
                for j in 0..8 {
                    ms += mn[j] * (*bs.add(2 * j) + *bs.add(2 * j + 1));
                }
                acc[k] += d * dy * hsum_i32(si[k]) as f32 - dmin * dy * ms as f32;
            }
        }
        out[..NT].copy_from_slice(&acc);
    }

    #[inline(always)]
    pub unsafe fn q5k<const NT: usize>(w: &[u8], ab: &ActBatch, t0: usize, out: &mut [f32; NT_MAX]) {
        let n = ab.n;
        let nsb = n / QK_K;
        let m4 = _mm_set1_epi8(0x0F);
        let k10 = _mm_set1_epi8(0x10);
        let yb = bases::<NT>(ab.qk, n, t0);
        let mut acc = [0f32; NT];
        let wp = w.as_ptr();
        for i in 0..nsb {
            let b = wp.add(i * 176);
            let d = f16_to_f32(rd16p(b));
            let dmin = f16_to_f32(rd16p(b.add(2)));
            let scb = std::slice::from_raw_parts(b.add(4), 12);
            let mut sc = [0i16; 8];
            let mut mn = [0i32; 8];
            for j in 0..8 {
                let (s, m) = scale_min_k4(j, scb);
                sc[j] = s as i16;
                mn[j] = m as i32;
            }
            let qh0 = ld(b.add(16));
            let qh1 = ld(b.add(32));
            let q = b.add(48);
            let mut si = [_mm_setzero_si128(); NT];
            for j in 0..4 {
                let v0 = ld(q.add(32 * j));
                let v1 = ld(q.add(32 * j + 16));
                let ml = _mm_set1_epi8((1u8 << (2 * j)) as i8);
                let mh = _mm_set1_epi8((2u8 << (2 * j)) as i8);
                let hb = |h: __m128i, m: __m128i| _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(h, m), m), k10);
                let l0 = _mm_or_si128(_mm_and_si128(v0, m4), hb(qh0, ml));
                let l1 = _mm_or_si128(_mm_and_si128(v1, m4), hb(qh1, ml));
                let h0 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(v0, 4), m4), hb(qh0, mh));
                let h1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(v1, 4), m4), hb(qh1, mh));
                let sl = _mm_set1_epi16(sc[2 * j]);
                let sh = _mm_set1_epi16(sc[2 * j + 1]);
                for k in 0..NT {
                    let y = yb[k].add(i * QK_K + 64 * j);
                    let p = _mm_add_epi16(_mm_maddubs_epi16(l0, ld(y)), _mm_maddubs_epi16(l1, ld(y.add(16))));
                    let p2 = _mm_add_epi16(_mm_maddubs_epi16(h0, ld(y.add(32))), _mm_maddubs_epi16(h1, ld(y.add(48))));
                    si[k] = _mm_add_epi32(si[k], _mm_add_epi32(_mm_madd_epi16(p, sl), _mm_madd_epi16(p2, sh)));
                }
            }
            for k in 0..NT {
                let t = t0 + k;
                let dy = *ab.dk.get_unchecked(t * nsb + i);
                let bs = ab.bk.as_ptr().add((t * nsb + i) * 16);
                let mut ms = 0i32;
                for j in 0..8 {
                    ms += mn[j] * (*bs.add(2 * j) + *bs.add(2 * j + 1));
                }
                acc[k] += d * dy * hsum_i32(si[k]) as f32 - dmin * dy * ms as f32;
            }
        }
        out[..NT].copy_from_slice(&acc);
    }

    #[inline(always)]
    pub unsafe fn q6k<const NT: usize>(w: &[u8], ab: &ActBatch, t0: usize, out: &mut [f32; NT_MAX]) {
        let n = ab.n;
        let nsb = n / QK_K;
        let m4 = _mm_set1_epi8(0x0F);
        let m3 = _mm_set1_epi8(0x03);
        let m30 = _mm_set1_epi8(0x30);
        let mc = _mm_set1_epi8(0x0C);
        let yb = bases::<NT>(ab.qk, n, t0);
        let mut acc = [0f32; NT];
        let wp = w.as_ptr();
        for i in 0..nsb {
            let b = wp.add(i * 210);
            let d = f16_to_f32(rd16p(b.add(208)));
            let scp = b.add(192) as *const i8;
            let mut si = [_mm_setzero_si128(); NT];
            for nh in 0..2 {
                let ql = b.add(64 * nh);
                let qh = b.add(128 + 32 * nh);
                let qh0 = ld(qh);
                let qh1 = ld(qh.add(16));
                let ql0 = ld(ql);
                let ql1 = ld(ql.add(16));
                let ql2 = ld(ql.add(32));
                let ql3 = ld(ql.add(48));
                let g = [
                    (
                        _mm_or_si128(_mm_and_si128(ql0, m4), _mm_slli_epi16(_mm_and_si128(qh0, m3), 4)),
                        _mm_or_si128(_mm_and_si128(ql1, m4), _mm_slli_epi16(_mm_and_si128(qh1, m3), 4)),
                    ),
                    (
                        _mm_or_si128(_mm_and_si128(ql2, m4), _mm_slli_epi16(_mm_and_si128(qh0, mc), 2)),
                        _mm_or_si128(_mm_and_si128(ql3, m4), _mm_slli_epi16(_mm_and_si128(qh1, mc), 2)),
                    ),
                    (
                        _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql0, 4), m4), _mm_and_si128(qh0, m30)),
                        _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql1, 4), m4), _mm_and_si128(qh1, m30)),
                    ),
                    (
                        _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql2, 4), m4), _mm_and_si128(_mm_srli_epi16(qh0, 2), m30)),
                        _mm_or_si128(_mm_and_si128(_mm_srli_epi16(ql3, 4), m4), _mm_and_si128(_mm_srli_epi16(qh1, 2), m30)),
                    ),
                ];
                for (gi, &(qa, qb)) in g.iter().enumerate() {
                    let si_a = _mm_set1_epi16(*scp.add(8 * nh + 2 * gi) as i16);
                    let si_b = _mm_set1_epi16(*scp.add(8 * nh + 2 * gi + 1) as i16);
                    let off = i * QK_K + 128 * nh + 32 * gi;
                    for k in 0..NT {
                        let y = yb[k].add(off);
                        let s = _mm_add_epi32(
                            _mm_madd_epi16(_mm_maddubs_epi16(qa, ld(y)), si_a),
                            _mm_madd_epi16(_mm_maddubs_epi16(qb, ld(y.add(16))), si_b),
                        );
                        si[k] = _mm_add_epi32(si[k], s);
                    }
                }
            }
            for k in 0..NT {
                let t = t0 + k;
                let dy = *ab.dk.get_unchecked(t * nsb + i);
                let bs = ab.bk.as_ptr().add((t * nsb + i) * 16);
                let mut corr = 0i32;
                for m in 0..16 {
                    corr += *scp.add(m) as i32 * *bs.add(m);
                }
                acc[k] += d * dy * (hsum_i32(si[k]) - 32 * corr) as f32;
            }
        }
        out[..NT].copy_from_slice(&acc);
    }

    #[inline(always)]
    pub unsafe fn q8_0<const NT: usize>(w: &[u8], ab: &ActBatch, t0: usize, out: &mut [f32; NT_MAX]) {
        let n = ab.n;
        let nb = n / QK;
        let ones = _mm_set1_epi16(1);
        let yb = bases::<NT>(ab.q0, n, t0);
        let mut acc = [_mm_setzero_ps(); NT];
        let wp = w.as_ptr();
        for i in 0..nb {
            let b = wp.add(i * 34);
            let dw = f16_to_f32(rd16p(b));
            let x0 = ld(b.add(2));
            let x1 = ld(b.add(18));
            let a0 = _mm_sign_epi8(x0, x0);
            let a1 = _mm_sign_epi8(x1, x1);
            for k in 0..NT {
                let y = yb[k].add(i * 32);
                // int8*int8 puede llegar a 32512 por par: ensanchar a 32 bits antes de sumar
                let s = _mm_add_epi32(
                    _mm_madd_epi16(_mm_maddubs_epi16(a0, _mm_sign_epi8(ld(y), x0)), ones),
                    _mm_madd_epi16(_mm_maddubs_epi16(a1, _mm_sign_epi8(ld(y.add(16)), x1)), ones),
                );
                let dd = dw * *ab.d0.get_unchecked((t0 + k) * nb + i);
                acc[k] = _mm_add_ps(acc[k], _mm_mul_ps(_mm_cvtepi32_ps(s), _mm_set1_ps(dd)));
            }
        }
        for k in 0..NT {
            out[k] = hsum_ps(acc[k]);
        }
    }

    #[inline(always)]
    pub unsafe fn q4_0<const NT: usize>(w: &[u8], ab: &ActBatch, t0: usize, out: &mut [f32; NT_MAX]) {
        let n = ab.n;
        let nb = n / QK;
        let ones = _mm_set1_epi16(1);
        let m4 = _mm_set1_epi8(0x0F);
        let yb = bases::<NT>(ab.q0, n, t0);
        let mut acc = [_mm_setzero_ps(); NT];
        let mut corr = [0f32; NT];
        let wp = w.as_ptr();
        for i in 0..nb {
            let b = wp.add(i * 18);
            let dw = f16_to_f32(rd16p(b));
            let v = ld(b.add(2));
            let lo = _mm_and_si128(v, m4);
            let hi = _mm_and_si128(_mm_srli_epi16(v, 4), m4);
            for k in 0..NT {
                let y = yb[k].add(i * 32);
                let p = _mm_add_epi16(_mm_maddubs_epi16(lo, ld(y)), _mm_maddubs_epi16(hi, ld(y.add(16))));
                let s = _mm_madd_epi16(p, ones);
                let idx = (t0 + k) * nb + i;
                let dd = dw * *ab.d0.get_unchecked(idx);
                acc[k] = _mm_add_ps(acc[k], _mm_mul_ps(_mm_cvtepi32_ps(s), _mm_set1_ps(dd)));
                corr[k] += dd * *ab.s0.get_unchecked(idx) as f32;
            }
        }
        for k in 0..NT {
            out[k] = hsum_ps(acc[k]) - 8.0 * corr[k];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{dequant_row, f32_to_f16, quantize_row_q8};

    #[test]
    fn multi_matches_float() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let n = 512;
        let nt = 4;
        let x: Vec<f32> = (0..n * nt).map(|_| (rnd() % 2000) as f32 / 1000.0 - 1.0).collect();
        let mut q0 = vec![0i8; n * nt];
        let mut d0 = vec![0f32; n * nt / 32];
        let mut s0 = vec![0i32; n * nt / 32];
        let mut qk = vec![0i8; n * nt];
        let mut dk = vec![0f32; n * nt / 256];
        let mut bk = vec![0i32; n * nt / 16];
        for t in 0..nt {
            quantize_row_q8(&x[t * n..(t + 1) * n], &mut q0[t * n..(t + 1) * n], &mut d0[t * n / 32..(t + 1) * n / 32], &mut s0[t * n / 32..(t + 1) * n / 32]);
            quantize_row_q8k(&x[t * n..(t + 1) * n], &mut qk[t * n..(t + 1) * n], &mut dk[t * n / 256..(t + 1) * n / 256], &mut bk[t * n / 16..(t + 1) * n / 16]);
        }
        let ab = ActBatch { n, q0: &q0, d0: &d0, s0: &s0, qk: &qk, dk: &dk, bk: &bk, f: &x };
        for ty in [GType::Q4_K, GType::Q5_K, GType::Q6_K, GType::Q8_0, GType::Q4_0] {
            for _ in 0..10 {
                let mut w: Vec<u8> = (0..ty.row_bytes(n)).map(|_| rnd() as u8).collect();
                let bb = ty.block_bytes();
                for blk in 0..n / ty.block() {
                    let o = blk * bb + if ty == GType::Q6_K { 208 } else { 0 };
                    let h = f32_to_f16(0.01 + (rnd() % 100) as f32 / 5000.0).to_le_bytes();
                    w[o] = h[0];
                    w[o + 1] = h[1];
                    if matches!(ty, GType::Q4_K | GType::Q5_K) {
                        w[o + 2] = h[0];
                        w[o + 3] = h[1];
                    }
                }
                let mut wf = vec![0f32; n];
                dequant_row(ty, &w, &mut wf);
                for cnt in 1..=nt {
                    let mut out = [0f32; NT_MAX];
                    dot_multi(ty, &w, &ab, 0, cnt, &mut out);
                    for k in 0..cnt {
                        let xr = &x[k * n..(k + 1) * n];
                        let exact: f32 = wf.iter().zip(xr).map(|(a, b)| a * b).sum();
                        let mag: f32 = wf.iter().zip(xr).map(|(a, b)| (a * b).abs()).sum();
                        assert!((exact - out[k]).abs() < 0.01 * (1.0 + mag), "{ty:?} nt={cnt} k={k}: exact={exact} got={}", out[k]);
                    }
                }
            }
        }
    }
}

/// Microbenchmark de un solo hilo: matriz sintetica rows x cols contra `b` tokens.
pub fn microbench(ty: GType, rows: usize, cols: usize, b: usize, rows_chunk: usize) -> f64 {
    let mut w: Vec<u8> = (0..ty.row_bytes(cols) * rows).map(|i| (i * 2654435761usize >> 7) as u8).collect();
    let bb = ty.block_bytes();
    for blk in 0..w.len() / bb {
        let o = blk * bb + if ty == GType::Q6_K { 208 } else { 0 };
        w[o] = 0x00;
        w[o + 1] = 0x20;
    }
    let x: Vec<f32> = (0..cols * b).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
    let mut q0 = vec![0i8; cols * b];
    let mut d0 = vec![0f32; cols * b / 32];
    let mut s0 = vec![0i32; cols * b / 32];
    let mut qk = vec![0i8; cols * b];
    let mut dk = vec![0f32; cols * b / 256];
    let mut bk = vec![0i32; cols * b / 16];
    for t in 0..b {
        let r = t * cols..(t + 1) * cols;
        quant::quantize_row_q8(&x[r.clone()], &mut q0[r.clone()], &mut d0[t * cols / 32..(t + 1) * cols / 32], &mut s0[t * cols / 32..(t + 1) * cols / 32]);
        quantize_row_q8k(&x[r.clone()], &mut qk[r], &mut dk[t * cols / 256..(t + 1) * cols / 256], &mut bk[t * cols / 16..(t + 1) * cols / 16]);
    }
    let ab = ActBatch { n: cols, q0: &q0, d0: &d0, s0: &s0, qk: &qk, dk: &dk, bk: &bk, f: &x };
    let rb = ty.row_bytes(cols);
    let mut out = vec![0f32; rows * b];
    let t0 = std::time::Instant::now();
    let reps = 3;
    for _ in 0..reps {
        let mut r0 = 0;
        while r0 < rows {
            let r1 = (r0 + rows_chunk).min(rows);
            let mut t = 0;
            while t < b {
                let nt = (b - t).min(NT_MAX);
                for r in r0..r1 {
                    let mut o = [0f32; NT_MAX];
                    dot_multi(ty, &w[r * rb..(r + 1) * rb], &ab, t, nt, &mut o);
                    for k in 0..nt {
                        out[(t + k) * rows + r] = o[k];
                    }
                }
                t += nt;
            }
            r0 = r1;
        }
    }
    let dt = t0.elapsed().as_secs_f64() / reps as f64;
    std::hint::black_box(&out);
    (rows * cols * b) as f64 / dt / 1e9
}
