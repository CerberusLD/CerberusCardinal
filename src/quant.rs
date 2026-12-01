//! Formatos de cuantizacion GGML y kernels de producto punto.
//!
//! Estrategia: la activacion (vector de entrada) se cuantiza UNA vez por matmul a
//! bloques Q8 de 32 elementos (escala f32 + suma de enteros). Luego cada fila de
//! pesos cuantizados se multiplica en aritmetica entera con SIMD (SSSE3
//! `maddubs`), lo que mueve 4-8x menos memoria que f32. En inferencia de un token
//! el cuello de botella es el ancho de banda de RAM, asi que esto es lo que manda.

#[cfg(target_arch = "x86_64")]
#[allow(unused_imports)]
use std::arch::x86_64::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(non_camel_case_types)]
pub enum GType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q4_K,
    Q5_K,
    Q6_K,
}

pub const QK: usize = 32; // bloque de activacion
pub const QK_K: usize = 256;

impl GType {
    pub fn from_id(id: u32) -> Option<GType> {
        Some(match id {
            0 => GType::F32,
            1 => GType::F16,
            2 => GType::Q4_0,
            3 => GType::Q4_1,
            6 => GType::Q5_0,
            7 => GType::Q5_1,
            8 => GType::Q8_0,
            12 => GType::Q4_K,
            13 => GType::Q5_K,
            14 => GType::Q6_K,
            30 => GType::BF16,
            _ => return None,
        })
    }
    pub fn block(self) -> usize {
        match self {
            GType::F32 | GType::F16 | GType::BF16 => 1,
            GType::Q4_0 | GType::Q4_1 | GType::Q5_0 | GType::Q5_1 | GType::Q8_0 => 32,
            GType::Q4_K | GType::Q5_K | GType::Q6_K => 256,
        }
    }
    pub fn block_bytes(self) -> usize {
        match self {
            GType::F32 => 4,
            GType::F16 | GType::BF16 => 2,
            GType::Q4_0 => 18,
            GType::Q4_1 => 20,
            GType::Q5_0 => 22,
            GType::Q5_1 => 24,
            GType::Q8_0 => 34,
            GType::Q4_K => 144,
            GType::Q5_K => 176,
            GType::Q6_K => 210,
        }
    }
    pub fn row_bytes(self, n: usize) -> usize {
        n / self.block() * self.block_bytes()
    }
    pub fn is_float(self) -> bool {
        matches!(self, GType::F32 | GType::F16 | GType::BF16)
    }
    pub fn name(self) -> &'static str {
        match self {
            GType::F32 => "F32",
            GType::F16 => "F16",
            GType::BF16 => "BF16",
            GType::Q4_0 => "Q4_0",
            GType::Q4_1 => "Q4_1",
            GType::Q5_0 => "Q5_0",
            GType::Q5_1 => "Q5_1",
            GType::Q8_0 => "Q8_0",
            GType::Q4_K => "Q4_K",
            GType::Q5_K => "Q5_K",
            GType::Q6_K => "Q6_K",
        }
    }
}

pub fn type_name_id(id: u32) -> String {
    match GType::from_id(id) {
        Some(t) => t.name().to_string(),
        None => match id {
            10 => "Q2_K".into(),
            11 => "Q3_K".into(),
            15 => "Q8_K".into(),
            16..=23 => format!("IQ*({id})"),
            _ => format!("tipo#{id}"),
        },
    }
}

// ---------------------------------------------------------------- f16 ----

#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut e: u32 = 113;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[inline]
pub fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let mant = x & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let mut r = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        if rem > half || (rem == half && (r & 1) == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut r = ((e as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (r & 1) == 1) {
        r += 1;
    }
    sign | r as u16
}

#[inline(always)]
fn rd16(p: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([p[o], p[o + 1]])
}

#[inline(always)]
pub(crate) unsafe fn rd16p(p: *const u8) -> u16 {
    u16::from_le_bytes([*p, *p.add(1)])
}

#[inline(always)]
fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

#[inline(always)]
pub(crate) fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

// ------------------------------------------------------- dequantizacion ----

/// Decuantiza una fila completa de `out.len()` elementos.
pub fn dequant_row(ty: GType, src: &[u8], out: &mut [f32]) {
    let n = out.len();
    match ty {
        GType::F32 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f32::from_le_bytes(src[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        GType::F16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f16_to_f32(rd16(src, i * 2));
            }
        }
        GType::BF16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = bf16_to_f32(rd16(src, i * 2));
            }
        }
        _ => {
            let bb = ty.block_bytes();
            let bs = ty.block();
            for b in 0..n / bs {
                dequant_block(ty, &src[b * bb..(b + 1) * bb], &mut out[b * bs..(b + 1) * bs]);
            }
        }
    }
}

pub fn dequant_block(ty: GType, b: &[u8], y: &mut [f32]) {
    match ty {
        GType::Q4_0 => {
            let d = f16_to_f32(rd16(b, 0));
            for j in 0..16 {
                let q = b[2 + j];
                y[j] = ((q & 0xF) as i32 - 8) as f32 * d;
                y[j + 16] = ((q >> 4) as i32 - 8) as f32 * d;
            }
        }
        GType::Q4_1 => {
            let d = f16_to_f32(rd16(b, 0));
            let m = f16_to_f32(rd16(b, 2));
            for j in 0..16 {
                let q = b[4 + j];
                y[j] = (q & 0xF) as f32 * d + m;
                y[j + 16] = (q >> 4) as f32 * d + m;
            }
        }
        GType::Q5_0 => {
            let d = f16_to_f32(rd16(b, 0));
            let qh = u32::from_le_bytes(b[2..6].try_into().unwrap());
            for j in 0..16 {
                let xh0 = ((qh >> j) << 4) & 0x10;
                let xh1 = (qh >> (j + 12)) & 0x10;
                let q = b[6 + j] as u32;
                y[j] = (((q & 0xF) | xh0) as i32 - 16) as f32 * d;
                y[j + 16] = (((q >> 4) | xh1) as i32 - 16) as f32 * d;
            }
        }
        GType::Q5_1 => {
            let d = f16_to_f32(rd16(b, 0));
            let m = f16_to_f32(rd16(b, 2));
            let qh = u32::from_le_bytes(b[4..8].try_into().unwrap());
            for j in 0..16 {
                let xh0 = ((qh >> j) << 4) & 0x10;
                let xh1 = (qh >> (j + 12)) & 0x10;
                let q = b[8 + j] as u32;
                y[j] = ((q & 0xF) | xh0) as f32 * d + m;
                y[j + 16] = ((q >> 4) | xh1) as f32 * d + m;
            }
        }
        GType::Q8_0 => {
            let d = f16_to_f32(rd16(b, 0));
            for j in 0..32 {
                y[j] = (b[2 + j] as i8) as f32 * d;
            }
        }
        GType::Q4_K => {
            let d = f16_to_f32(rd16(b, 0));
            let dmin = f16_to_f32(rd16(b, 2));
            let sc = &b[4..16];
            let q = &b[16..144];
            for j in 0..4 {
                let (s1, m1) = scale_min_k4(2 * j, sc);
                let (s2, m2) = scale_min_k4(2 * j + 1, sc);
                let (d1, mm1) = (d * s1 as f32, dmin * m1 as f32);
                let (d2, mm2) = (d * s2 as f32, dmin * m2 as f32);
                for l in 0..32 {
                    let v = q[32 * j + l];
                    y[64 * j + l] = d1 * (v & 0xF) as f32 - mm1;
                    y[64 * j + 32 + l] = d2 * (v >> 4) as f32 - mm2;
                }
            }
        }
        GType::Q5_K => {
            let d = f16_to_f32(rd16(b, 0));
            let dmin = f16_to_f32(rd16(b, 2));
            let sc = &b[4..16];
            let qh = &b[16..48];
            let ql = &b[48..176];
            for j in 0..4 {
                let (s1, m1) = scale_min_k4(2 * j, sc);
                let (s2, m2) = scale_min_k4(2 * j + 1, sc);
                let (d1, mm1) = (d * s1 as f32, dmin * m1 as f32);
                let (d2, mm2) = (d * s2 as f32, dmin * m2 as f32);
                let u1 = 1u8 << (2 * j);
                let u2 = 2u8 << (2 * j);
                for l in 0..32 {
                    let v = ql[32 * j + l];
                    let h1 = if qh[l] & u1 != 0 { 16 } else { 0 };
                    let h2 = if qh[l] & u2 != 0 { 16 } else { 0 };
                    y[64 * j + l] = d1 * ((v & 0xF) + h1) as f32 - mm1;
                    y[64 * j + 32 + l] = d2 * ((v >> 4) + h2) as f32 - mm2;
                }
            }
        }
        GType::Q6_K => {
            let d = f16_to_f32(rd16(b, 208));
            for n in 0..2 {
                let ql = &b[64 * n..64 * n + 64];
                let qh = &b[128 + 32 * n..128 + 32 * n + 32];
                let sc = &b[192 + 8 * n..192 + 8 * n + 8];
                let yo = &mut y[128 * n..128 * n + 128];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                    let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                    yo[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                    yo[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                    yo[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                    yo[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                }
            }
        }
        GType::F32 | GType::F16 | GType::BF16 => unreachable!(),
    }
}

// ------------------------------------------------------- activaciones ----

/// Activacion cuantizada a Q8 en bloques de 32: `qs` enteros, `d` escala por
/// bloque y `s` suma de enteros del bloque (para terminos de offset/minimo).
pub struct ActRow<'a> {
    pub qs: &'a [i8],
    pub d: &'a [f32],
    pub s: &'a [i32],
    pub f: &'a [f32],
}

pub fn quantize_row_q8(x: &[f32], qs: &mut [i8], d: &mut [f32], s: &mut [i32]) {
    let nb = x.len() / QK;
    for b in 0..nb {
        let xb = &x[b * QK..(b + 1) * QK];
        let mut amax = 0f32;
        for &v in xb {
            amax = amax.max(v.abs());
        }
        let dd = amax / 127.0;
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let mut sum = 0i32;
        let qb = &mut qs[b * QK..(b + 1) * QK];
        for j in 0..QK {
            let q = (xb[j] * id).round() as i32;
            qb[j] = q as i8;
            sum += q;
        }
        d[b] = dd;
        s[b] = sum;
    }
}

// ------------------------------------------------- producto punto: API ----

/// Producto punto de una fila de pesos (tipo `ty`) con una activacion.
#[inline]
pub fn vec_dot(ty: GType, w: &[u8], a: &ActRow) -> f32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
    unsafe {
        match ty {
            GType::Q4_0 => return simd::dot_q4_0(w, a),
            GType::Q4_1 => return simd::dot_q4_1(w, a),
            GType::Q5_0 => return simd::dot_q5_0(w, a),
            GType::Q5_1 => return simd::dot_q5_1(w, a),
            GType::Q8_0 => return simd::dot_q8_0(w, a),
            GType::Q4_K => return simd::dot_q4_k(w, a),
            GType::Q5_K => return simd::dot_q5_k(w, a),
            GType::Q6_K => return simd::dot_q6_k(w, a),
            _ => {}
        }
    }
    match ty {
        GType::F32 => dot_f32_bytes(w, a.f),
        GType::F16 => dot_f16_f32(w, a.f),
        GType::BF16 => {
            let mut s = 0f32;
            for (i, &x) in a.f.iter().enumerate() {
                s += bf16_to_f32(rd16(w, i * 2)) * x;
            }
            s
        }
        _ => dot_generic(ty, w, a),
    }
}

/// Referencia escalar: decuantiza bloque a bloque y multiplica contra la
/// activacion Q8 decuantizada. Se usa como respaldo y en las pruebas.
pub fn dot_generic(ty: GType, w: &[u8], a: &ActRow) -> f32 {
    let bs = ty.block();
    let bb = ty.block_bytes();
    let n = a.qs.len();
    let mut tmp = [0f32; QK_K];
    let mut sum = 0f32;
    for b in 0..n / bs {
        dequant_block(ty, &w[b * bb..(b + 1) * bb], &mut tmp[..bs]);
        for j in 0..bs {
            let i = b * bs + j;
            sum += tmp[j] * a.qs[i] as f32 * a.d[i / QK];
        }
    }
    sum
}

pub fn dot_f32_bytes(w: &[u8], x: &[f32]) -> f32 {
    let wf = unsafe { std::slice::from_raw_parts(w.as_ptr() as *const f32, x.len()) };
    if (w.as_ptr() as usize) % 4 == 0 {
        dot_f32(wf, x)
    } else {
        let mut s = 0f32;
        for (i, &v) in x.iter().enumerate() {
            s += f32::from_le_bytes(w[i * 4..i * 4 + 4].try_into().unwrap()) * v;
        }
        s
    }
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx"))]
    unsafe {
        let n = a.len().min(b.len());
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 16 <= n {
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(a.as_ptr().add(i)), _mm256_loadu_ps(b.as_ptr().add(i))));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_loadu_ps(a.as_ptr().add(i + 8)), _mm256_loadu_ps(b.as_ptr().add(i + 8))));
            i += 16;
        }
        let mut s = hsum256(_mm256_add_ps(acc0, acc1));
        while i < n {
            s += a[i] * b[i];
            i += 1;
        }
        return s;
    }
    #[allow(unreachable_code)]
    {
        let mut s = [0f32; 8];
        let n = a.len().min(b.len());
        let mut i = 0;
        while i + 8 <= n {
            for k in 0..8 {
                s[k] += a[i + k] * b[i + k];
            }
            i += 8;
        }
        let mut t: f32 = s.iter().sum();
        while i < n {
            t += a[i] * b[i];
            i += 1;
        }
        t
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx"))]
#[inline(always)]
unsafe fn hsum256(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    let sh = _mm_movehdup_ps(s);
    let s2 = _mm_add_ps(s, sh);
    let h = _mm_movehl_ps(sh, s2);
    _mm_cvtss_f32(_mm_add_ss(s2, h))
}

/// Producto punto de un vector f16 (bytes) con f32.
#[inline]
pub fn dot_f16_f32(w: &[u8], x: &[f32]) -> f32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx", target_feature = "f16c"))]
    unsafe {
        let n = x.len();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0;
        let wp = w.as_ptr();
        while i + 16 <= n {
            let w0 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i * 2) as *const __m128i));
            let w1 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i * 2 + 16) as *const __m128i));
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(w0, _mm256_loadu_ps(x.as_ptr().add(i))));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(w1, _mm256_loadu_ps(x.as_ptr().add(i + 8))));
            i += 16;
        }
        let mut s = hsum256(_mm256_add_ps(acc0, acc1));
        while i < n {
            s += f16_to_f32(rd16(w, i * 2)) * x[i];
            i += 1;
        }
        return s;
    }
    #[allow(unreachable_code)]
    {
        let mut s = 0f32;
        for (i, &v) in x.iter().enumerate() {
            s += f16_to_f32(rd16(w, i * 2)) * v;
        }
        s
    }
}

/// Producto punto entre q (f32) y una fila K almacenada en f16 (cache KV).
#[inline]
#[allow(dead_code)]
pub fn dot_f32_f16(q: &[f32], k: &[u16]) -> f32 {
    let kb = unsafe { std::slice::from_raw_parts(k.as_ptr() as *const u8, k.len() * 2) };
    dot_f16_f32(kb, q)
}

/// out += a * v (v en f16)
#[inline]
pub fn axpy_f16(out: &mut [f32], a: f32, v: &[u16]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx", target_feature = "f16c"))]
    unsafe {
        let n = out.len();
        let va = _mm256_set1_ps(a);
        let mut i = 0;
        while i + 8 <= n {
            let vv = _mm256_cvtph_ps(_mm_loadu_si128(v.as_ptr().add(i) as *const __m128i));
            let o = _mm256_loadu_ps(out.as_ptr().add(i));
            _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_add_ps(o, _mm256_mul_ps(va, vv)));
            i += 8;
        }
        while i < n {
            out[i] += a * f16_to_f32(v[i]);
            i += 1;
        }
        return;
    }
    #[allow(unreachable_code)]
    for (o, &h) in out.iter_mut().zip(v) {
        *o += a * f16_to_f32(h);
    }
}

/// Convierte una fila f16 -> f32.
#[inline]
pub fn f16_row_to_f32(src: &[u16], dst: &mut [f32]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx", target_feature = "f16c"))]
    unsafe {
        let n = src.len();
        let mut i = 0;
        while i + 8 <= n {
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_cvtph_ps(_mm_loadu_si128(src.as_ptr().add(i) as *const __m128i)));
            i += 8;
        }
        while i < n {
            dst[i] = f16_to_f32(src[i]);
            i += 1;
        }
        return;
    }
    #[allow(unreachable_code)]
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = f16_to_f32(s);
    }
}

/// out[i] = q_i · k para 8 consultas a la vez (8 acumuladores independientes).
#[inline]
pub fn dot8_f32(q: &[&[f32]; 8], k: &[f32], out: &mut [f32; 8]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx"))]
    unsafe {
        let n = k.len();
        if n % 8 == 0 {
            let mut acc = [_mm256_setzero_ps(); 8];
            let mut i = 0;
            while i < n {
                let kv = _mm256_loadu_ps(k.as_ptr().add(i));
                for j in 0..8 {
                    acc[j] = _mm256_add_ps(acc[j], _mm256_mul_ps(_mm256_loadu_ps(q[j].as_ptr().add(i)), kv));
                }
                i += 8;
            }
            for j in 0..8 {
                out[j] = hsum256(acc[j]);
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    for j in 0..8 {
        out[j] = dot_f32(q[j], k);
    }
}

/// v = exp(v - mx) en sitio; devuelve la suma. Exponencial vectorizada (AVX,
/// polinomio de grado 6, error relativo ~2e-7) para el softmax de atencion.
pub fn exp_sub_sum(v: &mut [f32], mx: f32) -> f32 {
    let mut i = 0;
    #[allow(unused_mut, unused_assignments)]
    let mut sum = 0f32;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx"))]
    unsafe {
        let n = v.len();
        let vmx = _mm256_set1_ps(mx);
        let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
        let ln2hi = _mm256_set1_ps(0.693_359_4);
        let ln2lo = _mm256_set1_ps(-2.121_944_4e-4);
        let lo = _mm256_set1_ps(-87.0);
        let c = [1.987_569_1e-4f32, 1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 5.000_000_1e-1];
        let one = _mm256_set1_ps(1.0);
        let mut acc = _mm256_setzero_ps();
        while i + 8 <= n {
            let mut x = _mm256_sub_ps(_mm256_loadu_ps(v.as_ptr().add(i)), vmx);
            x = _mm256_max_ps(x, lo);
            let fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            x = _mm256_sub_ps(x, _mm256_mul_ps(fx, ln2hi));
            x = _mm256_sub_ps(x, _mm256_mul_ps(fx, ln2lo));
            let mut y = _mm256_set1_ps(c[0]);
            for &ck in &c[1..] {
                y = _mm256_add_ps(_mm256_mul_ps(y, x), _mm256_set1_ps(ck));
            }
            y = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(y, x), x), _mm256_add_ps(x, one));
            // 2^fx construyendo el exponente (enteros de 128 bits: AVX1 no tiene enteros de 256)
            let fi = _mm256_cvtps_epi32(fx);
            let k = _mm_set1_epi32(127);
            let e0 = _mm_slli_epi32(_mm_add_epi32(_mm256_castsi256_si128(fi), k), 23);
            let e1 = _mm_slli_epi32(_mm_add_epi32(_mm256_extractf128_si256(fi, 1), k), 23);
            let pow2 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_castsi128_ps(e0)), _mm_castsi128_ps(e1), 1);
            let r = _mm256_mul_ps(y, pow2);
            _mm256_storeu_ps(v.as_mut_ptr().add(i), r);
            acc = _mm256_add_ps(acc, r);
            i += 8;
        }
        sum = hsum256(acc);
    }
    while i < v.len() {
        let e = (v[i] - mx).exp();
        v[i] = e;
        sum += e;
        i += 1;
    }
    sum
}

/// out_j += sum_p w_j[p] * v[p]  para 8 consultas, con la salida en registros.
/// `vrows`: filas V en f16 (hd elementos cada una), `w`: 8 punteros a pesos por posicion.
pub fn wsum8_f16(out: &mut [&mut [f32]; 8], w: &[&[f32]; 8], vrows: &[u16], hd: usize, np: usize) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx", target_feature = "f16c"))]
    unsafe {
        if hd % 8 == 0 {
            let mut c = 0;
            while c < hd {
                let mut acc = [_mm256_setzero_ps(); 8];
                for p in 0..np {
                    let v = _mm256_cvtph_ps(_mm_loadu_si128(vrows.as_ptr().add(p * hd + c) as *const __m128i));
                    for j in 0..8 {
                        acc[j] = _mm256_add_ps(acc[j], _mm256_mul_ps(_mm256_broadcast_ss(w[j].get_unchecked(p)), v));
                    }
                }
                for j in 0..8 {
                    let o = out[j].as_mut_ptr().add(c);
                    _mm256_storeu_ps(o, _mm256_add_ps(_mm256_loadu_ps(o), acc[j]));
                }
                c += 8;
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    for p in 0..np {
        for j in 0..8 {
            let wj = w[j][p];
            for d in 0..hd {
                out[j][d] += wj * f16_to_f32(vrows[p * hd + d]);
            }
        }
    }
}

/// out += a * v
#[inline]
pub fn axpy_f32(out: &mut [f32], a: f32, v: &[f32]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx"))]
    unsafe {
        let n = out.len().min(v.len());
        let va = _mm256_set1_ps(a);
        let mut i = 0;
        while i + 8 <= n {
            let o = _mm256_loadu_ps(out.as_ptr().add(i));
            _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_add_ps(o, _mm256_mul_ps(va, _mm256_loadu_ps(v.as_ptr().add(i)))));
            i += 8;
        }
        while i < n {
            out[i] += a * v[i];
            i += 1;
        }
        return;
    }
    #[allow(unreachable_code)]
    for (o, &x) in out.iter_mut().zip(v) {
        *o += a * x;
    }
}

/// Convierte f32 -> f16 (para escribir en la cache KV).
#[inline]
pub fn store_f16(dst: &mut [u16], src: &[f32]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx", target_feature = "f16c"))]
    unsafe {
        let n = src.len();
        let mut i = 0;
        while i + 8 <= n {
            let h = _mm256_cvtps_ph(_mm256_loadu_ps(src.as_ptr().add(i)), _MM_FROUND_TO_NEAREST_INT);
            _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, h);
            i += 8;
        }
        while i < n {
            dst[i] = f32_to_f16(src[i]);
            i += 1;
        }
        return;
    }
    #[allow(unreachable_code)]
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = f32_to_f16(s);
    }
}

// ---------------------------------------------------- kernels SSSE3 ----

#[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
mod simd {
    use super::*;

    #[inline(always)]
    unsafe fn ld(p: *const u8) -> __m128i {
        _mm_loadu_si128(p as *const __m128i)
    }
    #[inline(always)]
    unsafe fn hsum_ps(v: __m128) -> f32 {
        let sh = _mm_movehdup_ps(v);
        let s = _mm_add_ps(v, sh);
        let h = _mm_movehl_ps(sh, s);
        _mm_cvtss_f32(_mm_add_ss(s, h))
    }
    /// sum(a_u8 * b_i8) en 4 lanes i32
    #[inline(always)]
    unsafe fn dot_u8i8(a: __m128i, b: __m128i) -> __m128i {
        _mm_madd_epi16(_mm_maddubs_epi16(a, b), _mm_set1_epi16(1))
    }
    #[inline(always)]
    unsafe fn fma(acc: __m128, s: __m128i, d: f32) -> __m128 {
        _mm_add_ps(acc, _mm_mul_ps(_mm_cvtepi32_ps(s), _mm_set1_ps(d)))
    }
    /// 16 bits -> 16 bytes con 0x10 donde el bit esta encendido.
    #[inline(always)]
    unsafe fn bits16_to_0x10(bits: u32) -> __m128i {
        let v = _mm_cvtsi32_si128(bits as i32);
        let sh = _mm_shuffle_epi8(v, _mm_set_epi8(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0));
        let mask = _mm_set_epi8(-128, 64, 32, 16, 8, 4, 2, 1, -128, 64, 32, 16, 8, 4, 2, 1);
        let t = _mm_cmpeq_epi8(_mm_and_si128(sh, mask), mask);
        _mm_and_si128(t, _mm_set1_epi8(0x10))
    }

    pub unsafe fn dot_q4_0(w: &[u8], a: &ActRow) -> f32 {
        let nb = a.d.len();
        let m4 = _mm_set1_epi8(0x0F);
        let mut acc = _mm_setzero_ps();
        let mut corr = 0f32;
        let wp = w.as_ptr();
        let qp = a.qs.as_ptr() as *const u8;
        for i in 0..nb {
            let b = wp.add(i * 18);
            let dd = f16_to_f32(rd16p(b)) * *a.d.get_unchecked(i);
            let v = ld(b.add(2));
            let lo = _mm_and_si128(v, m4);
            let hi = _mm_and_si128(_mm_srli_epi16(v, 4), m4);
            let s = _mm_add_epi32(dot_u8i8(lo, ld(qp.add(i * 32))), dot_u8i8(hi, ld(qp.add(i * 32 + 16))));
            acc = fma(acc, s, dd);
            corr += dd * *a.s.get_unchecked(i) as f32;
        }
        hsum_ps(acc) - 8.0 * corr
    }

    pub unsafe fn dot_q4_1(w: &[u8], a: &ActRow) -> f32 {
        let nb = a.d.len();
        let m4 = _mm_set1_epi8(0x0F);
        let mut acc = _mm_setzero_ps();
        let mut corr = 0f32;
        let wp = w.as_ptr();
        let qp = a.qs.as_ptr() as *const u8;
        for i in 0..nb {
            let b = wp.add(i * 20);
            let dy = *a.d.get_unchecked(i);
            let dd = f16_to_f32(rd16p(b)) * dy;
            let m = f16_to_f32(rd16p(b.add(2)));
            let v = ld(b.add(4));
            let lo = _mm_and_si128(v, m4);
            let hi = _mm_and_si128(_mm_srli_epi16(v, 4), m4);
            let s = _mm_add_epi32(dot_u8i8(lo, ld(qp.add(i * 32))), dot_u8i8(hi, ld(qp.add(i * 32 + 16))));
            acc = fma(acc, s, dd);
            corr += m * dy * *a.s.get_unchecked(i) as f32;
        }
        hsum_ps(acc) + corr
    }

    pub unsafe fn dot_q5_0(w: &[u8], a: &ActRow) -> f32 {
        let nb = a.d.len();
        let m4 = _mm_set1_epi8(0x0F);
        let mut acc = _mm_setzero_ps();
        let mut corr = 0f32;
        let wp = w.as_ptr();
        let qp = a.qs.as_ptr() as *const u8;
        for i in 0..nb {
            let b = wp.add(i * 22);
            let dd = f16_to_f32(rd16p(b)) * *a.d.get_unchecked(i);
            let qh = u32::from_le_bytes([*b.add(2), *b.add(3), *b.add(4), *b.add(5)]);
            let v = ld(b.add(6));
            let lo = _mm_or_si128(_mm_and_si128(v, m4), bits16_to_0x10(qh & 0xFFFF));
            let hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(v, 4), m4), bits16_to_0x10(qh >> 16));
            let s = _mm_add_epi32(dot_u8i8(lo, ld(qp.add(i * 32))), dot_u8i8(hi, ld(qp.add(i * 32 + 16))));
            acc = fma(acc, s, dd);
            corr += dd * *a.s.get_unchecked(i) as f32;
        }
        hsum_ps(acc) - 16.0 * corr
    }

    pub unsafe fn dot_q5_1(w: &[u8], a: &ActRow) -> f32 {
        let nb = a.d.len();
        let m4 = _mm_set1_epi8(0x0F);
        let mut acc = _mm_setzero_ps();
        let mut corr = 0f32;
        let wp = w.as_ptr();
        let qp = a.qs.as_ptr() as *const u8;
        for i in 0..nb {
            let b = wp.add(i * 24);
            let dy = *a.d.get_unchecked(i);
            let dd = f16_to_f32(rd16p(b)) * dy;
            let m = f16_to_f32(rd16p(b.add(2)));
            let qh = u32::from_le_bytes([*b.add(4), *b.add(5), *b.add(6), *b.add(7)]);
            let v = ld(b.add(8));
            let lo = _mm_or_si128(_mm_and_si128(v, m4), bits16_to_0x10(qh & 0xFFFF));
            let hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(v, 4), m4), bits16_to_0x10(qh >> 16));
            let s = _mm_add_epi32(dot_u8i8(lo, ld(qp.add(i * 32))), dot_u8i8(hi, ld(qp.add(i * 32 + 16))));
            acc = fma(acc, s, dd);
            corr += m * dy * *a.s.get_unchecked(i) as f32;
        }
        hsum_ps(acc) + corr
    }

    pub unsafe fn dot_q8_0(w: &[u8], a: &ActRow) -> f32 {
        let nb = a.d.len();
        let mut acc = _mm_setzero_ps();
        let wp = w.as_ptr();
        let qp = a.qs.as_ptr() as *const u8;
        for i in 0..nb {
            let b = wp.add(i * 34);
            let dd = f16_to_f32(rd16p(b)) * *a.d.get_unchecked(i);
            let x0 = ld(b.add(2));
            let x1 = ld(b.add(18));
            let y0 = ld(qp.add(i * 32));
            let y1 = ld(qp.add(i * 32 + 16));
            let s0 = dot_u8i8(_mm_sign_epi8(x0, x0), _mm_sign_epi8(y0, x0));
            let s1 = dot_u8i8(_mm_sign_epi8(x1, x1), _mm_sign_epi8(y1, x1));
            acc = fma(acc, _mm_add_epi32(s0, s1), dd);
        }
        hsum_ps(acc)
    }

    #[inline(always)]
    fn decode_k4_scales(sc: &[u8]) -> ([u8; 8], [u8; 8]) {
        let mut s = [0u8; 8];
        let mut m = [0u8; 8];
        for j in 0..8 {
            let (a, b) = scale_min_k4(j, sc);
            s[j] = a;
            m[j] = b;
        }
        (s, m)
    }

    pub unsafe fn dot_q4_k(w: &[u8], a: &ActRow) -> f32 {
        let nsb = a.qs.len() / QK_K;
        let m4 = _mm_set1_epi8(0x0F);
        let mut acc = _mm_setzero_ps();
        let mut corr = 0f32;
        let wp = w.as_ptr();
        let qp = a.qs.as_ptr() as *const u8;
        for i in 0..nsb {
            let b = wp.add(i * 144);
            let d = f16_to_f32(rd16p(b));
            let dmin = f16_to_f32(rd16p(b.add(2)));
            let (sc, mn) = decode_k4_scales(std::slice::from_raw_parts(b.add(4), 12));
            let q = b.add(16);
            for j in 0..4 {
                let v0 = ld(q.add(32 * j));
                let v1 = ld(q.add(32 * j + 16));
                let ab = i * 8 + 2 * j;
                // nibbles bajos -> sub-bloque 2j
                let y = qp.add(ab * 32);
                let p = _mm_add_epi16(
                    _mm_maddubs_epi16(_mm_and_si128(v0, m4), ld(y)),
                    _mm_maddubs_epi16(_mm_and_si128(v1, m4), ld(y.add(16))),
                );
                let s = _mm_madd_epi16(p, _mm_set1_epi16(sc[2 * j] as i16));
                let dy = *a.d.get_unchecked(ab);
                acc = fma(acc, s, d * dy);
                corr += dmin * mn[2 * j] as f32 * dy * *a.s.get_unchecked(ab) as f32;
                // nibbles altos -> sub-bloque 2j+1
                let y = qp.add((ab + 1) * 32);
                let p = _mm_add_epi16(
                    _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(v0, 4), m4), ld(y)),
                    _mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16(v1, 4), m4), ld(y.add(16))),
                );
                let s = _mm_madd_epi16(p, _mm_set1_epi16(sc[2 * j + 1] as i16));
                let dy = *a.d.get_unchecked(ab + 1);
                acc = fma(acc, s, d * dy);
                corr += dmin * mn[2 * j + 1] as f32 * dy * *a.s.get_unchecked(ab + 1) as f32;
            }
        }
        hsum_ps(acc) - corr
    }

    pub unsafe fn dot_q5_k(w: &[u8], a: &ActRow) -> f32 {
        let nsb = a.qs.len() / QK_K;
        let m4 = _mm_set1_epi8(0x0F);
        let k10 = _mm_set1_epi8(0x10);
        let mut acc = _mm_setzero_ps();
        let mut corr = 0f32;
        let wp = w.as_ptr();
        let qp = a.qs.as_ptr() as *const u8;
        for i in 0..nsb {
            let b = wp.add(i * 176);
            let d = f16_to_f32(rd16p(b));
            let dmin = f16_to_f32(rd16p(b.add(2)));
            let (sc, mn) = decode_k4_scales(std::slice::from_raw_parts(b.add(4), 12));
            let h0 = ld(b.add(16));
            let h1 = ld(b.add(32));
            let q = b.add(48);
            for j in 0..4 {
                let v0 = ld(q.add(32 * j));
                let v1 = ld(q.add(32 * j + 16));
                let ml = _mm_set1_epi8((1u8 << (2 * j)) as i8);
                let mh = _mm_set1_epi8((2u8 << (2 * j)) as i8);
                let hb = |h: __m128i, m: __m128i| _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(h, m), m), k10);
                let ab = i * 8 + 2 * j;
                let y = qp.add(ab * 32);
                let l0 = _mm_or_si128(_mm_and_si128(v0, m4), hb(h0, ml));
                let l1 = _mm_or_si128(_mm_and_si128(v1, m4), hb(h1, ml));
                let p = _mm_add_epi16(_mm_maddubs_epi16(l0, ld(y)), _mm_maddubs_epi16(l1, ld(y.add(16))));
                let s = _mm_madd_epi16(p, _mm_set1_epi16(sc[2 * j] as i16));
                let dy = *a.d.get_unchecked(ab);
                acc = fma(acc, s, d * dy);
                corr += dmin * mn[2 * j] as f32 * dy * *a.s.get_unchecked(ab) as f32;

                let y = qp.add((ab + 1) * 32);
                let u0 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(v0, 4), m4), hb(h0, mh));
                let u1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(v1, 4), m4), hb(h1, mh));
                let p = _mm_add_epi16(_mm_maddubs_epi16(u0, ld(y)), _mm_maddubs_epi16(u1, ld(y.add(16))));
                let s = _mm_madd_epi16(p, _mm_set1_epi16(sc[2 * j + 1] as i16));
                let dy = *a.d.get_unchecked(ab + 1);
                acc = fma(acc, s, d * dy);
                corr += dmin * mn[2 * j + 1] as f32 * dy * *a.s.get_unchecked(ab + 1) as f32;
            }
        }
        hsum_ps(acc) - corr
    }

    pub unsafe fn dot_q6_k(w: &[u8], a: &ActRow) -> f32 {
        let nsb = a.qs.len() / QK_K;
        let m4 = _mm_set1_epi8(0x0F);
        let m3 = _mm_set1_epi8(0x03);
        let m30 = _mm_set1_epi8(0x30);
        let mc = _mm_set1_epi8(0x0C);
        let k32 = _mm_set1_epi8(32);
        let mut acc = _mm_setzero_ps();
        let wp = w.as_ptr();
        let qp = a.qs.as_ptr() as *const u8;
        for i in 0..nsb {
            let b = wp.add(i * 210);
            let d = f16_to_f32(rd16p(b.add(208)));
            for n in 0..2 {
                let ql = b.add(64 * n);
                let qh = b.add(128 + 32 * n);
                let sc = b.add(192 + 8 * n) as *const i8;
                let qh0 = ld(qh);
                let qh1 = ld(qh.add(16));
                let ql0 = ld(ql);
                let ql1 = ld(ql.add(16));
                let ql2 = ld(ql.add(32));
                let ql3 = ld(ql.add(48));
                // 4 grupos de 32 (cada uno con dos escalas de 16)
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
                    let ab = i * 8 + 4 * n + gi;
                    let y = qp.add(ab * 32);
                    let y0 = ld(y);
                    let y1 = ld(y.add(16));
                    let pa = _mm_sub_epi16(_mm_maddubs_epi16(qa, y0), _mm_maddubs_epi16(k32, y0));
                    let pb = _mm_sub_epi16(_mm_maddubs_epi16(qb, y1), _mm_maddubs_epi16(k32, y1));
                    let s = _mm_add_epi32(
                        _mm_madd_epi16(pa, _mm_set1_epi16(*sc.add(2 * gi) as i16)),
                        _mm_madd_epi16(pb, _mm_set1_epi16(*sc.add(2 * gi + 1) as i16)),
                    );
                    acc = fma(acc, s, d * *a.d.get_unchecked(ab));
                }
            }
        }
        hsum_ps(acc)
    }
}

// ----------------------------------------------------------- pruebas ----

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn f(&mut self) -> f32 {
            (self.next() % 20000) as f32 / 10000.0 - 1.0
        }
    }

    fn random_row(ty: GType, n: usize, r: &mut Rng) -> Vec<u8> {
        let mut w: Vec<u8> = (0..ty.row_bytes(n)).map(|_| r.next() as u8).collect();
        let bb = ty.block_bytes();
        for b in 0..n / ty.block() {
            let blk = &mut w[b * bb..(b + 1) * bb];
            let mut put = |o: usize, v: f32| {
                let h = f32_to_f16(v).to_le_bytes();
                blk[o] = h[0];
                blk[o + 1] = h[1];
            };
            match ty {
                GType::Q4_0 | GType::Q5_0 | GType::Q8_0 => put(0, 0.01 + r.f().abs() * 0.05),
                GType::Q4_1 | GType::Q5_1 => {
                    put(0, 0.01 + r.f().abs() * 0.05);
                    put(2, r.f() * 0.1)
                }
                GType::Q4_K | GType::Q5_K => {
                    put(0, 0.01 + r.f().abs() * 0.02);
                    put(2, 0.01 + r.f().abs() * 0.02)
                }
                GType::Q6_K => put(208, 0.01 + r.f().abs() * 0.02),
                _ => {}
            }
        }
        w
    }

    #[test]
    fn f16_roundtrip() {
        for &v in &[0.0f32, 1.0, -2.5, 65504.0, 1e-5, 6e-8, -0.333] {
            let h = f32_to_f16(v);
            let b = f16_to_f32(h);
            assert!((b - v).abs() <= v.abs() * 1e-3 + 1e-7, "{v} -> {b}");
        }
    }

    #[test]
    fn simd_matches_reference() {
        let mut r = Rng(0x1234_5678_9abc_def1);
        let n = 1024;
        let x: Vec<f32> = (0..n).map(|_| r.f()).collect();
        let mut qs = vec![0i8; n];
        let mut d = vec![0f32; n / 32];
        let mut s = vec![0i32; n / 32];
        quantize_row_q8(&x, &mut qs, &mut d, &mut s);
        let a = ActRow { qs: &qs, d: &d, s: &s, f: &x };
        for ty in [GType::Q4_0, GType::Q4_1, GType::Q5_0, GType::Q5_1, GType::Q8_0, GType::Q4_K, GType::Q5_K, GType::Q6_K] {
            for _ in 0..20 {
                let w = random_row(ty, n, &mut r);
                let reference = dot_generic(ty, &w, &a);
                let fast = vec_dot(ty, &w, &a);
                let tol = 1e-3 * (1.0 + reference.abs());
                assert!((reference - fast).abs() < tol, "{:?}: ref={reference} fast={fast}", ty);
                // Comparacion con el valor exacto en f32
                let mut wf = vec![0f32; n];
                dequant_row(ty, &w, &mut wf);
                let exact = dot_f32(&wf, &x);
                let mag: f32 = wf.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum();
                assert!((exact - fast).abs() < 0.01 * (1.0 + mag), "{:?}: exact={exact} fast={fast} mag={mag}", ty);
            }
        }
    }

    #[test]
    fn f16_dot() {
        let mut r = Rng(99);
        let n = 77;
        let x: Vec<f32> = (0..n).map(|_| r.f()).collect();
        let k: Vec<u16> = (0..n).map(|_| f32_to_f16(r.f())).collect();
        let reference: f32 = x.iter().zip(&k).map(|(a, b)| a * f16_to_f32(*b)).sum();
        assert!((dot_f32_f16(&x, &k) - reference).abs() < 1e-4);
    }
}

#[cfg(test)]
mod tests_exp {
    use super::*;
    #[test]
    fn exp_vectorizada() {
        let xs: Vec<f32> = (0..1000).map(|i| -90.0 + i as f32 * 0.09).collect();
        let mut v = xs.clone();
        let s = exp_sub_sum(&mut v, 0.0);
        let mut want = 0f32;
        for (i, &x) in xs.iter().enumerate() {
            let e = x.exp();
            want += e;
            assert!((v[i] - e).abs() <= 1e-6 * e.max(1e-30) + 1e-37, "x={x}: {} vs {}", v[i], e);
        }
        assert!((s - want).abs() <= 1e-5 * want);
    }
}

// ------------------------------------------------- cache KV q8 (CPU) ----
// Fila de la cache KV q8: hd int8 seguidos de hd/32 escalas f16 (ver ptx::kv_row).

#[inline]
fn kv8_scale(row: &[u8], hd: usize, b: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([row[hd + 2 * b], row[hd + 2 * b + 1]]))
}

/// Producto punto de una fila q8 de la cache KV con un vector f32.
pub fn dot_kv8(row: &[u8], x: &[f32], hd: usize) -> f32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx", target_feature = "sse4.1"))]
    unsafe {
        let mut tot = _mm256_setzero_ps();
        for b in 0..hd / 32 {
            let mut acc = _mm256_setzero_ps();
            for j in (0..32).step_by(8) {
                let o = 32 * b + j;
                let bytes = _mm_loadl_epi64(row.as_ptr().add(o) as *const __m128i);
                let lo = _mm_cvtepi8_epi32(bytes);
                let hi = _mm_cvtepi8_epi32(_mm_srli_si128(bytes, 4));
                let f = _mm256_cvtepi32_ps(_mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(f, _mm256_loadu_ps(x.as_ptr().add(o))));
            }
            tot = _mm256_add_ps(tot, _mm256_mul_ps(acc, _mm256_set1_ps(kv8_scale(row, hd, b))));
        }
        return hsum256(tot);
    }
    #[allow(unreachable_code)]
    {
        let mut s = 0f32;
        for b in 0..hd / 32 {
            let mut a = 0f32;
            for j in 0..32 {
                a += (row[32 * b + j] as i8) as f32 * x[32 * b + j];
            }
            s += a * kv8_scale(row, hd, b);
        }
        s
    }
}

/// Fila q8 de la cache KV -> f32 (se convierte una vez y se usa para todas las cabezas del grupo).
pub fn kv8_to_f32(row: &[u8], hd: usize, out: &mut [f32]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx", target_feature = "sse4.1"))]
    unsafe {
        for b in 0..hd / 32 {
            let d = _mm256_set1_ps(kv8_scale(row, hd, b));
            for j in (0..32).step_by(8) {
                let o = 32 * b + j;
                let bytes = _mm_loadl_epi64(row.as_ptr().add(o) as *const __m128i);
                let lo = _mm_cvtepi8_epi32(bytes);
                let hi = _mm_cvtepi8_epi32(_mm_srli_si128(bytes, 4));
                let f = _mm256_cvtepi32_ps(_mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1));
                _mm256_storeu_ps(out.as_mut_ptr().add(o), _mm256_mul_ps(f, d));
            }
        }
        return;
    }
    #[allow(unreachable_code)]
    for b in 0..hd / 32 {
        let d = kv8_scale(row, hd, b);
        for j in 0..32 {
            out[32 * b + j] = d * (row[32 * b + j] as i8) as f32;
        }
    }
}

/// out += a * fila q8 de la cache KV.
pub fn axpy_kv8(out: &mut [f32], a: f32, row: &[u8], hd: usize) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx", target_feature = "sse4.1"))]
    unsafe {
        for b in 0..hd / 32 {
            let va = _mm256_set1_ps(a * kv8_scale(row, hd, b));
            for j in (0..32).step_by(8) {
                let o = 32 * b + j;
                let bytes = _mm_loadl_epi64(row.as_ptr().add(o) as *const __m128i);
                let lo = _mm_cvtepi8_epi32(bytes);
                let hi = _mm_cvtepi8_epi32(_mm_srli_si128(bytes, 4));
                let f = _mm256_cvtepi32_ps(_mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1));
                let op = out.as_mut_ptr().add(o);
                _mm256_storeu_ps(op, _mm256_add_ps(_mm256_loadu_ps(op), _mm256_mul_ps(va, f)));
            }
        }
        return;
    }
    #[allow(unreachable_code)]
    for b in 0..hd / 32 {
        let d = a * kv8_scale(row, hd, b);
        for j in 0..32 {
            out[32 * b + j] += d * (row[32 * b + j] as i8) as f32;
        }
    }
}
