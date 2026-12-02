//! Muestreo: penalizaciones, temperatura, top-k, top-p, min-p.

#[derive(Clone, Debug, PartialEq)]
pub struct SamplerCfg {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repeat_last_n: usize,
    pub seed: u64,
    /// 0 = desactivado, 1 = Mirostat v1, 2 = Mirostat v2.
    pub mirostat: u8,
    pub mirostat_tau: f32,
    pub mirostat_eta: f32,
    pub mirostat_m: usize,
}

impl Default for SamplerCfg {
    fn default() -> Self {
        SamplerCfg {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.0,
            repeat_penalty: 1.1,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repeat_last_n: 64,
            seed: 0,
            mirostat: 0,
            mirostat_tau: 5.0,
            mirostat_eta: 0.1,
            mirostat_m: 100,
        }
    }
}

pub struct Sampler {
    pub cfg: SamplerCfg,
    rng: u64,
    cand: Vec<(f32, u32)>,
    /// Estado de Mirostat: estimacion de la sorpresa media (se actualiza por token).
    mu: f32,
}

impl Sampler {
    pub fn new(cfg: SamplerCfg) -> Sampler {
        let seed = if cfg.seed == 0 {
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(42)
        } else {
            cfg.seed
        };
        let mu = 2.0 * cfg.mirostat_tau;
        Sampler { cfg, rng: seed | 1, cand: Vec::new(), mu }
    }

    fn rand(&mut self) -> f32 {
        // xorshift64*
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        let v = self.rng.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (v >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn sample(&mut self, logits: &mut [f32], history: &[u32]) -> u32 {
        let c = self.cfg.clone();
        // penalizaciones sobre los ultimos N tokens
        if (c.repeat_penalty != 1.0 || c.presence_penalty != 0.0 || c.frequency_penalty != 0.0) && c.repeat_last_n > 0 {
            let start = history.len().saturating_sub(c.repeat_last_n);
            let mut counts: std::collections::HashMap<u32, u32> = Default::default();
            for &t in &history[start..] {
                *counts.entry(t).or_default() += 1;
            }
            for (&t, &n) in &counts {
                if let Some(l) = logits.get_mut(t as usize) {
                    if c.repeat_penalty != 1.0 {
                        *l = if *l > 0.0 { *l / c.repeat_penalty } else { *l * c.repeat_penalty };
                    }
                    *l -= c.frequency_penalty * n as f32 + c.presence_penalty;
                }
            }
        }
        if c.temperature <= 0.0 {
            return argmax(logits);
        }
        if c.mirostat != 0 {
            return self.sample_mirostat(logits, &c);
        }
        // top-k por seleccion parcial (O(n))
        let k = if c.top_k == 0 { logits.len() } else { c.top_k.min(logits.len()) };
        self.cand.clear();
        self.cand.extend(logits.iter().enumerate().map(|(i, &l)| (l, i as u32)));
        if k < self.cand.len() {
            self.cand.select_nth_unstable_by(k - 1, |a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            self.cand.truncate(k);
        }
        self.cand.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let mx = self.cand[0].0;
        let mut sum = 0f32;
        for x in self.cand.iter_mut() {
            x.0 = ((x.0 - mx) / c.temperature).exp();
            sum += x.0;
        }
        for x in self.cand.iter_mut() {
            x.0 /= sum;
        }
        // min-p
        if c.min_p > 0.0 {
            let th = self.cand[0].0 * c.min_p;
            let keep = self.cand.iter().take_while(|x| x.0 >= th).count().max(1);
            self.cand.truncate(keep);
        }
        // top-p
        if c.top_p > 0.0 && c.top_p < 1.0 {
            let mut cum = 0f32;
            let mut keep = self.cand.len();
            for (i, x) in self.cand.iter().enumerate() {
                cum += x.0;
                if cum >= c.top_p {
                    keep = i + 1;
                    break;
                }
            }
            self.cand.truncate(keep);
        }
        let total: f32 = self.cand.iter().map(|x| x.0).sum();
        let mut r = self.rand() * total;
        for x in &self.cand {
            r -= x.0;
            if r <= 0.0 {
                return x.1;
            }
        }
        self.cand.last().map(|x| x.1).unwrap_or(0)
    }

    /// Mirostat v1/v2 (Basu et al.). Usa la sorpresa observada de cada token para
    /// mantener la perplejidad cerca de `mirostat_tau`.
    fn sample_mirostat(&mut self, logits: &mut [f32], c: &SamplerCfg) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let temp = c.temperature.max(1e-6);
        self.cand.clear();
        let mut sum = 0f32;
        for (i, &l) in logits.iter().enumerate() {
            let p = ((l - mx) / temp).exp();
            sum += p;
            self.cand.push((p, i as u32));
        }
        if !sum.is_finite() || sum <= 0.0 {
            return argmax(logits);
        }
        for x in self.cand.iter_mut() {
            x.0 /= sum;
        }
        self.cand.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        if c.mirostat == 1 {
            // v1: estima s_hat con los m tokens mas probables y calcula k.
            let m = c.mirostat_m.max(2).min(self.cand.len());
            let (mut sum_ti_bi, mut sum_ti_sq) = (0f32, 0f32);
            for i in 0..m.saturating_sub(1) {
                let (p0, p1) = (self.cand[i].0, self.cand[i + 1].0);
                if p0 <= 0.0 || p1 <= 0.0 {
                    break;
                }
                let t_i = (((i + 2) as f32) / ((i + 1) as f32)).ln();
                let b_i = (p0 / p1).ln();
                sum_ti_bi += t_i * b_i;
                sum_ti_sq += t_i * t_i;
            }
            let s_hat = if sum_ti_sq > 0.0 { sum_ti_bi / sum_ti_sq } else { 1.0 };
            let epsilon_hat = s_hat - 1.0;
            let n_vocab = logits.len().max(2) as f32;
            let k = if s_hat > 0.0 && epsilon_hat > 0.0 {
                let denom = 1.0 - n_vocab.powf(-epsilon_hat);
                let k = (epsilon_hat * 2f32.powf(self.mu) / denom).powf(1.0 / s_hat);
                if k.is_finite() { (k as usize).max(1) } else { self.cand.len() }
            } else {
                self.cand.len()
            };
            self.cand.truncate(k.min(self.cand.len()));
        } else {
            // v2: descarta los tokens cuya sorpresa (-log2 p) supera mu.
            let keep = self
                .cand
                .iter()
                .take_while(|(p, _)| *p > 0.0 && -p.log2() <= self.mu)
                .count()
                .max(1);
            self.cand.truncate(keep);
        }

        let total: f32 = self.cand.iter().map(|x| x.0).sum();
        let mut r = self.rand() * total;
        let mut chosen = self.cand[0];
        for x in &self.cand {
            r -= x.0;
            if r <= 0.0 {
                chosen = *x;
                break;
            }
        }
        let p = if total > 0.0 { chosen.0 / total } else { 1.0 };
        let surprise = -p.log2();
        self.mu -= c.mirostat_eta * (surprise - c.mirostat_tau);
        chosen.1
    }
}

pub fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peaked_logits() -> Vec<f32> {
        let mut v = vec![0.0f32; 16];
        v[3] = 4.0;
        v[7] = 2.0;
        v
    }

    #[test]
    fn mirostat_v1_and_v2_return_valid_tokens() {
        for mode in [1u8, 2] {
            let cfg = SamplerCfg { temperature: 1.0, mirostat: mode, seed: 7, ..Default::default() };
            let mut s = Sampler::new(cfg);
            for _ in 0..64 {
                let mut logits = peaked_logits();
                let t = s.sample(&mut logits, &[]);
                assert!((t as usize) < logits.len());
            }
            assert!(s.mu.is_finite());
        }
    }

    #[test]
    fn mirostat_off_keeps_normal_sampling() {
        let cfg = SamplerCfg { temperature: 1.0, mirostat: 0, seed: 7, ..Default::default() };
        let mut s = Sampler::new(cfg);
        let mut logits = peaked_logits();
        let t = s.sample(&mut logits, &[]);
        assert!((t as usize) < logits.len());
    }
}
