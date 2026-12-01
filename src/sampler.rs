//! Muestreo: penalizaciones, temperatura, top-k, top-p, min-p.

#[derive(Clone, Debug)]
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
        }
    }
}

pub struct Sampler {
    pub cfg: SamplerCfg,
    rng: u64,
    cand: Vec<(f32, u32)>,
}

impl Sampler {
    pub fn new(cfg: SamplerCfg) -> Sampler {
        let seed = if cfg.seed == 0 {
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(42)
        } else {
            cfg.seed
        };
        Sampler { cfg, rng: seed | 1, cand: Vec::new() }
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
