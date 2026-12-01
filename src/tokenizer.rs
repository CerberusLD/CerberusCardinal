//! Tokenizadores leidos del propio GGUF:
//!  * BPE a nivel de bytes estilo GPT-2 (Qwen, Llama 3, ...)
//!  * SentencePiece BPE con puntuaciones (Llama 1/2, Mistral, Gemma)

use crate::gguf::{Gguf, Result};
use std::collections::{BinaryHeap, HashMap};
use std::sync::Mutex;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Gpt2,
    Spm,
}

pub struct Tokenizer {
    pub kind: Kind,
    pub tokens: Vec<String>,
    pub types: Vec<i32>,
    scores: Vec<f32>,
    map: HashMap<String, u32>,
    merges: HashMap<(u32, u32), (u32, u32)>, // par -> (rango, id resultante)
    specials: Vec<(String, u32)>,            // ordenados por longitud desc
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
    byte_tokens: [u32; 256], // spm <0xXX>
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub add_bos: bool,
    add_space_prefix: bool,
    digits_max: usize,
    pub eog: Vec<u32>,
    cache: Mutex<HashMap<String, Vec<u32>>>,
}

fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs.iter()) {
        out[*b as usize] = char::from_u32(*c).unwrap();
    }
    out
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer> {
        let model = g.get_str("tokenizer.ggml.model").unwrap_or("gpt2");
        let kind = match model {
            "gpt2" => Kind::Gpt2,
            "llama" => Kind::Spm,
            other => return Err(format!("tokenizador '{other}' no soportado")),
        };
        let tokens: Vec<String> = g
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_arr())
            .ok_or("faltan tokens del vocabulario")?
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();
        let n = tokens.len();
        let types: Vec<i32> = g
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().map(|v| v.as_i64().unwrap_or(1) as i32).collect())
            .unwrap_or_else(|| vec![1; n]);
        let scores: Vec<f32> = g
            .get("tokenizer.ggml.scores")
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect())
            .unwrap_or_else(|| vec![0.0; n]);
        let mut map = HashMap::with_capacity(n);
        for (i, t) in tokens.iter().enumerate() {
            map.entry(t.clone()).or_insert(i as u32);
        }
        let mut merges = HashMap::new();
        if let Some(arr) = g.get("tokenizer.ggml.merges").and_then(|v| v.as_arr()) {
            for (rank, m) in arr.iter().enumerate() {
                let s = m.as_str().unwrap_or("");
                if let Some((a, b)) = s.split_once(' ') {
                    if let (Some(&ia), Some(&ib)) = (map.get(a), map.get(b)) {
                        let joined = format!("{a}{b}");
                        if let Some(&id) = map.get(&joined) {
                            merges.entry((ia, ib)).or_insert((rank as u32, id));
                        }
                    }
                }
            }
        }
        let mut specials: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(i, t)| (types[*i] == 3 || types[*i] == 4) && !t.is_empty())
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let byte_enc = bytes_to_unicode();
        let byte_dec = byte_enc.iter().enumerate().map(|(b, c)| (*c, b as u8)).collect();
        let mut byte_tokens = [0u32; 256];
        if kind == Kind::Spm {
            for b in 0..256 {
                byte_tokens[b] = *map.get(&format!("<0x{b:02X}>")).unwrap_or(&0);
            }
        }
        let bos = g.get_i64("tokenizer.ggml.bos_token_id").map(|v| v as u32);
        let eos = g.get_i64("tokenizer.ggml.eos_token_id").map(|v| v as u32);
        let add_bos = g
            .get("tokenizer.ggml.add_bos_token")
            .map(|v| v.as_i64().unwrap_or(0) != 0)
            .unwrap_or(kind == Kind::Spm);
        let add_space_prefix = g
            .get("tokenizer.ggml.add_space_prefix")
            .map(|v| v.as_i64().unwrap_or(1) != 0)
            .unwrap_or(kind == Kind::Spm);
        let pre = g.get_str("tokenizer.ggml.pre").unwrap_or("default");
        let digits_max = if pre == "qwen2" || pre == "qwen35" || pre == "deepseek-llm" { 1 } else { 3 };

        let mut eog: Vec<u32> = Vec::new();
        if let Some(e) = eos {
            eog.push(e);
        }
        if let Some(e) = g.get_i64("tokenizer.ggml.eot_token_id") {
            eog.push(e as u32);
        }
        for name in ["<|ifm|im_end|>", "<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|endoftext|>", "<|end|>", "<|eom_id|>", "</s>"] {
            if let Some(&id) = map.get(name) {
                if types[id as usize] == 3 || types[id as usize] == 4 || name == "</s>" {
                    eog.push(id);
                }
            }
        }
        eog.sort();
        eog.dedup();

        Ok(Tokenizer {
            kind,
            tokens,
            types,
            scores,
            map,
            merges,
            specials,
            byte_enc,
            byte_dec,
            byte_tokens,
            bos,
            eos,
            add_bos,
            add_space_prefix,
            digits_max,
            eog,
            cache: Mutex::new(HashMap::new()),
        })
    }

    #[allow(dead_code)]
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    #[allow(dead_code)]
    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.map.get(s).copied()
    }

    pub fn is_eog(&self, t: u32) -> bool {
        self.eog.contains(&t)
    }

    /// Tokeniza texto. Los tokens especiales (p.ej. `<|im_start|>`) se reconocen
    /// literalmente cuando `parse_special` es verdadero.
    pub fn encode(&self, text: &str, add_bos: bool, parse_special: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos && self.add_bos {
            if let Some(b) = self.bos {
                out.push(b);
            }
        }
        let mut rest = text;
        let mut first = true;
        while !rest.is_empty() {
            let mut found: Option<(usize, &str, u32)> = None;
            if parse_special {
                for (s, id) in &self.specials {
                    if let Some(p) = rest.find(s.as_str()) {
                        if found.map_or(true, |(fp, fs, _)| p < fp || (p == fp && s.len() > fs.len())) {
                            found = Some((p, s.as_str(), *id));
                        }
                    }
                }
            }
            match found {
                Some((p, s, id)) => {
                    if p > 0 {
                        self.encode_plain(&rest[..p], first, &mut out);
                    }
                    out.push(id);
                    rest = &rest[p + s.len()..];
                }
                None => {
                    self.encode_plain(rest, first, &mut out);
                    rest = "";
                }
            }
            first = false;
        }
        out
    }

    fn encode_plain(&self, text: &str, first: bool, out: &mut Vec<u32>) {
        match self.kind {
            Kind::Gpt2 => {
                for w in pre_tokenize(text, self.digits_max) {
                    self.bpe_word(w, out);
                }
            }
            Kind::Spm => {
                let mut s = String::with_capacity(text.len() + 3);
                if self.add_space_prefix && first {
                    s.push('▁');
                }
                for ch in text.chars() {
                    s.push(if ch == ' ' { '▁' } else { ch });
                }
                self.spm(&s, out);
            }
        }
    }

    fn bpe_word(&self, word: &str, out: &mut Vec<u32>) {
        if let Some(v) = self.cache.lock().unwrap().get(word) {
            out.extend_from_slice(v);
            return;
        }
        let enc: String = word.bytes().map(|b| self.byte_enc[b as usize]).collect();
        let mut syms: Vec<u32> = Vec::new();
        if let Some(&id) = self.map.get(&enc) {
            syms.push(id);
        } else {
            let mut buf = [0u8; 4];
            for ch in enc.chars() {
                let s = ch.encode_utf8(&mut buf);
                syms.push(*self.map.get(&*s).unwrap_or(&0));
            }
            loop {
                let mut best: Option<(u32, usize, u32)> = None;
                for i in 0..syms.len().saturating_sub(1) {
                    if let Some(&(rank, id)) = self.merges.get(&(syms[i], syms[i + 1])) {
                        if best.map_or(true, |(r, _, _)| rank < r) {
                            best = Some((rank, i, id));
                        }
                    }
                }
                match best {
                    Some((_, i, id)) => {
                        syms[i] = id;
                        syms.remove(i + 1);
                    }
                    None => break,
                }
            }
        }
        let mut c = self.cache.lock().unwrap();
        if c.len() < 200_000 {
            c.insert(word.to_string(), syms.clone());
        }
        out.extend_from_slice(&syms);
    }

    fn spm(&self, text: &str, out: &mut Vec<u32>) {
        // Simbolos = caracteres UTF-8; se fusionan por mayor puntuacion.
        #[derive(Clone, Copy)]
        struct Sym {
            start: usize,
            len: usize,
            prev: isize,
            next: isize,
        }
        let mut syms: Vec<Sym> = Vec::new();
        for (i, ch) in text.char_indices() {
            let n = syms.len() as isize;
            syms.push(Sym { start: i, len: ch.len_utf8(), prev: n - 1, next: n + 1 });
        }
        if let Some(l) = syms.last_mut() {
            l.next = -1;
        }
        #[derive(PartialEq)]
        struct Bigram {
            score: f32,
            left: usize,
            size: usize,
        }
        impl Eq for Bigram {}
        impl PartialOrd for Bigram {
            fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(o))
            }
        }
        impl Ord for Bigram {
            fn cmp(&self, o: &Self) -> std::cmp::Ordering {
                self.score.partial_cmp(&o.score).unwrap_or(std::cmp::Ordering::Equal).then(o.left.cmp(&self.left))
            }
        }
        let mut heap = BinaryHeap::new();
        let try_add = |heap: &mut BinaryHeap<Bigram>, syms: &Vec<Sym>, l: isize, r: isize| {
            if l < 0 || r < 0 {
                return;
            }
            let (a, b) = (syms[l as usize], syms[r as usize]);
            let s = &text[a.start..b.start + b.len];
            if let Some(&id) = self.map.get(s) {
                heap.push(Bigram { score: self.scores[id as usize], left: l as usize, size: s.len() });
            }
        };
        for i in 1..syms.len() {
            try_add(&mut heap, &syms, i as isize - 1, i as isize);
        }
        while let Some(bg) = heap.pop() {
            let l = bg.left;
            let r = syms[l].next;
            if syms[l].len == 0 || r < 0 {
                continue;
            }
            let r = r as usize;
            if syms[l].len + syms[r].len != bg.size {
                continue;
            }
            syms[l].len += syms[r].len;
            syms[r].len = 0;
            syms[l].next = syms[r].next;
            if syms[r].next >= 0 {
                let nn = syms[r].next as usize;
                syms[nn].prev = l as isize;
            }
            let (p, n) = (syms[l].prev, syms[l].next);
            try_add(&mut heap, &syms, p, l as isize);
            try_add(&mut heap, &syms, l as isize, n);
        }
        let mut i: isize = if syms.is_empty() { -1 } else { 0 };
        while i >= 0 {
            let s = syms[i as usize];
            let piece = &text[s.start..s.start + s.len];
            match self.map.get(piece) {
                Some(&id) => out.push(id),
                None => {
                    for b in piece.bytes() {
                        out.push(self.byte_tokens[b as usize]);
                    }
                }
            }
            i = s.next;
        }
    }

    /// Bytes que produce un token (puede ser UTF-8 parcial).
    pub fn decode_bytes(&self, id: u32, out: &mut Vec<u8>) {
        let Some(t) = self.tokens.get(id as usize) else { return };
        let ty = self.types.get(id as usize).copied().unwrap_or(1);
        if ty == 3 {
            // tokens de control (bos/eos...) no se muestran salvo los de chat
            if Some(id) == self.bos || Some(id) == self.eos {
                return;
            }
            out.extend_from_slice(t.as_bytes());
            return;
        }
        match self.kind {
            Kind::Gpt2 => {
                if ty == 4 {
                    out.extend_from_slice(t.as_bytes());
                    return;
                }
                for ch in t.chars() {
                    match self.byte_dec.get(&ch) {
                        Some(&b) => out.push(b),
                        None => {
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                }
            }
            Kind::Spm => {
                if ty == 6 || (t.len() == 6 && t.starts_with("<0x") && t.ends_with('>')) {
                    if let Ok(b) = u8::from_str_radix(&t[3..5], 16) {
                        out.push(b);
                        return;
                    }
                }
                out.extend_from_slice(t.replace('▁', " ").as_bytes());
            }
        }
    }

    #[allow(dead_code)]
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut b = Vec::new();
        for &i in ids {
            self.decode_bytes(i, &mut b);
        }
        String::from_utf8_lossy(&b).into_owned()
    }
}

/// Decodificador incremental: acumula bytes hasta formar UTF-8 valido.
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn push(&mut self, tok: &Tokenizer, id: u32) -> String {
        tok.decode_bytes(id, &mut self.pending);
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let r = s.to_string();
                self.pending.clear();
                r
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if e.error_len().is_some() {
                    // secuencia invalida: emitir con reemplazo
                    let r = String::from_utf8_lossy(&self.pending).into_owned();
                    self.pending.clear();
                    return r;
                }
                let r = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
                self.pending.drain(..valid);
                r
            }
        }
    }
}

#[inline]
fn is_l(c: char) -> bool {
    c.is_alphabetic()
}
#[inline]
fn is_n(c: char) -> bool {
    c.is_numeric()
}
#[inline]
fn is_s(c: char) -> bool {
    c.is_whitespace()
}

/// Pre-tokenizador equivalente a la regex de Qwen2 / Llama 3:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,k}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
pub fn pre_tokenize(text: &str, digits_max: usize) -> Vec<&str> {
    let cs: Vec<(usize, char)> = text.char_indices().collect();
    let n = cs.len();
    let at = |i: usize| -> usize { if i < n { cs[i].0 } else { text.len() } };
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let c = cs[i].1;
        // 1. contracciones
        if c == '\'' && i + 1 < n {
            let c1 = cs[i + 1].1.to_ascii_lowercase();
            let c2 = if i + 2 < n { cs[i + 2].1.to_ascii_lowercase() } else { '\0' };
            let len = match (c1, c2) {
                ('r', 'e') | ('v', 'e') | ('l', 'l') => 3,
                ('s', _) | ('t', _) | ('m', _) | ('d', _) => 2,
                _ => 0,
            };
            if len > 0 {
                out.push(&text[at(i)..at(i + len)]);
                i += len;
                continue;
            }
        }
        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        {
            let mut j = i;
            if !is_l(c) && c != '\r' && c != '\n' && !is_n(c) && i + 1 < n && is_l(cs[i + 1].1) {
                j += 1;
            }
            if j < n && is_l(cs[j].1) {
                while j < n && is_l(cs[j].1) {
                    j += 1;
                }
                out.push(&text[at(i)..at(j)]);
                i = j;
                continue;
            }
        }
        // 3. numeros
        if is_n(c) {
            let mut j = i;
            while j < n && is_n(cs[j].1) && j - i < digits_max {
                j += 1;
            }
            out.push(&text[at(i)..at(j)]);
            i = j;
            continue;
        }
        // 4. ` ?[^\s\p{L}\p{N}]+[\r\n]*`
        {
            let punct = |ch: char| !is_s(ch) && !is_l(ch) && !is_n(ch);
            let mut j = i;
            if c == ' ' && i + 1 < n && punct(cs[i + 1].1) {
                j += 1;
            }
            if j < n && punct(cs[j].1) {
                while j < n && punct(cs[j].1) {
                    j += 1;
                }
                while j < n && (cs[j].1 == '\r' || cs[j].1 == '\n') {
                    j += 1;
                }
                out.push(&text[at(i)..at(j)]);
                i = j;
                continue;
            }
        }
        // 5-7. espacios
        if is_s(c) {
            let mut j = i;
            let mut last_nl = None;
            while j < n && is_s(cs[j].1) {
                if cs[j].1 == '\r' || cs[j].1 == '\n' {
                    last_nl = Some(j);
                }
                j += 1;
            }
            if let Some(k) = last_nl {
                out.push(&text[at(i)..at(k + 1)]);
                i = k + 1;
                continue;
            }
            let run = j - i;
            let end = if j >= n { j } else if run > 1 { j - 1 } else { j };
            out.push(&text[at(i)..at(end)]);
            i = end;
            continue;
        }
        // respaldo: un caracter
        out.push(&text[at(i)..at(i + 1)]);
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::pre_tokenize;
    #[test]
    fn pretok() {
        assert_eq!(pre_tokenize("Hello world, it's 2024!\n\n  ok", 3), vec!["Hello", " world", ",", " it", "'s", " ", "202", "4", "!\n\n", " ", " ok"]);
        assert_eq!(pre_tokenize("a  b", 1), vec!["a", " ", " b"]);
    }
}
