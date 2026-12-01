//! Lector de archivos GGUF (v2/v3) con mmap: cero copias de los pesos.

use crate::quant::GType;
use crate::sys::Mmap;
use std::collections::HashMap;
use std::path::Path;

pub type Result<T> = std::result::Result<T, String>;

#[derive(Debug, Clone)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Arr(Vec<Value>),
}

impl Value {
    pub fn as_i64(&self) -> Option<i64> {
        Some(match *self {
            Value::U8(v) => v as i64,
            Value::I8(v) => v as i64,
            Value::U16(v) => v as i64,
            Value::I16(v) => v as i64,
            Value::U32(v) => v as i64,
            Value::I32(v) => v as i64,
            Value::U64(v) => v as i64,
            Value::I64(v) => v,
            Value::Bool(b) => b as i64,
            Value::F32(v) => v as i64,
            Value::F64(v) => v as i64,
            _ => return None,
        })
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v as f64),
            Value::F64(v) => Some(v),
            _ => self.as_i64().map(|v| v as f64),
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Value::Str(s) = self { Some(s) } else { None }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        if let Value::Arr(a) = self { Some(a) } else { None }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub type_id: u32,
    pub offset: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }
}

pub struct Gguf {
    pub mmap: Mmap,
    pub version: u32,
    pub kv: HashMap<String, Value>,
    pub tensors: HashMap<String, TensorInfo>,
    #[allow(dead_code)]
    pub tensor_order: Vec<String>,
    pub data_offset: usize,
}

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.p + n > self.b.len() {
            return Err("GGUF truncado".into());
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> { Ok(self.take(1)?[0]) }
    fn u16(&mut self) -> Result<u16> { Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap())) }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        let b = self.take(n)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }
    fn value(&mut self, t: u32) -> Result<Value> {
        Ok(match t {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.u8()? as i8),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.u16()? as i16),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let at = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n.min(1 << 24));
                for _ in 0..n {
                    v.push(self.value(at)?);
                }
                Value::Arr(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            _ => return Err(format!("tipo de valor GGUF desconocido: {t}")),
        })
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Gguf> {
        let mmap = Mmap::open(path).map_err(|e| format!("no se pudo abrir {}: {e}", path.display()))?;
        let (version, kv, tensors, tensor_order, data_offset) = {
            let mut r = Rd { b: mmap.as_slice(), p: 0 };
            if r.take(4)? != b"GGUF" {
                return Err(format!("{} no es un archivo GGUF", path.display()));
            }
            let version = r.u32()?;
            if !(2..=3).contains(&version) {
                return Err(format!("version GGUF no soportada: {version}"));
            }
            let n_tensors = r.u64()? as usize;
            let n_kv = r.u64()? as usize;
            let mut kv = HashMap::new();
            for _ in 0..n_kv {
                let k = r.string()?;
                let t = r.u32()?;
                let v = r.value(t)?;
                kv.insert(k, v);
            }
            let mut tensors = HashMap::new();
            let mut order = Vec::new();
            for _ in 0..n_tensors {
                let name = r.string()?;
                let nd = r.u32()? as usize;
                let mut dims = Vec::with_capacity(nd);
                for _ in 0..nd {
                    dims.push(r.u64()?);
                }
                let type_id = r.u32()?;
                let offset = r.u64()?;
                order.push(name.clone());
                tensors.insert(name.clone(), TensorInfo { name, dims, type_id, offset });
            }
            let align = kv.get("general.alignment").and_then(|v| v.as_i64()).unwrap_or(32) as usize;
            let data_offset = r.p.div_ceil(align) * align;
            (version, kv, tensors, order, data_offset)
        };
        let g = Gguf { mmap, version, kv, tensors, tensor_order, data_offset };
        // Validar limites de cada tensor soportado.
        for t in g.tensors.values() {
            if let Some(ty) = GType::from_id(t.type_id) {
                let bytes = ty.row_bytes(t.n_elements() as usize);
                let end = g.data_offset as u64 + t.offset + bytes as u64;
                if end > g.mmap.len() as u64 {
                    return Err(format!("tensor {} fuera de los limites del archivo", t.name));
                }
            }
        }
        Ok(g)
    }

    pub fn get(&self, k: &str) -> Option<&Value> {
        self.kv.get(k)
    }
    pub fn get_i64(&self, k: &str) -> Option<i64> {
        self.kv.get(k).and_then(|v| v.as_i64())
    }
    #[allow(dead_code)]
    pub fn get_f64(&self, k: &str) -> Option<f64> {
        self.kv.get(k).and_then(|v| v.as_f64())
    }
    pub fn get_str(&self, k: &str) -> Option<&str> {
        self.kv.get(k).and_then(|v| v.as_str())
    }
    pub fn arch(&self) -> &str {
        self.get_str("general.architecture").unwrap_or("llama")
    }

    /// Bytes crudos de un tensor dentro del mmap.
    pub fn tensor_data(&self, t: &TensorInfo) -> &[u8] {
        let ty = GType::from_id(t.type_id).expect("tipo no soportado");
        let n = ty.row_bytes(t.n_elements() as usize);
        let start = self.data_offset + t.offset as usize;
        &self.mmap.as_slice()[start..start + n]
    }
}
