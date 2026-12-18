//! Test-only GGUF v3 writer shared by the model-loader unit tests.

use crate::ggml::GgmlType;

type TensorRecord = (Vec<u8>, Vec<u64>, u32, u64, Vec<u8>);

/// A minimal GGUF v3 writer: metadata entries plus tensors with aligned data.
pub struct GgufBuilder {
    version: u32,
    meta: Vec<(Vec<u8>, u32, Vec<u8>)>,
    tensors: Vec<TensorRecord>,
    alignment: usize,
}

impl GgufBuilder {
    pub fn new(version: u32) -> Self {
        Self {
            version,
            meta: Vec::new(),
            tensors: Vec::new(),
            alignment: 32,
        }
    }

    fn push_str(buf: &mut Vec<u8>, s: &[u8]) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s);
    }

    pub fn add_meta_str(&mut self, key: &str, val: &str) {
        let mut v = Vec::new();
        Self::push_str(&mut v, val.as_bytes());
        self.meta.push((key.as_bytes().to_vec(), 8, v));
    }

    pub fn add_meta_u32(&mut self, key: &str, val: u32) {
        self.meta
            .push((key.as_bytes().to_vec(), 4, val.to_le_bytes().to_vec()));
    }

    pub fn add_meta_i32(&mut self, key: &str, val: i32) {
        self.meta
            .push((key.as_bytes().to_vec(), 5, val.to_le_bytes().to_vec()));
    }

    pub fn add_meta_f32(&mut self, key: &str, val: f32) {
        self.meta
            .push((key.as_bytes().to_vec(), 6, val.to_le_bytes().to_vec()));
    }

    pub fn add_meta_bool(&mut self, key: &str, val: bool) {
        self.meta
            .push((key.as_bytes().to_vec(), 7, vec![val as u8]));
    }

    pub fn add_meta_array_u32(&mut self, key: &str, vals: &[u32]) {
        let mut payload = Vec::new();
        payload.extend_from_slice(&4u32.to_le_bytes());
        payload.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        self.meta.push((key.as_bytes().to_vec(), 9, payload));
    }

    pub fn add_meta_raw(&mut self, key: &[u8], tag: u32, payload: Vec<u8>) {
        self.meta.push((key.to_vec(), tag, payload));
    }

    pub fn add_tensor(&mut self, name: &[u8], dims: &[u64], ty: GgmlType, data: Vec<u8>) {
        let align = self.alignment;
        let offset = self
            .tensors
            .last()
            .map(|(_, _, _, off, prev)| {
                let end = (*off as usize) + prev.len();
                let rem = end % align;
                if rem == 0 { end } else { end + (align - rem) }
            })
            .unwrap_or(0) as u64;
        self.tensors
            .push((name.to_vec(), dims.to_vec(), ty.to_u32(), offset, data));
    }

    pub fn add_tensor_raw(
        &mut self,
        name: &[u8],
        dims: &[u64],
        raw_ty: u32,
        offset: u64,
        data: Vec<u8>,
    ) {
        self.tensors
            .push((name.to_vec(), dims.to_vec(), raw_ty, offset, data));
    }

    pub fn build(self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.meta.len() as u64).to_le_bytes());
        for (k, tag, payload) in &self.meta {
            Self::push_str(&mut out, k);
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(payload);
        }
        for (name, dims, ty, off, _) in &self.tensors {
            Self::push_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
        }
        let align = self.alignment.max(1);
        let rem = out.len() % align;
        let data_start = if rem == 0 {
            out.len()
        } else {
            out.len() + (align - rem)
        };
        out.resize(data_start, 0);
        for (_, _, _, off, data) in self.tensors {
            let start = data_start + off as usize;
            if start + data.len() > out.len() {
                out.resize(start + data.len(), 0);
            }
            out[start..start + data.len()].copy_from_slice(&data);
        }
        out
    }
}
