//! Backend-neutral safetensors reader over a read-only mmap or byte buffer.
//!
//! HuggingFace checkpoints store one JSON header (tensor name -> dtype, shape and byte
//! offsets) followed by the raw tensor data. Shapes here are the HF/PyTorch convention:
//! row-major, outermost dimension first -- the opposite of GGUF's `dims[0]`-contiguous order.

use std::collections::BTreeMap;
use std::fs::File;
use std::ops::Range;
use std::path::{Path, PathBuf};

use memmap2::Mmap;

use crate::error::{Error, Result, SafetensorsError};

/// Element type of a safetensors tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StDtype {
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
    F8E4M3,
    F8E5M2,
}

impl StDtype {
    /// Parse the header's dtype string (`"F32"`, `"BF16"`, ...).
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "F64" => Self::F64,
            "F32" => Self::F32,
            "F16" => Self::F16,
            "BF16" => Self::BF16,
            "I64" => Self::I64,
            "I32" => Self::I32,
            "I16" => Self::I16,
            "I8" => Self::I8,
            "U8" => Self::U8,
            "BOOL" => Self::Bool,
            "F8_E4M3" => Self::F8E4M3,
            "F8_E5M2" => Self::F8E5M2,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F64 => "F64",
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::I64 => "I64",
            Self::I32 => "I32",
            Self::I16 => "I16",
            Self::I8 => "I8",
            Self::U8 => "U8",
            Self::Bool => "BOOL",
            Self::F8E4M3 => "F8_E4M3",
            Self::F8E5M2 => "F8_E5M2",
        }
    }

    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::I8 | Self::U8 | Self::Bool | Self::F8E4M3 | Self::F8E5M2 => 1,
        }
    }
}

/// One tensor's header entry: dtype, HF-order shape and byte range in the data section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StTensor {
    pub dtype: StDtype,
    pub shape: Vec<usize>,
    /// Byte range relative to the start of the data section.
    pub offsets: Range<usize>,
}

impl StTensor {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn nbytes(&self) -> usize {
        self.offsets.len()
    }
}

enum Backing {
    Mmap(Mmap),
    Bytes(Vec<u8>),
}

impl Backing {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m,
            Self::Bytes(b) => b,
        }
    }
}

/// A memory-mapped safetensors file with a validated tensor directory.
pub struct Safetensors {
    backing: Backing,
    data_start: usize,
    tensors: BTreeMap<String, StTensor>,
}

impl Safetensors {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).map_err(|e| Error::io(Some(path.to_path_buf()), e))?;
        // SAFETY: the mapping is read-only and the file is not mutated through this handle.
        let mmap =
            unsafe { Mmap::map(&file) }.map_err(|e| Error::io(Some(PathBuf::from(path)), e))?;
        Self::parse(Backing::Mmap(mmap))
    }

    /// Parse an in-memory safetensors file (used by tests and by callers that already
    /// hold the bytes).
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::parse(Backing::Bytes(bytes))
    }

    fn parse(backing: Backing) -> Result<Self> {
        let buf = backing.as_slice();
        if buf.len() < 8 {
            return Err(SafetensorsError::HeaderTooShort { len: buf.len() }.into());
        }
        let header_len = u64::from_le_bytes(buf[..8].try_into().unwrap());
        let data_start = 8usize
            .checked_add(usize::try_from(header_len).map_err(|_| {
                SafetensorsError::HeaderLength {
                    header: header_len,
                    file_len: buf.len(),
                }
            })?)
            .filter(|&end| end <= buf.len())
            .ok_or(SafetensorsError::HeaderLength {
                header: header_len,
                file_len: buf.len(),
            })?;
        let header: serde_json::Value = serde_json::from_slice(&buf[8..data_start])
            .map_err(|e| SafetensorsError::InvalidHeader(e.to_string()))?;
        let entries = header
            .as_object()
            .ok_or_else(|| SafetensorsError::InvalidHeader("header is not a JSON object".into()))?;
        let data_len = buf.len() - data_start;
        let mut tensors = BTreeMap::new();
        for (name, value) in entries {
            if name == "__metadata__" {
                continue;
            }
            let dtype_name = value.get("dtype").and_then(|v| v.as_str()).ok_or_else(|| {
                SafetensorsError::MissingField {
                    what: format!("tensor {name:?}"),
                    field: "dtype",
                }
            })?;
            let dtype = StDtype::from_name(dtype_name).ok_or_else(|| {
                SafetensorsError::InvalidHeader(format!(
                    "tensor {name:?}: unknown dtype {dtype_name}"
                ))
            })?;
            let shape = value
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| SafetensorsError::MissingField {
                    what: format!("tensor {name:?}"),
                    field: "shape",
                })?
                .iter()
                .map(|d| {
                    d.as_u64()
                        .and_then(|d| usize::try_from(d).ok())
                        .ok_or_else(|| SafetensorsError::InvalidField {
                            what: format!("tensor {name:?}"),
                            field: "shape",
                            value: d.to_string(),
                        })
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let offsets = value
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .filter(|a| a.len() == 2)
                .ok_or_else(|| SafetensorsError::MissingField {
                    what: format!("tensor {name:?}"),
                    field: "data_offsets",
                })?;
            let bounds: Vec<usize> = offsets
                .iter()
                .map(|o| {
                    o.as_u64()
                        .and_then(|o| usize::try_from(o).ok())
                        .ok_or_else(|| SafetensorsError::InvalidField {
                            what: format!("tensor {name:?}"),
                            field: "data_offsets",
                            value: o.to_string(),
                        })
                })
                .collect::<std::result::Result<_, _>>()?;
            let (begin, end) = (bounds[0], bounds[1]);
            if begin > end || end > data_len {
                return Err(SafetensorsError::TensorOutOfBounds {
                    tensor: name.clone(),
                    end,
                    data_len,
                }
                .into());
            }
            let tensor = StTensor {
                dtype,
                shape,
                offsets: begin..end,
            };
            let expected = tensor.numel().checked_mul(dtype.size()).ok_or_else(|| {
                SafetensorsError::InvalidField {
                    what: format!("tensor {name:?}"),
                    field: "shape",
                    value: "element count overflows".into(),
                }
            })?;
            if expected != tensor.nbytes() {
                return Err(SafetensorsError::SizeMismatch {
                    tensor: name.clone(),
                    shape: tensor.shape.clone(),
                    dtype: dtype.name().to_owned(),
                    expected,
                    actual: tensor.nbytes(),
                }
                .into());
            }
            tensors.insert(name.clone(), tensor);
        }
        Ok(Self {
            backing,
            data_start,
            tensors,
        })
    }

    pub fn tensor(&self, name: &str) -> Result<&StTensor> {
        self.tensors.get(name).ok_or_else(|| {
            SafetensorsError::MissingTensor {
                name: name.to_owned(),
            }
            .into()
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        Ok(&self.tensor(name)?.shape)
    }

    /// Raw bytes of a tensor.
    pub fn bytes(&self, t: &StTensor) -> &[u8] {
        let start = self.data_start + t.offsets.start;
        let end = self.data_start + t.offsets.end;
        &self.backing.as_slice()[start..end]
    }

    /// Decode a tensor to f32. `F32`, `F16` and `BF16` are supported; the weights of the
    /// Olmicro checkpoints are BF16.
    pub fn read_f32(&self, t: &StTensor) -> Result<Vec<f32>> {
        let raw = self.bytes(t);
        let out: Vec<f32> = match t.dtype {
            StDtype::F32 => raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect(),
            StDtype::F16 => raw
                .chunks_exact(2)
                .map(|b| half::f16::from_bits(u16::from_le_bytes(b.try_into().unwrap())).to_f32())
                .collect(),
            StDtype::BF16 => raw
                .chunks_exact(2)
                .map(|b| {
                    let bits = u16::from_le_bytes(b.try_into().unwrap()) as u32;
                    f32::from_bits(bits << 16)
                })
                .collect(),
            other => {
                return Err(SafetensorsError::UnsupportedDtype {
                    dtype: other.name().to_owned(),
                }
                .into());
            }
        };
        Ok(out)
    }

    /// Decode a named tensor to f32.
    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        self.read_f32(self.tensor(name)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal safetensors file: `[u64 header_len] [JSON header] [data...]`.
    fn build(entries: &[(&str, StDtype, Vec<usize>, Vec<u8>)]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in entries {
            let begin = data.len();
            data.extend_from_slice(bytes);
            header.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": dtype.name(),
                    "shape": shape,
                    "data_offsets": [begin, data.len()],
                }),
            );
        }
        let json = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut out = Vec::new();
        out.extend_from_slice(&(json.len() as u64).to_le_bytes());
        out.extend_from_slice(&json);
        out.extend_from_slice(&data);
        out
    }

    #[test]
    fn reads_f32_and_bf16() {
        let f32_bytes: Vec<u8> = [1.5f32, -2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let bf16_bits = 0x3fc0u16; // 1.5 in bf16
        let bf16_bytes = bf16_bits.to_le_bytes().to_vec();
        let file = build(&[
            ("a", StDtype::F32, vec![2], f32_bytes),
            ("b", StDtype::BF16, vec![1], bf16_bytes),
        ]);
        let st = Safetensors::from_bytes(file).unwrap();
        assert_eq!(st.tensor_f32("a").unwrap(), vec![1.5, -2.0]);
        assert_eq!(st.tensor_f32("b").unwrap(), vec![1.5]);
        assert_eq!(st.shape("a").unwrap(), &[2]);
    }

    #[test]
    fn rejects_out_of_bounds_and_size_mismatch() {
        let mut file = build(&[("a", StDtype::F32, vec![2], vec![0; 8])]);
        // Corrupt the header: claim a 4-element tensor with 8 bytes of data.
        let header_len = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        let json = String::from_utf8(file[8..8 + header_len].to_vec()).unwrap();
        let bad = json.replace("\"shape\":[2]", "\"shape\":[4]");
        let mut out = Vec::new();
        out.extend_from_slice(&(bad.len() as u64).to_le_bytes());
        out.extend_from_slice(bad.as_bytes());
        out.extend_from_slice(&file[8 + header_len..]);
        file = out;
        assert!(matches!(
            Safetensors::from_bytes(file).err().unwrap(),
            Error::Safetensors(SafetensorsError::SizeMismatch { .. })
        ));
    }

    #[test]
    fn rejects_truncated_file() {
        assert!(matches!(
            Safetensors::from_bytes(vec![0u8; 3]).err().unwrap(),
            Error::Safetensors(SafetensorsError::HeaderTooShort { .. })
        ));
    }
}
