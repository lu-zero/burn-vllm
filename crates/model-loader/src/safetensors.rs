//! Minimal mmap safetensors reader, including sharded indexes.




/// Safetensors element type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F16,
    BF16,
    F32,
    F64,
}

impl Dtype {
    fn parse(text: &str) -> Result<Self> {
        Ok(match text {
            "BOOL" => Self::Bool,
            "U8" => Self::U8,
            "I8" => Self::I8,
            "U16" => Self::U16,
            "I16" => Self::I16,
            "U32" => Self::U32,
            "I32" => Self::I32,
            "U64" => Self::U64,
            "I64" => Self::I64,
            "F16" => Self::F16,
            "BF16" => Self::BF16,
            "F32" => Self::F32,
            "F64" => Self::F64,
            other => {
                return Err(StReadError(format!("unknown dtype {other:?}")).into());
            }
        })
    }

    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::BF16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }
}

/// One tensor's header entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// Byte offsets relative to the data section.
    pub data_offsets: (usize, usize),
}

impl TensorInfo {
    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Byte length.
    pub fn nbytes(&self) -> usize {
        self.data_offsets.1 - self.data_offsets.0
    }
}

/// A borrowed tensor view.
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    pub name: &'a str,
    pub dtype: Dtype,
    pub shape: &'a [usize],
    pub data: &'a [u8],
}

/// One mmap'd safetensors file.
pub struct SafeTensors {
    path: PathBuf,
    mmap: Mmap,
    data_start: usize,
    tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
    metadata: HashMap<String, String>,
}

impl SafeTensors {
    /// Open and validate a safetensors file.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 8 {
            return Err(StReadError(format!(
                "{}: shorter than the 8-byte header length",
                path.display()
            ))
            .into());
        }
        let header_len = u64::from_le_bytes(mmap[..8].try_into().unwrap()) as usize;
        let data_start = 8usize.checked_add(header_len).ok_or_else(|| {
            StReadError(format!("{}: header length overflow", path.display()))
        })?;
        if data_start > mmap.len() {
            return Err(StReadError(format!(
                "{}: header ends at {data_start}, file is {} bytes",
                path.display(),
                mmap.len()
            ))
            .into());
        }
        let header: serde_json::Value = serde_json::from_slice(&mmap[8..data_start])
            .map_err(|err| StReadError(format!("{}: header JSON: {err}", path.display())))?;
        let object = header.as_object().ok_or_else(|| {
            StReadError(format!("{}: header is not a JSON object", path.display()))
        })?;

        let mut tensors = Vec::new();
        let mut index = HashMap::new();
        let mut metadata = HashMap::new();
        for (name, value) in object {
            if name == "__metadata__" {
                if let Some(map) = value.as_object() {
                    for (key, value) in map {
                        if let Some(value) = value.as_str() {
                            metadata.insert(key.clone(), value.to_string());
                        }
                    }
                }
                continue;
            }
            let dtype_text = value["dtype"]
                .as_str()
                .ok_or_else(|| StReadError(format!("{name}: missing dtype")))?;
            let dtype = Dtype::parse(dtype_text)?;
            let shape = value["shape"]
                .as_array()
                .ok_or_else(|| StReadError(format!("{name}: missing shape")))?
                .iter()
                .map(|dim| {
                    dim.as_u64()
                        .map(|dim| dim as usize)
                        .ok_or_else(|| StReadError(format!("{name}: invalid shape")))
                })
                .collect::<std::result::Result<Vec<_>, StReadError>>()?;
            let offsets = value["data_offsets"]
                .as_array()
                .ok_or_else(|| StReadError(format!("{name}: missing data_offsets")))?;
            if offsets.len() != 2 {
                return Err(StReadError(format!(
                    "{name}: data_offsets must have two entries"
                ))
                .into());
            }
            let start = offsets[0].as_u64().unwrap_or(0) as usize;
            let end = offsets[1].as_u64().unwrap_or(0) as usize;
            if end < start || data_start + end > mmap.len() {
                return Err(StReadError(format!(
                    "{name}: data [{start}, {end}) outside the file"
                ))
                .into());
            }
            index.insert(name.clone(), tensors.len());
            tensors.push(TensorInfo {
                name: name.clone(),
                dtype,
                shape,
                data_offsets: (start, end),
            });
        }

        Ok(Self {
            path: path.to_path_buf(),
            mmap,
            data_start,
            tensors,
            index,
            metadata,
        })
    }

    /// File path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Header metadata entries.
    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    /// Tensor headers in file order.
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// Look up one tensor by name.
    pub fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        self.index
            .get(name)
            .and_then(|index| self.tensor_at(*index))
    }

    fn tensor_at(&self, index: usize) -> Option<TensorView<'_>> {
        let info = self.tensors.get(index)?;
        let start = self.data_start + info.data_offsets.0;
        let end = self.data_start + info.data_offsets.1;
        Some(TensorView {
            name: &info.name,
            dtype: info.dtype,
            shape: &info.shape,
            data: &self.mmap[start..end],
        })
    }
}

/// A single safetensors file or a sharded model directory.
pub struct ShardedSafeTensors {
    shards: Vec<SafeTensors>,
    index: HashMap<String, (usize, usize)>,
}

impl ShardedSafeTensors {
    /// Open a model directory (or one shard/index path).
    pub fn open(path: &Path) -> Result<Self> {
        let directory = if path.is_dir() {
            path.to_path_buf()
        } else {
            path.parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."))
        };

        let single = directory.join("model.safetensors");
        if single.is_file() {
            let shard = SafeTensors::open(&single)?;
            let index = shard
                .tensors
                .iter()
                .enumerate()
                .map(|(i, info)| (info.name.clone(), (0, i)))
                .collect();
            return Ok(Self {
                shards: vec![shard],
                index,
            });
        }

        let index_path = directory.join("model.safetensors.index.json");
        let index: serde_json::Value = serde_json::from_slice(&fs::read(&index_path)?)
            .map_err(|err| StReadError(format!("{}: {err}", index_path.display())))?;
        let weight_map = index["weight_map"].as_object().ok_or_else(|| {
            StReadError(format!("{}: missing weight_map", index_path.display()))
        })?;

        let mut files = Vec::<String>::new();
        for file in weight_map.values() {
            let file = file.as_str().ok_or_else(|| {
                StReadError(format!("{}: non-string shard name", index_path.display()))
            })?;
            if !files.iter().any(|known| known == file) {
                files.push(file.to_string());
            }
        }
        let shards = files
            .iter()
            .map(|file| SafeTensors::open(&directory.join(file)))
            .collect::<Result<Vec<_>>>()?;
        let file_index: HashMap<&str, usize> = files
            .iter()
            .enumerate()
            .map(|(i, file)| (file.as_str(), i))
            .collect();

        let mut tensors = HashMap::new();
        for (name, file) in weight_map {
            let file = file.as_str().unwrap();
            let shard = file_index[file];
            let tensor =
                shards[shard].index.get(name).copied().ok_or_else(|| {
                    StReadError(format!("{name}: missing from shard {file}"))
                })?;
            tensors.insert(name.clone(), (shard, tensor));
        }
        Ok(Self {
            shards,
            index: tensors,
        })
    }

    /// Shard files.
    pub fn shards(&self) -> &[SafeTensors] {
        &self.shards
    }

    /// All tensor names.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.index.keys().map(String::as_str)
    }

    /// Look up one tensor by name.
    pub fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        let (shard, index) = *self.index.get(name)?;
        self.shards[shard].tensor_at(index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(path: &Path, entries: &[(&str, &[usize], &[u8])]) {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, bytes) in entries {
            let start = data.len();
            data.extend_from_slice(bytes);
            header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, data.len()],
                }),
            );
        }
        let mut head = serde_json::to_vec(&header).unwrap();
        head.resize(head.len().div_ceil(8) * 8, b' ');
        let mut out = Vec::new();
        out.extend_from_slice(&(head.len() as u64).to_le_bytes());
        out.extend_from_slice(&head);
        out.extend_from_slice(&data);
        fs::write(path, out).unwrap();
    }

    #[test]
    fn reads_a_single_shard() {
        let dir = std::env::temp_dir().join(format!("model-loader-st-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.safetensors");
        write(
            &path,
            &[
                ("a", &[2], &1.0f32.to_le_bytes().repeat(2)),
                (
                    "b",
                    &[1, 2],
                    &[2.0f32, 3.0]
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect::<Vec<_>>(),
                ),
            ],
        );
        let shard = SafeTensors::open(&path).unwrap();
        let a = shard.tensor("a").unwrap();
        assert_eq!(a.dtype, Dtype::F32);
        assert_eq!(a.shape, &[2]);
        assert_eq!(a.data.len(), 8);
        assert!(shard.tensor("missing").is_none());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn follows_a_shard_index() {
        let dir = std::env::temp_dir().join(format!("model-loader-st-idx-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let one = dir.join("model-00001-of-00002.safetensors");
        let two = dir.join("model-00002-of-00002.safetensors");
        write(&one, &[("a", &[1], &1.0f32.to_le_bytes())]);
        write(&two, &[("b", &[1], &2.0f32.to_le_bytes())]);
        let index = serde_json::json!({
            "weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}
        });
        fs::write(dir.join("model.safetensors.index.json"), index.to_string()).unwrap();
        let sharded = ShardedSafeTensors::open(&dir).unwrap();
        assert_eq!(sharded.tensor("a").unwrap().data.len(), 4);
        assert_eq!(sharded.tensor("b").unwrap().data.len(), 4);
        assert_eq!(sharded.names().count(), 2);
        fs::remove_dir_all(&dir).unwrap();
    }
}

use std::collections::HashMap;
use std::fs;
use std::fs::File;
use std::path::{Path, PathBuf};
use memmap2::Mmap;
use std::collections::BTreeMap;
use std::ops::Range;
use crate::error::{Error, Result, SafetensorsError, StReadError};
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
mod tests_safetensors {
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
