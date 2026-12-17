//! Backend-neutral safetensors readers: one over a read-only mmap or byte buffer
//! (Olmicro), one for sharded indexes (EXL3, Megatron consolidated checkpoints).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::fs::File;
use std::ops::Range;
use std::path::{Path, PathBuf};

use memmap2::Mmap;

use crate::error::{Error, Exl3Error, Result, SafetensorsError};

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
    F8E4M3,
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
            "F8_E4M3" => Self::F8E4M3,
            other => {
                return Err(Exl3Error(format!("unknown dtype {other:?}")).into());
            }
        })
    }

    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 | Self::F8E4M3 => 1,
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
        let file = File::open(path).map_err(|e| Error::io(Some(path.to_path_buf()), e))?;
        // SAFETY: the mapping is read-only and the file is not mutated through this handle.
        let mmap =
            unsafe { Mmap::map(&file) }.map_err(|e| Error::io(Some(path.to_path_buf()), e))?;
        if mmap.len() < 8 {
            return Err(Exl3Error(format!(
                "{}: shorter than the 8-byte header length",
                path.display()
            ))
            .into());
        }
        let header_len = u64::from_le_bytes(mmap[..8].try_into().unwrap()) as usize;
        let data_start = 8usize
            .checked_add(header_len)
            .ok_or_else(|| Exl3Error(format!("{}: header length overflow", path.display())))?;
        if data_start > mmap.len() {
            return Err(Exl3Error(format!(
                "{}: header ends at {data_start}, file is {} bytes",
                path.display(),
                mmap.len()
            ))
            .into());
        }
        let header: serde_json::Value = serde_json::from_slice(&mmap[8..data_start])
            .map_err(|err| Exl3Error(format!("{}: header JSON: {err}", path.display())))?;
        let object = header
            .as_object()
            .ok_or_else(|| Exl3Error(format!("{}: header is not a JSON object", path.display())))?;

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
                .ok_or_else(|| Exl3Error(format!("{name}: missing dtype")))?;
            let dtype = Dtype::parse(dtype_text)?;
            let shape = value["shape"]
                .as_array()
                .ok_or_else(|| Exl3Error(format!("{name}: missing shape")))?
                .iter()
                .map(|dim| {
                    dim.as_u64()
                        .map(|dim| dim as usize)
                        .ok_or_else(|| Exl3Error(format!("{name}: invalid shape")))
                })
                .collect::<std::result::Result<Vec<_>, Exl3Error>>()?;
            let offsets = value["data_offsets"]
                .as_array()
                .ok_or_else(|| Exl3Error(format!("{name}: missing data_offsets")))?;
            if offsets.len() != 2 {
                return Err(
                    Exl3Error(format!("{name}: data_offsets must have two entries")).into(),
                );
            }
            let start = offsets[0].as_u64().unwrap_or(0) as usize;
            let end = offsets[1].as_u64().unwrap_or(0) as usize;
            let in_bounds =
                end >= start && data_start.checked_add(end).is_some_and(|e| e <= mmap.len());
            if !in_bounds {
                return Err(
                    Exl3Error(format!("{name}: data [{start}, {end}) outside the file")).into(),
                );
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

/// Metadata recorded by a sharded safetensors index file.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IndexMetadata {
    /// Total byte size of all shards, when the index declares it.
    pub total_size: Option<u64>,
}

/// A single safetensors file or a sharded model directory.
pub struct ShardedSafeTensors {
    shards: Vec<SafeTensors>,
    index: HashMap<String, (usize, usize)>,
    metadata: IndexMetadata,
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
                metadata: IndexMetadata::default(),
            });
        }

        Self::open_with_index(&directory, "model.safetensors.index.json")
    }

    /// Open a sharded checkpoint through an explicitly named index file, e.g.
    /// `consolidated.safetensors.index.json` for Megatron-style consolidated checkpoints.
    pub fn open_with_index(directory: &Path, index_file: &str) -> Result<Self> {
        let index_path = directory.join(index_file);
        let bytes = fs::read(&index_path).map_err(|e| Error::io(Some(index_path.clone()), e))?;
        let index: serde_json::Value = serde_json::from_slice(&bytes).map_err(|err| {
            SafetensorsError::InvalidHeader(format!("{}: {err}", index_path.display()))
        })?;
        let metadata = IndexMetadata {
            total_size: match index.get("metadata").and_then(|m| m.get("total_size")) {
                None => None,
                Some(value) => Some(value.as_u64().ok_or_else(|| {
                    SafetensorsError::InvalidHeader(format!(
                        "{}: metadata.total_size is not an unsigned integer",
                        index_path.display()
                    ))
                })?),
            },
        };
        let weight_map = index
            .get("weight_map")
            .and_then(|m| m.as_object())
            .ok_or_else(|| SafetensorsError::MissingField {
                what: index_path.display().to_string(),
                field: "weight_map",
            })?;

        let mut files = BTreeSet::new();
        let mut entries = Vec::with_capacity(weight_map.len());
        for (name, file) in weight_map {
            let file = file
                .as_str()
                .ok_or_else(|| SafetensorsError::InvalidField {
                    what: format!("tensor {name:?}"),
                    field: "weight_map",
                    value: file.to_string(),
                })?;
            files.insert(file.to_string());
            entries.push((name.as_str(), file));
        }

        let files: Vec<String> = files.into_iter().collect();
        let shards = files
            .iter()
            .map(|file| SafeTensors::open(&directory.join(file)))
            .collect::<Result<Vec<_>>>()?;
        let file_index: HashMap<&str, usize> = files
            .iter()
            .enumerate()
            .map(|(i, file)| (file.as_str(), i))
            .collect();

        let mut tensors = HashMap::with_capacity(entries.len());
        for (name, file) in entries {
            let shard = file_index[file];
            let tensor = shards[shard].index.get(name).copied().ok_or_else(|| {
                SafetensorsError::MissingTensor {
                    name: format!("{name} in shard {file}"),
                }
            })?;
            tensors.insert(name.to_string(), (shard, tensor));
        }
        Ok(Self {
            shards,
            index: tensors,
            metadata,
        })
    }

    /// Index metadata (`total_size`).
    pub fn metadata(&self) -> &IndexMetadata {
        &self.metadata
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

    /// Look up one tensor by name, failing with [`SafetensorsError::MissingTensor`]
    /// when the index does not contain it.
    pub fn tensor_required(&self, name: &str) -> Result<TensorView<'_>> {
        self.tensor(name).ok_or_else(|| {
            SafetensorsError::MissingTensor {
                name: name.to_string(),
            }
            .into()
        })
    }
}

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
    use std::time::{SystemTime, UNIX_EPOCH};

    const CONSOLIDATED: &str = "consolidated.safetensors.index.json";

    /// Builds a safetensors file from (name, dtype, shape, raw bytes) entries.
    fn st_bytes(entries: &[(&str, &str, &[usize], &[u8])]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, raw) in entries {
            let start = data.len();
            data.extend_from_slice(raw);
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, data.len()],
                }),
            );
        }
        let header = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(&header);
        file.extend_from_slice(&data);
        file
    }

    fn bf16(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!(
                "burn_vllm_st_{label}_{}_{nanos}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_index(dir: &Path, name: &str, index: serde_json::Value) {
        fs::write(dir.join(name), serde_json::to_vec(&index).unwrap()).unwrap();
    }

    /// Two shards with Megatron-style names covering every supported dtype.
    fn consolidated_checkpoint() -> TempDir {
        let dir = TempDir::new("consolidated");
        let shard1 = dir.path().join("consolidated-00001-of-00004.safetensors");
        let shard2 = dir.path().join("consolidated-00002-of-00004.safetensors");
        fs::write(
            &shard1,
            st_bytes(&[
                (
                    "layers.12.attention.wq.weight",
                    "BF16",
                    &[2, 2],
                    &bf16(&[1.0, 2.0, 3.0, 4.0]),
                ),
                (
                    "layers.12.attention.wq.qscale_weight",
                    "F32",
                    &[2],
                    &f32_bytes(&[0.5, 0.25]),
                ),
                (
                    "layers.12.experts.0.w1.weight",
                    "U8",
                    &[2, 3],
                    &[0xA5, 0x5A, 0x01, 0x02, 0x03, 0x04],
                ),
                (
                    "layers.12.attention.indexer.wk.weight",
                    "F8_E4M3",
                    &[4],
                    &[0x00, 0x38, 0xB8, 0x7E],
                ),
            ]),
        )
        .unwrap();
        fs::write(
            &shard2,
            st_bytes(&[
                (
                    "mtp_layers.0.gate.weight",
                    "BF16",
                    &[1, 2],
                    &bf16(&[-1.5, 0.5]),
                ),
                (
                    "tok_embeddings.weight",
                    "F32",
                    &[2],
                    &f32_bytes(&[9.0, -9.0]),
                ),
                ("mtp_norm.weight", "F32", &[3], &f32_bytes(&[1.0, 2.0, 3.0])),
            ]),
        )
        .unwrap();
        write_index(
            dir.path(),
            CONSOLIDATED,
            serde_json::json!({
                "metadata": { "total_size": 4096 },
                "weight_map": {
                    "layers.12.attention.wq.weight": "consolidated-00001-of-00004.safetensors",
                    "layers.12.attention.wq.qscale_weight": "consolidated-00001-of-00004.safetensors",
                    "layers.12.experts.0.w1.weight": "consolidated-00001-of-00004.safetensors",
                    "layers.12.attention.indexer.wk.weight": "consolidated-00001-of-00004.safetensors",
                    "mtp_layers.0.gate.weight": "consolidated-00002-of-00004.safetensors",
                    "tok_embeddings.weight": "consolidated-00002-of-00004.safetensors",
                    "mtp_norm.weight": "consolidated-00002-of-00004.safetensors",
                },
            }),
        );
        dir
    }

    fn expect_err(result: Result<ShardedSafeTensors>) -> Error {
        match result {
            Ok(_) => panic!("expected an error, got a reader"),
            Err(err) => err,
        }
    }

    #[test]
    fn consolidated_index_parses_and_tensors_resolve_across_shards() {
        let dir = consolidated_checkpoint();
        let reader = ShardedSafeTensors::open_with_index(dir.path(), CONSOLIDATED).unwrap();

        assert_eq!(reader.shards().len(), 2);
        assert_eq!(reader.metadata().total_size, Some(4096));
        assert_eq!(reader.names().count(), 7);

        // The index routes each Megatron name to the shard that actually holds it.
        assert!(
            reader.shards()[0]
                .tensor("layers.12.attention.wq.weight")
                .is_some()
        );
        assert!(
            reader.shards()[0]
                .tensor("mtp_layers.0.gate.weight")
                .is_none()
        );
        assert!(
            reader.shards()[1]
                .tensor("mtp_layers.0.gate.weight")
                .is_some()
        );

        let wq = reader
            .tensor_required("layers.12.attention.wq.weight")
            .unwrap();
        assert_eq!(wq.dtype, Dtype::BF16);
        assert_eq!(wq.shape, &[2, 2]);
        assert_eq!(wq.data, bf16(&[1.0, 2.0, 3.0, 4.0]));

        let gate = reader.tensor_required("mtp_layers.0.gate.weight").unwrap();
        assert_eq!(gate.dtype, Dtype::BF16);
        assert_eq!(gate.shape, &[1, 2]);
        assert_eq!(gate.data, bf16(&[-1.5, 0.5]));

        let expert = reader
            .tensor_required("layers.12.experts.0.w1.weight")
            .unwrap();
        assert_eq!(expert.dtype, Dtype::U8);
        assert_eq!(expert.shape, &[2, 3]);
        assert_eq!(expert.data, &[0xA5, 0x5A, 0x01, 0x02, 0x03, 0x04]);

        let scale = reader
            .tensor_required("layers.12.attention.wq.qscale_weight")
            .unwrap();
        assert_eq!(scale.dtype, Dtype::F32);
        assert_eq!(scale.data, f32_bytes(&[0.5, 0.25]));

        let fp8 = reader
            .tensor_required("layers.12.attention.indexer.wk.weight")
            .unwrap();
        assert_eq!(fp8.dtype, Dtype::F8E4M3);
        assert_eq!(fp8.shape, &[4]);
        assert_eq!(fp8.data, &[0x00, 0x38, 0xB8, 0x7E]);
    }

    #[test]
    fn index_without_metadata_has_no_total_size() {
        let dir = TempDir::new("no-metadata");
        fs::write(
            dir.path().join("model-00001-of-00001.safetensors"),
            st_bytes(&[("a.weight", "F32", &[1], &f32_bytes(&[1.0]))]),
        )
        .unwrap();
        write_index(
            dir.path(),
            CONSOLIDATED,
            serde_json::json!({
                "weight_map": { "a.weight": "model-00001-of-00001.safetensors" },
            }),
        );
        let reader = ShardedSafeTensors::open_with_index(dir.path(), CONSOLIDATED).unwrap();
        assert_eq!(reader.metadata().total_size, None);
        assert_eq!(reader.tensor("a.weight").unwrap().data, f32_bytes(&[1.0]));
    }

    #[test]
    fn open_with_index_is_needed_for_consolidated_names() {
        let dir = consolidated_checkpoint();
        // `open` only knows model.safetensors[.index.json].
        assert!(matches!(
            ShardedSafeTensors::open(dir.path()),
            Err(Error::Io { path: Some(_), .. })
        ));
        assert!(ShardedSafeTensors::open_with_index(dir.path(), CONSOLIDATED).is_ok());
    }

    #[test]
    fn missing_index_is_an_io_error_with_the_path() {
        let dir = TempDir::new("missing-index");
        match expect_err(ShardedSafeTensors::open_with_index(
            dir.path(),
            CONSOLIDATED,
        )) {
            Error::Io {
                path: Some(path), ..
            } => assert!(path.ends_with(CONSOLIDATED), "path: {path:?}"),
            err => panic!("unexpected error: {err}"),
        }
    }

    #[test]
    fn missing_shard_is_an_io_error_with_the_path() {
        let dir = TempDir::new("missing-shard");
        write_index(
            dir.path(),
            CONSOLIDATED,
            serde_json::json!({
                "metadata": { "total_size": 1 },
                "weight_map": { "a.weight": "consolidated-00009-of-00009.safetensors" },
            }),
        );
        match expect_err(ShardedSafeTensors::open_with_index(
            dir.path(),
            CONSOLIDATED,
        )) {
            Error::Io {
                path: Some(path), ..
            } => assert!(
                path.ends_with("consolidated-00009-of-00009.safetensors"),
                "path: {path:?}"
            ),
            err => panic!("unexpected error: {err}"),
        }
    }

    #[test]
    fn tensor_listed_in_index_but_absent_from_its_shard_is_reported() {
        let dir = TempDir::new("ghost-tensor");
        fs::write(
            dir.path().join("shard.safetensors"),
            st_bytes(&[("present.weight", "F32", &[1], &f32_bytes(&[1.0]))]),
        )
        .unwrap();
        write_index(
            dir.path(),
            CONSOLIDATED,
            serde_json::json!({
                "weight_map": { "ghost.weight": "shard.safetensors" },
            }),
        );
        match expect_err(ShardedSafeTensors::open_with_index(
            dir.path(),
            CONSOLIDATED,
        )) {
            Error::Safetensors(SafetensorsError::MissingTensor { name }) => {
                assert!(name.contains("ghost.weight"), "name: {name}");
                assert!(name.contains("shard.safetensors"), "name: {name}");
            }
            err => panic!("unexpected error: {err}"),
        }
    }

    #[test]
    fn malformed_index_is_rejected() {
        let dir = TempDir::new("bad-index");
        fs::write(dir.path().join(CONSOLIDATED), b"not json").unwrap();
        assert!(matches!(
            ShardedSafeTensors::open_with_index(dir.path(), CONSOLIDATED),
            Err(Error::Safetensors(SafetensorsError::InvalidHeader(_)))
        ));

        write_index(
            dir.path(),
            CONSOLIDATED,
            serde_json::json!({ "metadata": {} }),
        );
        assert!(matches!(
            ShardedSafeTensors::open_with_index(dir.path(), CONSOLIDATED),
            Err(Error::Safetensors(SafetensorsError::MissingField {
                field: "weight_map",
                ..
            }))
        ));

        write_index(
            dir.path(),
            CONSOLIDATED,
            serde_json::json!({ "weight_map": { "a.weight": 7 } }),
        );
        assert!(matches!(
            ShardedSafeTensors::open_with_index(dir.path(), CONSOLIDATED),
            Err(Error::Safetensors(SafetensorsError::InvalidField {
                field: "weight_map",
                ..
            }))
        ));
    }

    #[test]
    fn shard_header_offsets_past_the_file_are_rejected() {
        let dir = TempDir::new("bad-offsets");
        let header = serde_json::json!({
            "w.weight": { "dtype": "F32", "shape": [2], "data_offsets": [0, 8] },
        });
        let header = serde_json::to_vec(&header).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(&header);
        file.extend_from_slice(&[0u8; 4]);
        fs::write(dir.path().join("shard.safetensors"), file).unwrap();
        write_index(
            dir.path(),
            CONSOLIDATED,
            serde_json::json!({ "weight_map": { "w.weight": "shard.safetensors" } }),
        );
        match expect_err(ShardedSafeTensors::open_with_index(
            dir.path(),
            CONSOLIDATED,
        )) {
            Error::Exl3(Exl3Error(msg)) => {
                assert!(msg.contains("outside the file"), "msg: {msg}")
            }
            err => panic!("unexpected error: {err}"),
        }
    }

    #[test]
    fn missing_tensor_lookup_is_none_and_required_is_an_error() {
        let dir = consolidated_checkpoint();
        let reader = ShardedSafeTensors::open_with_index(dir.path(), CONSOLIDATED).unwrap();
        assert!(reader.tensor("nope.weight").is_none());
        match reader.tensor_required("nope.weight") {
            Err(Error::Safetensors(SafetensorsError::MissingTensor { name })) => {
                assert_eq!(name, "nope.weight");
            }
            other => panic!("unexpected result: {:?}", other.map(|_| ())),
        }
    }
}
