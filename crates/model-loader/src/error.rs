//! Strict error types for GGUF parsing, GGML block layouts, and model validation.

use std::fmt;
use std::path::PathBuf;

use crate::ggml::GgmlType;

/// Crate-wide result type using [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// Tag describing the type of a GGUF metadata [`Value`](crate::Value).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ValueKind {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F32,
    F64,
    Bool,
    Str,
    Array,
}

impl fmt::Display for ValueKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::U8 => "u8",
            Self::I8 => "i8",
            Self::U16 => "u16",
            Self::I16 => "i16",
            Self::U32 => "u32",
            Self::I32 => "i32",
            Self::U64 => "u64",
            Self::I64 => "i64",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::Bool => "bool",
            Self::Str => "string",
            Self::Array => "array",
        };
        f.write_str(s)
    }
}

/// Errors arising from GGML tensor type IDs, block alignment, and dequantization buffers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayoutError {
    UnsupportedGgmlType {
        raw: u32,
    },
    EmptyShape,
    BlockAlignment {
        ty: GgmlType,
        elements: u64,
        block_size: usize,
    },
    Overflow {
        ty: GgmlType,
        context: &'static str,
    },
    BufferLengthMismatch {
        ty: GgmlType,
        expected_bytes: usize,
        actual_bytes: usize,
    },
}

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedGgmlType { raw } => {
                write!(f, "unsupported ggml type id {raw}")
            }
            Self::EmptyShape => write!(f, "tensor shape must have at least one dimension"),
            Self::BlockAlignment {
                ty,
                elements,
                block_size,
            } => write!(
                f,
                "ggml type {ty}: element count {elements} is not divisible by block size {block_size}"
            ),
            Self::Overflow { ty, context } => {
                write!(
                    f,
                    "ggml type {ty}: integer overflow while computing {context}"
                )
            }
            Self::BufferLengthMismatch {
                ty,
                expected_bytes,
                actual_bytes,
            } => write!(
                f,
                "ggml type {ty}: expected {expected_bytes} source bytes, got {actual_bytes}"
            ),
        }
    }
}

impl std::error::Error for LayoutError {}

/// Errors arising from parsing a GGUF v2/v3 header, metadata table, or tensor directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseError {
    InvalidMagic {
        found: [u8; 4],
    },
    UnsupportedVersion {
        version: u32,
    },
    UnexpectedEof {
        offset: usize,
        needed: usize,
        available: usize,
    },
    Overflow {
        context: &'static str,
    },
    InvalidUtf8 {
        context: &'static str,
        offset: usize,
    },
    UnknownValueType {
        tag: u32,
    },
    UnsupportedGgmlType {
        raw: u32,
    },
    InvalidAlignment {
        alignment: u64,
    },
    DuplicateMetadataKey {
        key: String,
    },
    DuplicateTensor {
        name: String,
    },
    EmptyShape {
        name: String,
    },
    InvalidBlockLayout {
        name: String,
        ty: GgmlType,
        row_elements: u64,
        block_size: usize,
    },
    TensorOutOfBounds {
        name: String,
        offset: usize,
        nbytes: usize,
        file_len: usize,
    },
    NestingTooDeep {
        max_depth: usize,
    },
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic { found } => {
                write!(f, "gguf: invalid magic bytes {found:?}, expected b\"GGUF\"")
            }
            Self::UnsupportedVersion { version } => {
                write!(f, "gguf: unsupported version {version} (expected 2 or 3)")
            }
            Self::UnexpectedEof {
                offset,
                needed,
                available,
            } => write!(
                f,
                "gguf: unexpected end of file at offset {offset} (needed {needed} bytes, {available} available)"
            ),
            Self::Overflow { context } => {
                write!(f, "gguf: integer overflow while parsing {context}")
            }
            Self::InvalidUtf8 { context, offset } => {
                write!(f, "gguf: invalid UTF-8 in {context} at offset {offset}")
            }
            Self::UnknownValueType { tag } => {
                write!(f, "gguf: unknown metadata value type tag {tag}")
            }
            Self::UnsupportedGgmlType { raw } => {
                write!(f, "gguf: unsupported ggml tensor type id {raw}")
            }
            Self::InvalidAlignment { alignment } => {
                write!(
                    f,
                    "gguf: invalid general.alignment {alignment} (must be a positive integer)"
                )
            }
            Self::DuplicateMetadataKey { key } => {
                write!(f, "gguf: duplicate metadata key {key:?}")
            }
            Self::DuplicateTensor { name } => {
                write!(f, "gguf: duplicate tensor entry {name:?}")
            }
            Self::EmptyShape { name } => {
                write!(f, "gguf: tensor {name:?} has an empty shape")
            }
            Self::InvalidBlockLayout {
                name,
                ty,
                row_elements,
                block_size,
            } => write!(
                f,
                "gguf: tensor {name:?} ({ty}) row width {row_elements} is not divisible by block size {block_size}"
            ),
            Self::TensorOutOfBounds {
                name,
                offset,
                nbytes,
                file_len,
            } => write!(
                f,
                "gguf: tensor {name:?} (offset {offset} + {nbytes} bytes) exceeds file length {file_len}"
            ),
            Self::NestingTooDeep { max_depth } => {
                write!(
                    f,
                    "gguf: metadata array nesting exceeds maximum depth {max_depth}"
                )
            }
        }
    }
}

impl std::error::Error for ParseError {}

/// Errors arising from validating metadata, tensor shapes/dtypes, or unconsumed tensors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValidationError {
    MissingMetadata {
        key: String,
    },
    MetadataTypeMismatch {
        key: String,
        expected: &'static str,
        actual: ValueKind,
    },
    MetadataOutOfRange {
        key: String,
        expected: &'static str,
    },
    UnsupportedFileType {
        actual: String,
        expected: String,
    },
    UnsupportedArchitecture {
        actual: String,
        supported: Vec<String>,
    },
    UnsupportedSplitFile {
        split_no: u64,
        split_count: u64,
    },
    MissingTensor {
        name: String,
    },
    MissingTensorInSplitShard {
        name: String,
        split_no: u64,
        split_count: u64,
    },
    UnexpectedTensor {
        name: String,
    },
    RankMismatch {
        name: String,
        expected: usize,
        actual: usize,
        dims: Vec<u64>,
    },
    ShapeMismatch {
        name: String,
        expected: Vec<u64>,
        actual: Vec<u64>,
    },
    DtypeMismatch {
        name: String,
        expected: Vec<GgmlType>,
        actual: GgmlType,
    },
    UnconsumedTensors {
        tensors: Vec<String>,
    },
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingMetadata { key } => {
                write!(f, "gguf: missing required metadata key {key:?}")
            }
            Self::MetadataTypeMismatch {
                key,
                expected,
                actual,
            } => write!(
                f,
                "gguf: metadata key {key:?} has type {actual}, expected {expected}"
            ),
            Self::MetadataOutOfRange { key, expected } => {
                write!(f, "gguf: metadata key {key:?} out of range for {expected}")
            }
            Self::UnsupportedFileType { actual, expected } => write!(
                f,
                "gguf: unsupported general.type {actual:?}, expected {expected:?}"
            ),
            Self::UnsupportedArchitecture { actual, supported } => write!(
                f,
                "gguf: unsupported architecture {actual:?} (supported: {})",
                supported.join(", ")
            ),
            Self::UnsupportedSplitFile {
                split_no,
                split_count,
            } => write!(
                f,
                "gguf: split GGUF files are not supported (shard {split_no} of {split_count})"
            ),
            Self::MissingTensor { name } => write!(f, "gguf: missing required tensor {name:?}"),
            Self::MissingTensorInSplitShard {
                name,
                split_no,
                split_count,
            } => write!(
                f,
                "gguf: missing tensor {name:?} (this file is shard {split_no} of {split_count}; \
                 only its own tensors are listed, so the tensor may live in another shard)"
            ),
            Self::UnexpectedTensor { name } => {
                write!(f, "gguf: unexpected tensor {name:?} present in checkpoint")
            }
            Self::RankMismatch {
                name,
                expected,
                actual,
                dims,
            } => write!(
                f,
                "gguf: tensor {name:?} has rank {actual} ({dims:?}), expected rank {expected}"
            ),
            Self::ShapeMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "gguf: tensor {name:?} has shape {actual:?}, expected {expected:?}"
            ),
            Self::DtypeMismatch {
                name,
                expected,
                actual,
            } => {
                let allowed: Vec<&'static str> = expected.iter().map(|t| t.as_str()).collect();
                write!(
                    f,
                    "gguf: tensor {name:?} has dtype {actual}, expected [{}]",
                    allowed.join(", ")
                )
            }
            Self::UnconsumedTensors { tensors } => {
                write!(
                    f,
                    "gguf: {} tensor(s) were not consumed by the model: {}",
                    tensors.len(),
                    tensors.join(", ")
                )
            }
        }
    }
}

impl std::error::Error for ValidationError {}

/// Errors arising from HF safetensors checkpoints, their `config.json`, or inventory checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafetensorsError {
    HeaderTooShort {
        len: usize,
    },
    HeaderLength {
        header: u64,
        file_len: usize,
    },
    InvalidHeader(String),
    MissingField {
        what: String,
        field: &'static str,
    },
    InvalidField {
        what: String,
        field: &'static str,
        value: String,
    },
    UnsupportedDtype {
        dtype: String,
    },
    TensorOutOfBounds {
        tensor: String,
        end: usize,
        data_len: usize,
    },
    SizeMismatch {
        tensor: String,
        shape: Vec<usize>,
        dtype: String,
        expected: usize,
        actual: usize,
    },
    MissingTensor {
        name: String,
    },
    UnexpectedTensor {
        name: String,
    },
    ShapeMismatch {
        name: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
}

impl fmt::Display for SafetensorsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HeaderTooShort { len } => {
                write!(
                    f,
                    "safetensors: file is {len} bytes, shorter than the 8-byte header length"
                )
            }
            Self::HeaderLength { header, file_len } => write!(
                f,
                "safetensors: header length {header} does not fit in a {file_len}-byte file"
            ),
            Self::InvalidHeader(msg) => write!(f, "safetensors: invalid header: {msg}"),
            Self::MissingField { what, field } => {
                write!(f, "safetensors: {what} is missing required field {field:?}")
            }
            Self::InvalidField { what, field, value } => {
                write!(f, "safetensors: {what} has invalid {field}: {value}")
            }
            Self::UnsupportedDtype { dtype } => {
                write!(f, "safetensors: unsupported dtype {dtype}")
            }
            Self::TensorOutOfBounds {
                tensor,
                end,
                data_len,
            } => write!(
                f,
                "safetensors: tensor {tensor:?} ends at byte {end}, past the {data_len}-byte data section"
            ),
            Self::SizeMismatch {
                tensor,
                shape,
                dtype,
                expected,
                actual,
            } => write!(
                f,
                "safetensors: tensor {tensor:?} {dtype}{shape:?} needs {expected} bytes, header reserves {actual}"
            ),
            Self::MissingTensor { name } => {
                write!(f, "safetensors: missing required tensor {name:?}")
            }
            Self::UnexpectedTensor { name } => {
                write!(
                    f,
                    "safetensors: unexpected tensor {name:?} present in checkpoint"
                )
            }
            Self::ShapeMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "safetensors: tensor {name:?} has shape {actual:?}, expected {expected:?}"
            ),
        }
    }
}

impl std::error::Error for SafetensorsError {}

/// Top-level error type returned by `model-loader`.
#[derive(Debug)]
pub enum Error {
    Io {
        path: Option<PathBuf>,
        source: std::io::Error,
    },
    Parse(ParseError),
    Layout(LayoutError),
    Validation(ValidationError),
    Safetensors(SafetensorsError),
    StRead(StReadError),
    Exl3(Exl3Error),
}

/// Safetensors container errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StReadError(pub String);

impl fmt::Display for StReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "safetensors: {}", self.0)
    }
}

impl std::error::Error for StReadError {}

/// EXL3 trellis errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exl3Error(pub String);

impl fmt::Display for Exl3Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "exl3: {}", self.0)
    }
}

impl std::error::Error for Exl3Error {}

impl Error {
    pub(crate) fn io(path: impl Into<Option<PathBuf>>, source: std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            source,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io {
                path: Some(path),
                source,
            } => write!(f, "io error for {}: {source}", path.display()),
            Self::Io { path: None, source } => write!(f, "io error: {source}"),
            Self::Parse(err) => fmt::Display::fmt(err, f),
            Self::Layout(err) => fmt::Display::fmt(err, f),
            Self::Validation(err) => fmt::Display::fmt(err, f),
            Self::Safetensors(err) => fmt::Display::fmt(err, f),
            Self::StRead(err) => fmt::Display::fmt(err, f),
            Self::Exl3(err) => fmt::Display::fmt(err, f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Parse(err) => Some(err),
            Self::Layout(err) => Some(err),
            Self::Validation(err) => Some(err),
            Self::Safetensors(err) => Some(err),
            Self::StRead(err) => Some(err),
            Self::Exl3(err) => Some(err),
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(source: std::io::Error) -> Self {
        Self::io(None, source)
    }
}

impl From<ParseError> for Error {
    fn from(err: ParseError) -> Self {
        Self::Parse(err)
    }
}

impl From<LayoutError> for Error {
    fn from(err: LayoutError) -> Self {
        Self::Layout(err)
    }
}

impl From<ValidationError> for Error {
    fn from(err: ValidationError) -> Self {
        Self::Validation(err)
    }
}

impl From<SafetensorsError> for Error {
    fn from(err: SafetensorsError) -> Self {
        Self::Safetensors(err)
    }
}

impl From<StReadError> for Error {
    fn from(err: StReadError) -> Self {
        Self::StRead(err)
    }
}

impl From<Exl3Error> for Error {
    fn from(err: Exl3Error) -> Self {
        Self::Exl3(err)
    }
}
