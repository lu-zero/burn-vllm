//! Backend-neutral GGUF (v2/v3) reader over a read-only mmap or byte buffer,
//! with strict metadata, shape/dtype, and tensor consumption validation.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::Mmap;

use crate::error::{Error, LayoutError, ParseError, Result, ValidationError, ValueKind};
use crate::ggml::{GgmlType, dequant_to_vec};

const MAX_ARRAY_DEPTH: usize = 8;
const DEFAULT_ALIGNMENT: usize = 32;

/// A GGUF metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
    Array(Vec<Value>),
}

impl Value {
    /// Discriminant tag for error reporting.
    pub fn kind(&self) -> ValueKind {
        match self {
            Self::U8(_) => ValueKind::U8,
            Self::I8(_) => ValueKind::I8,
            Self::U16(_) => ValueKind::U16,
            Self::I16(_) => ValueKind::I16,
            Self::U32(_) => ValueKind::U32,
            Self::I32(_) => ValueKind::I32,
            Self::U64(_) => ValueKind::U64,
            Self::I64(_) => ValueKind::I64,
            Self::F32(_) => ValueKind::F32,
            Self::F64(_) => ValueKind::F64,
            Self::Bool(_) => ValueKind::Bool,
            Self::Str(_) => ValueKind::Str,
            Self::Array(_) => ValueKind::Array,
        }
    }

    /// Return as `u64` if this is a non-negative integer or boolean.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::I8(v) => u64::try_from(v).ok(),
            Self::U16(v) => Some(v as u64),
            Self::I16(v) => u64::try_from(v).ok(),
            Self::U32(v) => Some(v as u64),
            Self::I32(v) => u64::try_from(v).ok(),
            Self::U64(v) => Some(v),
            Self::I64(v) => u64::try_from(v).ok(),
            Self::Bool(v) => Some(v as u64),
            _ => None,
        }
    }

    /// Return as `i64` if this is an integer (within `i64` range) or boolean.
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::U8(v) => Some(v as i64),
            Self::I8(v) => Some(v as i64),
            Self::U16(v) => Some(v as i64),
            Self::I16(v) => Some(v as i64),
            Self::U32(v) => Some(v as i64),
            Self::I32(v) => Some(v as i64),
            Self::U64(v) => i64::try_from(v).ok(),
            Self::I64(v) => Some(v),
            Self::Bool(v) => Some(v as i64),
            _ => None,
        }
    }

    /// Return as `f64` if this is a float or integer/boolean value.
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F32(v) => Some(v as f64),
            Self::F64(v) => Some(v),
            Self::U64(v) => Some(v as f64),
            Self::I64(v) => Some(v as f64),
            _ => self.as_i64().map(|v| v as f64),
        }
    }

    /// Return as `bool` if this is a boolean value.
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    /// Return as `&str` if this is a string value.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    /// Return as `&[Value]` if this is an array value.
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }
}

/// Metadata entry for a single tensor in a GGUF file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: `dims[0]` is the contiguous (row) dimension.
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Absolute byte offset into the shard file.
    pub offset: usize,
    pub nbytes: usize,
    /// Zero-based shard index for multi-shard GGUFs (`0` for single-file GGUFs).
    pub shard_idx: usize,
}

impl TensorInfo {
    /// Total scalar elements in the tensor.
    pub fn numel(&self) -> u64 {
        self.dims.iter().product()
    }

    /// Number of dimensions (`dims.len()`).
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// Validate that the tensor rank equals `expected`.
    pub fn check_rank(&self, expected: usize) -> std::result::Result<(), ValidationError> {
        if self.dims.len() != expected {
            return Err(ValidationError::RankMismatch {
                name: self.name.clone(),
                expected,
                actual: self.dims.len(),
                dims: self.dims.clone(),
            });
        }
        Ok(())
    }

    /// Validate that `dims` matches `expected` exactly.
    pub fn check_shape(&self, expected: &[u64]) -> std::result::Result<(), ValidationError> {
        if self.dims.as_slice() != expected {
            return Err(ValidationError::ShapeMismatch {
                name: self.name.clone(),
                expected: expected.to_vec(),
                actual: self.dims.clone(),
            });
        }
        Ok(())
    }

    /// Validate that `ty` equals `expected`.
    pub fn check_dtype(&self, expected: GgmlType) -> std::result::Result<(), ValidationError> {
        if self.ty != expected {
            return Err(ValidationError::DtypeMismatch {
                name: self.name.clone(),
                expected: vec![expected],
                actual: self.ty,
            });
        }
        Ok(())
    }

    /// Validate that `ty` is contained in `allowed`.
    pub fn check_dtypes(&self, allowed: &[GgmlType]) -> std::result::Result<(), ValidationError> {
        if !allowed.contains(&self.ty) {
            return Err(ValidationError::DtypeMismatch {
                name: self.name.clone(),
                expected: allowed.to_vec(),
                actual: self.ty,
            });
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
mod os_hints {
    use std::fs::File;
    use std::os::fd::AsRawFd;

    const POSIX_FADV_SEQUENTIAL: i32 = 2;
    const POSIX_FADV_WILLNEED: i32 = 3;
    const POSIX_FADV_DONTNEED: i32 = 4;
    const MADV_SEQUENTIAL: i32 = 2;

    unsafe extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
    }

    pub fn fadvise_willneed(file: &File, offset: usize, len: usize) {
        if len == 0 {
            return;
        }
        // SAFETY: `fd` is an open file descriptor owned by `file`.
        unsafe {
            let _ = posix_fadvise(file.as_raw_fd(), offset as i64, len as i64, POSIX_FADV_WILLNEED);
        }
    }

    pub fn fadvise_dontneed(file: &File, offset: usize, len: usize) {
        // SAFETY: `fd` is an open file descriptor owned by `file`. `len == 0` means to EOF.
        unsafe {
            let _ = posix_fadvise(file.as_raw_fd(), offset as i64, len as i64, POSIX_FADV_DONTNEED);
        }
    }

    pub fn fadvise_sequential(file: &File) {
        // SAFETY: `fd` is an open file descriptor owned by `file`.
        unsafe {
            let _ = posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_SEQUENTIAL);
        }
    }

    pub fn madvise_sequential(ptr: *const u8, len: usize) {
        if len == 0 {
            return;
        }
        // SAFETY: `ptr..ptr+len` is a valid read-only file mapping from `memmap2::Mmap`.
        unsafe {
            let _ = madvise(ptr as *mut std::ffi::c_void, len, MADV_SEQUENTIAL);
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod os_hints {
    use std::fs::File;
    pub fn fadvise_willneed(_file: &File, _offset: usize, _len: usize) {}
    pub fn fadvise_dontneed(_file: &File, _offset: usize, _len: usize) {}
    pub fn fadvise_sequential(_file: &File) {}
    pub fn madvise_sequential(_ptr: *const u8, _len: usize) {}
}

fn read_exact_at_file(file: &File, offset: usize, dst: &mut [u8]) -> std::io::Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(dst, offset as u64)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0usize;
        while done < dst.len() {
            let n = file.seek_read(&mut dst[done..], (offset + done) as u64)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF in seek_read",
                ));
            }
            done += n;
        }
        Ok(())
    }
}

enum ShardBacking {
    Mmap { mmap: Mmap, file: Arc<File> },
    /// Pure file-descriptor streaming (no `mmap`): reads tensor ranges via lock-free `pread`
    /// without mapping the whole model into virtual address space.
    File { file: Arc<File>, len: usize },
    Owned(Vec<u8>),
}

impl ShardBacking {
    fn len(&self) -> usize {
        match self {
            Self::Mmap { mmap, .. } => mmap.len(),
            Self::File { len, .. } => *len,
            Self::Owned(v) => v.len(),
        }
    }

    fn as_slice(&self) -> Option<&[u8]> {
        match self {
            Self::Mmap { mmap, .. } => Some(mmap),
            Self::File { .. } => None,
            Self::Owned(v) => Some(v),
        }
    }

    fn is_streaming(&self) -> bool {
        matches!(self, Self::File { .. })
    }

    fn read_exact_at(&self, offset: usize, dst: &mut [u8]) -> Result<()> {
        match self {
            Self::Mmap { mmap, .. } => {
                dst.copy_from_slice(&mmap[offset..offset + dst.len()]);
                Ok(())
            }
            Self::File { file, .. } => {
                read_exact_at_file(file, offset, dst).map_err(|e| Error::io(None, e))
            }
            Self::Owned(v) => {
                dst.copy_from_slice(&v[offset..offset + dst.len()]);
                Ok(())
            }
        }
    }

    fn advise_willneed(&self, offset: usize, len: usize) {
        match self {
            Self::Mmap { file, .. } | Self::File { file, .. } => {
                os_hints::fadvise_willneed(file, offset, len);
            }
            Self::Owned(_) => {}
        }
    }

    fn advise_dontneed(&self, offset: usize, len: usize) {
        match self {
            Self::Mmap { file, .. } | Self::File { file, .. } => {
                os_hints::fadvise_dontneed(file, offset, len);
            }
            Self::Owned(_) => {}
        }
    }

    fn advise_sequential(&self) {
        match self {
            Self::Mmap { mmap, file } => {
                os_hints::fadvise_sequential(file);
                os_hints::madvise_sequential(mmap.as_ptr(), mmap.len());
            }
            Self::File { file, .. } => {
                os_hints::fadvise_sequential(file);
            }
            Self::Owned(_) => {}
        }
    }
}

/// Discover all sibling shard paths for a split GGUF named `<prefix>-NNNNN-of-MMMMM.gguf`.
fn discover_shard_paths(path: &Path, split_count: u64) -> Option<Vec<PathBuf>> {
    let fname = path.file_name()?.to_str()?;
    let stem = fname.strip_suffix(".gguf")?;
    let (before_of, count_str) = stem.rsplit_once("-of-")?;
    if count_str.is_empty() || !count_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let parsed_count: u64 = count_str.parse().ok()?;
    if parsed_count != split_count || split_count < 2 {
        return None;
    }
    let (prefix, idx_str) = before_of.rsplit_once('-')?;
    if idx_str.is_empty() || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let parsed_idx: u64 = idx_str.parse().ok()?;
    if parsed_idx == 0 || parsed_idx > split_count {
        return None;
    }
    let idx_w = idx_str.len();
    let cnt_w = count_str.len();
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut paths = Vec::with_capacity(split_count as usize);
    for k in 1..=split_count {
        let candidate = dir.join(format!("{prefix}-{k:0idx_w$}-of-{split_count:0cnt_w$}.gguf"));
        if !candidate.is_file() {
            return None;
        }
        paths.push(candidate);
    }
    Some(paths)
}

/// Split-shard notice derived from metadata: `None` unless the file declares
/// `split.count > 1`.
fn gguf_split_notice(
    meta: &HashMap<String, Value>,
    tensors_in_shard: usize,
) -> Option<SplitNotice> {
    let count = meta.get("split.count").and_then(Value::as_u64)?;
    if count <= 1 {
        return None;
    }
    let no = meta.get("split.no").and_then(Value::as_u64).unwrap_or(0);
    let tensors_declared = meta.get("split.tensors.count").and_then(Value::as_u64);
    Some(SplitNotice {
        no,
        count,
        tensors_in_shard,
        tensors_declared,
    })
}

/// Parsed GGUF (v2/v3) file or multi-shard set backed by memory maps, file-descriptor
/// `pread` streams, or an owned byte buffer.
pub struct Gguf {
    shards: Vec<ShardBacking>,
    version: u32,
    alignment: usize,
    data_offset: usize,
    pub meta: HashMap<String, Value>,
    pub tensors: HashMap<String, TensorInfo>,
    split: Option<SplitNotice>,
}

/// Split-shard context for a file that declares `split.count > 1` and was
/// opened in per-shard mode: only the tensors listed in *this* shard are
/// present; the rest live in the other shards of the set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitNotice {
    /// Zero-based shard index (`split.no`).
    pub no: u64,
    /// Total shards in the set (`split.count`).
    pub count: u64,
    /// Tensors listed in this shard's header.
    pub tensors_in_shard: usize,
    /// Tensors declared for the whole set (`split.tensors.count`), if present.
    pub tensors_declared: Option<u64>,
}

enum HeaderSource<'a> {
    Slice(&'a [u8]),
    File {
        reader: BufReader<&'a File>,
        len: usize,
    },
}

struct Cursor<'a> {
    src: HeaderSource<'a>,
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn from_slice(buf: &'a [u8]) -> Self {
        Self {
            src: HeaderSource::Slice(buf),
            pos: 0,
        }
    }

    fn from_file(file: &'a File, len: usize) -> Self {
        Self {
            src: HeaderSource::File {
                reader: BufReader::with_capacity(256 * 1024, file),
                len,
            },
            pos: 0,
        }
    }

    fn total_len(&self) -> usize {
        match &self.src {
            HeaderSource::Slice(b) => b.len(),
            HeaderSource::File { len, .. } => *len,
        }
    }

    fn remaining(&self) -> usize {
        self.total_len().saturating_sub(self.pos)
    }

    fn read_fixed<const N: usize>(&mut self) -> Result<[u8; N]> {
        let end = self
            .pos
            .checked_add(N)
            .ok_or(ParseError::Overflow { context: "cursor" })?;
        if end > self.total_len() {
            return Err(ParseError::UnexpectedEof {
                offset: self.pos,
                needed: N,
                available: self.remaining(),
            }
            .into());
        }
        let mut out = [0u8; N];
        match &mut self.src {
            HeaderSource::Slice(buf) => out.copy_from_slice(&buf[self.pos..end]),
            HeaderSource::File { reader, .. } => {
                reader.read_exact(&mut out).map_err(|e| {
                    if e.kind() == std::io::ErrorKind::UnexpectedEof {
                        Error::Parse(ParseError::UnexpectedEof {
                            offset: self.pos,
                            needed: N,
                            available: self.remaining(),
                        })
                    } else {
                        Error::io(None, e)
                    }
                })?;
            }
        }
        self.pos = end;
        Ok(out)
    }

    fn read_vec(&mut self, n: usize) -> Result<Vec<u8>> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(ParseError::Overflow { context: "cursor" })?;
        if end > self.total_len() {
            return Err(ParseError::UnexpectedEof {
                offset: self.pos,
                needed: n,
                available: self.remaining(),
            }
            .into());
        }
        let mut out = vec![0u8; n];
        match &mut self.src {
            HeaderSource::Slice(buf) => out.copy_from_slice(&buf[self.pos..end]),
            HeaderSource::File { reader, .. } => {
                reader.read_exact(&mut out).map_err(|e| {
                    if e.kind() == std::io::ErrorKind::UnexpectedEof {
                        Error::Parse(ParseError::UnexpectedEof {
                            offset: self.pos,
                            needed: n,
                            available: self.remaining(),
                        })
                    } else {
                        Error::io(None, e)
                    }
                })?;
            }
        }
        self.pos = end;
        Ok(out)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_fixed::<4>()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_fixed::<8>()?))
    }

    fn usize_len(&mut self, context: &'static str) -> Result<usize> {
        let v = self.u64()?;
        Ok(usize::try_from(v).map_err(|_| ParseError::Overflow { context })?)
    }

    fn string_utf8(&mut self, context: &'static str) -> Result<String> {
        let n = self.usize_len(context)?;
        let offset = self.pos;
        let bytes = self.read_vec(n)?;
        String::from_utf8(bytes).map_err(|_| ParseError::InvalidUtf8 { context, offset }.into())
    }

    fn string_lossy(&mut self) -> Result<String> {
        let n = self.usize_len("string value length")?;
        let bytes = self.read_vec(n)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn value(&mut self, ty: u32, depth: usize) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(self.read_fixed::<1>()?[0]),
            1 => Value::I8(self.read_fixed::<1>()?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.read_fixed::<2>()?)),
            3 => Value::I16(i16::from_le_bytes(self.read_fixed::<2>()?)),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => Value::Bool(self.read_fixed::<1>()?[0] != 0),
            8 => Value::Str(self.string_lossy()?),
            9 => {
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(ParseError::NestingTooDeep {
                        max_depth: MAX_ARRAY_DEPTH,
                    }
                    .into());
                }
                let et = self.u32()?;
                if et > 12 {
                    return Err(ParseError::UnknownValueType { tag: et }.into());
                }
                let n = self.usize_len("array length")?;
                let mut v = Vec::with_capacity(n.min(self.remaining()).min(4096));
                for _ in 0..n {
                    v.push(self.value(et, depth + 1)?);
                }
                Value::Array(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            tag => return Err(ParseError::UnknownValueType { tag }.into()),
        })
    }
}

fn align_up(pos: usize, align: usize) -> std::result::Result<usize, ParseError> {
    let rem = pos % align;
    if rem == 0 {
        Ok(pos)
    } else {
        pos.checked_add(align - rem).ok_or(ParseError::Overflow {
            context: "data section offset",
        })
    }
}

struct ParsedShard {
    backing: ShardBacking,
    version: u32,
    alignment: usize,
    data_offset: usize,
    meta: HashMap<String, Value>,
    tensors: HashMap<String, TensorInfo>,
    split: Option<SplitNotice>,
}

impl Gguf {
    /// Open and validate a GGUF (v2/v3) via read-only `mmap`.
    /// If the file is part of a split set (`split.count > 1`) and all sibling shards are
    /// present in the same directory (`<prefix>-00001-of-0000N.gguf`), loads and merges
    /// the complete multi-shard model automatically.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_mode(path.as_ref(), false, false)
    }

    /// Open and validate a GGUF (v2/v3) in pure file-descriptor (`pread`) streaming mode
    /// without mapping the file into virtual address space. Automatically merges sibling
    /// shards when opening a split GGUF.
    pub fn open_streaming(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_mode(path.as_ref(), true, false)
    }

    /// Open an explicit list of GGUF shard paths and merge them into a single [`Gguf`].
    pub fn open_shards<P: AsRef<Path>>(paths: &[P], streaming: bool) -> Result<Self> {
        if paths.is_empty() {
            return Err(ParseError::UnexpectedEof {
                offset: 0,
                needed: 4,
                available: 0,
            }
            .into());
        }
        let mut parsed = Vec::with_capacity(paths.len());
        for p in paths {
            parsed.push(Self::open_single_shard(p.as_ref(), streaming)?);
        }
        if parsed.len() == 1 {
            return Self::from_single_parsed(parsed.remove(0), false);
        }
        Self::merge_shards(parsed)
    }

    /// Open and validate a GGUF (v2/v3) via read-only `mmap`, allowing a single split shard
    /// (`split.count > 1`) to be inspected in isolation.
    pub fn open_allow_split(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_mode(path.as_ref(), false, true)
    }

    /// Parse and validate a single-file GGUF (v2/v3) from an owned byte buffer.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        let parsed = Self::parse_shard(ShardBacking::Owned(bytes))?;
        Self::from_single_parsed(parsed, false)
    }

    /// Parse and validate a GGUF (v2/v3) from an owned byte buffer, allowing split shards.
    pub fn from_bytes_allow_split(bytes: Vec<u8>) -> Result<Self> {
        let parsed = Self::parse_shard(ShardBacking::Owned(bytes))?;
        Self::from_single_parsed(parsed, true)
    }

    fn open_single_shard(path: &Path, streaming: bool) -> Result<ParsedShard> {
        let file = File::open(path).map_err(|e| Error::io(Some(path.to_path_buf()), e))?;
        let backing = if streaming {
            let meta = file
                .metadata()
                .map_err(|e| Error::io(Some(path.to_path_buf()), e))?;
            let len = usize::try_from(meta.len()).map_err(|_| ParseError::Overflow {
                context: "file length",
            })?;
            ShardBacking::File {
                file: Arc::new(file),
                len,
            }
        } else {
            // SAFETY: the model file is treated as immutable for the process lifetime.
            let mmap =
                unsafe { Mmap::map(&file) }.map_err(|e| Error::io(Some(path.to_path_buf()), e))?;
            ShardBacking::Mmap {
                mmap,
                file: Arc::new(file),
            }
        };
        Self::parse_shard(backing)
    }

    fn open_mode(path: &Path, streaming: bool, allow_split: bool) -> Result<Self> {
        let first = Self::open_single_shard(path, streaming)?;
        if !allow_split
            && let Some(notice) = first.split
            && notice.count > 1
            && let Some(shard_paths) = discover_shard_paths(path, notice.count)
        {
            let mut shards = Vec::with_capacity(shard_paths.len());
            let first_idx = notice.no as usize;
            let mut first_opt = Some(first);
            for (idx, sp) in shard_paths.iter().enumerate() {
                if idx == first_idx
                    && let Some(s) = first_opt.take()
                {
                    shards.push(s);
                } else {
                    shards.push(Self::open_single_shard(sp, streaming)?);
                }
            }
            return Self::merge_shards(shards);
        }
        Self::from_single_parsed(first, allow_split)
    }

    fn from_single_parsed(parsed: ParsedShard, allow_split: bool) -> Result<Self> {
        let gguf = Self {
            shards: vec![parsed.backing],
            version: parsed.version,
            alignment: parsed.alignment,
            data_offset: parsed.data_offset,
            meta: parsed.meta,
            tensors: parsed.tensors,
            split: parsed.split,
        };
        if !allow_split
            && let Some((split_no, split_count)) = gguf.split_info()
            && split_count > 1
        {
            return Err(ValidationError::UnsupportedSplitFile {
                split_no,
                split_count,
            }
            .into());
        }
        Ok(gguf)
    }

    fn merge_shards(mut parsed: Vec<ParsedShard>) -> Result<Self> {
        parsed.sort_by_key(|s| s.split.map_or(0, |n| n.no));
        let expected_count = parsed.len() as u64;
        for (idx, s) in parsed.iter().enumerate() {
            if let Some(n) = s.split
                && (n.count != expected_count || n.no != idx as u64)
            {
                return Err(ValidationError::UnsupportedSplitFile {
                    split_no: n.no,
                    split_count: n.count,
                }
                .into());
            }
        }
        let version = parsed[0].version;
        let alignment = parsed[0].alignment;
        let data_offset = parsed[0].data_offset;
        let mut meta = HashMap::new();
        let mut tensors = HashMap::new();
        let mut shards = Vec::with_capacity(parsed.len());
        for (shard_idx, s) in parsed.into_iter().enumerate() {
            if shard_idx == 0 {
                meta = s.meta;
            } else {
                for (k, v) in s.meta {
                    meta.entry(k).or_insert(v);
                }
            }
            for (name, mut info) in s.tensors {
                if tensors.contains_key(&name) {
                    return Err(ParseError::DuplicateTensor { name }.into());
                }
                info.shard_idx = shard_idx;
                tensors.insert(name, info);
            }
            shards.push(s.backing);
        }
        Ok(Self {
            shards,
            version,
            alignment,
            data_offset,
            meta,
            tensors,
            split: None,
        })
    }

    fn parse_shard(backing: ShardBacking) -> Result<ParsedShard> {
        let buf_len = backing.len();
        let (version, alignment, data_offset, meta, tensors) = {
            let mut c = match &backing {
                ShardBacking::Mmap { mmap, .. } => Cursor::from_slice(mmap),
                ShardBacking::Owned(v) => Cursor::from_slice(v),
                ShardBacking::File { file, len } => Cursor::from_file(file, *len),
            };
            let magic = c.read_fixed::<4>()?;
            if &magic != b"GGUF" {
                return Err(ParseError::InvalidMagic { found: magic }.into());
            }
            let version = c.u32()?;
            if !(2..=3).contains(&version) {
                return Err(ParseError::UnsupportedVersion { version }.into());
            }
            let n_tensors = c.usize_len("tensor count")?;
            let n_kv = c.usize_len("metadata count")?;

            let mut meta = HashMap::with_capacity(n_kv.min(c.remaining()).min(4096));
            for _ in 0..n_kv {
                let k = c.string_utf8("metadata key")?;
                let t = c.u32()?;
                let val = c.value(t, 0)?;
                if meta.contains_key(&k) {
                    return Err(ParseError::DuplicateMetadataKey { key: k }.into());
                }
                meta.insert(k, val);
            }

            let mut infos = Vec::with_capacity(n_tensors.min(c.remaining()).min(4096));
            for _ in 0..n_tensors {
                let name = c.string_utf8("tensor name")?;
                let nd_u32 = c.u32()?;
                let nd = nd_u32 as usize;
                if nd == 0 {
                    return Err(ParseError::EmptyShape { name }.into());
                }
                let mut dims = Vec::with_capacity(nd.min(c.remaining() / 8).min(16));
                for _ in 0..nd {
                    dims.push(c.u64()?);
                }
                let raw_ty = c.u32()?;
                let ty = GgmlType::from_u32(raw_ty)
                    .map_err(|_| ParseError::UnsupportedGgmlType { raw: raw_ty })?;
                let off = c.usize_len("tensor offset")?;
                infos.push((name, dims, ty, off));
            }

            let alignment = match meta.get("general.alignment") {
                None => DEFAULT_ALIGNMENT,
                Some(v) => {
                    let raw = v.as_u64().ok_or(ParseError::InvalidAlignment {
                        alignment: v.as_i64().unwrap_or(0) as u64,
                    })?;
                    if raw == 0 {
                        return Err(ParseError::InvalidAlignment { alignment: 0 }.into());
                    }
                    usize::try_from(raw)
                        .map_err(|_| ParseError::InvalidAlignment { alignment: raw })?
                }
            };
            let data_offset = align_up(c.pos, alignment)?;

            let mut tensors = HashMap::with_capacity(infos.len());
            for (name, dims, ty, off) in infos {
                if tensors.contains_key(&name) {
                    return Err(ParseError::DuplicateTensor { name }.into());
                }
                let mut numel = 1u64;
                for &d in &dims {
                    numel = numel.checked_mul(d).ok_or(ParseError::Overflow {
                        context: "tensor element count",
                    })?;
                }
                let _ = numel;
                let nbytes = match ty.tensor_bytes(&dims) {
                    Ok(n) => n,
                    Err(LayoutError::EmptyShape) => {
                        return Err(ParseError::EmptyShape { name }.into());
                    }
                    Err(LayoutError::BlockAlignment {
                        ty,
                        elements,
                        block_size,
                    }) => {
                        return Err(ParseError::InvalidBlockLayout {
                            name,
                            ty,
                            row_elements: elements,
                            block_size,
                        }
                        .into());
                    }
                    Err(LayoutError::Overflow { .. }) | Err(_) => {
                        return Err(ParseError::Overflow {
                            context: "tensor byte size",
                        }
                        .into());
                    }
                };
                let offset = data_offset.checked_add(off).ok_or(ParseError::Overflow {
                    context: "tensor file offset",
                })?;
                let end = offset.checked_add(nbytes).ok_or(ParseError::Overflow {
                    context: "tensor end offset",
                })?;
                if end > buf_len {
                    return Err(ParseError::TensorOutOfBounds {
                        name,
                        offset,
                        nbytes,
                        file_len: buf_len,
                    }
                    .into());
                }
                tensors.insert(
                    name.clone(),
                    TensorInfo {
                        name,
                        dims,
                        ty,
                        offset,
                        nbytes,
                        shard_idx: 0,
                    },
                );
            }

            (version, alignment, data_offset, meta, tensors)
        };

        let split = gguf_split_notice(&meta, tensors.len());
        Ok(ParsedShard {
            backing,
            version,
            alignment,
            data_offset,
            meta,
            tensors,
            split,
        })
    }

    /// GGUF format version (`2` or `3`).
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Tensor data alignment in bytes.
    pub fn alignment(&self) -> usize {
        self.alignment
    }

    /// Byte offset where the aligned tensor data section begins.
    pub fn data_offset(&self) -> usize {
        self.data_offset
    }

    /// Total byte length across all backing shard files or buffers.
    pub fn file_len(&self) -> usize {
        self.shards.iter().map(ShardBacking::len).sum()
    }

    /// Total byte length across all shards as `u64`.
    pub fn total_file_bytes(&self) -> u64 {
        self.shards.iter().map(|s| s.len() as u64).sum()
    }

    /// Number of backing shard files (`1` for single-file GGUFs).
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// `true` when opened in file-descriptor (`pread`) streaming mode without `mmap`.
    pub fn is_streaming(&self) -> bool {
        self.shards.iter().any(ShardBacking::is_streaming)
    }

    /// `(split.no, split.count)` if `split.count` metadata is present.
    pub fn split_info(&self) -> Option<(u64, u64)> {
        let count = self.meta.get("split.count").and_then(Value::as_u64)?;
        let no = self
            .meta
            .get("split.no")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        Some((no, count))
    }

    /// Split-shard context when this file declares `split.count > 1` and was
    /// opened in per-shard mode (`open_allow_split`): only this shard's
    /// tensors are present in [`Gguf::tensors`].
    pub fn split(&self) -> Option<SplitNotice> {
        self.split
    }

    /// Return a raw metadata [`Value`] or [`ValidationError::MissingMetadata`].
    pub fn meta_value(&self, key: &str) -> std::result::Result<&Value, ValidationError> {
        self.meta
            .get(key)
            .ok_or_else(|| ValidationError::MissingMetadata {
                key: key.to_owned(),
            })
    }

    pub fn meta_u64(&self, key: &str) -> std::result::Result<u64, ValidationError> {
        let val = self.meta_value(key)?;
        match *val {
            Value::I8(v) if v < 0 => Err(ValidationError::MetadataOutOfRange {
                key: key.to_owned(),
                expected: "u64",
            }),
            Value::I16(v) if v < 0 => Err(ValidationError::MetadataOutOfRange {
                key: key.to_owned(),
                expected: "u64",
            }),
            Value::I32(v) if v < 0 => Err(ValidationError::MetadataOutOfRange {
                key: key.to_owned(),
                expected: "u64",
            }),
            Value::I64(v) if v < 0 => Err(ValidationError::MetadataOutOfRange {
                key: key.to_owned(),
                expected: "u64",
            }),
            _ => val
                .as_u64()
                .ok_or_else(|| ValidationError::MetadataTypeMismatch {
                    key: key.to_owned(),
                    expected: "u64",
                    actual: val.kind(),
                }),
        }
    }

    pub fn meta_usize(&self, key: &str) -> std::result::Result<usize, ValidationError> {
        let v = self.meta_u64(key)?;
        usize::try_from(v).map_err(|_| ValidationError::MetadataOutOfRange {
            key: key.to_owned(),
            expected: "usize",
        })
    }

    pub fn meta_i64(&self, key: &str) -> std::result::Result<i64, ValidationError> {
        let val = self.meta_value(key)?;
        match *val {
            Value::U64(v) if i64::try_from(v).is_err() => {
                Err(ValidationError::MetadataOutOfRange {
                    key: key.to_owned(),
                    expected: "i64",
                })
            }
            _ => val
                .as_i64()
                .ok_or_else(|| ValidationError::MetadataTypeMismatch {
                    key: key.to_owned(),
                    expected: "i64",
                    actual: val.kind(),
                }),
        }
    }

    pub fn meta_f64(&self, key: &str) -> std::result::Result<f64, ValidationError> {
        let val = self.meta_value(key)?;
        val.as_f64()
            .ok_or_else(|| ValidationError::MetadataTypeMismatch {
                key: key.to_owned(),
                expected: "f64",
                actual: val.kind(),
            })
    }

    pub fn meta_bool(&self, key: &str) -> std::result::Result<bool, ValidationError> {
        let val = self.meta_value(key)?;
        val.as_bool()
            .ok_or_else(|| ValidationError::MetadataTypeMismatch {
                key: key.to_owned(),
                expected: "bool",
                actual: val.kind(),
            })
    }

    pub fn meta_str(&self, key: &str) -> std::result::Result<&str, ValidationError> {
        let val = self.meta_value(key)?;
        val.as_str()
            .ok_or_else(|| ValidationError::MetadataTypeMismatch {
                key: key.to_owned(),
                expected: "string",
                actual: val.kind(),
            })
    }

    pub fn meta_array(&self, key: &str) -> std::result::Result<&[Value], ValidationError> {
        let val = self.meta_value(key)?;
        val.as_array()
            .ok_or_else(|| ValidationError::MetadataTypeMismatch {
                key: key.to_owned(),
                expected: "array",
                actual: val.kind(),
            })
    }

    /// Optional `general.type` metadata string.
    pub fn file_type(&self) -> Option<&str> {
        self.meta.get("general.type").and_then(Value::as_str)
    }

    /// Verify `general.type` is absent or `"model"` (rejecting LoRA adapters, imatrix, etc.).
    pub fn require_model_file(&self) -> std::result::Result<(), ValidationError> {
        if let Some(val) = self.meta.get("general.type") {
            let s = val
                .as_str()
                .ok_or_else(|| ValidationError::MetadataTypeMismatch {
                    key: "general.type".to_owned(),
                    expected: "string",
                    actual: val.kind(),
                })?;
            if s != "model" {
                return Err(ValidationError::UnsupportedFileType {
                    actual: s.to_owned(),
                    expected: "model".to_owned(),
                });
            }
        }
        Ok(())
    }

    /// Read `general.architecture`.
    pub fn architecture(&self) -> std::result::Result<&str, ValidationError> {
        self.meta_str("general.architecture")
    }

    /// Read `general.architecture` and require it to be in `supported`.
    pub fn require_architecture(
        &self,
        supported: &[&str],
    ) -> std::result::Result<&str, ValidationError> {
        let arch = self.architecture()?;
        if !supported.contains(&arch) {
            return Err(ValidationError::UnsupportedArchitecture {
                actual: arch.to_owned(),
                supported: supported.iter().map(|s| (*s).to_owned()).collect(),
            });
        }
        Ok(arch)
    }

    /// Return `true` if tensor `name` is present in the file.
    pub fn contains_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Look up tensor `name` or return [`ValidationError::MissingTensor`].
    ///
    /// For a file opened in per-shard mode that declares `split.count > 1`,
    /// a missing name returns [`ValidationError::MissingTensorInSplitShard`]:
    /// the tensor may live in another shard of the set.
    pub fn tensor(&self, name: &str) -> std::result::Result<&TensorInfo, ValidationError> {
        self.tensors.get(name).ok_or_else(|| match self.split {
            Some(SplitNotice { no, count, .. }) if count > 1 => {
                ValidationError::MissingTensorInSplitShard {
                    name: name.to_owned(),
                    split_no: no,
                    split_count: count,
                }
            }
            _ => ValidationError::MissingTensor {
                name: name.to_owned(),
            },
        })
    }

    pub fn tensor_with_rank(
        &self,
        name: &str,
        expected_rank: usize,
    ) -> std::result::Result<&TensorInfo, ValidationError> {
        let t = self.tensor(name)?;
        t.check_rank(expected_rank)?;
        Ok(t)
    }

    pub fn tensor_with_shape(
        &self,
        name: &str,
        expected_dims: &[u64],
    ) -> std::result::Result<&TensorInfo, ValidationError> {
        let t = self.tensor(name)?;
        t.check_shape(expected_dims)?;
        Ok(t)
    }

    pub fn tensor_with_dtype(
        &self,
        name: &str,
        expected: GgmlType,
    ) -> std::result::Result<&TensorInfo, ValidationError> {
        let t = self.tensor(name)?;
        t.check_dtype(expected)?;
        Ok(t)
    }

    pub fn tensor_with_dtypes(
        &self,
        name: &str,
        allowed: &[GgmlType],
    ) -> std::result::Result<&TensorInfo, ValidationError> {
        let t = self.tensor(name)?;
        t.check_dtypes(allowed)?;
        Ok(t)
    }

    pub fn tensor_expect(
        &self,
        name: &str,
        expected_dims: &[u64],
        allowed_dtypes: &[GgmlType],
    ) -> std::result::Result<&TensorInfo, ValidationError> {
        let t = self.tensor(name)?;
        t.check_shape(expected_dims)?;
        t.check_dtypes(allowed_dtypes)?;
        Ok(t)
    }

    /// Return [`ValidationError::UnexpectedTensor`] if `name` exists in the file.
    pub fn forbid_tensor(&self, name: &str) -> std::result::Result<(), ValidationError> {
        if self.tensors.contains_key(name) {
            return Err(ValidationError::UnexpectedTensor {
                name: name.to_owned(),
            });
        }
        Ok(())
    }

    /// Raw encoded bytes for `info` (requires mmap or owned backing; use [`Self::read_tensor_bytes`]
    /// or [`Self::read_range_into`] when opened via [`Self::open_streaming`]).
    pub fn bytes(&self, info: &TensorInfo) -> &[u8] {
        let slice = self.shards[info.shard_idx]
            .as_slice()
            .expect("Gguf::bytes called on a file-streamed GGUF; use read_tensor_bytes/read_range_into");
        &slice[info.offset..info.offset + info.nbytes]
    }

    /// Return a borrowed slice of `info` when backed by mmap/memory, or `None` when file-streamed.
    pub fn bytes_slice(&self, info: &TensorInfo) -> Option<&[u8]> {
        self.shards[info.shard_idx]
            .as_slice()
            .map(|s| &s[info.offset..info.offset + info.nbytes])
    }

    /// Read `[rel_offset .. rel_offset + dst.len()]` of tensor `info` into `dst`.
    /// Uses lock-free positional `pread` when backed by a file descriptor.
    pub fn read_range_into(
        &self,
        info: &TensorInfo,
        rel_offset: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        let end = rel_offset
            .checked_add(dst.len())
            .ok_or(ParseError::Overflow {
                context: "tensor slice read",
            })?;
        if end > info.nbytes {
            return Err(ParseError::TensorOutOfBounds {
                name: info.name.clone(),
                offset: info.offset.saturating_add(rel_offset),
                nbytes: dst.len(),
                file_len: self.shards[info.shard_idx].len(),
            }
            .into());
        }
        self.shards[info.shard_idx].read_exact_at(info.offset + rel_offset, dst)
    }

    /// Return `[rel_offset .. rel_offset + len]` of tensor `info` zero-copy when mmap'd,
    /// or freshly read via `pread` when file-streamed.
    pub fn read_tensor_bytes(
        &self,
        info: &TensorInfo,
        rel_offset: usize,
        len: usize,
    ) -> Result<Cow<'_, [u8]>> {
        let end = rel_offset.checked_add(len).ok_or(ParseError::Overflow {
            context: "tensor slice read",
        })?;
        if end > info.nbytes {
            return Err(ParseError::TensorOutOfBounds {
                name: info.name.clone(),
                offset: info.offset.saturating_add(rel_offset),
                nbytes: len,
                file_len: self.shards[info.shard_idx].len(),
            }
            .into());
        }
        if let Some(slice) = self.shards[info.shard_idx].as_slice() {
            Ok(Cow::Borrowed(
                &slice[info.offset + rel_offset..info.offset + end],
            ))
        } else {
            let mut buf = vec![0u8; len];
            self.shards[info.shard_idx].read_exact_at(info.offset + rel_offset, &mut buf)?;
            Ok(Cow::Owned(buf))
        }
    }

    /// Return all bytes of tensor `info` zero-copy when mmap'd, or via `pread` when file-streamed.
    pub fn read_tensor_all(&self, info: &TensorInfo) -> Result<Cow<'_, [u8]>> {
        self.read_tensor_bytes(info, 0, info.nbytes)
    }

    /// Advise the OS to asynchronously read ahead `[rel_offset .. rel_offset + len]` of `info`.
    pub fn advise_willneed(&self, info: &TensorInfo, rel_offset: usize, len: usize) {
        if rel_offset >= info.nbytes {
            return;
        }
        let clamped = len.min(info.nbytes - rel_offset);
        self.shards[info.shard_idx].advise_willneed(info.offset + rel_offset, clamped);
    }

    /// Advise the OS that clean cached pages for `[rel_offset .. rel_offset + len]` of `info`
    /// may be evicted from the page cache.
    pub fn advise_dontneed(&self, info: &TensorInfo, rel_offset: usize, len: usize) {
        if rel_offset >= info.nbytes {
            return;
        }
        let clamped = len.min(info.nbytes - rel_offset);
        self.shards[info.shard_idx].advise_dontneed(info.offset + rel_offset, clamped);
    }

    /// Advise the OS to read ahead sequentially across all shard files (prevents Linux
    /// read-ahead collapse when mapped models exceed page cache).
    pub fn advise_sequential(&self) {
        for s in &self.shards {
            s.advise_sequential();
        }
    }

    /// Advise the OS that clean page cache pages across all shards may be dropped.
    pub fn advise_drop_all(&self) {
        for s in &self.shards {
            s.advise_dontneed(0, 0);
        }
    }

    /// Dequantize tensor `info` into a `Vec<f32>`.
    pub fn dequant_tensor(&self, info: &TensorInfo) -> std::result::Result<Vec<f32>, LayoutError> {
        let raw = self.read_tensor_all(info).map_err(|_| {
            LayoutError::BufferLengthMismatch {
                ty: info.ty,
                expected_bytes: info.nbytes,
                actual_bytes: 0,
            }
        })?;
        dequant_to_vec(info.ty, &raw, info.numel() as usize)
    }

    /// Look up tensor `name` and dequantize it into a `Vec<f32>`.
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.tensor(name)?;
        let raw = self.read_tensor_all(info)?;
        Ok(dequant_to_vec(info.ty, &raw, info.numel() as usize)?)
    }

    /// Start a strict tensor-consumption session that flags unconsumed tensors on [`TensorSession::finish`].
    pub fn session(&self) -> TensorSession<'_> {
        TensorSession::new(self)
    }
}

/// Tracks which tensors in a [`Gguf`] have been consumed by a model loader.
pub struct TensorSession<'a> {
    gguf: &'a Gguf,
    consumed: HashSet<&'a str>,
}

impl<'a> TensorSession<'a> {
    pub fn new(gguf: &'a Gguf) -> Self {
        Self {
            gguf,
            consumed: HashSet::with_capacity(gguf.tensors.len()),
        }
    }

    pub fn gguf(&self) -> &'a Gguf {
        self.gguf
    }

    pub fn take(&mut self, name: &str) -> std::result::Result<&'a TensorInfo, ValidationError> {
        let (key, info) = self.gguf.tensors.get_key_value(name).ok_or_else(|| {
            ValidationError::MissingTensor {
                name: name.to_owned(),
            }
        })?;
        self.consumed.insert(key.as_str());
        Ok(info)
    }

    pub fn take_optional(&mut self, name: &str) -> Option<&'a TensorInfo> {
        let (key, info) = self.gguf.tensors.get_key_value(name)?;
        self.consumed.insert(key.as_str());
        Some(info)
    }

    pub fn take_with_rank(
        &mut self,
        name: &str,
        expected_rank: usize,
    ) -> std::result::Result<&'a TensorInfo, ValidationError> {
        let info = self.take(name)?;
        info.check_rank(expected_rank)?;
        Ok(info)
    }

    pub fn take_with_shape(
        &mut self,
        name: &str,
        expected_dims: &[u64],
    ) -> std::result::Result<&'a TensorInfo, ValidationError> {
        let info = self.take(name)?;
        info.check_shape(expected_dims)?;
        Ok(info)
    }

    pub fn take_with_dtype(
        &mut self,
        name: &str,
        expected: GgmlType,
    ) -> std::result::Result<&'a TensorInfo, ValidationError> {
        let info = self.take(name)?;
        info.check_dtype(expected)?;
        Ok(info)
    }

    pub fn take_with_dtypes(
        &mut self,
        name: &str,
        allowed: &[GgmlType],
    ) -> std::result::Result<&'a TensorInfo, ValidationError> {
        let info = self.take(name)?;
        info.check_dtypes(allowed)?;
        Ok(info)
    }

    pub fn take_expect(
        &mut self,
        name: &str,
        expected_dims: &[u64],
        allowed_dtypes: &[GgmlType],
    ) -> std::result::Result<&'a TensorInfo, ValidationError> {
        let info = self.take(name)?;
        info.check_shape(expected_dims)?;
        info.check_dtypes(allowed_dtypes)?;
        Ok(info)
    }

    pub fn take_f32(&mut self, name: &str) -> Result<Vec<f32>> {
        let info = self.take(name)?;
        Ok(self.gguf.dequant_tensor(info)?)
    }

    pub fn take_f32_with_shape(&mut self, name: &str, expected_dims: &[u64]) -> Result<Vec<f32>> {
        let info = self.take_with_shape(name, expected_dims)?;
        Ok(self.gguf.dequant_tensor(info)?)
    }

    pub fn forbid(&self, name: &str) -> std::result::Result<(), ValidationError> {
        self.gguf.forbid_tensor(name)
    }

    pub fn mark_consumed(&mut self, name: &str) -> bool {
        if let Some((key, _)) = self.gguf.tensors.get_key_value(name) {
            self.consumed.insert(key.as_str());
            true
        } else {
            false
        }
    }

    pub fn mark_consumed_matching(&mut self, mut pred: impl FnMut(&str) -> bool) -> usize {
        let mut count = 0usize;
        for key in self.gguf.tensors.keys() {
            if pred(key.as_str()) && self.consumed.insert(key.as_str()) {
                count += 1;
            }
        }
        count
    }

    /// Sorted list of tensor names present in the GGUF that have not been consumed yet.
    pub fn unconsumed(&self) -> Vec<&'a str> {
        let mut rest: Vec<&'a str> = self
            .gguf
            .tensors
            .keys()
            .map(String::as_str)
            .filter(|k| !self.consumed.contains(k))
            .collect();
        rest.sort_unstable();
        rest
    }

    /// Succeed iff every tensor in the GGUF has been marked consumed.
    pub fn finish(self) -> std::result::Result<(), ValidationError> {
        let unconsumed = self.unconsumed();
        if !unconsumed.is_empty() {
            return Err(ValidationError::UnconsumedTensors {
                tensors: unconsumed.into_iter().map(str::to_owned).collect(),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    type TensorRecord = (Vec<u8>, Vec<u64>, u32, u64, Vec<u8>);

    struct GgufBuilder {
        version: u32,
        meta: Vec<(Vec<u8>, u32, Vec<u8>)>,
        tensors: Vec<TensorRecord>,
        alignment: usize,
    }

    impl GgufBuilder {
        fn new(version: u32) -> Self {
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

        fn add_meta_str(&mut self, key: &str, val: &str) {
            let mut v = Vec::new();
            Self::push_str(&mut v, val.as_bytes());
            self.meta.push((key.as_bytes().to_vec(), 8, v));
        }

        fn add_meta_u32(&mut self, key: &str, val: u32) {
            self.meta
                .push((key.as_bytes().to_vec(), 4, val.to_le_bytes().to_vec()));
        }

        fn add_meta_i32(&mut self, key: &str, val: i32) {
            self.meta
                .push((key.as_bytes().to_vec(), 5, val.to_le_bytes().to_vec()));
        }

        fn add_meta_f32(&mut self, key: &str, val: f32) {
            self.meta
                .push((key.as_bytes().to_vec(), 6, val.to_le_bytes().to_vec()));
        }

        fn add_meta_bool(&mut self, key: &str, val: bool) {
            self.meta
                .push((key.as_bytes().to_vec(), 7, vec![val as u8]));
        }

        fn add_meta_raw(&mut self, key: &[u8], tag: u32, payload: Vec<u8>) {
            self.meta.push((key.to_vec(), tag, payload));
        }

        fn add_tensor(&mut self, name: &[u8], dims: &[u64], ty: GgmlType, data: Vec<u8>) {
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

        fn add_tensor_raw(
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

        fn build(self) -> Vec<u8> {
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
            let data_start = align_up(out.len(), align).unwrap();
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

    #[test]
    fn valid_v2_and_v3_and_mmap_open() {
        for version in [2u32, 3u32] {
            let mut b = GgufBuilder::new(version);
            b.add_meta_str("general.architecture", "test_arch");
            b.add_meta_str("general.type", "model");
            b.add_meta_u32("test_arch.layers", 4);
            b.add_meta_i32("test_arch.signed", -3);
            b.add_meta_f32("test_arch.eps", 1e-5);
            b.add_meta_bool("test_arch.flag", true);
            let w_bytes = [1.0f32.to_le_bytes(), (-2.0f32).to_le_bytes()].concat();
            b.add_tensor(b"w.weight", &[2], GgmlType::F32, w_bytes);
            let bytes = b.build();

            let g = Gguf::from_bytes(bytes.clone()).unwrap();
            assert_eq!(g.version(), version);
            assert_eq!(g.alignment(), 32);
            assert_eq!(g.require_architecture(&["test_arch"]).unwrap(), "test_arch");
            assert!(g.require_model_file().is_ok());
            assert_eq!(g.meta_usize("test_arch.layers").unwrap(), 4);
            assert_eq!(g.meta_i64("test_arch.signed").unwrap(), -3);
            assert!((g.meta_f64("test_arch.eps").unwrap() - 1e-5).abs() < 1e-10);
            assert!(g.meta_bool("test_arch.flag").unwrap());
            assert_eq!(g.read_f32("w.weight").unwrap(), vec![1.0, -2.0]);

            if version == 3 {
                let nanos = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos();
                let path = std::env::temp_dir().join(format!(
                    "burn_vllm_loader_test_{}_{nanos}.gguf",
                    std::process::id()
                ));
                {
                    let mut f = File::create(&path).unwrap();
                    f.write_all(&bytes).unwrap();
                }
                let gm = Gguf::open(&path).unwrap();
                assert_eq!(gm.read_f32("w.weight").unwrap(), vec![1.0, -2.0]);
                std::fs::remove_file(&path).ok();
            }
        }
    }

    #[test]
    fn parse_errors_are_strict_and_descriptive() {
        // Invalid magic
        let err = Gguf::from_bytes(b"NOPE\x03\0\0\0".to_vec()).err().unwrap();
        assert!(matches!(
            err,
            Error::Parse(ParseError::InvalidMagic {
                found: [b'N', b'O', b'P', b'E']
            })
        ));
        assert!(err.to_string().contains("magic"));

        // Unsupported version
        let mut bad_ver = Vec::new();
        bad_ver.extend_from_slice(b"GGUF");
        bad_ver.extend_from_slice(&4u32.to_le_bytes());
        let err = Gguf::from_bytes(bad_ver).err().unwrap();
        assert!(matches!(
            err,
            Error::Parse(ParseError::UnsupportedVersion { version: 4 })
        ));

        // Unexpected EOF (including huge untrusted count)
        let mut eof = Vec::new();
        eof.extend_from_slice(b"GGUF");
        eof.extend_from_slice(&3u32.to_le_bytes());
        eof.extend_from_slice(&u64::MAX.to_le_bytes());
        eof.extend_from_slice(&0u64.to_le_bytes());
        let err = Gguf::from_bytes(eof).err().unwrap();
        assert!(matches!(
            err,
            Error::Parse(ParseError::UnexpectedEof { .. })
        ));

        // Invalid UTF-8 in metadata key
        let mut b = GgufBuilder::new(3);
        b.add_meta_raw(&[0xFF, 0xFE], 4, 1u32.to_le_bytes().to_vec());
        let err = Gguf::from_bytes(b.build()).err().unwrap();
        assert!(matches!(
            err,
            Error::Parse(ParseError::InvalidUtf8 {
                context: "metadata key",
                ..
            })
        ));

        // Duplicate metadata key
        let mut b = GgufBuilder::new(3);
        b.add_meta_u32("dup", 1);
        b.add_meta_u32("dup", 2);
        let err = Gguf::from_bytes(b.build()).err().unwrap();
        assert!(matches!(
            err,
            Error::Parse(ParseError::DuplicateMetadataKey { ref key }) if key == "dup"
        ));

        // Unknown value type tag
        let mut b = GgufBuilder::new(3);
        b.add_meta_raw(b"bad", 99, vec![]);
        let err = Gguf::from_bytes(b.build()).err().unwrap();
        assert!(matches!(
            err,
            Error::Parse(ParseError::UnknownValueType { tag: 99 })
        ));

        // Nested arrays exceeding MAX_ARRAY_DEPTH
        let mut b = GgufBuilder::new(3);
        let mut nested = Vec::new();
        for _ in 0..=MAX_ARRAY_DEPTH {
            nested.extend_from_slice(&9u32.to_le_bytes());
            nested.extend_from_slice(&1u64.to_le_bytes());
        }
        nested.extend_from_slice(&4u32.to_le_bytes());
        nested.extend_from_slice(&1u64.to_le_bytes());
        nested.extend_from_slice(&7u32.to_le_bytes());
        b.add_meta_raw(b"deep", 9, {
            // strip outer element type+len? No, outer tag is 9 so payload starts at inner element type:
            nested
        });
        let err = Gguf::from_bytes(b.build()).err().unwrap();
        assert!(matches!(
            err,
            Error::Parse(ParseError::NestingTooDeep { max_depth: 8 })
        ));

        // Invalid alignment (0)
        let mut b = GgufBuilder::new(3);
        b.add_meta_u32("general.alignment", 0);
        let err = Gguf::from_bytes(b.build()).err().unwrap();
        assert!(matches!(
            err,
            Error::Parse(ParseError::InvalidAlignment { alignment: 0 })
        ));

        // Empty tensor shape
        let mut b = GgufBuilder::new(3);
        b.add_tensor_raw(b"empty", &[], 0, 0, vec![]);
        let err = Gguf::from_bytes(b.build()).err().unwrap();
        assert!(matches!(
            err,
            Error::Parse(ParseError::EmptyShape { ref name }) if name == "empty"
        ));

        // Unsupported ggml type
        let mut b = GgufBuilder::new(3);
        b.add_tensor_raw(b"badty", &[4], 999, 0, vec![0; 16]);
        let err = Gguf::from_bytes(b.build()).err().unwrap();
        assert!(matches!(
            err,
            Error::Parse(ParseError::UnsupportedGgmlType { raw: 999 })
        ));

        // Duplicate tensor
        let mut b = GgufBuilder::new(3);
        b.add_tensor(b"t", &[1], GgmlType::F32, vec![0; 4]);
        b.add_tensor(b"t", &[1], GgmlType::F32, vec![0; 4]);
        let err = Gguf::from_bytes(b.build()).err().unwrap();
        assert!(matches!(
            err,
            Error::Parse(ParseError::DuplicateTensor { ref name }) if name == "t"
        ));

        // Invalid block layout (dims[0] = 16 for Q8_0 which needs 32)
        let mut b = GgufBuilder::new(3);
        b.add_tensor(b"badblock", &[16, 2], GgmlType::Q8_0, vec![0; 34]);
        let err = Gguf::from_bytes(b.build()).err().unwrap();
        assert!(matches!(
            err,
            Error::Parse(ParseError::InvalidBlockLayout {
                ref name,
                ty: GgmlType::Q8_0,
                row_elements: 16,
                block_size: 32,
            }) if name == "badblock"
        ));

        // Tensor out of bounds
        let mut b = GgufBuilder::new(3);
        b.add_tensor_raw(b"oob", &[4], GgmlType::F32.to_u32(), 1024, vec![0; 4]);
        let err = Gguf::from_bytes(b.build()).err().unwrap();
        assert!(matches!(
            err,
            Error::Parse(ParseError::TensorOutOfBounds { ref name, .. }) if name == "oob"
        ));
    }

    #[test]
    fn validation_and_tensor_session_errors() {
        let mut b = GgufBuilder::new(3);
        b.add_meta_str("general.architecture", "other");
        b.add_meta_str("general.type", "adapter");
        b.add_meta_i32("neg", -5);
        b.add_meta_u32("split.no", 0);
        b.add_meta_u32("split.count", 2);
        b.add_tensor(b"a.weight", &[2, 2], GgmlType::F32, vec![0; 16]);
        b.add_tensor(b"b.weight", &[2], GgmlType::F32, vec![0; 8]);
        let bytes = b.build();

        // Split file rejected by default
        let err = Gguf::from_bytes(bytes.clone()).err().unwrap();
        assert!(matches!(
            err,
            Error::Validation(ValidationError::UnsupportedSplitFile {
                split_no: 0,
                split_count: 2
            })
        ));

        let g = Gguf::from_bytes_allow_split(bytes).unwrap();
        assert_eq!(
            g.require_model_file().unwrap_err(),
            ValidationError::UnsupportedFileType {
                actual: "adapter".into(),
                expected: "model".into()
            }
        );
        assert_eq!(
            g.require_architecture(&["qwen35", "inkling2_loop"])
                .unwrap_err(),
            ValidationError::UnsupportedArchitecture {
                actual: "other".into(),
                supported: vec!["qwen35".into(), "inkling2_loop".into()],
            }
        );
        assert_eq!(
            g.meta_u64("missing").unwrap_err(),
            ValidationError::MissingMetadata {
                key: "missing".into()
            }
        );
        assert_eq!(
            g.meta_u64("neg").unwrap_err(),
            ValidationError::MetadataOutOfRange {
                key: "neg".into(),
                expected: "u64"
            }
        );
        assert_eq!(
            g.meta_u64("general.architecture").unwrap_err(),
            ValidationError::MetadataTypeMismatch {
                key: "general.architecture".into(),
                expected: "u64",
                actual: ValueKind::Str,
            }
        );
        assert!(matches!(
            g.tensor("missing").unwrap_err(),
            ValidationError::MissingTensorInSplitShard {
                ref name,
                split_no: 0,
                split_count: 2,
            } if name == "missing"
        ));
        assert_eq!(
            g.forbid_tensor("a.weight").unwrap_err(),
            ValidationError::UnexpectedTensor {
                name: "a.weight".into()
            }
        );
        assert_eq!(
            g.tensor_with_rank("a.weight", 1).unwrap_err(),
            ValidationError::RankMismatch {
                name: "a.weight".into(),
                expected: 1,
                actual: 2,
                dims: vec![2, 2],
            }
        );
        assert_eq!(
            g.tensor_with_shape("a.weight", &[2, 3]).unwrap_err(),
            ValidationError::ShapeMismatch {
                name: "a.weight".into(),
                expected: vec![2, 3],
                actual: vec![2, 2],
            }
        );
        let dtype_err = g
            .tensor_with_dtypes("a.weight", &[GgmlType::F16, GgmlType::Bf16])
            .unwrap_err();
        assert_eq!(
            dtype_err,
            ValidationError::DtypeMismatch {
                name: "a.weight".into(),
                expected: vec![GgmlType::F16, GgmlType::Bf16],
                actual: GgmlType::F32,
            }
        );
        assert!(dtype_err.to_string().contains("F16, BF16"));

        // TensorSession tracks unconsumed tensors and returns sorted error
        let mut s1 = g.session();
        s1.take_expect("a.weight", &[2, 2], &[GgmlType::F32])
            .unwrap();
        assert_eq!(s1.unconsumed(), vec!["b.weight"]);
        let unconsumed_err = s1.finish().unwrap_err();
        assert_eq!(
            unconsumed_err,
            ValidationError::UnconsumedTensors {
                tensors: vec!["b.weight".into()],
            }
        );
        assert!(unconsumed_err.to_string().contains("b.weight"));

        let mut s2 = g.session();
        s2.take("a.weight").unwrap();
        s2.take("b.weight").unwrap();
        assert!(s2.finish().is_ok());

        // IO error includes path
        let io_err = Gguf::open("/nonexistent/does_not_exist_12345.gguf")
            .err()
            .unwrap();
        assert!(matches!(io_err, Error::Io { path: Some(_), .. }));
        assert!(io_err.to_string().contains("does_not_exist_12345.gguf"));
    }

    /// Inkling-2 APEX Balanced is a loader regression: all 704 tensors must tabulate,
    /// including the 14 ggml type 7 (Q5_1) `ffn_down_exps` tensors.
    #[test]
    fn apex_balanced_loads() {
        let path =
            Path::new("/mnt/models/inkling2-mini-apex-gguf/Inkling-2-Mini-APEX-Balanced.gguf");
        if !path.exists() {
            eprintln!("skipping: APEX GGUF not present");
            return;
        }
        let g = Gguf::open(path).unwrap();
        assert_eq!(g.meta_str("general.architecture").unwrap(), "inkling2_loop");
        assert_eq!(g.tensors.len(), 704);
        assert_eq!(
            g.tensors
                .values()
                .filter(|t| t.ty == GgmlType::Q5_1)
                .count(),
            14
        );
        assert_eq!(g.tensor("token_embd.weight").unwrap().dims[0], 2304);
    }
    #[test]
    fn split_shard_files_expose_notice_and_enriched_missing_tensor() {
        // A split-shard header: split.count/split.no as u16 (as some writers
        // emit them), split.tensors.count as i32, one shard-local tensor.
        let mut b = GgufBuilder::new(3);
        b.add_meta_str("general.architecture", "test_arch");
        b.add_meta_raw(b"split.count", 2, 2u16.to_le_bytes().to_vec());
        b.add_meta_raw(b"split.no", 2, 0u16.to_le_bytes().to_vec());
        b.add_meta_raw(b"split.tensors.count", 5, 1416i32.to_le_bytes().to_vec());
        let w_bytes = [1.0f32.to_le_bytes(), (-2.0f32).to_le_bytes()].concat();
        b.add_tensor(b"w.weight", &[2], GgmlType::F32, w_bytes);
        let bytes = b.build();

        // Strict open rejects split files outright.
        let err = Gguf::from_bytes(bytes.clone()).err().unwrap();
        assert!(matches!(
            err,
            Error::Validation(ValidationError::UnsupportedSplitFile {
                split_no: 0,
                split_count: 2
            })
        ));

        // Per-shard mode loads it and exposes the notice.
        let g = Gguf::from_bytes_allow_split(bytes).unwrap();
        let notice = g.split().expect("split notice");
        assert_eq!(notice.no, 0);
        assert_eq!(notice.count, 2);
        assert_eq!(notice.tensors_in_shard, 1);
        assert_eq!(notice.tensors_declared, Some(1416));
        assert!(g.tensor("w.weight").is_ok());

        // A tensor that is not in this shard gets the shard-aware error.
        let err = g.tensor("other_shard.weight").err().unwrap();
        assert!(matches!(
            err,
            ValidationError::MissingTensorInSplitShard {
                split_no: 0,
                split_count: 2,
                ..
            }
        ));
        let msg = err.to_string();
        assert!(msg.contains("shard 0 of 2"), "message: {msg}");
        assert!(msg.contains("other_shard.weight"), "message: {msg}");
    }

    #[test]
    fn single_file_missing_tensor_keeps_plain_error() {
        let mut b = GgufBuilder::new(3);
        b.add_meta_str("general.architecture", "test_arch");
        let w_bytes = [1.0f32.to_le_bytes()].concat();
        b.add_tensor(b"w.weight", &[1], GgmlType::F32, w_bytes);
        let g = Gguf::from_bytes(b.build()).unwrap();
        assert!(g.split().is_none());
        assert!(matches!(
            g.tensor("nope.weight"),
            Err(ValidationError::MissingTensor { .. })
        ));
    }

    #[test]
    fn multi_shard_auto_discovery_and_streaming_io() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "burn_vllm_sharded_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let p1 = dir.join("model-00001-of-00002.gguf");
        let p2 = dir.join("model-00002-of-00002.gguf");

        let mut b1 = GgufBuilder::new(3);
        b1.add_meta_str("general.architecture", "test_arch");
        b1.add_meta_u32("split.no", 0);
        b1.add_meta_u32("split.count", 2);
        b1.add_meta_u32("split.tensors.count", 2);
        let a_vals = [1.5f32, -2.5, 3.25, 4.0];
        let a_bytes: Vec<u8> = a_vals.iter().flat_map(|f| f.to_le_bytes()).collect();
        b1.add_tensor(b"blk.0.a.weight", &[4], GgmlType::F32, a_bytes.clone());

        let mut b2 = GgufBuilder::new(3);
        b2.add_meta_u32("split.no", 1);
        b2.add_meta_u32("split.count", 2);
        b2.add_meta_u32("split.tensors.count", 2);
        let b_vals = [10.0f32, 20.0, 30.0, 40.0];
        let b_bytes: Vec<u8> = b_vals.iter().flat_map(|f| f.to_le_bytes()).collect();
        b2.add_tensor(b"blk.1.b.weight", &[4], GgmlType::F32, b_bytes.clone());

        std::fs::write(&p1, b1.build()).unwrap();
        // Before shard 2 exists, strict open must fail with UnsupportedSplitFile.
        assert!(matches!(
            Gguf::open(&p1),
            Err(Error::Validation(ValidationError::UnsupportedSplitFile {
                split_no: 0,
                split_count: 2
            }))
        ));

        std::fs::write(&p2, b2.build()).unwrap();

        // Both mmap open (from shard 1 or shard 2) and streaming open merge both shards.
        for g in [
            Gguf::open(&p1).unwrap(),
            Gguf::open(&p2).unwrap(),
            Gguf::open_streaming(&p1).unwrap(),
        ] {
            assert_eq!(g.shard_count(), 2);
            assert!(g.split().is_none());
            assert_eq!(g.architecture().unwrap(), "test_arch");
            assert_eq!(g.read_f32("blk.0.a.weight").unwrap(), a_vals);
            assert_eq!(g.read_f32("blk.1.b.weight").unwrap(), b_vals);

            let tb = g.tensor("blk.1.b.weight").unwrap();
            assert_eq!(tb.shard_idx, 1);
            let mut slice_buf = [0u8; 8];
            g.read_range_into(tb, 4, &mut slice_buf).unwrap();
            assert_eq!(&slice_buf, &b_bytes[4..12]);
            assert_eq!(g.read_tensor_bytes(tb, 8, 8).unwrap().as_ref(), &b_bytes[8..16]);

            // Out-of-bounds slice read must return TensorOutOfBounds.
            assert!(matches!(
                g.read_range_into(tb, 12, &mut slice_buf),
                Err(Error::Parse(ParseError::TensorOutOfBounds { .. }))
            ));

            // OS page-cache hints are safe no-ops/advisories on valid tensors.
            g.advise_sequential();
            g.advise_willneed(tb, 0, tb.nbytes);
            g.advise_dontneed(tb, 0, tb.nbytes);
            g.advise_drop_all();
        }

        let gs = Gguf::open_streaming(&p1).unwrap();
        assert!(gs.is_streaming());
        assert!(gs.bytes_slice(gs.tensor("blk.0.a.weight").unwrap()).is_none());

        std::fs::remove_dir_all(&dir).ok();
    }
}
