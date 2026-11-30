//! Backend-neutral GGUF (v2/v3) loader, GGML block layouts, f32 dequantization, and
//! strict error reporting.

pub mod error;
pub mod ggml;
pub mod gguf;
pub mod iq_grids;

pub use error::{Error, LayoutError, ParseError, Result, ValidationError, ValueKind};
pub use ggml::{BlockLayout, GgmlType, dequant, dequant_to_vec, ksign, q3k_scale};
pub use gguf::{Gguf, TensorInfo, TensorSession, Value};
