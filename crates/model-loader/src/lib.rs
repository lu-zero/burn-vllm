//! Backend-neutral GGUF (v2/v3) loader, GGML block layouts, f32 dequantization, and
//! strict error reporting.

pub mod error;
pub mod ggml;
pub mod gguf;
pub mod iq_grids;
pub mod models;

pub use error::{Error, LayoutError, ParseError, Result, ValidationError, ValueKind};
pub use ggml::{BlockLayout, GgmlType, dequant, dequant_to_vec, ksign, q3k_scale};
pub use gguf::{Gguf, SplitNotice, TensorInfo, TensorSession, Value};
pub use models::{
    ContrastiveConfig, Inkling2Config, LlamaConfig, Qwen4Config, Qwen35Config,
    validate_contrastive, validate_inkling2, validate_llama, validate_qwen4, validate_qwen35,
};
