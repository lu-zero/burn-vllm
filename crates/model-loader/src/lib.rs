//! Backend-neutral GGUF (v2/v3) loader, GGML block layouts, f32 dequantization, and
//! strict error reporting.

pub mod error;
pub mod exl3;
#[cfg(target_arch = "aarch64")]
mod exl3_neon;
pub mod ggml;
pub mod gguf;
pub mod iq_grids;
pub mod models;
pub mod safetensors;
#[cfg(test)]
pub(crate) mod test_gguf;

pub use error::{
    Error, Exl3Error, LayoutError, ParseError, Result, SafetensorsError, ValidationError, ValueKind,
};
pub use exl3::{
    Codebook, Exl3Tensor, decode_codeword, dequantize_linear, reconstruct_inner, tile_codeword,
    tile_row_major_index,
};
pub use ggml::{BlockLayout, GgmlType, dequant, dequant_to_vec, ksign, q3k_scale};
pub use gguf::{Gguf, SplitNotice, TensorInfo, TensorSession, Value};
pub use models::{
    BienenelfeConfig, ContrastiveConfig, ExpertGating, GGUF_ARCH, GgufBlockSlot, Inkling2Config,
    LayerPlan, LayerSlot, LlamaConfig, NemoChonkConfig, NemoChonkGguf, NemoChonkGgufConfig,
    OlmicroConfig, OlmicroLayer, Qwen4Config, Qwen35Config, SlotKind, TensorIndex, ValidationMode,
    olmicro_tensor_inventory, validate_bienenelfe, validate_contrastive, validate_inkling2,
    validate_llama, validate_nemochonk, validate_olmicro, validate_qwen4, validate_qwen4_with_ple,
    validate_qwen35,
};
pub use safetensors::{
    Dtype as SafetensorsDtype, SafeTensors, Safetensors, ShardedSafeTensors, StDtype, StTensor,
    TensorInfo as SafetensorsTensorInfo, TensorView as SafetensorsTensorView,
};
