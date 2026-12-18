//! Backend-neutral model configuration parsing and strict GGUF tensor inventory validation.

pub mod bienenelfe;
pub mod contrastive;
pub mod inkling2;
pub mod llama;
pub mod nemochonk;
pub mod olmicro;
pub mod qwen35;
pub mod qwen4;

pub use bienenelfe::{BienenelfeConfig, ExpertGating, validate_bienenelfe};
pub use contrastive::{ContrastiveConfig, validate_contrastive};
pub use inkling2::{Inkling2Config, validate_inkling2};
pub use llama::{LlamaConfig, validate_llama};
pub use nemochonk::{
    GGUF_ARCH, GgufBlockSlot, LayerPlan, LayerSlot, NemoChonkConfig, NemoChonkGguf,
    NemoChonkGgufConfig, SlotKind, TensorIndex, ValidationMode, validate_nemochonk,
};
pub use olmicro::{OlmicroConfig, OlmicroLayer, olmicro_tensor_inventory, validate_olmicro};
pub use qwen4::{Qwen4Config, validate_qwen4, validate_qwen4_with_ple};
pub use qwen35::{Qwen35Config, validate_qwen35};
