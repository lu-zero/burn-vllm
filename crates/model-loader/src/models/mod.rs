//! Backend-neutral model configuration parsing and strict GGUF tensor inventory validation.

pub mod contrastive;
pub mod inkling2;
pub mod llama;
pub mod olmicro;
pub mod qwen35;

pub use contrastive::{ContrastiveConfig, validate_contrastive};
pub use inkling2::{Inkling2Config, validate_inkling2};
pub use llama::{LlamaConfig, validate_llama};
pub use olmicro::{OlmicroConfig, OlmicroLayer, olmicro_tensor_inventory, validate_olmicro};
pub use qwen35::{Qwen35Config, validate_qwen35};
