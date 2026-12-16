//! Wingsuit runtime adapters, daemon orchestrator, and CLI wiring.

pub mod cli;
pub mod daemon;
pub mod desktop;
pub mod doctor;
pub mod inference;
pub mod mcp;
pub mod voice;

/// Reports whether this binary was compiled with the `cuda` acceleration feature enabled.
pub const fn cuda_compiled() -> bool {
    cfg!(feature = "cuda")
}
