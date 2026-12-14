//! Wingsuit runtime adapters and CLI wiring.

pub mod desktop;
pub mod inference;

/// Reports whether this binary was compiled with the `cuda` acceleration feature enabled.
pub const fn cuda_compiled() -> bool {
    cfg!(feature = "cuda")
}
