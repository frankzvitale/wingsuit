//! Wingsuit CLI entrypoint.

#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "CLI entrypoint writes user-facing status and usage output"
)]

use std::env;
use std::process::ExitCode;

use tracing_subscriber::EnvFilter;
use wingsuit::cuda_compiled;
use wingsuit_core::ArmingMode;

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .try_init();
}

fn main() -> ExitCode {
    init_tracing();
    let mut args = env::args().skip(1);
    match args.next().as_deref() {
        None | Some("help" | "--help" | "-h") => {
            println!("wingsuit {}", env!("CARGO_PKG_VERSION"));
            println!("Usage: wingsuit <status|version|help>");
            ExitCode::SUCCESS
        }
        Some("version" | "--version" | "-V") => {
            println!("wingsuit {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Some("status") => {
            let accel = if cuda_compiled() { "cuda" } else { "cpu" };
            let mode = ArmingMode::default();
            println!(
                "wingsuit {} (acceleration={accel}, default_mode={mode:?})",
                env!("CARGO_PKG_VERSION")
            );
            ExitCode::SUCCESS
        }
        Some(other) => {
            eprintln!("unknown subcommand: {other}");
            ExitCode::FAILURE
        }
    }
}
