//! Wingsuit CLI entrypoint.

#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "CLI entrypoint writes user-facing status and usage output"
)]

use std::env;
use std::process::ExitCode;

use wingsuit::cuda_compiled;
use wingsuit_core::ArmingMode;

fn main() -> ExitCode {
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
