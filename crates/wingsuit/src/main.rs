//! Wingsuit CLI entrypoint.

#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "CLI entrypoint writes user-facing status and usage output"
)]

use std::process::ExitCode;

use clap::Parser as _;
use tracing_subscriber::EnvFilter;
use wingsuit::cli::{Cli, dispatch};

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(filter)
        .with_target(false)
        .try_init();
}

#[tokio::main]
async fn main() -> ExitCode {
    init_tracing();
    let cli = Cli::parse();
    match dispatch(cli).await {
        Ok(output) => {
            if !output.is_empty() {
                println!("{output}");
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
