//! Daemon orchestrator and local UNIX control socket protocol.

pub mod control;
pub mod runner;

pub use control::{ControlReply, ControlRequest, default_socket_path, send_control_request};
pub use runner::{DaemonServer, DryRunNoopActuator};
