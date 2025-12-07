//! OpenPipe client and Rig integration (OpenAI-compatible).
//!
//! # Example
//! ```
//! use rig::providers::openpipe;
//!
//! let client = openpipe::Client::from_env();
//! let model = client.completion_model("gpt-4o");
//! ```
pub mod client;
pub mod completion;
pub mod streaming;

pub use client::*;
pub use completion::*;

