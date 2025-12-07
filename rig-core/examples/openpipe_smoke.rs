//! Minimal OpenPipe smoke test that makes a real network call.
//!
//! Prereqs:
//! - Set `OPENPIPE_API_KEY` in your environment.
//! - Pick a model name that exists in your OpenPipe account (defaults to `gpt-4o`).
use rig::completion::CompletionRequestBuilder;
use rig::providers::openpipe;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();

    // Build client from the OPENPIPE_API_KEY environment variable.
    let client = openpipe::Client::from_env();

    // Lightweight connectivity/auth check.
    let models = client.list_models().await?;
    println!("models: {models}");

    // Run a simple completion. Change the model string if needed.
    let model = client.completion_model("gpt-4o");
    let response = CompletionRequestBuilder::new(model, "Say hi from Rig (OpenPipe smoke test)")
        .preamble("Be concise and friendly.".to_string())
        .temperature(0.2)
        .send()
        .await?;

    println!("assistant choice: {:#?}", response.choice);
    Ok(())
}


