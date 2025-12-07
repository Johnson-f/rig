use crate::{
    client::{
        self, BearerAuth, Capabilities, Capable, DebugExt, Nothing, Provider, ProviderBuilder,
        ProviderClient,
    },
    completion::GetTokenUsage,
    http_client,
    http_client::HttpClientExt,
};
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use std::fmt::Debug;

// ================================================================
// Main OpenPipe Client
// ================================================================
const OPENPIPE_API_BASE_URL: &str = "https://api.openpipe.ai/v1";

#[derive(Debug, Default, Clone, Copy)]
pub struct OpenPipeExt;
#[derive(Debug, Default, Clone, Copy)]
pub struct OpenPipeExtBuilder;

type OpenPipeApiKey = BearerAuth;

pub type Client<H = reqwest::Client> = client::Client<OpenPipeExt, H>;
pub type ClientBuilder<H = reqwest::Client> =
    client::ClientBuilder<OpenPipeExtBuilder, OpenPipeApiKey, H>;

impl Provider for OpenPipeExt {
    type Builder = OpenPipeExtBuilder;

    // `/models` is lightweight and requires auth; swap if OpenPipe adds a cheaper verify endpoint.
    const VERIFY_PATH: &'static str = "/models";

    fn build<H>(
        _: &crate::client::ClientBuilder<Self::Builder, OpenPipeApiKey, H>,
    ) -> http_client::Result<Self> {
        Ok(Self)
    }
}

impl<H> Capabilities<H> for OpenPipeExt {
    type Completion = Capable<super::CompletionModel<H>>;
    type Embeddings = Nothing;
    type Transcription = Nothing;
    #[cfg(feature = "image")]
    type ImageGeneration = Nothing;

    #[cfg(feature = "audio")]
    type AudioGeneration = Nothing;
}

impl DebugExt for OpenPipeExt {}

impl ProviderBuilder for OpenPipeExtBuilder {
    type Output = OpenPipeExt;
    type ApiKey = OpenPipeApiKey;

    const BASE_URL: &'static str = OPENPIPE_API_BASE_URL;
}

impl ProviderClient for Client {
    type Input = OpenPipeApiKey;

    /// Create a new OpenPipe client from the `OPENPIPE_API_KEY` environment variable.
    /// Panics if the environment variable is not set.
    fn from_env() -> Self {
        let api_key = std::env::var("OPENPIPE_API_KEY").expect("OPENPIPE_API_KEY not set");

        Self::new(&api_key).unwrap()
    }

    fn from_val(input: Self::Input) -> Self {
        Self::new(input).unwrap()
    }
}

#[derive(Debug, Deserialize)]
pub(crate) struct ApiErrorResponse {
    pub message: String,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum ApiResponse<T> {
    Ok(T),
    Err(ApiErrorResponse),
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

impl std::fmt::Display for Usage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Prompt tokens: {} Total tokens: {}",
            self.prompt_tokens, self.total_tokens
        )
    }
}

impl GetTokenUsage for Usage {
    fn token_usage(&self) -> Option<crate::completion::Usage> {
        let mut usage = crate::completion::Usage::new();

        usage.input_tokens = self.prompt_tokens as u64;
        usage.output_tokens = self.completion_tokens as u64;
        usage.total_tokens = self.total_tokens as u64;

        Some(usage)
    }
}

impl<H> Client<H>
where
    H: http_client::HttpClientExt + Clone + 'static,
{
    /// Fetch available models (also used as a lightweight verify target).
    pub async fn list_models(&self) -> http_client::Result<serde_json::Value> {
        let req = self
            .get("/models")?
            .body(http_client::NoBody)
            .map_err(http_client::Error::from)?;

        let response = self.send::<_, Bytes>(req).await?;
        let body = response.into_body().await?;

        serde_json::from_slice::<serde_json::Value>(&body)
            .map_err(http_client::instance_error)
    }
}

