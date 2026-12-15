use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

/// Round-robin endpoint state for load balancing across multiple oMLX servers.
pub struct Endpoint(InnerEndpoint);

struct InnerEndpoint {
    urls: Vec<String>,
    counter: AtomicUsize,
}

impl Clone for Endpoint {
    fn clone(&self) -> Self {
        Self(InnerEndpoint {
            urls: self.0.urls.clone(),
            counter: AtomicUsize::new(self.0.counter.load(Ordering::SeqCst)),
        })
    }
}

impl Endpoint {
    pub fn new(s: &str) -> Self {
        let urls: Vec<String> = s
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        assert!(!urls.is_empty(), "endpoint must not be empty");
        Self(InnerEndpoint {
            urls,
            counter: AtomicUsize::new(0),
        })
    }

    pub fn next(&self) -> &str {
        let idx = self.0.counter.fetch_add(1, Ordering::SeqCst) % self.0.urls.len();
        &self.0.urls[idx]
    }
}

// ---------------------------------------------------------------------------
// Embedding API types
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct SingleEmbedRequest<'a> {
    model: &'a str,
    input: &'a str,
}

#[derive(Serialize)]
struct BatchEmbedRequest<'a> {
    model: &'a str,
    input: &'a [&'a str],
}

#[derive(Deserialize)]
struct EmbedResponse {
    data: Vec<EmbedItem>,
}

#[derive(Deserialize)]
struct EmbedItem {
    embedding: Vec<f32>,
}

// ---------------------------------------------------------------------------
// Shared embedding function
// ---------------------------------------------------------------------------

/// Shared reqwest client for embedding requests.
static EMBED_CLIENT: std::sync::LazyLock<reqwest::Client> = std::sync::LazyLock::new(|| {
    reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(120))
        .build()
        .unwrap()
});

/// Embed a single text string via the oMLX embeddings endpoint.
pub async fn embed_text(
    text: &str,
    endpoint: &Endpoint,
    api_token: &str,
    model: &str,
) -> Result<Vec<f32>> {
    let client = &*EMBED_CLIENT;

    let mut last_err = None;
    for attempt in 1..=10 {
        let url = endpoint.next();
        let result = (|| async {
            let resp = client
                .post(url)
                .header("Authorization", format!("bearer {api_token}"))
                .json(&SingleEmbedRequest { model, input: text })
                .send()
                .await
                .context("failed to send embedding request")?;

            let body = resp
                .text()
                .await
                .context("failed to read embedding response body")?;

            let parsed: EmbedResponse = serde_json::from_str(&body)
                .with_context(|| format!("failed to parse embedding response: {}", body))?;

            Ok::<Vec<f32>, anyhow::Error>(
                parsed
                    .data
                    .into_iter()
                    .flat_map(|item| item.embedding)
                    .collect(),
            )
        })();

        match result.await {
            Ok(v) => return Ok(v),
            Err(e) => {
                if attempt < 10 {
                    let delay = Duration::from_secs(1) + Duration::from_millis(attempt * 50);
                    println!(
                        "Retrying embedding request in {:?} on {} (attempt {}/10)...",
                        delay,
                        url,
                        attempt + 1
                    );
                    tokio::time::sleep(delay).await;
                }
                last_err = Some(e);
            }
        }
    }
    Err(last_err.unwrap())
}

/// Embed multiple text strings in a single HTTP request.
pub async fn embed_texts(
    texts: &[&str],
    endpoint: &Endpoint,
    api_token: &str,
    model: &str,
) -> Result<Vec<Vec<f32>>> {
    let client = &*EMBED_CLIENT;

    let mut last_err = None;
    for attempt in 1..=10 {
        let url = endpoint.next();
        let result = (|| async {
            let resp = client
                .post(url)
                .header("Authorization", format!("bearer {api_token}"))
                .json(&BatchEmbedRequest {
                    model,
                    input: texts,
                })
                .send()
                .await
                .context("failed to send embedding request")?;

            let body = resp
                .text()
                .await
                .context("failed to read embedding response body")?;

            let parsed: EmbedResponse = serde_json::from_str(&body)
                .with_context(|| format!("failed to parse embedding response: {}", body))?;

            Ok(parsed
                .data
                .into_iter()
                .map(|item| item.embedding)
                .collect::<Vec<_>>())
        })();

        match result.await {
            Ok(v) => return Ok(v),
            Err(e) => {
                if attempt < 10 {
                    let delay = Duration::from_secs(1) + Duration::from_millis(attempt * 50);
                    println!(
                        "Retrying embedding request in {:?} on {} (attempt {}/10)...",
                        delay,
                        url,
                        attempt + 1
                    );
                    tokio::time::sleep(delay).await;
                }
                last_err = Some(e);
            }
        }
    }
    Err(last_err.unwrap())
}
