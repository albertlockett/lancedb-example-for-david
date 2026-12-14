use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::time::Duration;

// ---------------------------------------------------------------------------
// Embedding API types
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct EmbedRequest<'a> {
    model: &'a str,
    input: &'a str,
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

/// Embed a single text string via the oMLX embeddings endpoint.
pub async fn embed_text(
    text: &str,
    endpoint: &str,
    api_token: &str,
    model: &str,
) -> Result<Vec<f32>> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(120))
        .build()?;

    let mut last_err = None;
    for attempt in 1..=3 {
        let result = (|| async {
            let resp = client
                .post(endpoint)
                .header("Authorization", format!("bearer {api_token}"))
                .json(&EmbedRequest { model, input: text })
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
                parsed.data.into_iter().flat_map(|item| item.embedding).collect(),
            )
        })();

        match result.await {
            Ok(v) => return Ok(v),
            Err(e) => {
                if attempt < 3 {
                    let delay = Duration::from_millis(1000 * (1 << (attempt - 1))); // 1s, 2s, 4s
                    tokio::time::sleep(delay).await;
                    println!("Retrying embedding request (attempt {}/3)...", attempt + 1);
                }
                last_err = Some(e);
            }
        }
    }
    Err(last_err.unwrap())
}
