use anyhow::{Context, Result};
use clap::Parser;
use futures::TryStreamExt;
use lancedb::DistanceType;
use lancedb::query::{ExecutableQuery, QueryBase};
use lancedb_caselaw_example::{Endpoint, embed_text};
use serde::Serialize;
use std::sync::Arc;

use actix_web::middleware::Logger;

// ---------------------------------------------------------------------------
// CLI arguments
// ---------------------------------------------------------------------------

/// Search caselaw chunks by embedding similarity (HTTP server)
#[derive(Parser)]
#[command(
    name = "query",
    about = "Search caselaw chunks by embedding similarity"
)]
struct Args {
    /// Embedding endpoint URL
    #[arg(long, default_value = "")]
    endpoint: String,

    /// oMLX API token
    #[arg(long, default_value = "")]
    api_token: String,

    /// Embedding model name
    #[arg(long, default_value = "Qwen3-Embedding-4B-4bit-DWQ")]
    embed_model: String,

    /// LanceDB database path
    #[arg(long, default_value = "caselaw")]
    db: String,

    /// Server port
    #[arg(long, default_value_t = 8080)]
    port: u16,
}

// ---------------------------------------------------------------------------
// HTTP response types
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct SearchResponse {
    query: String,
    results: Vec<SearchResult>,
}

#[derive(Serialize)]
struct SearchResult {
    distance: f32,
    text: String,
}

#[derive(Serialize)]
struct ErrorResponse {
    error: String,
}

// ---------------------------------------------------------------------------
// Shared state
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct AppState {
    db: Arc<lancedb::Connection>,
    endpoint: Arc<Endpoint>,
    api_token: String,
    embed_model: String,
}

// ---------------------------------------------------------------------------
// Search handler
// ---------------------------------------------------------------------------

async fn search(
    state: actix_web::web::Data<AppState>,
    path: actix_web::web::Path<String>,
    query: actix_web::web::Query<std::collections::HashMap<String, String>>,
) -> actix_web::HttpResponse {
    let table_name = path.into_inner();

    let query = match query.get("q") {
        Some(q) => q.clone(),
        None => {
            return actix_web::HttpResponse::BadRequest().json(ErrorResponse {
                error: "missing query parameter 'q'".to_string(),
            });
        }
    };

    // Open the table from the shared connection (cheap per-request)
    let table = match state.db.open_table(&table_name).execute().await {
        Ok(t) => t,
        Err(e) => {
            return actix_web::HttpResponse::NotFound().json(ErrorResponse {
                error: format!("table not found: {}", e),
            });
        }
    };

    let start = std::time::Instant::now();
    let row_count = table.count_rows(None).await.unwrap_or(0);
    println!("{}: {} rows", table_name, row_count);

    // Embed the query
    let query_vec = match embed_text(
        &query,
        &state.endpoint,
        &state.api_token,
        &state.embed_model,
    )
    .await
    {
        Ok(v) => v,
        Err(e) => {
            return actix_web::HttpResponse::InternalServerError().json(ErrorResponse {
                error: e.to_string(),
            });
        }
    };

    let query_start = std::time::Instant::now();
    // Run nearest-neighbor search
    let results = match table
        .query()
        .nearest_to(query_vec.as_slice())
        .expect("invalid query vector")
        .distance_type(DistanceType::L2)
        .limit(10)
        .execute()
        .await
    {
        Ok(stream) => match stream.try_collect::<Vec<_>>().await {
            Ok(batches) => batches,
            Err(e) => {
                return actix_web::HttpResponse::InternalServerError().json(ErrorResponse {
                    error: e.to_string(),
                });
            }
        },
        Err(e) => {
            return actix_web::HttpResponse::InternalServerError().json(ErrorResponse {
                error: e.to_string(),
            });
        }
    };

    // Extract results from Arrow batches
    let mut search_results = Vec::new();
    for batch in &results {
        for j in 0..batch.num_rows() {
            let text_col = batch.column_by_name("text");
            let dist_col = batch.column_by_name("_distance").and_then(|c| {
                c.as_ref()
                    .as_any()
                    .downcast_ref::<lancedb::arrow::arrow_array::Float32Array>()
            });

            let text = text_col
                .and_then(|c| {
                    c.as_ref()
                        .as_any()
                        .downcast_ref::<lancedb::arrow::arrow_array::StringArray>()
                })
                .map(|a| a.value(j).to_string());

            let dist = dist_col.map(|a| a.value(j));

            if let (Some(text), Some(dist)) = (text, dist) {
                search_results.push(SearchResult {
                    distance: dist,
                    text,
                });
            }
        }
    }

    let start_micros_dur = start.elapsed().as_micros() as f64 / 1000.0;
    let query_start_dur = query_start.elapsed().as_micros() as f64 / 1000.0;
    println!(
        "{}: total = {} ms, emebdding = {} ms, query = {} ms",
        table_name,
        start_micros_dur,
        start_micros_dur - query_start_dur,
        query_start_dur
    );
    actix_web::HttpResponse::Ok().json(SearchResponse {
        query,
        results: search_results,
    })
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    env_logger::init();

    // Connect to LanceDB once
    let db = lancedb::connect(&args.db)
        .execute()
        .await
        .context("failed to open LanceDB database")?;

    let endpoint = Endpoint::new(&args.endpoint);

    let state = AppState {
        db: Arc::new(db),
        endpoint: Arc::new(endpoint),
        api_token: args.api_token,
        embed_model: args.embed_model,
    };

    println!("Listening on http://0.0.0.0:{}", args.port);

    actix_web::HttpServer::new(move || {
        actix_web::App::new()
            .app_data(actix_web::web::Data::new(state.clone()))
            .wrap(Logger::new(
                "%a \"%r\" %s %T \"%{Referer}i\" \"%{User-Agent}i\" %D",
            ))
            .route("/search/{table}", actix_web::web::get().to(search))
    })
    .bind(format!("0.0.0.0:{}", args.port))?
    .run()
    .await
    .context("server failed")?;

    Ok(())
}
