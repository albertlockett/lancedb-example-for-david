use anyhow::{Context, Result};
use clap::Parser;
use lancedb::query::{ExecutableQuery, QueryBase};
use lancedb_caselaw_example::embed_text;
use futures::TryStreamExt;

/// Search caselaw chunks by embedding similarity
#[derive(Parser)]
#[command(name = "query", about = "Search caselaw chunks by embedding similarity")]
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

    /// LanceDB database path (passed to lancedb::connect)
    #[arg(long, default_value = "caselaw")]
    db: String,

    /// Table name to query
    #[arg(long, default_value = "chunks")]
    table: String,

    /// Search string
    #[arg(required = true)]
    query: String,
}

#[tokio::main]
async fn main() -> Result<()> {
    let start = std::time::Instant::now();
    let args = Args::parse();

    println!("=== LanceDB Caselaw Query ===\n");
    println!("Query:   \"{}\"", args.query);
    println!("Endpoint: {}", args.endpoint);
    println!("Model:    {}\n", args.embed_model);

    // Embed the query string
    println!("Embedding query string...");
    let query_vec = embed_text(&args.query, &args.endpoint, &args.api_token, &args.embed_model)
        .await
        .context("failed to embed query")?;
    println!("Query embedding dimensions: {}\n", query_vec.len());

    // Open the LanceDB database and table
    let db = lancedb::connect(&args.db)
        .execute()
        .await
        .context("failed to open LanceDB database")?;

    let table = db
        .open_table(&args.table)
        .execute()
        .await
        .context("failed to open table")?;

    let row_count = table.count_rows(None).await?;
    println!("Table contains {} rows\n", row_count);

    // Find nearest neighbors using cosine distance
    println!("Searching for nearest neighbors...\n");
    let results: Vec<_> = table
        .query()
        .nearest_to(query_vec.as_slice())?
        .distance_type(lancedb::DistanceType::Cosine)
        .limit(3)
        .execute()
        .await
        .context("failed to run search query")?
        .try_collect()
        .await
        .context("failed to collect search results")?;

    println!("Top 3 results (cosine distance, lower is closer):");
    let mut row_num = 0;
    for batch in results.iter() {
        for j in 0..batch.num_rows() {
            row_num += 1;
            println!("\n--- Result {} ---", row_num);

            let text_col = batch.column_by_name("text");
            let dist_col = batch
                .column_by_name("_distance")
                .and_then(|c| c.as_ref().as_any().downcast_ref::<lancedb::arrow::arrow_array::Float32Array>());

            let text = text_col
                .and_then(|c| c.as_ref().as_any().downcast_ref::<lancedb::arrow::arrow_array::StringArray>())
                .map(|a| a.value(j));

            let dist = dist_col.map(|a| a.value(j));

            if let (Some(text), Some(dist)) = (text, dist) {
                println!("  Distance: {:.4}", dist);
                println!("  Text:     {}", text.lines().take(2).collect::<Vec<_>>().join("…"));
            }
        }
    }

    println!("\n=== Query complete ===");
    Ok(())
}
