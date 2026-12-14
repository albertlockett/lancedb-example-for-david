use anyhow::{Context, Result};
use clap::Parser;
use lancedb::arrow::arrow_array::{
    FixedSizeListArray, Int32Array, RecordBatch, Float32Array, StringArray,
};
use lancedb::arrow::arrow_schema::{DataType, Field, Schema};
use lancedb::arrow::arrow_buffer::NullBuffer;
use lancedb_caselaw_example::embed_text;
use std::io::{BufRead, BufReader, Read};
use std::path::PathBuf;
use std::sync::Arc;

/// Ingest caselaw text: chunk, embed via oMLX, write to LanceDB.
#[derive(Parser)]
#[command(name = "ingest", about = "Chunk, embed, and write caselaw text to LanceDB")]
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

    /// Table name to create
    #[arg(long, default_value = "chunks")]
    table: String,

    /// Overwrite existing table
    #[arg(long)]
    overwrite: bool,

    /// Path to a file to ingest (reads raw bytes, splits into chunks)
    #[arg(long)]
    input_file: Option<PathBuf>,

    /// Max words per chunk
    #[arg(long, default_value_t = 256)]
    chunk_size: usize,

    /// Batch size for LanceDB writes
    #[arg(long, default_value_t = 100)]
    batch_size: usize,

    /// Maximum total rows to write
    #[arg(long, default_value_t = 10000)]
    max_rows: usize,
}

fn build_embedding_array(embeddings: &[Vec<f32>], dim: usize) -> Arc<dyn lancedb::arrow::arrow_array::Array> {
    let inner_values: Vec<f32> = embeddings.iter().flat_map(|emb| emb.iter().copied()).collect();
    let inner = Arc::new(Float32Array::from(inner_values));
    let field = Field::new("item", DataType::Float32, true);
    let validity = NullBuffer::from_iter(std::iter::repeat(true).take(embeddings.len()));
    Arc::new(FixedSizeListArray::new(
        Arc::new(field),
        dim as i32,
        inner,
        Some(validity),
    ))
}

/// A chunk iterator that yields one chunk at a time from a file.
/// Never holds more than one chunk in memory.
struct ChunkIterator {
    reader: BufReader<std::fs::File>,
    chunk_size: usize,
    words: Vec<String>,
    total_emitted: usize,
    limit: usize,
}

impl ChunkIterator {
    fn new(file: std::fs::File, chunk_size: usize, limit: usize) -> Result<Self> {
        Ok(Self {
            reader: BufReader::new(file),
            chunk_size,
            words: Vec::new(),
            total_emitted: 0,
            limit,
        })
    }

    fn next_chunk(&mut self) -> Result<Option<String>> {
        if self.total_emitted >= self.limit {
            return Ok(None);
        }

        loop {
            let line = match self.reader.by_ref().lines().next() {
                Some(Ok(line)) => line,
                Some(Err(e)) => return Err(anyhow::anyhow!(e).context("failed to read line")),
                None => {
                    if !self.words.is_empty() {
                        self.total_emitted += 1;
                        return Ok(Some(std::mem::take(&mut self.words).join(" ")));
                    }
                    return Ok(None);
                }
            };

            for word in line.split_whitespace() {
                self.words.push(word.to_string());
                if self.words.len() == self.chunk_size {
                    let chunk = std::mem::take(&mut self.words).join(" ");
                    self.total_emitted += 1;
                    return Ok(Some(chunk));
                }
            }
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    env_logger::init();

    let input_path = args.input_file.as_ref().ok_or_else(|| {
        anyhow::anyhow!("Please provide --input-file to specify the file to ingest")
    })?;

    let file_name = input_path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "unknown".to_string());

    println!("=== LanceDB Caselaw Ingest ===\n");
    println!("Endpoint:  {}", args.endpoint);
    println!("Model:     {}", args.embed_model);
    println!("Database:  {}", args.db);
    println!("Table:     {}", args.table);
    println!("Overwrite: {}", args.overwrite);
    println!("Chunk size: {} words", args.chunk_size);
    println!("Batch size: {}\n", args.batch_size);

    let file_size = std::fs::metadata(input_path)
        .with_context(|| format!("failed to read file metadata: {}", file_name))?
        .len();
    println!("Loaded {file_name}: {file_size} bytes\n");

    let file = std::fs::File::open(input_path)
        .with_context(|| format!("failed to open input file: {}", file_name))?;

    let mut chunk_iter = ChunkIterator::new(file, args.chunk_size, args.max_rows)?;

    let db = lancedb::connect(&args.db)
        .execute()
        .await
        .context("failed to open LanceDB database")?;

    if args.overwrite {
        let _ = db.drop_table(&args.table, &[]).await;
        println!("Creating new table '{}'\n", args.table);
    } else {
        println!("Using existing table '{}'\n", args.table);
    }

    let mut total_rows: usize = 0;
    let mut batch_count: usize = 0;
    let mut next_id: i32 = 0;
    let mut db_schema: Option<Arc<Schema>> = None;

    loop {
        let mut batch_texts: Vec<String> = Vec::with_capacity(args.batch_size);
        for _ in 0..args.batch_size {
            match chunk_iter.next_chunk()? {
                Some(chunk) => batch_texts.push(chunk),
                None => break,
            }
        }

        if batch_texts.is_empty() {
            break;
        }

        batch_count += 1;
        println!("Embedding batch {} ({} chunks)...", batch_count, batch_texts.len());

        let batch_futures: Vec<_> = batch_texts.iter().map(|text| {
            embed_text(text, &args.endpoint, &args.api_token, &args.embed_model)
        }).collect();
        let batch_embeddings: Vec<Vec<f32>> = futures::future::join_all(batch_futures)
            .await
            .into_iter()
            .collect::<Result<Vec<_>>>()?;

        // On first batch, learn dimensions and create the table
        let (schema, table) = if let Some(s) = &db_schema {
            // Already created
            let table = db.open_table(&args.table).execute().await?;
            (s.clone(), table)
        } else {
            let dim = batch_embeddings[0].len();
            let s = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new("text", DataType::Utf8, false),
                Field::new(
                    "embedding",
                    DataType::FixedSizeList(
                        Arc::new(Field::new("item", DataType::Float32, true)),
                        dim as i32,
                    ),
                    true,
                ),
            ]));
            let table = if args.overwrite {
                let empty_batch = RecordBatch::try_new(
                    s.clone(),
                    vec![
                        Arc::new(Int32Array::from(Vec::<i32>::new())),
                        Arc::new(StringArray::from(Vec::<&str>::new())),
                        Arc::new(build_embedding_array(&[], dim)),
                    ],
                )
                .context("failed to build empty RecordBatch")?;
                db.create_table(&args.table, empty_batch)
                    .execute()
                    .await
                    .context("failed to create LanceDB table")?
            } else {
                match db.open_table(&args.table).execute().await {
                    Ok(table) => table,
                    Err(_) => {
                        let empty_batch = RecordBatch::try_new(
                            s.clone(),
                            vec![
                                Arc::new(Int32Array::from(Vec::<i32>::new())),
                                Arc::new(StringArray::from(Vec::<&str>::new())),
                                Arc::new(build_embedding_array(&[], dim)),
                            ],
                        )
                        .context("failed to build empty RecordBatch")?;
                        db.create_table(&args.table, empty_batch)
                            .execute()
                            .await
                            .context("failed to create LanceDB table")?
                    }
                }
            };
            db_schema = Some(s.clone());
            (s, table)
        };

        let n = batch_texts.len();
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(
                    (next_id..next_id + n as i32).collect::<Vec<_>>()
                )),
                Arc::new(StringArray::from(
                    batch_texts.iter().map(|s| s.as_str()).collect::<Vec<_>>()
                )),
                Arc::new(build_embedding_array(&batch_embeddings, batch_embeddings[0].len())),
            ],
        )
        .context("failed to build RecordBatch")?;

        table.add(batch).execute().await?;
        total_rows += n;
        next_id += n as i32;

        let progress = (total_rows as f64 / args.max_rows as f64 * 100.0).min(100.0) as usize;
        println!("  Progress: {}% ({} of {} rows) - batch {} completed",
            progress, total_rows, args.max_rows, batch_count);
    }

    println!("\nTotal rows: {} across {} batches\n", total_rows, batch_count);
    println!("=== Ingest complete ===");
    Ok(())
}
