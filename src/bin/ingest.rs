use anyhow::{Context, Result};
use clap::Parser;
use lancedb::arrow::arrow_array::{
    FixedSizeListArray, Float32Array, Int32Array, RecordBatch, StringArray,
};
use lancedb::arrow::arrow_buffer::NullBuffer;
use lancedb::arrow::arrow_schema::{DataType, Field, Schema};
use lancedb_caselaw_example::{Endpoint, embed_texts};
use std::io::{BufRead, BufReader, Read};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::sync::mpsc;

/// Ingest caselaw text: chunk, embed via oMLX, write to LanceDB.
#[derive(Parser)]
#[command(
    name = "ingest",
    about = "Chunk, embed, and write caselaw text to LanceDB"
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

    /// Automatically skip already-ingested chunks (count rows in existing table)
    ///
    /// WARNING: DO NOT USE if you're going to insert multiple files simultaneously
    /// by running multiple instances of the ingest job as this will naively read
    /// how many rows in the table and skip ahead
    #[arg(long)]
    auto_skip: bool,
}

fn build_embedding_array(
    embeddings: &[Vec<f32>],
    dim: usize,
) -> Arc<dyn lancedb::arrow::arrow_array::Array> {
    let inner_values: Vec<f32> = embeddings
        .iter()
        .flat_map(|emb| emb.iter().copied())
        .collect();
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
    skip: usize,
    skipped: usize,
}

impl ChunkIterator {
    fn new(file: std::fs::File, chunk_size: usize, limit: usize) -> Result<Self> {
        Ok(Self {
            reader: BufReader::new(file),
            chunk_size,
            words: Vec::new(),
            total_emitted: 0,
            limit,
            skip: 0,
            skipped: 0,
        })
    }

    fn new_with_skip(
        file: std::fs::File,
        chunk_size: usize,
        limit: usize,
        skip: usize,
    ) -> Result<Self> {
        Ok(Self {
            reader: BufReader::new(file),
            chunk_size,
            words: Vec::new(),
            total_emitted: 0,
            limit,
            skip,
            skipped: 0,
        })
    }

    fn next_chunk(&mut self) -> Result<Option<String>> {
        // If we still need to skip chunks, consume them without returning
        while self.skipped < self.skip {
            loop {
                let line = match self.reader.by_ref().lines().next() {
                    Some(Ok(line)) => line,
                    Some(Err(e)) => return Err(anyhow::anyhow!(e).context("failed to read line")),
                    None => {
                        if !self.words.is_empty() {
                            self.skipped += 1;
                            self.words.clear();
                        }
                        return Ok(None); // EOF during skip
                    }
                };
                for word in line.split_whitespace() {
                    self.words.push(word.to_string());
                    if self.words.len() == self.chunk_size {
                        self.skipped += 1;
                        self.words.clear();
                        break;
                    }
                }
            }
        }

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

impl Iterator for ChunkIterator {
    type Item = Result<String>;

    fn next(&mut self) -> Option<Self::Item> {
        match self.next_chunk() {
            Ok(Some(chunk)) => Some(Ok(chunk)),
            Ok(None) => None,
            Err(e) => Some(Err(e)),
        }
    }
}

/// Consumes chunks from a receiver, accumulates them into batches,
/// batch-embeds, and writes to LanceDB.
async fn consumer(
    mut rx: mpsc::Receiver<String>,
    endpoint: Endpoint,
    api_token: String,
    embed_model: String,
    batch_size: usize,
    table: lancedb::Table,
    schema: Arc<Schema>,
    _max_rows: usize,
    id_counter: Arc<AtomicUsize>,
) -> Result<(usize, usize)> {
    // (rows_written, batches_completed)
    let mut total: usize = 0;
    let mut batch_count: usize = 0;
    let mut buffer: Vec<String> = Vec::with_capacity(batch_size);

    while let Some(chunk) = rx.recv().await {
        buffer.push(chunk);

        if buffer.len() == batch_size {
            batch_count += 1;

            // Embed the batch
            let texts: Vec<_> = buffer.iter().map(|s| s.as_str()).collect();
            let embeddings = embed_texts(&texts, &endpoint, &api_token, &embed_model)
                .await
                .context("batch embedding failed")?;

            // Get unique start ID and advance the counter
            let start_id: usize = id_counter.fetch_add(buffer.len(), Ordering::SeqCst);
            let n = buffer.len();

            // Build and write RecordBatch
            let record = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(
                        (start_id as i32..(start_id + n) as i32).collect::<Vec<_>>(),
                    )),
                    Arc::new(StringArray::from(
                        buffer.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
                    )),
                    Arc::new(build_embedding_array(&embeddings, embeddings[0].len())),
                ],
            )
            .context("failed to build RecordBatch")?;

            table.add(record).execute().await?;
            total += n;
            buffer.clear();
        }
    }

    // Flush any remaining chunks
    if !buffer.is_empty() {
        batch_count += 1;

        let texts: Vec<_> = buffer.iter().map(|s| s.as_str()).collect();
        let embeddings = embed_texts(&texts, &endpoint, &api_token, &embed_model)
            .await
            .context("remaining batch embedding failed")?;

        let start_id: usize = id_counter.fetch_add(buffer.len(), Ordering::SeqCst);
        let n = buffer.len();

        let record = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(
                    (start_id as i32..(start_id + n) as i32).collect::<Vec<_>>(),
                )),
                Arc::new(StringArray::from(
                    buffer.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
                )),
                Arc::new(build_embedding_array(&embeddings, embeddings[0].len())),
            ],
        )
        .context("failed to build RecordBatch")?;

        table.add(record).execute().await?;
        total += n;
    }

    Ok((total, batch_count))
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
    println!("Endpoints: {}", args.endpoint);
    println!("Model:     {}", args.embed_model);
    println!("Database:  {}", args.db);
    println!("Table:     {}", args.table);
    println!("Overwrite: {}", args.overwrite);
    println!("Chunk size: {} words", args.chunk_size);
    println!("Batch size: {}", args.batch_size);
    println!("Auto skip: {}", args.auto_skip);
    println!("Consumers: 4\n");

    let endpoint = Endpoint::new(&args.endpoint);

    let file_size = std::fs::metadata(input_path)
        .with_context(|| format!("failed to read file metadata: {}", file_name))?
        .len();
    println!("Loaded {file_name}: {file_size} bytes\n");

    // --- Auto-skip: check existing table, connect to DB, create iterator ---
    let db = lancedb::connect(&args.db)
        .execute()
        .await
        .context("failed to open LanceDB database")?;

    let mut skip_rows: usize = 0;
    let table_exists = args.auto_skip && db.open_table(&args.table).execute().await.is_ok();

    if table_exists {
        let tbl = db.open_table(&args.table).execute().await?;
        skip_rows = tbl.count_rows(None).await.unwrap_or(0);
        if skip_rows > 0 {
            println!(
                "Table has {skip_rows} rows — skipping ahead {skip_rows} chunks, resuming from chunk {}",
                skip_rows + 1
            );
        } else {
            println!("No existing table, creating fresh");
        }
    }

    let mut chunk_iter = if skip_rows > 0 {
        let probe_file = std::fs::File::open(input_path)
            .with_context(|| format!("failed to open input file: {}", file_name))?;
        ChunkIterator::new_with_skip(probe_file, args.chunk_size, args.max_rows, skip_rows)?
    } else {
        let probe_file = std::fs::File::open(input_path)
            .with_context(|| format!("failed to open input file: {}", file_name))?;
        ChunkIterator::new(probe_file, args.chunk_size, args.max_rows)?
    };

    let first_chunk = chunk_iter
        .next_chunk()?
        .context("failed to read first chunk")?;
    println!("Probing embedding dimension...");
    let probe_embeddings = embed_texts(
        &[&first_chunk],
        &endpoint,
        &args.api_token,
        &args.embed_model,
    )
    .await?;
    let dim = probe_embeddings[0].len();
    println!("Embedding dimension: {}\n", dim);

    // --- Create table schema ---
    let schema = Arc::new(Schema::new(vec![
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

    // --- Open or create table ---
    let table = if !args.auto_skip || args.overwrite {
        // Normal or overwrite mode: create (or recreate) table
        if args.overwrite {
            let _ = db.drop_table(&args.table, &[]).await;
            println!("Creating new table '{}'\n", args.table);
        } else {
            println!("Using existing table '{}'\n", args.table);
        }

        let empty_batch = RecordBatch::try_new(
            schema.clone(),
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
        // Auto-skip, table exists, don't overwrite — reopen existing
        println!("Resuming ingestion into existing table '{}'\n", args.table);
        db.open_table(&args.table)
            .execute()
            .await
            .context("failed to open existing LanceDB table")?
    };
    let num_consumers: usize = 8;
    let mut senders: Vec<mpsc::Sender<String>> = Vec::with_capacity(num_consumers);
    let mut receivers: Vec<mpsc::Receiver<String>> = Vec::with_capacity(num_consumers);

    for _ in 0..num_consumers {
        let (tx, rx) = mpsc::channel(50);
        senders.push(tx);
        receivers.push(rx);
    }

    // Shared ID counter for unique IDs across all consumers
    let id_counter = Arc::new(AtomicUsize::new(1));

    // --- Spawn consumer tasks ---
    let consumer_handles: Vec<_> = receivers
        .into_iter()
        .map(|rx| {
            tokio::spawn(consumer(
                rx,
                endpoint.clone(),
                args.api_token.clone(),
                args.embed_model.clone(),
                args.batch_size,
                table.clone(),
                schema.clone(),
                args.max_rows,
                id_counter.clone(),
            ))
        })
        .collect();

    // --- Producer: send first probe chunk, then round-robin the rest ---
    let mut sender_idx: usize = 0;

    // Send the probe chunk into the channel
    senders[sender_idx].send(first_chunk).await?;
    sender_idx = (sender_idx + 1) % num_consumers;

    // Send remaining chunks round-robin across consumers
    for chunk in chunk_iter {
        let chunk = chunk?;
        senders[sender_idx].send(chunk).await?;
        sender_idx = (sender_idx + 1) % num_consumers;
    }

    // Drop all senders to close channels and signal consumers to finish
    drop(senders);

    // --- Collect results from all consumers ---
    let mut total_rows: usize = 0;
    let mut total_batches: usize = 0;

    for (i, handle) in consumer_handles.into_iter().enumerate() {
        let (rows, batches) = handle
            .await
            .context(format!("consumer task {} panicked", i))??;
        total_rows += rows;
        total_batches += batches;
    }

    println!(
        "\nTotal rows: {} across {} batches\n",
        total_rows, total_batches
    );
    println!("=== Ingest complete ===");
    Ok(())
}
