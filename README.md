# LanceDB Caselaw Example

Stream text files into LanceDB with vector embeddings, then search by semantic similarity.

## Prerequisites

- Rust toolchain (edition 2024)
- [oMLX](https://github.com/unum-cloud/omlx) running with an embedding model

### oMLX setup

Download and run oMLX with an embedding model (examples):

```bash
# Download a model
uvx huggingface-cli download mlx-community/nomicai-modernbert-embed-base-4bit \
  --local-dir ~/.omlx/models/nomicai-modernbert-embed-base-4bit

# Run the server
omlx serve --model ~/.omlx/models/nomicai-modernbert-embed-base-4bit
```

The server defaults to port 8000. Set an API token for bearer auth:

```bash
export OMLX_API_TOKEN=your-token-here
```

## Environment variables

### `RUST_LOG`

Controls logging verbosity for all binaries. LanceDB and other internal crates are visible at `debug`:

| Level | Command |
|-------|---------|
| `info` | `cargo run --bin ingest ...` (default) |
| `debug` | `RUST_LOG=debug cargo run --bin query ...` |
| `trace` | `RUST_LOG=trace cargo run --bin optimize ...` |

## Build

```bash
cargo build --bins
```

## Ingest

Chunk a text file, generate embeddings, and write to LanceDB. Memory usage stays bounded regardless of file size.

```bash
cargo run --bin ingest \
  -- --input-file data/enwik9 \
  --endpoint http://localhost:8000/v1/embeddings \
  --api-token your-token-here
```

### Ingest options

The options might be out of date .. for better reference read the source

| Flag | Default | Description |
|------|---------|-------------|
| `--endpoint` | *(empty)* | Embedding API URL |
| `--api-token` | *(empty)* | oMLX bearer token |
| `--embed-model` | `Qwen3-Embedding-4B-4bit-DWQ` | Model name sent to oMLX |
| `--db` | `caselaw` | LanceDB database path |
| `--table` | `chunks` | Table name to create |
| `--input-file` | *(required)* | File from which to read text to embed |
| `--chunk-size` | `256` | Words per chunk |
| `--batch-size` | `100` | Embeddings per HTTP request |
| `--max-rows` | `10000` | Maximum total rows to write |
| `--overwrite` | *(off)* | Drop and recreate the table |

By default, `--overwrite` is off. The first run creates the table; subsequent runs append.

```bash
# First run — creates the table
cargo run --bin ingest -- --input-file data/enwik9 ...

# Subsequent runs — appends without recreating
cargo run --bin ingest -- --input-file data/other.txt ...
```

## Query (HTTP Server)

Run the query binary to start an HTTP server that serves semantic search:

```bash
cargo run --bin query \
  -- --endpoint http://localhost:8000/v1/embeddings \
  --api-token your-token-here
```

Then search with curl:

```bash
curl "http://localhost:8080/search/chunks?q=standing+ovation"
```

### Server options

The options might be out of date .. for better reference read the source

| Flag | Default | Description |
|------|---------|-------------|
| `--endpoint` | *(empty)* | Embedding API URL |
| `--api-token` | *(empty)* | oMLX bearer token |
| `--embed-model` | `Qwen3-Embedding-4B-4bit-DWQ` | Model name sent to oMLX |
| `--db` | `caselaw` | LanceDB database path |
| `--port` | `8080` | Server listen port |

The table name goes in the URL path: `GET /search/{table}?q=<query>`.
Returns the top 10 closest chunks by L2 distance as JSON.

## Optimize

Run compaction and create a vector index for faster queries.

```bash
cargo run --bin optimize -- --db caselaw --table chunks
```

### Optimize options

| Flag | Default | Description |
|------|---------|-------------|
| `--db` | `caselaw` | LanceDB database path |
| `--table` | `chunks` | Table name |
| `--num-partitions` | `10` | IVF partitions |
| `--num-sub-vectors` | `64` | PQ code subspaces |

This performs two steps:

1. **Compaction** — merges small Lance files, removes dead rows
2. **IVF-PQ index** — builds a vector index on the `embedding` column

## Architecture

```
┌──────────┐    ┌───────────┐    ┌─────────┐    ┌────────┐
│   File   │───▶│  Chunks   │───▶│  Embed  │───▶│ LanceDB│
│ (stream) │    │ (batch)   │    │ (HTTP)  │    │  table │
└──────────┘    └───────────┘    └─────────┘    └────────┘
```

- **ChunkIterator** reads line-by-line, emits one chunk at a time — never accumulates more than one batch in memory.
- **embed_text()** (in `lib.rs`) handles the HTTP call with a 120s timeout and 3 retries with exponential backoff.
- Vector dimension is learned from the first embedding response, so any model works without code changes.

## Model choices

| Model | Params | Vector dim | Speed |
|-------|--------|------------|-------|
| `Qwen3-Embedding-4B-4bit-DWQ` | 4B | 2560 | Slow (~3-5s/emb) |
| `nomicai-modernbert-embed-base-4bit` | 0.1B | 768 | Fast (~0.1-0.5s/emb) |

Or use whatever other model you have installed.

Change the model with `--embed-model`. LanceDB handles any dimension.
