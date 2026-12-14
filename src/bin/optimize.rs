use anyhow::{Context, Result};
use clap::Parser;
use lancedb::index::{Index, vector::IvfPqIndexBuilder};

/// Run LanceDB table compaction and create an IVF-PQ vector index
#[derive(Parser)]
#[command(name = "optimize", about = "Compact table and create IVF-PQ index")]
struct Args {
    /// LanceDB database path
    #[arg(long, default_value = "caselaw")]
    db: String,

    /// Table name to optimize
    #[arg(long, default_value = "chunks")]
    table: String,

    /// Number of IVF partitions for the vector index
    #[arg(long, default_value_t = 10)]
    num_partitions: u32,

    /// Number of PQ sub-vectors for the vector index
    #[arg(long, default_value_t = 64)]
    num_sub_vectors: u32,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    env_logger::init();

    println!("=== LanceDB Table Optimization ===\n");
    println!("Database:  {}", args.db);
    println!("Table:     {}", args.table);
    println!("Partitions:  {}", args.num_partitions);
    println!("Sub-vectors: {}\n", args.num_sub_vectors);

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

    // Step 1: Run compaction
    println!("Running compaction on '{}'...", args.table);
    let stats = table
        .compact(Default::default())
        .await
        .context("failed to compact table")?;

    let compaction = stats
        .compaction
        .as_ref()
        .context("compaction metrics missing")?;

    println!(
        "Compacted {} files, removed {} dead files\n",
        compaction.files_added, compaction.files_removed
    );

    // Step 2: Create IVF-PQ index
    println!("Creating IVF-PQ index on 'embedding' column...");
    let ivf_pq = IvfPqIndexBuilder::default()
        .num_partitions(args.num_partitions)
        .num_sub_vectors(args.num_sub_vectors)
        .distance_type(lancedb::DistanceType::L2);

    table
        .create_index(&["embedding"], Index::IvfPq(ivf_pq))
        .execute()
        .await
        .context("failed to create index")?;

    println!("Index created with {} partitions...\n", args.num_partitions);

    // Step 3: Report index statistics
    if let Ok(row_count) = table.count_rows(None).await {
        println!("Table has {} indexed rows", row_count);
    }

    println!("=== Optimization complete ===");
    Ok(())
}
