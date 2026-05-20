use std::io::{self, BufWriter, Write};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use clap::Parser;
use polars::prelude::*;

#[derive(Debug, Parser)]
#[command(name = "pqdata", version, about = "Convert Parquet to JSONL/NDJSON")]
struct Cli {
    /// Number of rows to output.
    #[arg(long, value_name = "INT")]
    limit: Option<u32>,

    /// Input Parquet files.
    #[arg(value_name = "file name", required = true)]
    file_names: Vec<PathBuf>,
}

pub fn run() -> Result<()> {
    let cli = Cli::parse();

    // stdoutをcallback内から触るために Arc<Mutex<_>> にする。
    // sink_batches の callback は Send + Sync + 'static が必要。
    let out = Arc::new(Mutex::new(BufWriter::new(io::stdout())));

    let chunk_size = NonZeroUsize::new(8192);

    for file_name in cli.file_names {
        let Ok(path) = PlRefPath::try_from_path(file_name.as_path()) else {
            return Err(anyhow::anyhow!(
                "invalid file path: {}",
                file_name.display()
            ));
        };
        let mut lf = LazyFrame::scan_parquet(path, ScanArgsParquet::default())
            .with_context(|| format!("failed to scan parquet file: {}", file_name.display()))?;

        if let Some(limit) = cli.limit {
            lf = lf.limit(limit);
        }

        let writer = Arc::clone(&out);

        let callback = PlanCallback::new(move |mut df: DataFrame| -> PolarsResult<bool> {
            let mut guard = writer.lock().map_err(|_| {
                PolarsError::ComputeError("stdout writer mutex was poisoned".into())
            })?;

            JsonWriter::new(&mut *guard)
                .with_json_format(JsonFormat::JsonLines)
                .finish(&mut df)
                .map_err(|e| {
                    PolarsError::ComputeError(format!("failed to write JSONL batch: {e}").into())
                })?;

            // false = まだ止めない。
            // true を返すと「もう結果は不要」として早期停止を意味する。
            Ok(false)
        });

        let sink_lf = lf
            .sink_batches(
                callback, true,       // maintain_order
                chunk_size, // rows per batch hint
            )
            .context("failed to create batch sink")?;

        // sink_batches は LazyFrame を返すので、ここで実行する。
        sink_lf.collect().with_context(|| {
            format!(
                "failed to execute parquet-to-jsonl pipeline: {}",
                file_name.display()
            )
        })?;
    }

    out.lock()
        .map_err(|_| anyhow::anyhow!("stdout writer mutex was poisoned"))?
        .flush()
        .context("failed to flush stdout")?;

    Ok(())
}
