# Runtime Execution Runner

Minimal execution package for remote GPU nodes (Python 3.12).

## Setup
Place node-local task configs, training datasets, and reference files under `local/`.
Both `local/` and `outputs/` are ignored by Git.

```sh
bash scripts/run_job.sh local/job.json --check
bash scripts/run_job.sh local/job.json --run
```

Batch generation entry: `scripts/run_gen.slurm <work_dir>`.
Backend dependency manifest: [backend_manifest.json](ref/backend_manifest.json).
