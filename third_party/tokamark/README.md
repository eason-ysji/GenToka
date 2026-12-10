# TokaMark data reader and benchmark tools

This directory contains the TokaMark and MAST_tools packages used by
GenToka to read and preprocess FAIR-MAST data and evaluate benchmark tasks.
The included implementation provides the signal metadata required for the
additional disruption-prediction tasks as well as the original TokaMark
benchmark task definitions.

Install this dependency in the same Python environment as GenToka:

```bash
pip install ./third_party/tokamark
```

The default local data directory, relative to the GenToka repository root,
is `data/tokamark_v1`. See [DATA.md](../../DATA.md) for required data and labels.

For Groups 1–4, start with a [task definition](src/tokamark/tasks_configs/) to see
the signals and time intervals requested for each window. In the [dataset
factories](src/tokamark/data.py), `initialize_MAST_dataset` sets up the shot
reader and signal transforms, and `initialize_TokaMark_dataset` wraps that
reader in a window iterator. To follow a reported error back to its inputs,
read `aggregate_windows_metrics` in the [benchmark evaluator](src/tokamark/evaluator.py).
It groups window errors by shot ID and signal name before computing the
shot-level summaries.

The TokaMark and MAST_tools software is distributed under the license in
[LICENSE.md](LICENSE.md). The upstream FAIR-MAST data and TokaMark benchmark
retain their respective attribution and licensing requirements.
