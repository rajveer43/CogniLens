# Architecture

| Package | Responsibility |
| --- | --- |
| `models` | load a model and find its blocks, final norm and head |
| `activations` | hooks, typed activation caches, chunked collection |
| `lenses` | one subpackage per method, plus `LensSuite` |
| `interventions` | residual-stream edits and controls |
| `benchmarks` | WorkspaceBench, splits, metrics |
| `experiments` | configuration, manifest, stages |
| `analysis` | statistics, figures, reports |
| `storage` | resumable experiment directories |

**Layer convention.** Layer `l` is the residual stream *after* block `l`, counted from 0.

**What the lenses share.** `Lens` defines fitting, reading, directions and checkpoints. J and R share one row
estimator because R is published as the same estimator on a different backward graph, and J++ averages those rows per
cluster. The Template and Oracle lenses share only the whitening code.

**Changes from the original plan.** `test_suite.py`, `test_statistics.py` and `test_reporting_cli.py` were added. Lens
checkpoints live in `lenses/base.py` and activation files in `activations/cache.py`, so there are no separate
`storage/checkpoints.py`, `storage/artifacts.py` or `activations/storage.py` modules.
