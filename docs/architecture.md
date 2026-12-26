# Architecture

CogniLens separates model loading, activation collection, readouts and experiments. This lets you use a lens on its own or include it in a comparative study.

| Package | Responsibility |
| --- | --- |
| `models` | Loads models and locates decoder blocks, the final normalization and the output head. |
| `activations` | Captures intermediate values and collects them in batches. |
| `lenses` | Implements individual lenses and the `LensSuite` coordinator. |
| `interventions` | Changes activations and runs comparison controls. |
| `benchmarks` | Provides prompts, data splits and evaluation metrics. |
| `experiments` | Manages study configuration and stages. |
| `analysis` | Produces statistics, figures and reports. |
| `storage` | Organizes resumable experiment directories. |

## Layer numbering

Layer `l` means the residual stream **after** decoder block `l`. Numbering starts at 0. The residual stream is the running set of values that blocks read from and write to.

## Shared components

The base `Lens` interface covers fitting, reading, directions and checkpoints. J-Lens and R-Lens use a shared estimator with different backward rules. J++ combines maps by cluster. Template and Oracle lenses share whitening code, which adjusts for variation in activation directions.

See the [API overview](api_reference.md) for entry points.
