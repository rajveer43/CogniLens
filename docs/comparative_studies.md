# Comparative studies

A comparative study evaluates several lenses on the same benchmark. It can also change activations and compare the model's answers with control runs. Fitting the lenses first helps keep the benchmark separate from training text.

## Run a study

1. Fit each lens on text that is not in the benchmark, and save it.

   ```bash
   cognilens lens fit --model MODEL --lens j --corpus corpus.txt --output lenses/j.safetensors
   cognilens lens fit --model MODEL --lens jpp --corpus corpus.txt --labelled labelled.jsonl --output lenses/jpp.safetensors
   ```

2. Describe the run in YAML ([example](https://github.com/rajveer43/CogniLens/blob/main/configs/experiment.yaml)) and start it.

   ```bash
   cognilens experiment run configs/experiment.yaml --output results/run1
   cognilens experiment resume results/run1
   ```

The model name, precision and checkpoint paths in the configuration must match your setup. A run directory holds `manifest.json` (model, revisions, precision, hardware, versions, dataset hash, lens settings and
hashes), the dataset, one JSONL file per stage, `statistics.json` and the report. Finished examples are never recomputed.
Resuming with different settings is refused, so results cannot mix.

## Read the results

- Interventions run by default only on examples the model gets right (`only_correct`). The report gives the count.
- The main causal comparison is the damage from ablation *minus* the damage from the norm-matched control, with a paired
  bootstrap interval, a permutation test corrected across lenses and layers (Holm), and Cohen's dz. The interval
  summarizes uncertainty from resampling paired examples. Cohen's dz expresses the mean paired difference in
  units of its standard deviation.
- A concept a lens cannot represent, such as a multi-token word for a token lens, is counted separately, not as a miss.
- The report's best layer per lens is chosen on the same data, so confirm it on another split.
- There is no combined score.

## Figures

Use `results.plot(...)` for `recall`, `availability`, `similarity`, `causal_effect`, `patching`, `recovery`, `persistence`, `task_accuracy` and `effect_size` plots. Use `plot_precision([run1, run2])` to compare precisions.
