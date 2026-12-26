# Leaderboard

The [CogniBench leaderboard](https://rajveer43.github.io/CogniLens/leaderboard/) has two tracks that are never combined:

- **Models:** how often a language model answers CogniBench prompts correctly.
- **Lenses:** how well a lens reads concepts inside one named model. Lenses are not compared across models.

No score measures consciousness, awareness, feelings or welfare.

## Protocol 1

A protocol defines the dataset and scoring rules so submissions can be compared consistently.

- The dataset is `CogniBench.create(seed=42)`. Its fingerprint is checked.
- Results use all 125 examples of the `test` split.
- A model's answer is its single most likely next token. Capital letters do not matter.
- Every lens chooses from the same four layers, at 20%, 40%, 60% and 80% of the model's depth, so fit yours at those
  layers. A 30-layer model uses 6, 12, 18 and 24. The layer with the largest gap between target and control recall on
  the `validation` split is used on `test`.
- Lenses must not be fitted on CogniBench prompts.
- An Oracle Lens that does no better than its shuffled control is refused.

Changing the prompts or the scoring needs a new protocol version and a new table.

## Scores

| Track | Score | Meaning |
| --- | --- | --- |
| Models | Mean of six | Mean accuracy over the six task families, used for sorting. Families have equal weight |
| Models | Automatic control | Accuracy on prompts that need no integration. Not in the mean |
| Lenses | Difference | Target minus control recall@10, used for sorting |
| Lenses | Extra damage | Drop in answer log-probability from ablation, minus the norm-matched control |

A bootstrap interval estimates uncertainty by resampling the examples. The intervals here use a 95% confidence level. P-values use a paired permutation test with Holm correction across the lenses in
one table, so they can change when a lens is added. Extra damage uses only the examples where the model's
most likely token is the answer exactly as written.

An interval of 100 to 100 does not mean certainty. A bootstrap cannot show uncertainty when every answer is the same.

## Submit a result

Choose a track and replace the uppercase placeholders with your own values. The lens track also needs a fitted checkpoint and a description of its fitting text.

```bash
cognilens leaderboard run --track models --model ORG/MODEL \
  --submitted-by GITHUB_USERNAME --output leaderboard/submissions/SUBMISSION_ID

cognilens leaderboard run --track lenses --model ORG/MODEL --lens j --checkpoint LENS_FILE \
  --fit-corpus "Describe the text" --submitted-by GITHUB_USERNAME --output leaderboard/submissions/SUBMISSION_ID

cognilens leaderboard validate leaderboard/submissions/SUBMISSION_ID
cognilens leaderboard build
```

Add `--revision` to use a specific model commit. Then open a pull request with the new folder and the updated
`website/data/leaderboard.json`.

## Format 1.0

A submission is a folder with exactly two files. Its name is the submission ID: lowercase letters, digits, dots and
hyphens. Unknown fields are refused, and so are emails, home folder paths and access tokens in `entry.json`.

### entry.json

| Field | Content |
| --- | --- |
| `format_version`, `protocol_version` | `"1.0"` and `"1"` |
| `track` | `"models"` or `"lenses"` |
| `submission_id`, `submitted_by`, `date` | folder name, GitHub username, `YYYY-MM-DD` |
| `model` | `name`, `revision` (full commit hash), `precision`, `quantization`, `num_layers` |
| `lens` | `null` in the models track. Otherwise the lens name, chosen layer, validation counts, fitting text and settings |
| `dataset` | `name`, `seed`, `split`, `fingerprint` |
| `software`, `hardware` | versions and device |
| `code_url`, `notes` | an `https://` link or `null`, and up to 500 characters |

### predictions.jsonl

One line per test example. Anything not measured is `null`, never zero.

| Track | Fields |
| --- | --- |
| Models | `example`, `scorable`, `answer_ids`, `top_token`, `answer_logprob`, `confidence` |
| Lenses | `example`, `representable`, `labels` (top 10), `model_correct`, `ablation` (`damage`, `kl` and `correct` for the ablation and each control) |

Scores are calculated from the predictions. There is no score field. Scores are recomputed from these lines. JSON Schemas are in
[leaderboard/schema](https://github.com/rajveer43/CogniLens/tree/main/leaderboard/schema).

## Status

- **Self-reported:** the submitter ran it. Validation checks the format and arithmetic, not honesty.
- **Reproduced:** a maintainer ran it again with matching results, then added its ID to `leaderboard/reproduced.json`.

The prompts are synthetic, public and not validated by people. A model may have seen them.
