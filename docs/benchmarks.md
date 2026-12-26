# Benchmarks

CogniBench provides synthetic prompts for testing specific tasks. A benchmark **split** is a subset used for a particular stage, such as validation or testing. The splits use different prompt wordings.

`CogniBench.create(categories, seed, per_template)` generates short prompts scored on the next token.

| Task | Tests |
| --- | --- |
| `information_integration` | joining two facts through an item the question does not name |
| `flexible_generalization` | ordering people by a familiar or an invented relation |
| `working_memory` | keeping a fact across 1, 3 or 5 filler sentences |
| `global_availability` | reporting or using the same kind of fact in different ways |
| `selective_attention` | reporting the cued item among similar ones |
| `metacognition` | judging whether information is sufficient, correct or consistent |
| `automatic_control` | copying and fixed associations, with no integration needed |

- Each split has its own wordings (template-level holdout), which also serve as the paraphrases.
- Each example has a counterpart with a different answer, for patching, and a control concept, for readouts.
- Yes/no tasks are balanced within each split, so answering one way scores half.
- `ComparativeExperiment` counts only the answer exactly as written, so " No" is not " no". The leaderboard ignores
  capital letters.
- `human_validated` is `False` on generated items. Load checked items with `from_jsonl` and select them with
  `filter(validated=True)`.
- Add tasks with `register_template`. Export with `to_jsonl` and `to_csv`.

Accuracy is the fraction of answers scored as correct on these prompts. It does not measure a workspace, metacognitive access or consciousness.

Published results and the submission format are on the [leaderboard](leaderboard.md) page.
