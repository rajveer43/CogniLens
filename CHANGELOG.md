# Changelog

This project follows [semantic versioning](https://semver.org).

## Unreleased

- V-Lens (Huang and Wang, 2026): reads concepts from a vision encoder's intermediate layers.
- `CogniVisionModel` and the `transformers-vision` backend for vision-language models; `vision` extra.

## 0.1.0

- Architecture discovery and a common adapter for Hugging Face decoder models; optional Unsloth backend.
- Six lenses: Logit, J, J++, R, Template and Oracle.
- Causal interventions with random, norm-matched, unrelated and sham controls.
- CogniBench, a resumable comparative experiment runner, paired statistics, figures and reports.
- The `cognilens` command.
- CogniBench leaderboard with a fixed protocol, a strict submission format and recomputed scores.
- Logo, project website and hosted documentation.
