---
title: Research
description: The papers CogniLens builds on, how to cite them, and what the results can and cannot show.
---
CogniLens implements published methods. If you use a lens, cite the work behind it.

## Papers behind the lenses

| Lens | Source |
| --- | --- |
| J, Template and Oracle | Gurnee et al., [*Verbalizable Representations Form a Global Workspace in Language Models*](https://transformer-circuits.pub/2026/workspace/index.html), 2026 |
| J++ | Ayonrinde and Lindsey, *J++ Lens: Jacobian Filtering Enables More Faithful Workspace Lenses*, 2026 |
| R | Blank and Bhatia, 2026, using RelP ([arXiv:2508.21258](https://arxiv.org/abs/2508.21258)) |
| V | Huang and Wang, *Probing the "Conscious" Mind: Selective Access and Global Workspace in Vision-Language Models*, 2026 ([arXiv:2611.26590](https://arxiv.org/abs/2611.26590)) |

The J-Lens estimator follows [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens), and the J++ procedure follows [safety-research/jpp_lens](https://github.com/safety-research/jpp_lens). Both are licensed under Apache-2.0.

## What the results can show

CogniLens keeps five things apart in every report:

1. **Behaviour:** what the model outputs.
2. **Representation:** what a lens reads. This is a correlation.
3. **Cause:** what changes when an activation is edited.
4. **Theory:** how that relates to ideas such as Global Workspace Theory.
5. **Open questions:** subjective experience and welfare.

No step proves the next. **Nothing CogniLens reports shows that a model is conscious or has feelings**, and it has no consciousness score.

## What has not been tested

- Development runs used one small language model, SmolLM2-135M. Larger models such as Qwen3-4B, CUDA, Unsloth and 4-bit loading are untested.
- V-Lens was run on one small vision-language model, SmolVLM-256M, where its readouts were weak. The paper's results have not been reproduced.
- The Oracle Lens has not been trained to a useful level. It warns when it does no better than a shuffled control.
- The R and J++ lenses do not support mixture-of-experts models.

## Cite CogniLens

```bibtex
@software{rathod_cognilens,
  author  = {Rathod, Rajveer},
  title   = {CogniLens},
  version = {0.2.0},
  url     = {https://github.com/rajveer43/CogniLens},
  license = {Apache-2.0}
}
```

Cite CogniLens with the [project DOI](https://doi.org/10.5281/zenodo.25653893). For release 0.1.0, use the [version DOI](https://doi.org/10.5281/zenodo.25653894).
