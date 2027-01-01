---
title: The seven lenses
layout: lenses
description: What each of the seven CogniLens lenses reads, what it needs, and how far its implementation has been checked.
---
Each lens translates the numbers inside a model into words, and each makes different assumptions. Running them side by side shows where they agree. A readout is a correlation: to learn whether the model *uses* what you read, [remove it and see what changes](https://cognilens.readthedocs.io/en/latest/causal_interventions/).

The first six read a language model's decoder and run side by side. V-Lens reads the vision encoder of a vision-language model: it runs on its own, and has no built-in intervention yet.
