# CogniLens documentation

CogniLens is a Python framework for studying what happens inside a language model as it processes text. It helps you read patterns in the model's internal activations and test whether changing those patterns affects its output.

An **activation** is a set of numbers produced during a model's computation. A **lens** turns activations into a readout, such as a list of likely words or phrases. A readout can suggest what information is present. It does not show on its own that the model uses that information.

These guides are for Python users learning about model interpretability and researchers designing experiments.

## Start here

1. [Install CogniLens](installation.md).
2. [Run your first readout](quickstart.md).
3. Explore the [tutorials](tutorials.md) for notebooks and scripts.

## Explore the guides

| If you want to… | Read |
| --- | --- |
| Choose a lens | [Lens methods](lens_methods.md) |
| Check whether your model is supported | [Model support](model_support.md) |
| Test the effect of an activation change | [Causal interventions](causal_interventions.md) |
| Work with evaluation prompts | [Benchmarks](benchmarks.md) |
| Run a study across lenses | [Comparative studies](comparative_studies.md) |
| Understand published scores | [Leaderboard](leaderboard.md) |
| Find help with common problems | [Frequently asked questions](faq.md) |

Read [Scientific limitations](scientific_limitations.md) before interpreting results. For signatures and package structure, see the [API overview](api_reference.md), [API details](api_details.md) and [Architecture](architecture.md).
