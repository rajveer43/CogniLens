# Frequently asked questions

## What does a lens tell me?

A lens reads information from a model's activations. A readout alone cannot tell you whether the model uses that information to produce its answer. See [Scientific limitations](scientific_limitations.md).

## Why do my readouts look different from the quickstart?

Readouts depend on the model, layer, precision and fitting text. The quickstart uses only two short fitting documents. Use more representative text and evaluate on separate prompts for a meaningful comparison.

## Why does model verification fail?

CogniLens compares logits reconstructed from the final residual with the model's own logits. If they differ, check the model's architecture and the parts CogniLens discovered. See [Model support](model_support.md) for overrides.

## Why is a lens reporting that it is not fitted?

Some lenses need a fit before they can read activations. Fit the lens for the layers you plan to analyze, or load a compatible saved checkpoint. The Logit Lens needs no fitting.

## Why is a patching result based on fewer examples?

Patching requires prompts with equal token lengths. Unmatched pairs are skipped. Check the reported `n` and see [Causal interventions](causal_interventions.md).

## How should I handle limited memory?

Start with a smaller model and fewer layers. Jacobian fitting can store a matrix with one row and column per hidden dimension for each layer. The Oracle Lens also needs two model copies. See [Lens methods](lens_methods.md) for costs.

## Can I resume a study?

Yes. Use `cognilens experiment resume` with the run directory. The saved settings must match the resumed run. See [Comparative studies](comparative_studies.md).
