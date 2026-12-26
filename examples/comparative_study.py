"""The full workflow with all six lenses: benchmark, interventions, statistics, report."""

from all_six_lenses import LAYER, fit_suite

from cognilens import CogniModel, ComparativeExperiment, WorkspaceBench

model = CogniModel.from_pretrained("HuggingFaceTB/SmolLM2-135M", torch_dtype="float32")
benchmark = WorkspaceBench.create(categories=["information_integration", "working_memory", "selective_attention",
                                              "global_availability", "metacognition"], seed=42)
experiment = ComparativeExperiment(model, fit_suite(model), benchmark,
                                   ["ablation", "activation_patching", "restoration"])
results = experiment.run(layers=[LAYER], limit_per_task=1)
print(results.generate_report().export("results/comparative_study.html"))
