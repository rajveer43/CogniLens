"""The comparative experiment: baseline, readouts, interventions, statistics."""

from __future__ import annotations

import logging
import shutil
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from cognilens.activations.hooks import resolve_layers
from cognilens.analysis.causal import baseline_statistics, intervention_statistics, readout_statistics
from cognilens.benchmarks import Benchmark, WorkspaceBench
from cognilens.experiments.configuration import AnalysisSection, ExperimentConfig
from cognilens.experiments.reproducibility import describe_model, environment, set_seed, tensors_hash
from cognilens.experiments.runner import StageRunner
from cognilens.lenses.registry import PROVENANCE
from cognilens.lenses.suite import LensSuite
from cognilens.models.base import CogniModel
from cognilens.storage import ExperimentStore

log = logging.getLogger(__name__)
INTERVENTIONS = ("ablation", "activation_patching", "restoration")


class ExperimentResults:
    """A finished (or loaded) experiment."""

    def __init__(self, store: ExperimentStore, _temporary: Any = None):
        self.store, self._temporary = store, _temporary  # keeps a temporary directory alive
        self.manifest = store.read_json("manifest.json")
        self.statistics = store.read_json("statistics.json")
        if self.manifest is None or self.statistics is None:
            raise ValueError(f"{store.root} does not hold a finished CogniLens experiment.")

    @classmethod
    def load(cls, path: str | Path) -> ExperimentResults:
        if not Path(path).is_dir():
            raise FileNotFoundError(f"No experiment directory at {path}")
        return cls(ExperimentStore(path))

    def records(self, stage: str) -> list[dict]:
        """Per-example records of ``baseline``, ``readouts`` or ``interventions``."""
        return [r for row in self.store.rows(stage) for r in row["records"]]

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        if path.resolve() != self.store.root.resolve():
            if path.exists() and any(path.iterdir()):
                raise FileExistsError(f"{path} is not empty; choose a new directory.")
            shutil.copytree(self.store.root, path, dirs_exist_ok=True)
        return path

    def generate_report(self):
        from cognilens.analysis.reporting import Report

        return Report(self)

    def plot(self, metric: str = "causal_effect", group_by: str = "lens", save_path: str | Path | None = None):
        from cognilens.analysis.visualization import plot

        return plot(self, metric, group_by, save_path)


class ComparativeExperiment:
    def __init__(self, model: CogniModel, lenses: LensSuite | Iterable[str] = ("logit",),
                 benchmark: Benchmark | str = "workspace", interventions: Iterable[str] = ("ablation",),
                 output_dir: str | Path | None = None, analysis: AnalysisSection | None = None,
                 name: str = "experiment"):
        self.model = model
        self.suite = lenses if isinstance(lenses, LensSuite) else LensSuite(model, lenses)
        if self.suite.model is not model:
            raise ValueError("The lens suite belongs to another model.")
        self.benchmark, self.interventions = benchmark, list(interventions)
        self.output_dir, self.analysis, self.name = output_dir, analysis or AnalysisSection(), name

    def _dataset(self, dataset, split, seed) -> Benchmark:
        chosen = dataset if dataset is not None else self.benchmark
        if isinstance(chosen, str):
            if chosen in ("workspace", "workspace_bench"):
                chosen = WorkspaceBench.create(seed=seed)
            elif Path(chosen).is_file():
                chosen = WorkspaceBench.from_jsonl(chosen)
            else:
                raise ValueError(f"Unknown dataset {chosen!r}: use 'workspace_bench', a JSONL path or a Benchmark.")
        kept = chosen.filter(split=split) if split else chosen
        if not len(kept):
            raise ValueError(f"The dataset has no examples in split {split!r}.")
        return kept

    def run(self, dataset: Benchmark | str | None = None, layers: Any = None, seed: int = 42,
            interventions: Iterable[str] | None = None, split: str | None = "test",
            limit_per_task: int | None = None) -> ExperimentResults:
        """Run, or resume, the experiment. With ``output_dir`` set, finished work is never repeated."""
        kinds = list(interventions) if interventions is not None else self.interventions
        unknown = [k for k in kinds if k not in INTERVENTIONS]
        if unknown:
            raise ValueError(f"Unknown interventions {unknown}; available: {list(INTERVENTIONS)}")
        set_seed(seed)
        self.model.get_tokenizer()
        self.model.verify()
        self.suite.require_fitted()
        settings = self.analysis
        wanted = resolve_layers(settings.layers if layers is None else layers, self.model.get_num_layers())
        bench = self._dataset(dataset, split, seed)
        if limit_per_task is not None:
            counts: dict[str, int] = {}
            kept = []
            for example in bench:
                counts[example.task] = counts.get(example.task, 0) + 1
                if counts[example.task] <= limit_per_task:
                    kept.append(example)
            bench = type(bench)(kept, bench.seed)

        temporary = None
        if self.output_dir is None:
            temporary = tempfile.TemporaryDirectory(prefix="cognilens-")
        store = ExperimentStore(self.output_dir or temporary.name)
        self._manifest(store, bench, wanted, kinds, seed, split)
        if not store.path("dataset.jsonl").exists():
            bench.to_jsonl(store.path("dataset.jsonl"))

        requested = settings.intervention_layers
        if requested is not None:
            requested = resolve_layers(requested, self.model.get_num_layers())
        stage = StageRunner(self.model, self.suite, wanted, requested, settings.positions, settings.top_k, seed)
        log.info("baseline: %d examples", len(bench))
        baseline = store.run_stage("baseline", bench, lambda e: e.id, stage.baseline)
        log.info("readouts: %d lenses, %d layers", len(self.suite.lenses), len(wanted))
        readouts = store.run_stage("readouts", bench, lambda e: e.id, stage.readouts)
        by_id = {r["example"]: r for r in baseline}
        eligible = [e for e in bench if by_id[e.id]["scorable"]
                    and (by_id[e.id]["correct"] or not settings.only_correct)]
        log.info("interventions %s: %d eligible examples", kinds, len(eligible))
        causal = store.run_stage("interventions", eligible if kinds else [], lambda e: e.id,
                                 lambda e: stage.interventions(e, by_id[e.id], kinds))
        options = (settings.bootstrap_samples, settings.confidence_level, seed)
        store.write_json("statistics.json", {
            "baseline": baseline_statistics(baseline, *options),
            "readouts": readout_statistics(readouts, settings.top_k, *options),
            "interventions": intervention_statistics(causal, *options),
            "num_examples": len(bench), "num_eligible_for_intervention": len(eligible)})
        return ExperimentResults(store, temporary)

    def _manifest(self, store, bench, layers, kinds, seed, split) -> None:
        identity = {
            "name": self.name, "seed": seed, "split": split, "layers": layers, "interventions": kinds,
            "analysis": self.analysis.model_dump(mode="json"),
            "dataset": {"class": type(bench).__name__, "version": bench.version, "sha256": bench.fingerprint,
                        "num_examples": len(bench)},
            "model": describe_model(self.model),
            "lenses": {n: {"config": x.config.model_dump(mode="json"), "fit_info": x.fit_info,
                           "layers": x.fitted_layers, "provenance": PROVENANCE.get(n, "custom"),
                           "state_sha256": tensors_hash(x.state())} for n, x in self.suite.lenses.items()}}
        existing = store.read_json("manifest.json")
        if existing is None:
            store.write_json("manifest.json", {"identity": identity, "environment": environment()})
            return
        changed = [k for k in identity if existing["identity"].get(k) != identity[k]]
        if changed:
            raise ValueError(f"{store.root} holds a different experiment (changed: {changed}). Resuming would mix "
                             "results; use a new output_dir.")


def experiment_from_config(config: ExperimentConfig, output_dir: str | Path) -> ComparativeExperiment:
    """Load the model and lens checkpoints a configuration names. Unfitted lenses fail before the model loads."""
    needed = [n for n in config.lenses if n != "logit" and n not in config.lens_checkpoints]
    if needed:
        raise ValueError(f"lens_checkpoints is missing paths for {needed}. Create them with 'cognilens lens fit'.")
    missing = [p for n, p in config.lens_checkpoints.items() if n in config.lenses and not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"Lens checkpoints not found: {missing}")
    m = config.model
    extra = {"load_in_4bit": True} if m.load_in_4bit else {}
    model = CogniModel.from_pretrained(m.name, backend=m.backend, torch_dtype=m.precision, revision=m.revision,
                                       device_map=m.device_map, **extra)
    suite = LensSuite(model, config.lenses)
    for name in config.lenses:
        if name in config.lens_checkpoints:
            suite[name].load(config.lens_checkpoints[name])
    d = config.dataset
    bench = (WorkspaceBench.create(d.categories, config.experiment.seed, d.per_template)
             if d.name in ("workspace", "workspace_bench") else WorkspaceBench.from_jsonl(d.name))
    return ComparativeExperiment(model, suite, bench, config.interventions, output_dir, config.analysis,
                                 config.experiment.name)
