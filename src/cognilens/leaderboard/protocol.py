"""Protocol version 1, and the code that runs it. Changing prompts or scoring needs a new version."""

from __future__ import annotations

import datetime
import json
import logging
from pathlib import Path
from typing import Any

import torch

from cognilens.benchmarks import CogniBench
from cognilens.benchmarks.base import BenchmarkExample
from cognilens.experiments.reproducibility import describe_model, environment, set_seed
from cognilens.experiments.runner import StageRunner, answer_token
from cognilens.leaderboard.schema import FORMAT_VERSION, Entry
from cognilens.lenses.suite import LensSuite
from cognilens.models.base import CogniModel

log = logging.getLogger(__name__)
PROTOCOL_VERSION = "1"
SEED, TOP_K = 42, 10
FINGERPRINT = "437d04e5e882293ae23f8b5cd96553c901889c8905e6482f12de7237735cb2d0"
DEPTHS = (0.2, 0.4, 0.6, 0.8)


def protocol_dataset() -> CogniBench:
    bench = CogniBench.create(seed=SEED)
    if bench.fingerprint != FINGERPRINT:
        raise ValueError("CogniBench no longer matches leaderboard protocol 1. Its prompts were changed or extra "
                         "templates are registered.")
    return bench


def protocol_layers(num_layers: int) -> list[int]:
    """Candidate layers at fixed depths, so every lens gets the same choice. The last layer is not used."""
    return sorted({min(round(num_layers * depth), num_layers - 2) for depth in DEPTHS})


def _revision(model: CogniModel) -> str:
    found = describe_model(model)["revision"]
    if found is None:
        from huggingface_hub import try_to_load_from_cache

        path = try_to_load_from_cache(model.name, "config.json", revision=model.revision or "main")
        found = Path(path).parent.name if isinstance(path, str) else None
    if found is None:
        raise ValueError(f"Cannot tell which revision of {model.name} was loaded. Leaderboard models must come from "
                         "the Hugging Face Hub.")
    return found


def _prepare(model: CogniModel, output: str | Path) -> tuple[Path, dict[str, Any]]:
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty; choose a new directory.")
    set_seed(SEED)
    model.get_tokenizer()
    model.verify()
    about, packages = describe_model(model), environment()
    device = model.device.type
    return output, {
        "format_version": FORMAT_VERSION, "protocol_version": PROTOCOL_VERSION,
        "submission_id": output.resolve().name, "date": datetime.date.today().isoformat(),
        "model": {"name": model.name, "revision": _revision(model),
                  "precision": about["precision"].removeprefix("torch."), "quantization": about["quantization"],
                  "num_layers": model.get_num_layers()},
        "dataset": {"name": "cognibench", "seed": SEED, "split": "test", "fingerprint": FINGERPRINT},
        "software": {"cognilens": packages["cognilens"], "torch": packages["packages"]["torch"],
                     "transformers": packages["packages"]["transformers"]},
        "hardware": torch.cuda.get_device_name() if device == "cuda" else device, "code_url": None}


def _write(output: Path, entry: dict, rows: list[dict]) -> Path:
    from cognilens.leaderboard.scoring import load_submission

    checked = Entry.model_validate_json(json.dumps(entry))
    output.mkdir(parents=True, exist_ok=True)
    (output / "entry.json").write_text(json.dumps(checked.model_dump(mode="json"), indent=2) + "\n")
    (output / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    load_submission(output)
    return output


def accepted_answers(model: CogniModel, example: BenchmarkExample) -> list[int]:
    """First tokens that count as the answer, whatever its capital letters. Ones the wrong answer shares do not."""
    def first_tokens(answer):
        found = [answer_token(model, example.prompt, a) for a in (answer, answer.lower(), answer.capitalize())]
        return [t for t in dict.fromkeys(found) if t is not None]

    wrong = first_tokens(example.counterpart_answer) if example.counterpart_answer else []
    return [t for t in first_tokens(example.expected_answer) if t not in wrong]


def run_models(model: CogniModel, output: str | Path, submitted_by: str, notes: str = "") -> Path:
    """Score a model on the full test split and write a submission folder."""
    output, entry = _prepare(model, output)
    stage = StageRunner(model, LensSuite(model, ["logit"]), [], None, "all", TOP_K, SEED)
    rows = []
    for example in protocol_dataset().filter(split="test"):
        row = stage.baseline(example)[0]
        rows.append({"example": example.id, "scorable": row["scorable"], "answer_ids": accepted_answers(model, example)}
                    | {k: row.get(k) for k in ("top_token", "answer_logprob", "confidence")})
    return _write(output, entry | {"track": "models", "submitted_by": submitted_by, "lens": None, "notes": notes}, rows)


def run_lenses(model: CogniModel, lens_name: str, output: str | Path, submitted_by: str,
               checkpoint: str | Path | None = None, fit_corpus: str | None = None, notes: str = "") -> Path:
    """Choose the lens's layer on the validation split, then measure it on the test split."""
    if lens_name != "logit" and not (checkpoint and fit_corpus):
        raise ValueError(f"The {lens_name} lens needs a checkpoint and a description of the text it was fitted on.")
    output, entry = _prepare(model, output)
    suite = LensSuite(model, [lens_name])
    lens = suite[lens_name]
    if checkpoint:
        lens.load(checkpoint)
    if lens.fit_info.get("beats_shuffled_control") is False:
        raise ValueError("This Oracle Lens does no better than its shuffled control, so its readouts are not "
                         "informative and it cannot be submitted.")
    layers = protocol_layers(model.get_num_layers())
    if missing := sorted(set(layers) - set(lens.fitted_layers)):
        raise ValueError(f"The protocol compares layers {layers}; this lens is not fitted for {missing}.")

    bench = protocol_dataset()
    log.info("choosing a layer from %s on the validation split", layers)
    chooser = StageRunner(model, suite, layers, None, "all", TOP_K, SEED)
    seen = [r for e in bench.filter(split="validation") for r in chooser.readouts(e) if r["representable"]]
    candidates = [{"layer": layer, "n": len(rows), "hits": sum(r["rank"] is not None for r in rows),
                   "control_hits": sum(r["control_rank"] is not None for r in rows)}
                  for layer in layers if (rows := [r for r in seen if r["layer"] == layer])]
    if not candidates:
        raise ValueError("This lens cannot represent any validation concept.")
    layer = max(candidates, key=lambda c: ((c["hits"] - c["control_hits"]) / c["n"], -c["layer"]))["layer"]

    log.info("measuring layer %d on the test split", layer)
    stage = StageRunner(model, suite, [layer], [layer], "all", TOP_K, SEED)
    rows = []
    for example in bench.filter(split="test"):
        base, read = stage.baseline(example)[0], stage.readouts(example)[0]
        correct, ablation = base.get("correct"), None
        if correct and read["representable"]:
            found = stage.interventions(example, base, ["ablation"])[0]
            names = ("ablated", "random", "norm_matched", "sham", "unrelated")
            ablation = {k: {n: found[k].get(n) for n in names} for k in ("damage", "kl", "correct")}
        rows.append({"example": example.id, "representable": read["representable"], "labels": read["labels"],
                     "model_correct": correct, "ablation": ablation})
    info = lens.fit_info
    return _write(output, entry | {
        "track": "lenses", "submitted_by": submitted_by, "notes": notes,
        "lens": {"name": lens_name, "layer": layer, "layer_selected_on": "validation", "layer_candidates": candidates,
                 "fit_corpus": fit_corpus, "fit_corpus_sha256": info.get("corpus_sha256"),
                 "fit_documents": info.get("num_prompts") or info.get("num_documents") or info.get("num_contexts"),
                 "labelled_prompts": info.get("num_labelled_prompts"),
                 "config": lens.config.model_dump(mode="json")}}, rows)
