"""Check submissions and recompute every score with the experiment runner's own statistics."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from cognilens.analysis.causal import baseline_statistics, intervention_statistics, readout_statistics
from cognilens.analysis.statistics import holm, paired_bootstrap, stratified_bootstrap_mean
from cognilens.benchmarks.cognibench import CONTROL_TASK
from cognilens.experiments.runner import StageRunner, matching_rank
from cognilens.leaderboard.protocol import (
    FINGERPRINT,
    PROTOCOL_VERSION,
    SEED,
    TOP_K,
    protocol_dataset,
    protocol_layers,
)
from cognilens.leaderboard.schema import Entry, LensPrediction, ModelPrediction

FILES = {"entry.json", "predictions.jsonl"}
MAX_BYTES = 5_000_000
OPTIONS = (2000, 0.95, SEED)


class SubmissionError(ValueError):
    """A submission breaks the format or the protocol."""


@dataclass(frozen=True)
class Submission:
    entry: Entry
    predictions: list[ModelPrediction] | list[LensPrediction]


def _explain(error: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'line'}: {e['msg']}" for e in error.errors()[:5])


def load_submission(path: str | Path) -> Submission:
    """Read and check one submission folder; raise :class:`SubmissionError` on the first kind of problem found."""
    path = Path(path)

    def fail(message: str):
        raise SubmissionError(f"{path.name}: {message}")

    if not path.is_dir():
        fail("not a submission folder")
    present = {p.name for p in path.iterdir()}
    if present != FILES:
        fail(f"must hold exactly {sorted(FILES)}; missing {sorted(FILES - present)}, unexpected "
             f"{sorted(present - FILES)}")
    for name in FILES:
        file = path / name
        if file.is_symlink() or not file.is_file() or file.stat().st_size > MAX_BYTES:
            fail(f"{name} must be a regular file under {MAX_BYTES // 1_000_000} MB")
    try:
        entry = Entry.model_validate_json((path / "entry.json").read_bytes())
    except ValidationError as error:
        fail(f"entry.json: {_explain(error)}")
    if entry.submission_id != path.resolve().name:
        fail(f"submission_id {entry.submission_id!r} must equal the folder name")
    if entry.protocol_version != PROTOCOL_VERSION:
        fail(f"protocol_version must be {PROTOCOL_VERSION!r}")
    if (entry.dataset.seed, entry.dataset.fingerprint) != (SEED, FINGERPRINT):
        fail("the dataset seed or fingerprint is not the official CogniBench for this protocol")
    if lens := entry.lens:
        if [c.layer for c in lens.layer_candidates] != protocol_layers(entry.model.num_layers):
            fail(f"layer_candidates must be layers {protocol_layers(entry.model.num_layers)}")
        best = max(lens.layer_candidates, key=lambda c: (c.margin, -c.layer))
        if lens.layer != best.layer:
            fail(f"layer {lens.layer} was not the best on validation; layer {best.layer} was")

    kind = LensPrediction if lens else ModelPrediction
    predictions = []
    for number, line in enumerate((path / "predictions.jsonl").read_bytes().splitlines(), 1):
        try:
            predictions.append(kind.model_validate_json(line))
        except ValidationError as error:
            fail(f"predictions.jsonl line {number}: {_explain(error)}")
    expected = {e.id for e in protocol_dataset().filter(split="test")}
    found = [p.example for p in predictions]
    if unknown := sorted(set(found) - expected):
        fail(f"unknown examples: {unknown[:5]}")
    if repeated := sorted({x for x in found if found.count(x) > 1}):
        fail(f"examples appear more than once: {repeated[:5]}")
    if missing := sorted(expected - set(found)):
        fail(f"{len(missing)} test examples are missing, such as {missing[:5]}")
    return Submission(entry, sorted(predictions, key=lambda p: p.example))


def _interval(value: dict | None) -> dict | None:
    return None if value is None else {k: round(value[k], 4) for k in ("estimate", "low", "high")} | {"n": value["n"]}


def score_model(submission: Submission) -> dict[str, Any]:
    tasks = {e.id: e.task for e in protocol_dataset()}
    records = [p.model_dump() | {"task": tasks[p.example], "correct": p.scorable and p.top_token in p.answer_ids}
               for p in submission.predictions]
    stats = baseline_statistics(records, *OPTIONS)
    accuracy = {t["task"]: _interval(t["accuracy"]) for t in stats["tasks"]}
    families = sorted(set(tasks.values()) - {CONTROL_TASK})
    groups = [[float(r["correct"]) for r in records if r["task"] == f and r["scorable"]] for f in families]
    # A family with nothing scorable leaves the mean undefined rather than counting as zero.
    mean = _interval(asdict(stratified_bootstrap_mean(groups, *OPTIONS))) if all(groups) else None
    return {"mean_accuracy": mean, "families": {f: accuracy.get(f) for f in families},
            "automatic_control": accuracy.get(CONTROL_TASK), "unscorable": stats["unscorable"]}


def score_lens(submission: Submission) -> dict[str, Any]:
    examples, lens = {e.id: e for e in protocol_dataset()}, submission.entry.lens
    readouts, ablations = [], []
    for p in submission.predictions:
        example, free = examples[p.example], lens.name == "oracle"
        control = example.control_concept
        common = {"example": p.example, "lens": lens.name, "layer": lens.layer}
        readouts.append(common | {
            "representable": p.representable, "labels": p.labels, "entropy": None,
            "rank": matching_rank(p.labels, StageRunner.concept(example), free),
            "control_rank": matching_rank(p.labels, control, free) if control else None})
        if p.ablation:
            found = p.ablation.model_dump()
            ablations.append(common | {"kind": "ablation"} | found | {"correct": found["correct"] | {"baseline": True}})
    row = readout_statistics(readouts, TOP_K, *OPTIONS)["by_layer"][0]
    usable = [r for r in readouts if r["representable"]]
    margin = asdict(paired_bootstrap([r["rank"] is not None for r in usable],
                                     [r["control_rank"] is not None for r in usable], *OPTIONS)) if usable else None
    causal = intervention_statistics(ablations, *OPTIONS)["ablation"]
    return {"recall": _interval(row.get("recall")), "margin": _interval(margin),
            "control_recall": None if row.get("control_recall") is None else round(row["control_recall"], 4),
            "not_representable": row["not_representable"],
            "excess_damage": _interval(causal[0]["excess_over_norm_matched"]) if causal else None,
            "p_value": causal[0]["p_value"] if causal else None}


def _about(entry: Entry, reproduced: set[str]) -> dict[str, Any]:
    m = entry.model
    return {"id": entry.submission_id, "model": m.name, "revision": m.revision, "precision": m.precision,
            "quantization": m.quantization, "date": entry.date, "submitted_by": entry.submitted_by,
            "status": "Reproduced" if entry.submission_id in reproduced else "Self-reported"}


def build(root: str | Path = "leaderboard", output: str | Path = "website/data/leaderboard.json") -> dict[str, Any]:
    """Score every submission and write the website's data. One invalid submission stops the build."""
    root = Path(root)
    folders = sorted(p for p in (root / "submissions").iterdir() if not p.name.startswith("."))
    submissions = [load_submission(p) for p in folders]
    reproduced = set(json.loads((root / "reproduced.json").read_text()))
    if unknown := reproduced - {s.entry.submission_id for s in submissions}:
        raise SubmissionError(f"reproduced.json lists unknown submissions: {sorted(unknown)}")

    def order(row, key):
        return (row[key] is None, -(row[key] or {"estimate": 0})["estimate"], row["id"])

    models = [_about(s.entry, reproduced) | score_model(s) for s in submissions if s.entry.track == "models"]
    groups = defaultdict(list)
    for s in submissions:
        if lens := s.entry.lens:
            groups[s.entry.model.name, s.entry.model.revision].append(_about(s.entry, reproduced) | {
                "lens": lens.name, "layer": lens.layer, "fit_corpus": lens.fit_corpus,
                "fit_documents": lens.fit_documents, "labelled_prompts": lens.labelled_prompts} | score_lens(s))
    for rows in groups.values():  # p-values are corrected across the lenses compared in one table
        tested = [r for r in rows if r["p_value"] is not None]
        for row, p in zip(tested, holm([r["p_value"] for r in tested]), strict=True):
            row["p_holm"] = round(p, 4)
        for row in rows:
            row.setdefault("p_holm", None)
            del row["p_value"]
    board = {"protocol_version": PROTOCOL_VERSION, "fingerprint": FINGERPRINT,
             "models": sorted(models, key=lambda r: order(r, "mean_accuracy")),
             "lenses": [{"model": name, "revision": revision, "rows": sorted(rows, key=lambda r: order(r, "margin"))}
                        for (name, revision), rows in sorted(groups.items())]}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(board, indent=1) + "\n")
    (root / "schema").mkdir(exist_ok=True)
    for name, kind in (("entry", Entry), ("predictions-models", ModelPrediction), ("predictions-lenses",
                                                                                   LensPrediction)):
        (root / "schema" / f"{name}.schema.json").write_text(json.dumps(kind.model_json_schema(), indent=2) + "\n")
    return board
