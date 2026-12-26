"""Turn experiment records into estimates with intervals, controls and corrected tests."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from typing import Any

from cognilens.analysis.similarity import persistence, topk_overlap
from cognilens.analysis.statistics import (
    bootstrap_mean,
    cohens_dz,
    holm,
    mcnemar,
    paired_bootstrap,
    paired_permutation,
)
from cognilens.benchmarks.metrics import calibration_error, ndcg_at_k, recall_at_k


def _group(records: list[dict], *keys: str) -> dict[tuple, list[dict]]:
    out = defaultdict(list)
    for r in records:
        out[tuple(r[k] for k in keys)].append(r)
    return dict(sorted(out.items()))  # each key position holds one type, so layers sort as numbers


def baseline_statistics(records: list[dict], samples: int, confidence: float, seed: int) -> dict[str, Any]:
    scored = [r for r in records if r["scorable"]]
    out: dict[str, Any] = {"unscorable": len(records) - len(scored), "tasks": []}
    for (task,), rows in _group(scored, "task").items():
        correct = [float(r["correct"]) for r in rows]
        out["tasks"].append({
            "task": task, "accuracy": asdict(bootstrap_mean(correct, samples, confidence, seed)),
            "answer_logprob": asdict(bootstrap_mean([r["answer_logprob"] for r in rows], samples, confidence, seed)),
            "calibration_error": calibration_error([r["confidence"] for r in rows], [r["correct"] for r in rows])})
    return out


def readout_statistics(records: list[dict], top_k: int, samples: int, confidence: float, seed: int) -> dict[str, Any]:
    """Recall of the target concept, next to recall of an equally plausible control concept.

    Concepts a lens cannot represent are left out of its recall and counted.
    """
    out: dict[str, Any] = {"by_layer": [], "agreement": [], "persistence": []}
    for (lens, layer), rows in _group(records, "lens", "layer").items():
        usable = [r for r in rows if r["representable"]]
        row = {"lens": lens, "layer": layer, "n": len(usable), "not_representable": len(rows) - len(usable)}
        if usable:
            ranks = [r["rank"] for r in usable]
            hits = [float(r is not None) for r in ranks]
            row |= {"recall": asdict(bootstrap_mean(hits, samples, confidence, seed)),
                    "recall_at_1": recall_at_k(ranks, 1), "ndcg": ndcg_at_k(ranks, top_k),
                    "control_recall": recall_at_k([r["control_rank"] for r in usable], top_k)}
        entropies = [r["entropy"] for r in rows if r["entropy"] is not None]
        row["mean_entropy"] = sum(entropies) / len(entropies) if entropies else None
        out["by_layer"].append(row)
    for (lens,), rows in _group([r for r in records if r["representable"]], "lens").items():
        runs = [persistence({r["layer"]: r["rank"] is not None for r in group})
                for group in _group(rows, "example").values()]
        out["persistence"].append({"lens": lens, "mean_layers": sum(runs) / len(runs), "n": len(runs),
                                   "layers_measured": len({r["layer"] for r in rows})})
    pairs = defaultdict(list)
    for (_, layer), rows in _group(records, "example", "layer").items():
        for a in rows:
            for b in rows:
                pairs[a["lens"], b["lens"], layer].append(topk_overlap(a["labels"], b["labels"]))
    out["agreement"] = [{"lens_a": a, "lens_b": b, "layer": layer, "jaccard": sum(v) / len(v), "n": len(v)}
                        for (a, b, layer), v in sorted(pairs.items())]
    return out


def intervention_statistics(records: list[dict], samples: int, confidence: float, seed: int) -> dict[str, Any]:
    """Damage is ``baseline - edited`` answer log-probability, compared with the norm-matched control."""
    out: dict[str, Any] = {"ablation": [], "patching": [], "restoration": []}

    def interval(values):
        return asdict(bootstrap_mean(values, samples, confidence, seed))

    ablations = [r for r in records if r["kind"] == "ablation"]
    for (lens, layer), rows in _group(ablations, "lens", "layer").items():
        damage = {c: [r["damage"][c] for r in rows] for c in ("ablated", "random", "norm_matched", "sham")}
        paired = [r for r in rows if r["damage"].get("unrelated") is not None]
        row = {"lens": lens, "layer": layer, "n": len(rows), "damage": {c: interval(v) for c, v in damage.items()},
               "excess_over_norm_matched": asdict(paired_bootstrap(damage["ablated"], damage["norm_matched"], samples,
                                                                   confidence, seed)),
               "p_value": paired_permutation(damage["ablated"], damage["norm_matched"], seed=seed),
               "effect_size_dz": cohens_dz(damage["ablated"], damage["norm_matched"]),
               "kl": interval([r["kl"]["ablated"] for r in rows]),
               "accuracy_change": sum(r["correct"]["ablated"] - r["correct"]["baseline"] for r in rows) / len(rows),
               "mcnemar_p": mcnemar([r["correct"]["ablated"] for r in rows],
                                    [r["correct"]["norm_matched"] for r in rows]),
               "specificity": None}
        if paired:
            row["specificity"] = asdict(paired_bootstrap([r["damage"]["ablated"] for r in paired],
                                                         [r["damage"]["unrelated"] for r in paired], samples,
                                                         confidence, seed))
        out["ablation"].append(row)
    for row, p in zip(out["ablation"], holm([r["p_value"] for r in out["ablation"]]), strict=True):
        row["p_holm"] = p
    for (lens, layer), rows in _group([r for r in records if r["kind"] == "patching"], "lens", "layer").items():
        out["patching"].append({"lens": lens, "layer": layer, "n": len(rows),
                                "counterpart_logprob_gain": interval([r["counterpart_gain"] for r in rows]),
                                "flip_rate": interval([float(r["flipped"]) for r in rows])})
    for (lens, layer), rows in _group([r for r in records if r["kind"] == "restoration"], "lens", "layer").items():
        ratios = [r["recovery"] for r in rows if r["recovery"] is not None]
        out["restoration"].append({"lens": lens, "layer": layer, "n": len(ratios),
                                   "too_little_damage": len(rows) - len(ratios),
                                   "recovery": interval(ratios) if ratios else None})
    return out
