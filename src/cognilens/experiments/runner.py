"""The per-example work of each experiment stage."""

from __future__ import annotations

import re

import torch

from cognilens.benchmarks.base import BenchmarkExample
from cognilens.benchmarks.metrics import first_rank
from cognilens.interventions import (
    CausalIntervention,
    ablate,
    norm_matched,
    patch,
    random_ablation,
    recovery_ratio,
    restoration_experiment,
    sham,
)
from cognilens.lenses.suite import LensSuite
from cognilens.models.base import CogniModel


def answer_token(model: CogniModel, prompt: str, answer: str) -> int | None:
    """The first token ``answer`` adds after ``prompt``; ``None`` if adding it retokenizes the prompt."""
    tokenizer = model.get_tokenizer()
    before, after = tokenizer(prompt)["input_ids"], tokenizer(f"{prompt} {answer}")["input_ids"]
    eos = tokenizer.eos_token_id
    while before and before[-1] == eos and eos is not None:  # tokenizers that close every text
        before = before[:-1]
    return after[len(before)] if after[:len(before)] == before and len(after) > len(before) else None


def matching_rank(labels: list[str], concept: str, phrases: bool) -> int | None:
    """Rank of the label naming ``concept``. Free-form phrases count if they contain it as a whole word."""
    if not phrases:
        return first_rank(labels, [concept])
    pattern = re.compile(rf"\b{re.escape(concept.lower())}\b")
    return next((i for i, label in enumerate(labels, 1) if pattern.search(label.lower())), None)


class StageRunner:
    def __init__(self, model: CogniModel, suite: LensSuite, layers: list[int], intervention_layers: list[int] | None,
                 positions: str, top_k: int, seed: int):
        self.model, self.suite, self.layers, self.top_k, self.seed = model, suite, layers, top_k, seed
        self.requested = intervention_layers
        self.positions = None if positions == "all" else [-1]
        self.engine = CausalIntervention(model)

    @staticmethod
    def concept(example: BenchmarkExample) -> str:
        return example.intermediate or example.expected_answer

    def intervention_layers(self, lens) -> list[int]:
        """Restoration needs a later layer, so the last layer is never used."""
        usable = [x for x in lens.fitted_layers if x < self.model.get_num_layers() - 1]
        if self.requested is not None:
            return [x for x in usable if x in self.requested]
        middle = self.model.get_num_layers() / 2
        return sorted(usable, key=lambda x: (abs(x - middle), x))[:1]

    def baseline(self, example: BenchmarkExample) -> list[dict]:
        answer = answer_token(self.model, example.prompt, example.expected_answer)
        other = (answer_token(self.model, example.counterpart_prompt, example.counterpart_answer)
                 if example.counterpart_prompt else None)
        row = {"example": example.id, "task": example.task, "answer_id": answer, "counterpart_id": other,
               "scorable": answer is not None and answer != other}
        if row["scorable"]:
            outcome, logits = self.engine.run(example.prompt, answer)
            row |= {"answer_logprob": outcome.answer_logprob, "correct": outcome.correct,
                    "top_token": outcome.top_token, "confidence": logits.softmax(-1).max().item()}
        return [row]

    def readouts(self, example: BenchmarkExample) -> list[dict]:
        result, rows, target = self.suite.analyze(example.prompt, self.layers, self.top_k, positions=[-1]), [], None
        target = self.concept(example)
        for layer, readouts in result.layers.items():
            for name, readout in readouts.items():
                labels, free = readout.labels[0][0], name == "oracle"
                control = example.control_concept
                rows.append({
                    "example": example.id, "task": example.task, "lens": name, "layer": layer, "concept": target,
                    "concept_kind": "intermediate" if example.intermediate else "answer", "labels": labels,
                    "representable": self.suite[name].concept_direction(target, layer) is not None,
                    "rank": matching_rank(labels, target, free),
                    "control_rank": matching_rank(labels, control, free) if control else None,
                    "entropy": None if readout.entropy is None else readout.entropy[0, 0].item()})
        return rows

    def interventions(self, example: BenchmarkExample, baseline: dict, kinds: list[str]) -> list[dict]:
        rows = []
        for name, lens in self.suite.lenses.items():
            for layer in self.intervention_layers(lens):
                direction = lens.concept_direction(self.concept(example), layer)
                if direction is None:
                    continue
                control = example.control_concept
                unrelated = lens.concept_direction(control, layer) if control else None
                common = {"example": example.id, "task": example.task, "lens": name, "layer": layer,
                          "evidence": "causal"}
                if "ablation" in kinds:
                    rows.append(common | self._ablation(example, baseline, direction, unrelated, layer))
                if "restoration" in kinds:
                    rows.append(common | self._restoration(example, baseline, direction, layer))
                if "activation_patching" in kinds:
                    span = direction[None] if unrelated is None else torch.stack([direction, unrelated])
                    rows += [common | r for r in self._patching(example, baseline, layer, span)]
        if "activation_patching" in kinds:  # whole-residual patching does not depend on a lens
            layers = sorted({x for lens in self.suite.lenses.values() for x in self.intervention_layers(lens)})
            for layer in layers:
                common = {"example": example.id, "task": example.task, "lens": "full_residual", "layer": layer,
                          "evidence": "causal"}
                rows += [common | r for r in self._patching(example, baseline, layer, None)]
        return rows

    def _ablation(self, example, baseline, direction, unrelated, layer) -> dict:
        dim, seed = len(direction), self.seed + int(example.id.encode().hex()[-6:], 16)
        edits = {"ablated": ablate(direction), "random": random_ablation(1, dim, seed),
                 "norm_matched": norm_matched(direction, seed), "sham": sham()}
        if unrelated is not None:
            edits["unrelated"] = ablate(unrelated)
        base, logits = self.engine.run(example.prompt, baseline["answer_id"])
        damage, kl, correct, norms = {}, {}, {"baseline": base.correct}, {}
        for name, edit in edits.items():
            out, _ = self.engine.run(example.prompt, baseline["answer_id"], {layer: edit}, positions=self.positions,
                                     condition=name, baseline_logits=logits)
            damage[name] = base.answer_logprob - out.answer_logprob
            kl[name], correct[name], norms[name] = out.kl_from_baseline, out.correct, out.edit_norm[layer]
        return {"kind": "ablation", "damage": damage, "kl": kl, "correct": correct, "edit_norm": norms}

    def _restoration(self, example, baseline, direction, layer) -> dict:
        later = min(layer + 2, self.model.get_num_layers() - 1)
        out = restoration_experiment(self.engine, example.prompt, baseline["answer_id"], direction, layer, later,
                                     positions=self.positions)
        scores = {k: v.answer_logprob for k, v in out.items()}
        return {"kind": "restoration", "restore_layer": later, "answer_logprob": scores,
                "recovery": recovery_ratio(scores["baseline"], scores["ablated"], scores["restored"])}

    def _patching(self, example, baseline, layer, directions) -> list[dict]:
        """Patch in the counterpart prompt. Prompts of different token length cannot be aligned and are skipped."""
        other = baseline["counterpart_id"]
        if other is None:
            return []
        source = self.engine.residuals(example.counterpart_prompt, [layer])[layer]
        length = self.model.encode(example.prompt)["input_ids"].shape[1]
        if source.shape[1] != length:
            return []
        where = self.engine.positions(self.positions, length)
        clean, logits = self.engine.run(example.prompt, other)
        out, _ = self.engine.run(example.prompt, other, {layer: patch(source[:, where], directions)}, positions=where,
                                 condition="patched", baseline_logits=logits)
        return [{"kind": "patching", "counterpart_gain": out.answer_logprob - clean.answer_logprob,
                 "flipped": out.correct}]
