"""Research reports that keep behaviour, representation, causation and interpretation apart."""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path
from typing import Any

from cognilens.analysis.visualization import NAMES, NothingToPlotError, plot

LIMITATIONS = [
    "Nothing in this report shows that a model is conscious, has feelings, or lacks them.",
    "Lens readouts are correlational. A concept that can be read out need not be used by the model.",
    "A causal effect shows that a direction matters for these outputs. It says nothing about experience.",
    "A model's statements about itself are behaviour, not evidence of subjective states.",
    "Global Workspace Theory is one contested theory. Task scores inspired by it do not measure consciousness "
    "or welfare.",
    "WorkspaceBench items are short synthetic prompts, scored on one next token. Results may not transfer.",
    "Lenses depend on their calibration data, layers and precision, all recorded in the manifest.",
    "Interventions can push activations off the model's usual distribution, and controls only partly rule that out.",
]


def _ci(value: dict | None, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{value['estimate']:.{digits}f} [{value['low']:.{digits}f}, {value['high']:.{digits}f}]"


def _num(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _finding(row: dict) -> str:
    """State a direction only where the corrected test and the interval both support it."""
    name, gap = f"{NAMES.get(row['lens'], row['lens'])} at layer {row['layer']}", row["excess_over_norm_matched"]
    if row["p_holm"] < 0.05 and gap["low"] > 0:
        return f"{name}: removing the concept direction hurt the answer more than a random change of the same size."
    if row["p_holm"] < 0.05 and gap["high"] < 0:
        return (f"{name}: removing the concept direction hurt the answer less than a random change of the same size, "
                "so this direction does not carry the answer here.")
    return f"{name}: no reliable difference from the norm-matched control."


class Report:
    """Sections are ``(heading, paragraphs, table, figure metrics)``; every export renders the same ones."""

    def __init__(self, results: Any):
        self.results = results
        self.sections = self._build()

    def _build(self) -> list[tuple[str, list[str], list[list[str]] | None, list[str]]]:
        stats, identity = self.results.statistics, self.results.manifest["identity"]
        environment = self.results.manifest["environment"]
        causal, k = stats["interventions"], identity["analysis"]["top_k"]
        setup = [["Setting", "Value"], ["Model", identity["model"]["name"]],
                 ["Model revision", str(identity["model"]["revision"])], ["Precision", identity["model"]["precision"]],
                 ["Quantization", str(identity["model"]["quantization"])], ["Device", identity["model"]["device"]],
                 ["Dataset", f"{identity['dataset']['class']} v{identity['dataset']['version']}, "
                             f"{identity['dataset']['num_examples']} examples, split {identity['split']}"],
                 ["Dataset SHA-256", identity["dataset"]["sha256"]], ["Seed", str(identity["seed"])],
                 ["Software", ", ".join(f"{p} {v}" for p, v in environment["packages"].items())]]
        setup += [[NAMES.get(n, n), x["provenance"]] for n, x in identity["lenses"].items()]

        behaviour = [["Task", "n", "Accuracy", "Answer log-probability", "Calibration error"]]
        behaviour += [[t["task"].replace("_", " "), str(t["accuracy"]["n"]), _ci(t["accuracy"]),
                       _ci(t["answer_logprob"]), _num(t["calibration_error"])] for t in stats["baseline"]["tasks"]]

        best: dict[str, dict] = {}
        for row in stats["readouts"]["by_layer"]:
            if row["n"] and (row["lens"] not in best
                             or row["recall"]["estimate"] > best[row["lens"]]["recall"]["estimate"]):
                best[row["lens"]] = row
        readout = [["Lens", "Best layer", "n", f"Recall@{k}", "Control concept recall", "NDCG", "Not representable"]]
        readout += [[NAMES.get(n, n), str(r["layer"]), str(r["n"]), _ci(r["recall"]), _num(r["control_recall"]),
                     _num(r["ndcg"]), str(r["not_representable"])] for n, r in best.items()]

        ablation = [["Lens", "Layer", "n", "Damage", "Norm-matched control", "Difference", "Holm p", "dz"]]
        ablation += [[NAMES.get(r["lens"], r["lens"]), str(r["layer"]), str(r["n"]), _ci(r["damage"]["ablated"]),
                      _ci(r["damage"]["norm_matched"]), _ci(r["excess_over_norm_matched"]), _num(r["p_holm"], 3),
                      _num(r["effect_size_dz"])] for r in causal["ablation"]]
        eligible = (f"{stats['num_eligible_for_intervention']} of {stats['num_examples']} examples were eligible for "
                    "intervention" + (", because only examples the unedited model answers correctly are used."
                                      if identity["analysis"]["only_correct"] else "."))
        findings = [_finding(r) for r in causal["ablation"]]
        restored = [f"{NAMES.get(r['lens'], r['lens'])} at layer {r['layer']}: recovery {_ci(r['recovery'])} on "
                    f"{r['n']} examples; {r['too_little_damage']} had too little damage to measure recovery."
                    for r in causal["restoration"]]
        return [
            ("Setup", [], setup, []),
            ("1. Observed computational behavior",
             ["Accuracy of the unedited model's next token. "
              f"{stats['baseline']['unscorable']} examples could not be scored with this tokenizer."],
             behaviour, ["task_accuracy"]),
            ("2. Representational evidence (correlational)",
             ["How often each lens lists the target concept at the prompt's last token. The control is an equally "
              "plausible concept that is not the target. The best layer is picked on the same data, so its recall is "
              "optimistic. The Oracle Lens counts any phrase containing the concept, a looser rule than the others."],
             readout, ["recall", "availability", "similarity", "persistence"]),
            ("3. Causal evidence", [eligible, *findings, *restored], ablation if causal["ablation"] else None,
             ["causal_effect", "effect_size", "patching", "recovery"]),
            ("4. Theory-specific interpretation",
             ["Global Workspace Theory predicts that selected information becomes available to many processes. "
              "Readable concepts whose removal changes behaviour are compatible with that prediction. They are also "
              "compatible with ordinary feature use in a network with no workspace, and this experiment does not "
              "separate the two."], None, []),
            ("5. Unresolved questions",
             ["Whether any of these computations relate to subjective experience, and what they would imply for AI "
              "welfare, is not addressed by these measurements."], None, []),
            ("Limitations", LIMITATIONS, None, [])]

    def to_markdown(self) -> str:
        out = [f"# CogniLens report: {self.results.manifest['identity']['name']}"]
        for heading, paragraphs, table, _ in self.sections:
            out.append(f"## {heading}")
            out += [f"- {p}" for p in paragraphs] if len(paragraphs) > 1 else paragraphs
            if table and len(table) > 1:
                rows = [[c.replace("|", "\\|") for c in row] for row in table]
                out.append("\n".join(["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * len(rows[0]),
                                      *("| " + " | ".join(row) + " |" for row in rows[1:])]))
        return "\n\n".join(out) + "\n"

    def to_html(self) -> str:
        title = html.escape(f"CogniLens report: {self.results.manifest['identity']['name']}")
        body = [f"<h1>{title}</h1>"]
        for heading, paragraphs, table, figures in self.sections:
            body.append(f"<h2>{html.escape(heading)}</h2>")
            tag = "li" if len(paragraphs) > 1 else "p"
            text = "".join(f"<{tag}>{html.escape(p)}</{tag}>" for p in paragraphs)
            body.append(f"<ul>{text}</ul>" if tag == "li" else text)
            if table and len(table) > 1:
                head = "".join(f"<th>{html.escape(c)}</th>" for c in table[0])
                rows = "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in table[1:])
                body.append(f'<div class="t"><table><tr>{head}</tr>{rows}</table></div>')
            for metric in figures:
                try:
                    figure = plot(self.results, metric)
                except NothingToPlotError as reason:
                    body.append(f"<p class='m'>{html.escape(metric)}: {html.escape(str(reason))}</p>")
                    continue
                buffer = io.BytesIO()
                figure.savefig(buffer, format="png")
                data = base64.b64encode(buffer.getvalue()).decode()
                label = html.escape(metric.replace("_", " "))
                body.append(f'<img alt="Figure: {label}" src="data:image/png;base64,{data}">')
        return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{title}</title><style>'
                "body{font:15px/1.55 system-ui,sans-serif;color:#191919;max-width:860px;"
                "margin:40px auto;padding:0 20px}"
                "table{border-collapse:collapse;font-size:13px}td,th{text-align:left;padding:6px 12px 6px 0;"
                "border-bottom:1px solid #e7e7e7;vertical-align:top}.t{overflow-x:auto}"
                "img{max-width:100%;margin:16px 0}"
                f".m{{color:#666}}</style></head><body>{''.join(body)}</body></html>")

    def export(self, path: str | Path) -> Path:
        """Write ``.html`` (with figures) or ``.md``."""
        path = Path(path)
        writers = {".html": self.to_html, ".md": self.to_markdown}
        if path.suffix not in writers:
            raise ValueError(f"Reports export to {sorted(writers)}, not {path.suffix!r}.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(writers[path.suffix](), encoding="utf-8")
        return path
