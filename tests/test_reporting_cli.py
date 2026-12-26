import json

import pytest

from cognilens import ComparativeExperiment, WorkspaceBench
from cognilens.analysis.visualization import PLOTS, NothingToPlotError, plot_interactive, plot_precision
from cognilens.cli import main as cli
from cognilens.experiments import AnalysisSection


@pytest.fixture(scope="module")
def results(word_model):
    analysis = AnalysisSection(bootstrap_samples=200, only_correct=False)
    return ComparativeExperiment(word_model, ["logit"], WorkspaceBench.create(per_template=3),
                                 ["ablation", "activation_patching"], analysis=analysis).run()


def test_every_plot_draws_or_says_why_not(results, tmp_path):
    for metric in PLOTS:
        if metric == "recovery":  # restoration was not run
            with pytest.raises(NothingToPlotError, match="no restoration"):
                results.plot(metric)
            continue
        axes = results.plot(metric, save_path=tmp_path / f"{metric}.png").axes[0]
        assert axes.get_title(loc="left") and axes.get_xlabel() or metric == "similarity"
        assert (tmp_path / f"{metric}.png").stat().st_size > 5000
    plot_precision([results, results], tmp_path / "p.png")
    assert len(plot_interactive(results).data) == 1
    with pytest.raises(ValueError, match="Unknown metric"):
        results.plot("consciousness")


def test_figures_keep_every_lens():
    from cognilens.analysis.visualization import STYLE, _lenses
    assert _lenses(n for n in reversed(STYLE)) == list(STYLE)  # a generator, as the plots pass it


def test_report_separates_evidence_and_always_has_limitations(results, tmp_path):
    report = results.generate_report()
    text = report.to_markdown()
    headings = ["Observed computational behavior", "Representational evidence", "Causal evidence",
                "Theory-specific interpretation", "Unresolved questions", "Limitations"]
    assert [text.index(h) for h in headings] == sorted(text.index(h) for h in headings)
    assert "Nothing in this report shows that a model is conscious" in text
    page = report.export(tmp_path / "r.html").read_text()
    assert page.count("<img") >= 6 and "no restoration" in page
    with pytest.raises(ValueError, match="export"):
        report.export(tmp_path / "r.pdf")


@pytest.mark.parametrize("low, high, p, words", [(0.1, 0.5, 0.01, "more than"), (-0.9, -0.3, 0.001, "less than"),
                                                 (0.01, 0.1, 0.06, "no reliable"), (-0.1, 0.2, 0.01, "no reliable")])
def test_findings_state_the_direction(low, high, p, words):
    from cognilens.analysis.reporting import _finding
    gap = {"low": low, "high": high}
    assert words in _finding({"lens": "j", "layer": 1, "p_holm": p, "excess_over_norm_matched": gap})


def test_cli_end_to_end(word_model, tmp_path, monkeypatch, capsys):
    import cognilens
    monkeypatch.setattr(cognilens.CogniModel, "from_pretrained", classmethod(lambda cls, *a, **k: word_model))
    from cognilens.experiments import comparative
    monkeypatch.setattr(comparative.CogniModel, "from_pretrained", classmethod(lambda cls, *a, **k: word_model))

    def run(*args):
        return cli.main([str(a) for a in args])

    bench, lens, out = tmp_path / "b.jsonl", tmp_path / "j.safetensors", tmp_path / "run"
    assert run("model", "inspect", "x") == 0
    assert run("benchmark", "generate", "workspace", "--output", bench, "--per-template", 2) == 0
    settings = '{"skip_first": 1, "rows_per_pass": 32}'
    assert run("lens", "fit", "--model", "x", "--lens", "j", "--corpus", bench, "--output", lens,
               "--config", settings) == 0
    assert run("analyze", "--model", "x", "--lenses", "logit", "j", "--checkpoint", f"j={lens}",
               "--text", "the cup is red", "--layers", 1) == 0
    assert "layer   1  j" in capsys.readouterr().out

    config = tmp_path / "c.yaml"
    config.write_text(json.dumps({"model": {"name": "x"}, "dataset": {"name": str(bench)}, "lenses": ["logit", "j"],
                                  "lens_checkpoints": {"j": str(lens)},
                                  "analysis": {"bootstrap_samples": 100, "only_correct": False}}))
    assert run("experiment", "run", config, "--output", out) == 0
    before = (out / "statistics.json").read_text()
    assert run("experiment", "resume", out) == 0 and (out / "statistics.json").read_text() == before
    assert run("report", "generate", out, "--output", out / "r.md") == 0 and (out / "r.md").exists()


def test_cli_errors_are_short_and_actionable(tmp_path, capsys):
    assert cli.main(["analyze", "--model", "x", "--lenses", "j", "--text", "hi"]) == 1
    assert "cognilens lens fit" in capsys.readouterr().err
    assert cli.main(["report", "generate", str(tmp_path / "nope")]) == 1
    assert "No experiment directory" in capsys.readouterr().err
