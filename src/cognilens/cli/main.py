"""The ``cognilens`` command."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from cognilens.version import __version__

LENS_NAMES = ["logit", "j", "jpp", "r", "template", "oracle"]


def _load_model(args) -> Any:
    from cognilens import CogniModel

    print(f"Loading {args.model} ...", file=sys.stderr)
    return CogniModel.from_pretrained(args.model, backend=args.backend, torch_dtype=args.precision,
                                      revision=getattr(args, "revision", None))


def _read_texts(path: str) -> list[str]:
    """Plain text, one document per line, or JSONL with a ``text`` or ``prompt`` field."""
    lines = [line for line in Path(path).read_text().splitlines() if line.strip()]
    if path.endswith(".jsonl"):
        lines = [(row := json.loads(line)).get("text") or row["prompt"] for line in lines]
    if not lines:
        raise ValueError(f"{path} has no text in it.")
    return lines


def model_inspect(args) -> None:
    model = _load_model(args)
    error = model.verify()
    print(json.dumps(model.spec.to_dict() | {"precision": str(model.dtype), "device": str(model.device),
                                             "unembedding_check_max_error": error}, indent=2))


def benchmark_generate(args) -> None:
    from cognilens import CogniBench

    bench = CogniBench.create(args.categories, args.seed, args.per_template)
    (bench.to_csv if args.output.endswith(".csv") else bench.to_jsonl)(args.output)
    print(f"Wrote {len(bench)} examples to {args.output}")


def lens_fit(args) -> None:
    from cognilens.lenses import get_lens
    from cognilens.lenses.jpp_lens import LabelledPrompt
    from cognilens.lenses.template_lens import TemplateVocabulary

    if args.lens == "jpp" and not args.labelled:
        raise ValueError("J++ needs --labelled: JSONL rows with 'prompt', 'concepts' and optionally 'group'.")
    if args.lens != "template" and not args.corpus:
        raise ValueError(f"The {args.lens} lens needs --corpus.")
    kind = get_lens(args.lens)
    config = kind.config_class(**json.loads(args.config)) if args.config else None
    model = _load_model(args)
    lens = kind(model, config)
    if args.lens == "template":
        source = args.vocabulary
        vocabulary = TemplateVocabulary.from_jsonl(source) if source else TemplateVocabulary.starter()
        lens.fit(vocabulary, args.layers or "all")
    elif args.lens == "oracle":
        lens.fit(_read_texts(args.corpus), progress=True)
    elif args.lens == "jpp":
        rows = [json.loads(line) for line in Path(args.labelled).read_text().splitlines() if line.strip()]
        labelled = [LabelledPrompt.from_concepts(model.tokenizer, r["prompt"], r["concepts"], r.get("group", "default"))
                    for r in rows]
        lens.fit(_read_texts(args.corpus), labelled, args.layers, progress=True)
    else:
        lens.fit(_read_texts(args.corpus), args.layers, progress=True)
    lens.save(args.output)
    print(f"Saved the {args.lens} lens for layers {lens.fitted_layers} to {args.output}")


def _checkpoints(pairs: list[str]) -> dict[str, str]:
    out = {}
    for pair in pairs:
        name, separator, path = pair.partition("=")
        if not separator or name not in LENS_NAMES:
            raise ValueError(f"--checkpoint takes LENS=PATH, got {pair!r}")
        out[name] = path
    return out


def analyze(args) -> None:
    from cognilens import LensSuite

    paths = _checkpoints(args.checkpoint)
    unfitted = [n for n in args.lenses if n != "logit" and n not in paths]
    if unfitted:
        raise ValueError(f"No checkpoint for {unfitted}. Create one with 'cognilens lens fit', then pass "
                         f"--checkpoint {unfitted[0]}=PATH.")
    texts = [args.text] if args.text else _read_texts(args.input)
    model = _load_model(args)
    suite = LensSuite(model, args.lenses)
    for name in args.lenses:
        if name in paths:
            suite[name].load(paths[name])
    results = [suite.analyze(text, args.layers or "all", args.top_k, positions=args.positions) for text in texts]
    if args.output:
        Path(args.output).write_text("".join(json.dumps(r.to_dict()) + "\n" for r in results))
        print(f"Wrote {len(results)} results to {args.output}")
        return
    for text, result in zip(texts, results, strict=True):
        print(f"\n{text}")
        for layer, readouts in result.layers.items():
            for name, readout in readouts.items():
                print(f"  layer {layer:>3}  {name:<8} {', '.join(repr(x) for x in readout.labels[0][-1])}")


def _finish(results, directory: str) -> None:
    results.generate_report().export(Path(directory) / "report.html")
    print(f"Results and report.html are in {directory}")


def experiment_run(args) -> None:
    from cognilens.experiments import ExperimentConfig, experiment_from_config

    config = ExperimentConfig.from_yaml(args.config)
    output = Path(args.output or f"results/{config.experiment.name}")
    experiment = experiment_from_config(config, output)
    output.mkdir(parents=True, exist_ok=True)
    config.to_yaml(output / "config.yaml")
    _finish(experiment.run(seed=config.experiment.seed, split=config.dataset.split), str(output))


def experiment_resume(args) -> None:
    from cognilens.experiments import ExperimentConfig, experiment_from_config

    saved = Path(args.directory) / "config.yaml"
    if not saved.is_file():
        raise FileNotFoundError(f"{saved} not found; only runs started with 'cognilens experiment run' can be resumed.")
    config = ExperimentConfig.from_yaml(saved)
    experiment = experiment_from_config(config, args.directory)
    _finish(experiment.run(seed=config.experiment.seed, split=config.dataset.split), args.directory)


def report_generate(args) -> None:
    from cognilens.experiments import ExperimentResults

    output = args.output or str(Path(args.directory) / "report.html")
    print(f"Wrote {ExperimentResults.load(args.directory).generate_report().export(output)}")


def leaderboard_run(args) -> None:
    from cognilens.leaderboard import run_lenses, run_models

    if args.track == "lenses" and not args.lens:
        raise ValueError("The lenses track needs --lens.")
    if args.track == "models" and (args.lens or args.checkpoint or args.fit_corpus):
        raise ValueError("--lens, --checkpoint and --fit-corpus belong to the lenses track.")
    model = _load_model(args)
    if args.track == "models":
        path = run_models(model, args.output, args.submitted_by, args.notes)
    else:
        path = run_lenses(model, args.lens, args.output, args.submitted_by, args.checkpoint, args.fit_corpus,
                          args.notes)
    print(f"Wrote a valid submission to {path}")


def leaderboard_validate(args) -> None:
    from cognilens.leaderboard import load_submission

    for directory in args.directories:
        entry = load_submission(directory).entry
        print(f"{entry.submission_id}: valid ({entry.track} track)")


def leaderboard_build(args) -> None:
    from cognilens.leaderboard import build

    board = build(args.root, args.output)
    count = len(board["models"]) + sum(len(g["rows"]) for g in board["lenses"])
    print(f"Scored {count} submissions into {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cognilens", description="Exploring the Hidden Mechanics of Intelligence.")
    parser.add_argument("--version", action="version", version=f"cognilens {__version__}")
    parser.add_argument("--debug", action="store_true", help="show full tracebacks")
    top = parser.add_subparsers(required=True, metavar="command")

    def group(name, text):
        return top.add_parser(name, help=text).add_subparsers(required=True, metavar="action")

    def with_model(p, positional=False):
        p.add_argument(*(["model"] if positional else ["--model"]), **({} if positional else {"required": True}),
                       help="Hugging Face model name or local path")
        p.add_argument("--backend", default="transformers")
        p.add_argument("--precision", default="auto", help="auto, float16, bfloat16 or float32")

    p = group("model", "inspect models").add_parser("inspect", help="show the discovered architecture")
    with_model(p, positional=True)
    p.set_defaults(run=model_inspect)

    p = group("benchmark", "create benchmarks").add_parser("generate", help="write a benchmark file")
    p.add_argument("name", choices=["cognibench"])
    p.add_argument("--output", default="cognibench.jsonl", help=".jsonl or .csv")
    p.add_argument("--categories", nargs="+")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--per-template", type=int, default=20)
    p.set_defaults(run=benchmark_generate)

    p = group("lens", "fit lenses").add_parser("fit", help="fit a lens and save it")
    with_model(p)
    p.add_argument("--lens", required=True, choices=LENS_NAMES[1:])
    p.add_argument("--output", required=True, help="checkpoint path (.safetensors)")
    p.add_argument("--corpus", help="text file, one document per line, or JSONL")
    p.add_argument("--labelled", help="J++ only: JSONL with prompt, concepts, group")
    p.add_argument("--vocabulary", help="Template Lens only: JSONL with phrase, category, contexts")
    p.add_argument("--layers", type=int, nargs="+")
    p.add_argument("--config", help='lens settings as JSON, e.g. \'{"rows_per_pass": 32}\'')
    p.set_defaults(run=lens_fit)

    p = top.add_parser("analyze", help="read prompts through lenses")
    with_model(p)
    p.add_argument("--lenses", nargs="+", default=["logit"], choices=LENS_NAMES)
    p.add_argument("--checkpoint", action="append", default=[], metavar="LENS=PATH")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="text or JSONL file of prompts")
    source.add_argument("--text")
    p.add_argument("--layers", type=int, nargs="+")
    p.add_argument("--positions", type=int, nargs="+", default=[-1])
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--output", help="write JSONL here instead of printing")
    p.set_defaults(run=analyze)

    actions = group("experiment", "run experiments")
    p = actions.add_parser("run", help="run a YAML configuration")
    p.add_argument("config")
    p.add_argument("--output")
    p.set_defaults(run=experiment_run)
    p = actions.add_parser("resume", help="continue an interrupted run")
    p.add_argument("directory")
    p.set_defaults(run=experiment_resume)

    actions = group("leaderboard", "create and check leaderboard submissions")
    p = actions.add_parser("run", help="run the protocol and write a submission folder")
    with_model(p)
    p.add_argument("--track", required=True, choices=["models", "lenses"])
    p.add_argument("--output", required=True, help="new folder; its name becomes the submission id")
    p.add_argument("--submitted-by", required=True, metavar="GITHUB_USERNAME")
    p.add_argument("--revision", help="model commit, branch or tag")
    p.add_argument("--lens", choices=LENS_NAMES)
    p.add_argument("--checkpoint", help="fitted lens (.safetensors)")
    p.add_argument("--fit-corpus", help="describe the text the lens was fitted on")
    p.add_argument("--notes", default="")
    p.set_defaults(run=leaderboard_run)
    p = actions.add_parser("validate", help="check submission folders")
    p.add_argument("directories", nargs="+")
    p.set_defaults(run=leaderboard_validate)
    p = actions.add_parser("build", help="recompute every score for the website")
    p.add_argument("--root", default="leaderboard")
    p.add_argument("--output", default="website/data/leaderboard.json")
    p.set_defaults(run=leaderboard_build)

    p = group("report", "create reports").add_parser("generate", help="rebuild the report of a finished run")
    p.add_argument("directory")
    p.add_argument("--output", help=".html or .md")
    p.set_defaults(run=report_generate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        args.run(args)
    except (ValueError, OSError, RuntimeError, ImportError, KeyError) as error:
        if args.debug:
            raise
        print(f"cognilens: error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
