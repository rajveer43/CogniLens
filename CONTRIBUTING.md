# Contributing

```bash
pip install -e ".[dev,visualization]"
pytest -n auto
ruff check src tests examples
```

Preview the website with `hugo server --source website`, and the documentation with
`pip install -r docs/requirements.txt && mkdocs serve`.

- Tests use tiny random models and must not download anything.
- A lens change needs a test against its definition, not only a shape check. For published methods, compare with the
  authors' code and say how in the pull request.
- Mark anything the original authors did not publish as a CogniLens extension: in the docstring, in `PROVENANCE`
  (`lenses/registry.py`) and in `docs/lens_methods.md`.
- Never return a placeholder for something that was not measured. Raise an error, or use `None` and count it.
- Do not add a metric that claims to measure consciousness or welfare.

New benchmark templates go through `register_template`; new model loaders through `register_backend`.

To add a leaderboard result, follow `docs/leaderboard.md`. Never edit `website/data/leaderboard.json` by hand. Only
maintainers edit `leaderboard/reproduced.json`, after running a submission again.
