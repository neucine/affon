# Retained evidence audits

These scripts inspect or rebuild saved parity batches and aggregate reports from earlier work. Evidence audits need the matching `affon-evidence` files and are not part of the active, self-contained parity test suite. Audit test names begin with `audit_` so ordinary `test_*.py` discovery does not run them. The release fast check still runs the selected layout, coverage, and model-report audits explicitly.

Run one explicitly when inspecting that historical evidence, for example:

```sh
python3 -m unittest discover -s test/parity/history -p 'audit_refresh.py'
```

New parity cases belong in `../cases/` and use `../run.py FILE`.

Older coverage inputs and model profiling tools are in [`benchmark/`](benchmark/README.md). The top-level `test/benchmark` path is kept as a compatibility link for saved reports.

Standalone CUDA and peer validation scripts from earlier investigations are in [`checks/`](checks/). They are not needed for the active parity runner. CUDA checks require a CUDA-enabled PyTorch environment.

The old multi-file batch comparator and report generator are `regression.py` and `report.py` here. The current runner writes one `result.json` per case and does its own baseline comparison.

The retained case lists are in [`catalogs/`](catalogs/README.md). They are still used by parity tests and saved-evidence audits, so they stay in Affon.
