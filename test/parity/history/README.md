# Retained evidence audits

These scripts inspect or rebuild saved parity batches and aggregate reports from earlier work. Evidence audits need the matching `affon-evidence` files and are not part of the active, self-contained parity test suite. Audit test names begin with `audit_` so ordinary `test_*.py` discovery does not run them.

Run one explicitly when inspecting that historical evidence, for example:

```sh
python3 -m unittest discover -s test/parity/history -p 'audit_refresh.py'
```

New parity cases belong in `../cases/` and use `../run.py --case`.
