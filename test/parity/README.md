# Parity tests

A parity case names one workload. Its run checks Affon output against an independent reference, then checks output and timing against a peer doing the same work. Timing runs only after the numerical check passes. A failed check still saves its result and makes the command fail.

## Add and run one case

Copy a JSON file in `cases/` and give it a stable ID, operation, dtype, and concrete shape. Add operation arguments only when that operation needs them. The ID names the device, dtype, operation, and variant; the file is the case definition. You do not run a generator or register the case in another file.

The CPU example uses Affon's internal CPU isolation build. Build it with `scripts/build-provider.sh cpu` if needed, and install PyTorch for the target Python environment.

```sh
python3 test/parity/run.py \
  --case test/parity/cases/cpu-add-small.json \
  --binary build/affon-cpu \
  --output-dir test/benchmark/results/add-small-NEW-RUN
```

Use a fresh output directory for each run. The result contains `case.json`, `manifest.json`, a readable `report.md`, the raw numerical check in `capability.json`, and raw Affon and peer timing samples in `operator_peer/` and `program_peer/`. The run records the binary hash, target, case hash, and measurement settings. Keep the result directory for reports or later comparisons.

To compare with an earlier run on the same target, add `--baseline PATH/TO/EARLIER-RUN`. The runner writes `regression.json` and `regression.md` into the new result directory. It compares timing only when the target, case definition, and measurement settings match. Timing suspects are reported; correctness failures fail the command. Review a baseline before using it. The runner never changes the baseline.

## Run an existing case list

The JSON files in `catalogs/` are retained case lists from earlier parity work. They remain runnable without regenerating them:

```sh
python3 test/parity/run.py \
  --catalog test/parity/catalogs/metal-regression-smoke.json \
  --cell metal/f32/add/small_dense \
  --binary build/affon \
  --output-dir test/benchmark/results/add-smoke-NEW-RUN
```

Omit `--cell` to run the full list. Large historical sweeps may still use `sweep.py` to resume interrupted runs. The case list is a snapshot, not a second source to edit when adding a new case. Historical catalogs and reports remain available through the [artifact index](../benchmark/results/PARITY-INDEX.md).

## Extend an operation

If an operation needs a new input shape, layout, or argument, extend the Affon worker and the independent Python and PyTorch references together. Run one new case first. Keep the output check and timing peer on the same inputs and target. [Case fields](SCHEMA.md) describe the existing operation contracts.

```sh
python3 -m unittest discover -s test/parity -p 'test_run_case.py'
python3 -m unittest discover -s test/parity -p 'test_layout.py'
```
