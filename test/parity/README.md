# Parity tests

A parity case names one workload. Its run checks Affon output against an independent reference, then checks output and timing against a peer doing the same work. Timing runs only after the numerical check passes. A failed check still saves its result and makes the command fail.

## Add and run one case

Create a JSON case file and give it a stable ID, operation, dtype, and concrete shape. Add operation arguments only when that operation needs them. The ID names the device, dtype, operation, and variant; the file is the case definition. You do not run a generator or register the case in another file.

For a CPU add case, save this as `.tmp/my-add.json`:

```json
{"id":"cpu/f32/add/small_dense","op":"add","dtype":"f32","shape":[2,4],"layout":"dense"}
```

The command below uses Affon's internal CPU isolation build. Build it with `scripts/build-provider.sh cpu` if needed, and install PyTorch for the target Python environment.

```sh
python3 test/parity/run.py \
  .tmp/my-add.json \
  --binary build/affon-cpu \
  --output-dir .tmp/parity-add-small-NEW-RUN
```

Use a fresh output directory for each run. It contains one `result.json` with the case, numerical check, raw Affon and peer timing samples, binary hash, peer version, target, and measurement settings. Keep that file for reports or later comparisons.

To compare with an earlier run on the same target, add `--baseline PATH/TO/EARLIER-RUN`. The comparison is saved in the new `result.json`. It compares timing only when the target, case definition, peer version, and measurement settings match. Timing suspects are reported; correctness failures fail the command. Review a baseline before using it. The runner never changes the baseline.

## Run an existing case list

The 140 retained case lists live in `history/catalogs/`. New cases can be saved wherever you keep test inputs. The lists cover earlier parity work; they are snapshots, not separate timing definitions. They remain runnable without regenerating them:

```sh
python3 test/parity/run.py \
  test/parity/history/catalogs/metal-regression-smoke.json \
  --cell metal/f32/add/small_dense \
  --binary build/affon \
  --output-dir .tmp/parity-add-smoke-NEW-RUN
```

Omit `--cell` to run the full list. Each selected case writes the same `result.json` as a single case, under a directory named by its case ID. A small `index.json` lists the results and pass status. Use a prior batch directory with `--baseline` to compare matching case paths. The case list is a snapshot, not a second source to edit when adding a new case. Historical catalogs and reports remain available through the [artifact index](history/benchmark/results/PARITY-INDEX.md).

Checks that inspect retained batches live in [`history/`](history/README.md). They are separate from the active tests, so a fresh checkout can run the command below without downloading old evidence.

## Extend an operation

If an operation needs a new input shape, layout, or argument, extend the Affon worker and the independent Python and PyTorch references together. Run one new case first. Keep the output check and timing peer on the same inputs and target. [Case fields](SCHEMA.md) describe the existing operation contracts.

```sh
python3 -m unittest discover -s test/parity -p 'test_*.py'
```

## Older benchmark material

The former `test/benchmark` tree and standalone reference checks are under [`history/benchmark/`](history/benchmark/README.md). It holds earlier coverage inputs, model profiling scripts, and links to retained evidence. `test/benchmark` and `test/parity/catalogs` are compatibility links for old commands and report paths; new operator and Program parity runs use this directory and `run.py`. The retained case lists are under `history/catalogs/`. Older engineering records are in [daydream](https://github.com/neucine/daydream/tree/main/projects/affon/docs/investigations).
