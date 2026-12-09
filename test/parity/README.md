# Parity tests

A parity case names one workload. Its run checks Affon output against an independent reference, then checks output and timing against a peer doing the same work. The reported timing measures execution through device completion. Full host materialization with `to_array()` or `tolist()` is recorded separately and does not affect the timing ratio. Timing runs only after the numerical check passes. A failed check still saves its result and makes the command fail.

The peer is not a fixed number. On a shared accelerator it changes between
runs, because the device is still ramping its clocks when the peer first
touches it. Since protocol `device-completion-no-readback-v2` the runner warms
the peer to a steady clock before each measured round, and every timing result
carries two extra fields so a reader can see how much to trust the ratio:
`peer_stability` (a `stable`/`marginal`/`unstable` verdict from the spread of
the per-round ratios) and `device_state` (the SM clock, memory clock, and
persistence mode the peer was measured in). Tune the warm-up with
`AFFON_CELL_PEER_WARMUP_SECONDS` (default 0.25; use about 0.6 on a cold
desktop GPU). A case that comes back `marginal` or `unstable` needs a paired
same-window rerun before its ratio is treated as real. See the CUDA
investigation note in the architecture record for the measurements behind this.

The independent reference and the timing peer use the relative tolerance
defined in `case.py`. Keep one policy so a result that passes numerical
correctness is not rejected again by a stricter timing check.

## Add and run one case

Create a JSON case file and give it a stable ID, operation, dtype, and concrete shape. Add operation arguments only when that operation needs them. The ID names the device, dtype, operation, and variant; the file is the case definition. You do not run a generator or register the case in another file.

For a CPU add case, save this as `.tmp/my-add.json`:

```json
{"id":"cpu/f32/add/small_dense","op":"add","dtype":"f32","shape":[2,4],"layout":"dense"}
```

The command below uses Affon's internal CPU isolation build. Build it with `tools/build-platform.sh cpu` if needed, and install PyTorch for the target Python environment.

```sh
python3 test/parity/run.py \
  .tmp/my-add.json \
  --binary build/affon-cpu \
  --output-dir .tmp/parity-add-small-NEW-RUN
```

Use a fresh output directory for each run. It contains one `result.json` with the case, numerical check, raw Affon and peer timing samples, binary hash, peer version, target, and measurement settings. Current results also record an exact UTC timestamp, Affon, Tensor, and Cyna source identity, the full catalog hash and size, the selected case count, the selection mode, and the timing protocol. A case result is the history record, so reports do not need a separate run ID.

To compare with an earlier run on the same target, add `--baseline PATH/TO/EARLIER-RUN`. The comparison is saved in the new `result.json`. It compares timing only when the target, case definition, peer version, and measurement settings match. Timing suspects are reported; correctness failures fail the command. Review a baseline before using it. The runner never changes the baseline.

## Run a list of cases

A list file contains the same case objects under `cases`. The runner selects the file type from its contents. For example:

```json
{"schema_version":1,"suite":"affon_capability_probes","cases":[{"id":"cpu/f32/add/small_dense","op":"add","dtype":"f32","shape":[2,4],"layout":"dense"}]}
```

Save this as `.tmp/my-cases.json`, then run:

```sh
python3 test/parity/run.py .tmp/my-cases.json \
  --binary build/affon-cpu \
  --output-dir .tmp/parity-list-NEW-RUN
```

Use `--cell ID` to select one or more exact case IDs. Each selected case writes the same `result.json` as a single case, under a directory named by its ID. `index.json` lists the results. A prior batch directory passed with `--baseline` compares matching case paths.

## Build the history index

Old evidence stays in its original files. Normalize version 1 and version 2
case results into one JSONL file outside the evidence root:

```sh
python3 test/parity/history.py /path/to/affon-evidence \
  --output /path/to/affon-parity-history.jsonl
```

The history record keeps the source `result.json` path and hash, so a report can
always trace a row back to the original evidence. For version 1 files, the
timestamp is the filesystem modification time and is marked as inferred. Source
commits are copied from an applicable manifest when one exists. Missing
metadata stays missing rather than being filled with a guess. See [the result
fields](SCHEMA.md#historical-versions) for the full migration rules.

The command reads results in parallel by default. Use `--jobs 1` when a
serial scan is easier to inspect or the evidence is on a device that dislikes
parallel reads.

## Extend an operation

If an operation needs a new input shape, layout, or argument, extend the Affon worker and the independent Python and PyTorch references together. Run one new case first. Keep the output check and timing peer on the same inputs and target. [Case fields](SCHEMA.md) describe the existing operation contracts.

```sh
python3 -m unittest discover -s test/parity -p 'test_*.py'
```
