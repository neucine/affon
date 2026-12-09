# Parity terms and case dimensions

The public workflow is **case → run → result**. One hand-written JSON case can be run with `run.py --case`; the runner saves correctness and peer timing together and can compare with `--baseline`. Existing catalog and result fields remain compatible with retained runs.

## A case

A case is one concrete thing to check. Its ID is stable, and its dimensions are derived from its ID and case definition.

| Dimension | Definition | Part of identity? |
| --- | --- | --- |
| `device` | CPU, Metal, or CUDA backend. The exact machine belongs to the run. | Yes |
| `dtype` | Primary value type. Index and output types can be recorded separately in the case contract. | Yes |
| `operation_family` | Browsing group for an operation, such as reduction or indexing. Derived from the operation vocabulary. | No; changing a group must not duplicate the case |
| `operation` | Affon operation under check. | Yes |
| `shape` | Concrete input dimensions. Additional input and output shapes belong in the case contract. | Yes, through the named case definition |
| `layout` | Declared dense, transposed, strided, or offset input view. Legacy catalogs infer this from the case ID unless they specify it. | Yes, through the named case definition |
| `regime` | A named size or behavior class, such as `short_axis` or `ragged`. | Yes |
| `variant` | A further named choice, such as an axis, top-k setting, or compile option. | Yes |
| `scope` | Operation, Program, or model piece. Current operation cases run both an operator check and a composed Program check. Dedicated Program and model piece cases need their own runners; this runner accepts operation cases only. | Yes for a dedicated Program or model case |
| `piece` | Graph or model identity for a dedicated Program or model case. | Yes when scope is Program or model piece |

The case ID uses `device/dtype/operation/regime[/variant]`. The `operation_family` is derived from the operation; it is not a separate combination axis. The JSON case definition supplies concrete shapes, index types, axes, and other operation arguments. A case list is a JSON object with `schema_version`, `suite`, and a `cases` array. Only declared cases are run; no implicit Cartesian product is claimed.

## A run and its results

A run records its target machine, software and binary identity, selected cases, and measurement settings. Each case gets three checks:

1. **Numerical:** Affon output against an independent formula, including the implementation Affon selected.
2. **Operator:** matched Affon and PyTorch correctness plus repeated timing.
3. **Program:** a specified composition, with its own correctness and repeated timing.

Active runs save one `result.json` per case: the case and its hash, target and binary identity, numerical result, raw operator and Program peer reports with Affon and peer timing samples, and an optional baseline comparison. A numerical failure skips timing and still saves the file. Catalog runs place these results under case-ID paths and write a short `index.json`. Previously saved historical reports keep their older layout and links.

Schema version 2 also makes each case result a self-contained history
record. There is no separate run record or generated run ID. Results can be
grouped later by exact timestamp, source revision, catalog hash, and target.
Schema version 1 results remain valid.

```json
{
  "schema_version": 2,
  "recorded_at": "2026-12-04T06:40:12Z",
  "catalog_sha256": "...",
  "catalog_case_count": 11948,
  "selected_case_count": 66,
  "selection_mode": "filtered",
  "timing_protocol": "device-completion-no-readback-v2",
  "source": {
    "affon": {
      "version": "0.4.2",
      "commit": "...",
      "dirty": false,
      "patch_sha256": null
    },
    "tensor": {
      "version": "0.1.0",
      "commit": "...",
      "dirty": false,
      "patch_sha256": null
    },
    "cyna": {
      "version": "cyna 0.6.1-beta.1",
      "executable_sha256": "...",
      "commit": null
    }
  },
  "provenance": {
    "timestamp_source": "exact",
    "source_identity": "exact",
    "catalog_source": "runner",
    "timing_protocol_source": "report"
  }
}
```

| Field | Meaning |
| --- | --- |
| `recorded_at` | UTC time when the case result was created. |
| `catalog_sha256` | Hash of the input catalog file. For one case, this is the hash of that case file. |
| `catalog_case_count` | Number of cases in the input catalog before `--cell` filtering. |
| `selected_case_count` | Number of cases selected for this execution. |
| `selection_mode` | `single`, `catalog`, or `filtered`. |
| `timing_protocol` | Stable name for the timing boundary. Raw timing scope remains in each peer report. |
| `source` | Source checkout and compiler identity used for the run. |
| `provenance` | Whether each field came from the result, a friendly external record, or an inferred fallback. |

`catalog_sha256` is the identity of the catalog file, not a Cartesian
product and not a hash of the selected subset. `selection_mode: "filtered"`
records that a focused run came from a larger catalog even though that case
result does not list the unselected cases.

The source `commit` identifies the checkout head. `dirty` records whether
that checkout had local changes. When changes existed, `patch_sha256` hashes
the tracked diff together with the status entries, including untracked paths;
the binary hash and raw samples remain the authoritative record of what ran.
The installed Cyna compiler is identified by version and executable hash.
Set `CYNA_SOURCE_ROOT` when the compiler is built from a source checkout to
also record its Git revision.

## Timing stability fields

The PyTorch peer measures against a device whose clock changes with load, so a
single ratio can be an artifact of when it ran rather than of Affon. From
timing protocol `device-completion-no-readback-v2` the runner warms the peer to
a steady clock before every measured round and records two fields on each
passing timing kind (`operator_peer`, `program_peer`). They sit beside
`affon_median_ms`, `peer_median_ms`, and `ratio`, and outside the peer
report `contract`, so they never affect the contract comparison that decides
whether two runs are timing-comparable.

| Field | Meaning |
| --- | --- |
| `peer_stability.verdict` | `stable` when the per-round ratios stay within 1.3x of each other, `marginal` up to 1.6x, `unstable` beyond that, and `insufficient` when fewer than two rounds exist. |
| `peer_stability.spread_factor` | The largest per-round ratio divided by the smallest. A narrow spread means the ratio is repeatable. |
| `peer_stability.round_ratios` | Each round's median of Affon divided by peer, kept so the verdict can be re-derived. |
| `device_state` | The SM clock, memory clock, and persistence mode read with `nvidia-smi` after the run, on CUDA only; otherwise absent. |

The 1.3 and 1.6 thresholds are chosen constants, not statistics: a within-run
spread at or below 1.3 was observed to track a repeatable cross-run number, and
anything wider means the peer moved while measuring. Treat `marginal` and
`unstable` as "rerun paired in one window before trusting this ratio". A v1
result has neither field; a report shows its stability as `not recorded`.

## Historical versions

Version 1 results do not contain `recorded_at`, source revisions, or catalog
counts. They must not be rewritten with guessed values. The history migration
command reads version 1 and version 2 results and emits a normalized JSONL
index:

```sh
python3 test/parity/history.py /path/to/affon-evidence \
  --output /path/to/affon-parity-history.jsonl
```

For old results, the migration uses the filesystem modification time and marks
`timestamp_source: "filesystem_mtime"`. It reads a nearby `index.json` for the
catalog hash, including the old `source_catalog_sha256` spelling. It applies
source commits from a nearby manifest only when that manifest applies to the
result path. Otherwise the source identity remains `unknown`. Timing protocol
is derived from the embedded timing scopes. The migration never changes a
retained `result.json`.

A check status is an **outcome**, not a case dimension. Run outcomes include passed, incorrect, and error. Coverage reporting separately classifies a planned cell as supported, unsupported, not applicable, or unknown. A passing timing check records samples; it does not accept a performance baseline.
