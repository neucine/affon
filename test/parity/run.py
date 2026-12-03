#!/usr/bin/env python3
"""Rerun a declared cell batch with numerical probes and matched peer timings."""
import argparse
import hashlib
import importlib.util
import json
import platform
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from case import contract_hash, normalize
import regression


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / ("test/parity/reference" if path in {"probe-capabilities.py", "benchmark-cells-pytorch.py"} else "tools") / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def target_for(cases):
    import torch
    backends = {case["id"].split("/")[0] for case in cases}
    if len(backends) != 1:
        raise ValueError("one backend per batch is required")
    backend = backends.pop()
    if backend == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch CUDA unavailable")
        return f"{torch.cuda.get_device_name()}/{platform.release()}/{platform.machine()}"
    if backend == "metal":
        if not torch.backends.mps.is_available():
            raise RuntimeError("PyTorch MPS unavailable")
    if backend == "cpu":
        return f"{platform.node()}/{platform.system()}/{platform.release()}/{platform.machine()}/cpu"
    model = subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip()
    return f"{model}/{platform.mac_ver()[0]}/{platform.machine()}"


def selected_cases(args, probes):
    if args.case:
        case = json.loads(args.case.read_text())
        if not isinstance(case, dict):
            raise ValueError("case file must contain one JSON object")
        catalog = {"schema_version": 1, "suite": "affon_capability_probes", "cases": [case]}
        source_bytes = args.case.read_bytes()
    else:
        source_bytes = args.catalog.read_bytes()
        catalog = json.loads(source_bytes)
    cases = probes.validate_catalog(catalog)
    selected = set(args.cell or ())
    if selected:
        missing = selected - {case["id"] for case in cases}
        if missing:
            raise ValueError(f"cases absent from input: {sorted(missing)}")
        cases = [case for case in cases if case["id"] in selected]
        catalog = {**catalog, "cases": cases}
    return catalog, cases, hashlib.sha256(source_bytes).hexdigest()


def compare_one(previous, current, timing_factor):
    reasons = []
    for key in ('case_sha256', 'target', 'peer_engine', 'peer_version', 'measurement'):
        if previous.get(key) != current.get(key):
            reasons.append(key)
    for kind in ('operator_peer', 'program_peer'):
        old_report = previous.get('timing', {}).get(kind, {}).get('report', {})
        new_report = current.get('timing', {}).get(kind, {}).get('report', {})
        if old_report.get('contract') != new_report.get('contract'):
            reasons.append(kind + '_contract')
    comparison = {'comparable': not reasons, 'mismatched': reasons,
                  'correctness_regression': previous.get('passed') is True and not current['passed'],
                  'timing': {}}
    if reasons:
        return comparison
    for kind in ('operator_peer', 'program_peer'):
        before, now = previous['timing'][kind], current['timing'][kind]
        if before['status'] != 'passed' or now['status'] != 'passed':
            continue
        prior = before['ratio']
        latest = now['ratio']
        comparison['timing'][kind] = {'relative_to_peer_change': latest / prior,
                                      'suspect': latest / prior >= timing_factor}
    return comparison


def run_one(args):
    if args.iterations < 1 or args.samples < 3 or args.rounds < 2:
        raise ValueError('need positive iterations, at least three samples and two rounds')
    if not args.binary.is_file():
        raise FileNotFoundError(args.binary)
    probes = load('capability_probes', 'probe-capabilities.py')
    catalog, cases, _ = selected_cases(args, probes)
    case = cases[0]
    normalize(case)
    try:
        import torch
    except ImportError as error:
        raise SystemExit('PyTorch is required for matched parity timing on this target') from error
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f'choose a fresh output directory: {output}')
    target = target_for(cases)
    output.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix='.probe-', dir=output) as temporary:
        snapshot = Path(temporary) / 'catalog.json'
        probe_path = Path(temporary) / 'capability.json'
        snapshot.write_text(json.dumps(catalog, indent=2) + '\n')
        try:
            subprocess.run([sys.executable, str(ROOT / 'test/parity/reference/probe-capabilities.py'),
                            '--binary', str(args.binary.resolve()), '--catalog', str(snapshot),
                            '--output', str(probe_path)], check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError((error.stderr or error.stdout or str(error)).strip()) from error
        probe = json.loads(probe_path.read_text())
    if len(probe['cases']) != 1 or probe['cases'][0]['id'] != case['id']:
        raise ValueError('numerical probe did not return the selected case')
    numerical = probe['cases'][0]
    result = {'schema_version': 1, 'suite': 'affon_parity_case', 'case': case,
              'case_sha256': contract_hash(case), 'target': target,
              'binary_sha256': probe['binary_sha256'], 'peer_engine': 'pytorch',
              'peer_version': torch.__version__,
              'measurement': {'iterations': args.iterations, 'samples': args.samples,
                              'rounds': args.rounds}, 'numerical': numerical, 'timing': {}}
    if numerical['status'] == 'correct':
        benchmark = load('cell_benchmark', 'benchmark-cells-pytorch.py')
        for kind in ('operator_peer', 'program_peer'):
            try:
                report = benchmark.one(args.binary, case, args.iterations,
                                       args.samples, args.rounds, target, kind)
                if report['cell_id'] != case['id'] or report['kind'] != kind:
                    raise ValueError('peer result does not match the selected case')
                status = 'passed' if report['correctness']['passed'] else 'incorrect'
                result['timing'][kind] = {
                    'status': status,
                    'affon_median_ms': statistics.median(report['affon_samples_ms']),
                    'peer_median_ms': statistics.median(report['peer_samples_ms']),
                    'ratio': report['ratio_of_medians'], 'report': report}
            except Exception as error:
                result['timing'][kind] = {'status': 'error',
                                          'error': f'{type(error).__name__}: {error}'}
    else:
        result['timing'] = {kind: {'status': 'skipped', 'reason': 'numerical check failed'}
                            for kind in ('operator_peer', 'program_peer')}
    result['passed'] = (numerical['status'] == 'correct' and
                        all(row['status'] == 'passed' for row in result['timing'].values()))
    if args.baseline:
        base = args.baseline / 'result.json' if args.baseline.is_dir() else args.baseline
        result['comparison'] = compare_one(json.loads(base.read_text()), result,
                                           args.timing_factor)
    (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'case': case['id'], 'passed': result['passed'],
                      'numerical': numerical['status'],
                      'operator_peer': result['timing']['operator_peer']['status'],
                      'operator_ratio': result['timing']['operator_peer'].get('ratio'),
                      'program_peer': result['timing']['program_peer']['status'],
                      'program_ratio': result['timing']['program_peer'].get('ratio'),
                      'timing_suspects': [kind for kind, row in result.get('comparison', {}).get('timing', {}).items()
                                          if row['suspect']],
                      'result': str(output / 'result.json')}), flush=True)
    if not result['passed'] or result.get('comparison', {}).get('correctness_regression'):
        raise SystemExit(1)


def run(args):
    if args.case:
        return run_one(args)
    if args.iterations < 1 or args.samples < 3 or args.rounds < 2:
        raise ValueError("need positive iterations, at least three samples and two rounds")
    if not args.binary.is_file():
        raise FileNotFoundError(args.binary)
    probes = load("capability_probes", "probe-capabilities.py")
    catalog, cases, source_catalog_sha256 = selected_cases(args, probes)
    catalog_bytes = (args.catalog.read_bytes() if args.catalog and not args.cell else
                     (json.dumps(catalog, indent=2) + "\n").encode())
    if not cases:
        raise ValueError("empty batch catalog")
    axes = {case['id']: normalize(case) for case in cases}
    if any(value['scope'] != 'operation' for value in axes.values()):
        raise ValueError('this runner accepts operation cases; Program and model piece runners need their own contracts')
    try:
        import torch
    except ImportError as error:
        raise SystemExit("PyTorch is required for matched parity timing on this target") from error
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"choose a fresh output directory: {output}")
    target = target_for(cases)
    output.mkdir(parents=True)
    snapshot = output / "catalog.json"
    snapshot.write_bytes(catalog_bytes)
    if args.case:
        (output / "case.json").write_bytes(args.case.read_bytes())
    probe_path = output / "capability.json"
    subprocess.run([sys.executable, str(ROOT / "test/parity/reference/probe-capabilities.py"),
                    "--binary", str(args.binary.resolve()), "--catalog", str(snapshot),
                    "--output", str(probe_path)], check=True)
    probe = json.loads(probe_path.read_text())
    expected_ids = [case["id"] for case in cases]
    if [row["id"] for row in probe["cases"]] != expected_ids:
        raise ValueError("probe omitted or reordered cells")
    importer = load("coverage_importer", "import-coverage-evidence.py")
    outcomes = importer.import_probe(probe_path, set(expected_ids))
    benchmark = load("cell_benchmark", "benchmark-cells-pytorch.py")
    case_by_id = {case['id']: case for case in cases}
    rows = {row["id"]: {"id": row["id"], "axes": axes[row["id"]],
                        "case_sha256": contract_hash(case_by_id[row['id']]),
                        "probe_status": row["status"],
                        "probe_artifact": "capability.json",
                        **({"probe_maximum_error": row["maximum_error"],
                            "probe_tolerance": row["tolerance"]}
                           if "maximum_error" in row else {}),
                        **({"probe_error": row["stderr"]} if "stderr" in row else {}),
                        "operator_peer": "not_run", "program_peer": "not_run"}
            for row in probe["cases"]}
    for kind in ("operator_peer", "program_peer"):
        passed_dir = output / kind
        failed_dir = output / f"{kind}_failures"
        passed_dir.mkdir()
        failed_dir.mkdir()
        for case in cases:
            cell = case["id"]
            if cell not in outcomes:
                rows[cell][kind] = "probe_not_correct"
                continue
            filename = cell.replace("/", "__") + ".json"
            try:
                report = benchmark.one(args.binary, case, args.iterations,
                                       args.samples, args.rounds, target, kind)
            except Exception as exc:
                path = failed_dir / filename
                path.write_text(json.dumps({"cell_id": cell, "kind": kind,
                                            "error": f"{type(exc).__name__}: {exc}"}, indent=2) + "\n")
                rows[cell][kind] = "error"
                rows[cell][kind + "_artifact"] = str(path.relative_to(output))
            else:
                passed = report["correctness"]["passed"]
                path = (passed_dir if passed else failed_dir) / filename
                path.write_text(json.dumps(report, indent=2) + "\n")
                if passed:
                    importer.import_benchmark(path, outcomes)
                rows[cell][kind] = "passed" if passed else "incorrect"
                rows[cell][kind + "_artifact"] = str(path.relative_to(output))
                rows[cell][kind + "_affon_ms"] = statistics.median(report["affon_samples_ms"])
                rows[cell][kind + "_peer_ms"] = statistics.median(report["peer_samples_ms"])
                rows[cell][kind + "_ratio"] = report["ratio_of_medians"]
                rows[cell][kind + "_maximum_error"] = report["correctness"]["max_abs_error"]
                rows[cell][kind + "_tolerance"] = report["correctness"]["tolerance"]
            print(f"{cell} {kind}: {rows[cell][kind]}", flush=True)
    for value in outcomes.values():
        value.pop("probe_contract")
        value.pop("peer_context", None)
    (output / "outcomes.json").write_text(json.dumps(outcomes, indent=2) + "\n")
    summary = {"schema_version": 1, "suite": "affon_coverage_batch_run",
               "catalog_sha256": hashlib.sha256(catalog_bytes).hexdigest(),
               "source_catalog_sha256": source_catalog_sha256,
               "binary_sha256": probe["binary_sha256"], "target": target,
               "peer_engine": "pytorch", "peer_version": torch.__version__,
               "iterations": args.iterations, "samples": args.samples, "rounds": args.rounds,
               "cells": [rows[cell] for cell in expected_ids]}
    (output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    subprocess.run([sys.executable, str(ROOT / "test/parity/report.py"),
                    str(output / "manifest.json"), "--output", str(output / "report.md")], check=True)
    if args.baseline:
        comparison = regression.compare(regression.read_manifest(args.baseline), summary,
                                        args.timing_factor)
        (output / "regression.json").write_text(json.dumps(comparison, indent=2) + "\n")
        (output / "regression.md").write_text(regression.render(comparison))
    print(json.dumps({"output": str(output), "candidate_cells": len(cases),
                      "correct": len(outcomes),
                      "operator_passed": sum(row["operator_peer"] == "passed" for row in rows.values()),
                      "program_passed": sum(row["program_peer"] == "passed" for row in rows.values())}))
    if any((row["probe_status"], row["operator_peer"], row["program_peer"]) !=
           ("correct", "passed", "passed") for row in rows.values()):
        raise SystemExit(1)
    if args.baseline and comparison["correctness_regressions"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--catalog", type=Path, help="existing list of cases")
    source.add_argument("--case", type=Path, help="one hand-written JSON case")
    parser.add_argument("--cell", action="append", default=[],
                        help="run only this exact catalog cell; repeat for a small selection")
    parser.add_argument("--binary", type=Path, default=ROOT / "build/affon")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--baseline", type=Path, help="previous run directory or manifest")
    parser.add_argument("--timing-factor", type=float, default=1.5)
    args = parser.parse_args()
    if args.case and args.cell:
        parser.error("--cell is only used with --catalog")
    if args.timing_factor <= 1:
        parser.error("--timing-factor must exceed 1")
    run(args)


if __name__ == "__main__":
    main()
