#!/usr/bin/env python3
"""Check parity for one case or a case list and record peer timings."""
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


def run_one(args, case, output, baseline=None):
    axes = normalize(case)
    if axes["scope"] != "operation":
        raise ValueError("this runner accepts operation cases only")
    catalog = {"schema_version": 1, "suite": "affon_capability_probes", "cases": [case]}
    try:
        import torch
    except ImportError as error:
        raise SystemExit('PyTorch is required for matched parity timing on this target') from error
    target = target_for([case])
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
    if baseline:
        base = baseline / 'result.json' if baseline.is_dir() else baseline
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
    return result


def case_directory(case_id):
    # The validated case ID is a stable path of backend, dtype, operation and variant.
    parts = case_id.split('/')
    if any(part in ('', '.', '..') or not part.replace('_', '').replace('-', '').isalnum()
           for part in parts):
        raise ValueError(f'unsafe case ID: {case_id}')
    return Path(*parts)


def run(args):
    if args.iterations < 1 or args.samples < 3 or args.rounds < 2:
        raise ValueError('need positive iterations, at least three samples and two rounds')
    if not args.binary.is_file():
        raise FileNotFoundError(args.binary)
    probes = load('capability_probes', 'probe-capabilities.py')
    _, cases, source_hash = selected_cases(args, probes)
    if not cases:
        raise ValueError('empty case selection')
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f'choose a fresh output directory: {output}')
    paths = [case_directory(case['id']) for case in cases]
    if len(set(paths)) != len(paths):
        raise ValueError('duplicate case ID')
    output.mkdir(parents=True)
    rows = []
    for case, relative in zip(cases, paths):
        destination = output if args.case else output / relative
        destination.mkdir(parents=True, exist_ok=True)
        baseline = args.baseline
        if baseline and args.catalog:
            baseline = baseline / relative
        result = run_one(args, case, destination, baseline)
        rows.append({'id': case['id'], 'passed': result['passed'],
                     'result': str((destination / 'result.json').relative_to(output))})
    if args.catalog:
        index = {'schema_version': 1, 'suite': 'affon_parity_batch',
                 'source_catalog_sha256': source_hash, 'cases': rows}
        (output / 'index.json').write_text(json.dumps(index, indent=2) + '\n')
        print(json.dumps({'index': str(output / 'index.json'),
                          'cases': len(rows), 'passed': sum(row['passed'] for row in rows)}))
    if not all(row['passed'] for row in rows):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help="one case or a list of cases")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--catalog", type=Path, help="older spelling for a case list")
    source.add_argument("--case", type=Path, help="older spelling for one case")
    parser.add_argument("--cell", action="append", default=[],
                        help="run only this exact catalog cell; repeat for a small selection")
    parser.add_argument("--binary", type=Path, default=ROOT / "build/affon")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--baseline", type=Path, help="previous case result or batch directory")
    parser.add_argument("--timing-factor", type=float, default=1.5)
    args = parser.parse_args()
    if bool(args.input) == bool(args.case or args.catalog):
        parser.error("provide one input file or use --case/--catalog")
    if args.input:
        contents = json.loads(args.input.read_text())
        if isinstance(contents, dict) and isinstance(contents.get('cases'), list):
            args.catalog = args.input
        else:
            args.case = args.input
    if args.case and args.cell:
        parser.error("--cell is only used with --catalog")
    if args.timing_factor <= 1:
        parser.error("--timing-factor must exceed 1")
    run(args)


if __name__ == "__main__":
    main()
