#!/usr/bin/env python3
"""Check parity for one case or a case list and record peer timings."""
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
import platform
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from case import contract_hash, normalize

# v2 warms the peer to a steady device clock before each measured round and
# records the per-round peer spread, because the PyTorch baseline is not a fixed
# number on a shared accelerator. Results under v1 are not timing-comparable
# with v2; the report keys movement on the protocol so the two never mix.
TIMING_PROTOCOL = 'device-completion-no-readback-v2'


@dataclass(frozen=True)
class Selection:
    catalog: dict
    cases: list
    catalog_sha256: str
    catalog_case_count: int
    selected_case_count: int
    mode: str


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')


def _git(path, *args, text=True):
    result = subprocess.run(['git', '-C', str(path), *args], check=False,
                            capture_output=True, text=text)
    return result.returncode, result.stdout


def source_checkout(path, version=None):
    path = Path(path)
    record = {'version': version, 'commit': None, 'dirty': None,
              'patch_sha256': None, 'error': None}
    if not path.exists():
        record['error'] = f'checkout not found: {path}'
        return record
    code, commit = _git(path, 'rev-parse', 'HEAD')
    if code:
        record['error'] = f'not a Git checkout: {path}'
        return record
    record['commit'] = commit.strip()
    code, status = _git(path, 'status', '--porcelain=v1', '--untracked-files=normal')
    if code:
        record['error'] = f'unable to inspect worktree: {path}'
        return record
    record['dirty'] = bool(status.strip())
    if record['dirty']:
        code, patch = _git(path, 'diff', '--binary', '--no-ext-diff', 'HEAD', '--')
        if code:
            record['error'] = f'unable to hash worktree changes: {path}'
        else:
            digest = hashlib.sha256()
            digest.update(commit.encode())
            digest.update(b'\0')
            digest.update(patch.encode())
            digest.update(b'\0')
            digest.update(status.encode())
            record['patch_sha256'] = digest.hexdigest()
    return record


def _manifest_metadata():
    candidates = [ROOT / 'cyna.toml', ROOT / 'cyna.macos.toml',
                  ROOT / 'cyna.linux.toml', ROOT / 'cyna.windows.toml']
    for path in candidates:
        if not path.is_file():
            continue
        try:
            manifest = tomllib.loads(path.read_text())
        except (OSError, tomllib.TOMLDecodeError):
            continue
        tensor = manifest.get('dependencies', {}).get('tensor', {})
        tensor_path = tensor.get('path')
        if tensor_path:
            return {
                'affon_version': manifest.get('version'),
                'tensor_path': (ROOT / tensor_path).resolve(),
                'tensor_version': tensor.get('version'),
            }
    return {'affon_version': None, 'tensor_path': ROOT.parent / 'tensor',
            'tensor_version': None}


def _compiler_record():
    configured = os.environ.get('CYNA_BIN', 'cyna')
    executable = shutil.which(configured)
    record = {'version': None, 'executable_sha256': None, 'commit': None,
              'dirty': None, 'patch_sha256': None, 'error': None}
    if not executable:
        record['error'] = f'Cyna compiler not found: {configured}'
        return record
    result = subprocess.run([executable, 'version'], check=False,
                            capture_output=True, text=True)
    if result.returncode:
        record['error'] = (result.stderr or result.stdout or
                           f'{executable} version failed').strip()
        return record
    record['version'] = (result.stdout.strip() or result.stderr.strip()) or None
    try:
        record['executable_sha256'] = hashlib.sha256(Path(executable).read_bytes()).hexdigest()
    except OSError as error:
        record['error'] = f'unable to hash compiler: {error}'
    source_root = os.environ.get('CYNA_SOURCE_ROOT')
    if source_root:
        checkout = source_checkout(source_root, record['version'])
        for key in ('commit', 'dirty', 'patch_sha256'):
            record[key] = checkout[key]
        if checkout['error']:
            record['source_error'] = checkout['error']
    return record


def capture_source_identity():
    metadata = _manifest_metadata()
    return {
        'affon': source_checkout(ROOT, metadata['affon_version']),
        'tensor': source_checkout(metadata['tensor_path'], metadata['tensor_version']),
        'cyna': _compiler_record(),
    }


def source_identity_is_exact(source):
    affon = source.get('affon', {})
    tensor = source.get('tensor', {})
    cyna = source.get('cyna', {})
    return (affon.get('commit') is not None and tensor.get('commit') is not None and
            affon.get('dirty') is False and tensor.get('dirty') is False and
            cyna.get('version') is not None and cyna.get('executable_sha256') is not None)


def timing_scopes(result):
    scopes = {}
    for kind in ('operator_peer', 'program_peer'):
        row = result.get('timing', {}).get(kind, {})
        scope = row.get('report', {}).get('contract', {}).get('timing_scope')
        if scope:
            scopes[kind] = scope
    return scopes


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
        mode = 'single'
    else:
        source_bytes = args.catalog.read_bytes()
        catalog = json.loads(source_bytes)
        mode = 'filtered' if args.cell else 'catalog'
    cases = probes.validate_catalog(catalog)
    catalog_count = len(cases)
    selected = set(args.cell or ())
    if selected:
        missing = selected - {case["id"] for case in cases}
        if missing:
            raise ValueError(f"cases absent from input: {sorted(missing)}")
        cases = [case for case in cases if case["id"] in selected]
    selected_catalog = {**catalog, "cases": cases}
    return Selection(catalog=selected_catalog, cases=cases,
                     catalog_sha256=hashlib.sha256(source_bytes).hexdigest(),
                     catalog_case_count=catalog_count,
                     selected_case_count=len(cases), mode=mode)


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


def run_one(args, case, output, baseline=None, selection=None, source=None):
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
    result = {'schema_version': 2, 'suite': 'affon_parity_case',
              'recorded_at': utc_now(), 'case': case,
              'case_sha256': contract_hash(case), 'target': target,
              'binary_sha256': probe['binary_sha256'], 'peer_engine': 'pytorch',
              'peer_version': torch.__version__,
              'measurement': {'iterations': args.iterations, 'samples': args.samples,
                              'rounds': args.rounds},
              'catalog_sha256': selection.catalog_sha256,
              'catalog_case_count': selection.catalog_case_count,
              'selected_case_count': selection.selected_case_count,
              'selection_mode': selection.mode,
              'timing_protocol': TIMING_PROTOCOL,
              'source': source,
              'provenance': {
                  'timestamp_source': 'exact',
                  'source_identity': ('exact' if source_identity_is_exact(source)
                                      else 'partial'),
                  'catalog_source': 'runner',
                  'timing_protocol_source': 'report',
              },
              'numerical': numerical, 'timing': {}}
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
                    'ratio': report['ratio_of_medians'],
                    'peer_stability': report.get('peer_stability'),
                    'device_state': report.get('device_state'),
                    'report': report}
            except Exception as error:
                result['timing'][kind] = {'status': 'error',
                                          'error': f'{type(error).__name__}: {error}'}
    else:
        result['timing'] = {kind: {'status': 'skipped', 'reason': 'numerical check failed'}
                            for kind in ('operator_peer', 'program_peer')}
    result['passed'] = (numerical['status'] == 'correct' and
                        all(row['status'] == 'passed' for row in result['timing'].values()))
    result['timing_scopes'] = timing_scopes(result)
    if baseline:
        base = baseline / 'result.json' if baseline.is_dir() else baseline
        result['comparison'] = compare_one(json.loads(base.read_text()), result,
                                           args.timing_factor)
    (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    operator = result['timing']['operator_peer']
    stability = (operator.get('peer_stability') or {}).get('verdict')
    print(json.dumps({'case': case['id'], 'passed': result['passed'],
                      'numerical': numerical['status'],
                      'operator_peer': operator['status'],
                      'operator_ratio': operator.get('ratio'),
                      'peer_stability': stability,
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
    selection = selected_cases(args, probes)
    cases = selection.cases
    if not cases:
        raise ValueError('empty case selection')
    source = capture_source_identity()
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
        result = run_one(args, case, destination, baseline, selection, source)
        rows.append({'id': case['id'], 'passed': result['passed'],
                     'result': str((destination / 'result.json').relative_to(output))})
    if args.catalog:
        index = {'schema_version': 2, 'suite': 'affon_parity_batch',
                 'catalog_sha256': selection.catalog_sha256,
                 'catalog_case_count': selection.catalog_case_count,
                 'selected_case_count': selection.selected_case_count,
                 'selection_mode': selection.mode,
                 'timing_protocol': TIMING_PROTOCOL,
                 'source': source, 'cases': rows}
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
