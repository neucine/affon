#!/usr/bin/env python3
"""Build a normalized history index from immutable parity result.json files."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path


def utc_timestamp(nanoseconds):
    return datetime.fromtimestamp(nanoseconds / 1_000_000_000, timezone.utc).isoformat(
        timespec='seconds').replace('+00:00', 'Z')


def load_json(path):
    return json.loads(path.read_text())


def nearest(root, directory, name, cache):
    if directory in cache:
        return cache[directory]
    path = directory
    found = None
    while True:
        candidate = path / name
        if candidate.is_file():
            found = candidate
            break
        if path == root or path.parent == path:
            break
        path = path.parent
    cache[directory] = (found, load_json(found) if found else None)
    return cache[directory]


def manifest_applies(manifest, result_path, root):
    if not manifest:
        return False
    groups = manifest.get('groups')
    if manifest.get('sources') and groups:
        relative = result_path.relative_to(root).as_posix()
        return any(relative == group or relative.startswith(group.rstrip('/') + '/')
                   for group in groups)
    return True


def normalize_manifest_sources(sources):
    if not isinstance(sources, dict):
        return None
    normalized = {}
    affon = sources.get('affon')
    if affon:
        normalized['affon'] = {'commit': affon}
    tensor = sources.get('tensor') or sources.get('compute_core')
    if tensor:
        normalized['tensor'] = {'commit': tensor}
    cyna = sources.get('cyna') or sources.get('cyna_local')
    if cyna:
        normalized['cyna'] = {'commit': cyna}
    extras = {key: value for key, value in sources.items()
              if key not in {'affon', 'tensor', 'compute_core', 'cyna', 'cyna_local'}}
    if extras:
        normalized['recorded_extras'] = extras
    return normalized or None


def timing_protocol(result):
    if result.get('source') and result.get('timing_protocol'):
        return result['timing_protocol'], 'result'
    scopes = []
    for kind in ('operator_peer', 'program_peer'):
        scope = (result.get('timing', {}).get(kind, {}).get('report', {})
                 .get('contract', {}).get('timing_scope'))
        if scope:
            scopes.append(scope.lower())
    if not scopes:
        return None, 'unknown'
    if all('host materialization excluded' in scope for scope in scopes):
        return 'device-completion-no-readback-v1', 'contract'
    if all('materialization' in scope and 'included' in scope for scope in scopes):
        return 'device-completion-with-host-readback-v1', 'contract'
    return 'mixed-or-unknown-timing-v1', 'contract'


def timing_summary(result):
    summary = {}
    for kind in ('operator_peer', 'program_peer'):
        row = result.get('timing', {}).get(kind, {})
        summary[kind] = {
            'status': row.get('status'),
            'affon_median_ms': row.get('affon_median_ms'),
            'peer_median_ms': row.get('peer_median_ms'),
            'ratio': row.get('ratio'),
        }
    return summary


def history_record(root, path, indexes, manifests):
    raw = path.read_bytes()
    result = json.loads(raw)
    if result.get('suite') != 'affon_parity_case':
        raise ValueError(f'{path}: not an Affon parity case result')
    relative = path.relative_to(root)
    exact_timestamp = result.get('recorded_at')
    if exact_timestamp:
        recorded_at = exact_timestamp
        timestamp_source = result.get('provenance', {}).get('timestamp_source', 'exact')
    else:
        recorded_at = utc_timestamp(path.stat().st_mtime_ns)
        timestamp_source = 'filesystem_mtime'

    index_path, index = nearest(root, path.parent, 'index.json', indexes)
    manifest_path, manifest = nearest(root, path.parent, 'manifest.json', manifests)
    if not manifest_applies(manifest, path, root):
        manifest_path, manifest = None, None

    catalog_sha256 = result.get('catalog_sha256')
    catalog_case_count = result.get('catalog_case_count')
    selected_case_count = result.get('selected_case_count')
    selection_mode = result.get('selection_mode')
    catalog_source = result.get('provenance', {}).get('catalog_source')
    if catalog_sha256 is None and index:
        catalog_sha256 = (index.get('catalog_sha256') or
                          index.get('source_catalog_sha256'))
        selected_case_count = len(index.get('cases', []))
        catalog_source = 'index'
    if catalog_sha256 is None and manifest:
        catalog_sha256 = (manifest.get('catalog_sha256') or
                          manifest.get('source_catalog_sha256'))
        if isinstance(manifest.get('cells'), list):
            catalog_case_count = len(manifest['cells'])
        catalog_source = 'manifest'
    if catalog_case_count is None and index and index.get('catalog_case_count') is not None:
        catalog_case_count = index['catalog_case_count']
    if catalog_case_count is None and manifest:
        backend = result.get('case', {}).get('id', '').split('/', 1)[0]
        backend_record = manifest.get('backends', {}).get(backend, {})
        catalog_case_count = backend_record.get('catalog_cases')
    if isinstance(manifest.get('cells') if manifest else None, list):
        if '_case_ids' not in manifest:
            manifest['_case_ids'] = {cell.get('id') for cell in manifest['cells']}
        if result.get('case', {}).get('id') in manifest['_case_ids']:
            catalog_case_count = len(manifest['cells'])
            selected_case_count = len(manifest['cells'])
            selection_mode = 'catalog'
            catalog_source = 'manifest'
    if selected_case_count is None and index:
        selected_case_count = index.get('selected_case_count', len(index.get('cases', [])))
    if selection_mode is None and catalog_case_count is not None and selected_case_count is not None:
        selection_mode = 'catalog' if catalog_case_count == selected_case_count else 'filtered'
    selection_mode = selection_mode or 'unknown'
    catalog_source = catalog_source or 'unknown'

    source = result.get('source')
    if source:
        source_identity = result.get('provenance', {}).get('source_identity', 'exact')
        source_source = 'result'
    else:
        source = normalize_manifest_sources(manifest.get('sources')) if manifest else None
        source_identity = 'manifest' if source else 'unknown'
        source_source = 'manifest' if source else 'unknown'

    protocol, protocol_source = timing_protocol(result)
    return {
        'schema_version': 1,
        'suite': 'affon_parity_history_record',
        'result_path': relative.as_posix(),
        'result_sha256': hashlib.sha256(raw).hexdigest(),
        'result_schema_version': result.get('schema_version'),
        'recorded_at': recorded_at,
        'case': {
            'id': result.get('case', {}).get('id'),
            'sha256': result.get('case_sha256'),
        },
        'target': result.get('target'),
        'passed': result.get('passed'),
        'catalog_sha256': catalog_sha256,
        'catalog_case_count': catalog_case_count,
        'selected_case_count': selected_case_count,
        'selection_mode': selection_mode,
        'measurement': result.get('measurement'),
        'timing_protocol': protocol,
        'timing_scopes': result.get('timing_scopes', {}),
        'timing': timing_summary(result),
        'source': source,
        'provenance': {
            'timestamp_source': timestamp_source,
            'source_identity': source_identity,
            'source_record': source_source,
            'catalog_source': catalog_source,
            'timing_protocol_source': protocol_source,
            'index_path': index_path.relative_to(root).as_posix() if index_path else None,
            'manifest_path': manifest_path.relative_to(root).as_posix() if manifest_path else None,
            'result_binary_sha256': result.get('binary_sha256'),
        },
    }


def scan(root):
    indexes = {}
    manifests = {}
    for path in root.rglob('result.json'):
        yield history_record(root, path, indexes, manifests)


def scan_batch(task):
    root, paths = task
    root = Path(root)
    indexes = {}
    manifests = {}
    return [history_record(root, Path(path), indexes, manifests) for path in paths]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence_root', type=Path)
    parser.add_argument('--output', type=Path, required=True,
                        help='normalized JSONL path, outside the raw evidence')
    parser.add_argument('--jobs', type=int, default=min(8, os.cpu_count() or 1),
                        help='parallel result readers (default: up to 8)')
    args = parser.parse_args()
    root = args.evidence_root.resolve()
    output = args.output.resolve()
    if not root.is_dir():
        parser.error(f'evidence root is not a directory: {root}')
    if output == root or root in output.parents:
        parser.error('write the normalized history outside the raw evidence root')
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {
        'records': 0,
        'passed': 0,
        'timestamp_sources': {'exact': 0, 'filesystem_mtime': 0, 'unknown': 0},
        'source_identities': {'exact': 0, 'manifest': 0, 'partial': 0, 'unknown': 0},
    }
    temporary = output.with_name(output.name + '.tmp')
    paths = [str(path) for path in root.rglob('result.json')]
    batch_size = 100
    tasks = [(str(root), paths[index:index + batch_size])
             for index in range(0, len(paths), batch_size)]
    with temporary.open('w') as stream:
        if args.jobs == 1:
            batches = map(scan_batch, tasks)
            executor = None
        else:
            executor = ProcessPoolExecutor(max_workers=args.jobs)
            batches = executor.map(scan_batch, tasks)
        try:
            for batch in batches:
                for record in batch:
                    stream.write(json.dumps(record, sort_keys=True) + '\n')
                    counts['records'] += 1
                    counts['passed'] += record['passed'] is True
                    timestamp_source = record['provenance']['timestamp_source']
                    source_identity = record['provenance']['source_identity']
                    counts['timestamp_sources'][timestamp_source] = (
                        counts['timestamp_sources'].get(timestamp_source, 0) + 1)
                    counts['source_identities'][source_identity] = (
                        counts['source_identities'].get(source_identity, 0) + 1)
        finally:
            if executor:
                executor.shutdown(cancel_futures=True)
    if not counts['records']:
        temporary.unlink()
        parser.error(f'no result.json files found under {root}')
    os.replace(temporary, output)
    print(json.dumps({
        'output': str(output),
        'records': counts['records'],
        'passed': counts['passed'],
        'timestamp_sources': counts['timestamp_sources'],
        'source_identities': counts['source_identities'],
    }))


if __name__ == '__main__':
    main()
