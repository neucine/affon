import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    'parity_history', ROOT / 'test/parity/history.py')
history = importlib.util.module_from_spec(spec)
spec.loader.exec_module(history)


class HistoryTest(unittest.TestCase):
    def write_json(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def test_version_one_migrates_with_explicit_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result_path = root / 'run/cpu/f32/add/small/result.json'
            self.write_json(root / 'manifest.json', {
                'suite': 'affon_full_parity_baseline',
                'sources': {'affon': 'abc123', 'compute_core': 'def456',
                            'cyna_local': '987fed'},
                'groups': ['run'],
                'backends': {'cpu': {'catalog_cases': 2}},
            })
            self.write_json(root / 'run/index.json', {
                'schema_version': 1,
                'suite': 'affon_parity_batch',
                'source_catalog_sha256': 'catalog-hash',
                'cases': [{'id': 'cpu/f32/add/small'}],
            })
            self.write_json(result_path, {
                'schema_version': 1,
                'suite': 'affon_parity_case',
                'case': {'id': 'cpu/f32/add/small'},
                'case_sha256': 'case-hash',
                'target': 'cpu-target',
                'measurement': {'iterations': 10, 'samples': 5, 'rounds': 3},
                'timing': {
                    'operator_peer': {'status': 'passed',
                                      'report': {'contract': {'timing_scope':
                                          'host materialization excluded'}}},
                    'program_peer': {'status': 'passed',
                                     'report': {'contract': {'timing_scope':
                                         'host materialization excluded'}}},
                },
                'passed': True,
            })
            os.utime(result_path, ns=(1_700_000_000_000_000_000,
                                      1_700_000_123_000_000_000))
            record = next(history.scan(root))

        self.assertEqual(record['recorded_at'], '2023-11-14T22:15:23Z')
        self.assertEqual(record['provenance']['timestamp_source'], 'filesystem_mtime')
        self.assertEqual(record['provenance']['source_identity'], 'manifest')
        self.assertEqual(record['source']['tensor']['commit'], 'def456')
        self.assertEqual(record['source']['cyna']['commit'], '987fed')
        self.assertEqual(record['catalog_sha256'], 'catalog-hash')
        self.assertEqual(record['timing_protocol'],
                         'device-completion-no-readback-v1')
        self.assertEqual(record['catalog_case_count'], 2)
        self.assertEqual(record['selected_case_count'], 1)
        self.assertEqual(record['selection_mode'], 'filtered')

    def test_version_two_keeps_exact_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result_path = root / 'cpu/f32/add/small/result.json'
            self.write_json(result_path, {
                'schema_version': 2,
                'suite': 'affon_parity_case',
                'recorded_at': '2026-12-04T07:08:09Z',
                'case': {'id': 'cpu/f32/add/small'},
                'case_sha256': 'case-hash',
                'catalog_sha256': 'catalog-hash',
                'catalog_case_count': 10,
                'selected_case_count': 2,
                'selection_mode': 'filtered',
                'timing_protocol': 'device-completion-no-readback-v1',
                'source': {'affon': {'commit': 'abc'},
                           'tensor': {'commit': 'def'},
                           'cyna': {'version': 'cyna test'}},
                'provenance': {'timestamp_source': 'exact',
                               'source_identity': 'exact',
                               'catalog_source': 'runner'},
                'passed': True,
            })
            before = hashlib.sha256(result_path.read_bytes()).hexdigest()
            record = next(history.scan(root))
            after = hashlib.sha256(result_path.read_bytes()).hexdigest()

        self.assertEqual(record['recorded_at'], '2026-12-04T07:08:09Z')
        self.assertEqual(record['selection_mode'], 'filtered')
        self.assertEqual(record['provenance']['source_identity'], 'exact')
        self.assertEqual(record['result_sha256'], before)
        self.assertEqual(before, after)

    def test_unrelated_manifest_sources_are_not_applied(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_json(root / 'manifest.json', {
                'suite': 'affon_full_parity_baseline',
                'sources': {'affon': 'baseline-commit'},
                'groups': ['baseline'],
            })
            result_path = root / 'focused/result.json'
            self.write_json(result_path, {
                'schema_version': 1,
                'suite': 'affon_parity_case',
                'case': {'id': 'cpu/f32/add/small'},
                'passed': True,
            })
            record = next(history.scan(root))

        self.assertEqual(record['provenance']['source_identity'], 'unknown')
        self.assertIsNone(record['source'])

    def test_legacy_complete_catalog_manifest_sets_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cells = [{'id': 'cpu/f32/add/small'},
                     {'id': 'cpu/f32/add/large'}]
            self.write_json(root / 'manifest.json', {
                'suite': 'affon_coverage_batch_run',
                'catalog_sha256': 'catalog-hash',
                'cells': cells,
            })
            result_path = root / 'cpu/f32/add/small/result.json'
            self.write_json(result_path, {
                'schema_version': 1,
                'suite': 'affon_parity_case',
                'case': {'id': 'cpu/f32/add/small'},
                'passed': True,
            })
            record = next(history.scan(root))

        self.assertEqual(record['catalog_case_count'], 2)
        self.assertEqual(record['selected_case_count'], 2)
        self.assertEqual(record['selection_mode'], 'catalog')
        self.assertEqual(record['provenance']['catalog_source'], 'manifest')


if __name__ == '__main__':
    unittest.main()
