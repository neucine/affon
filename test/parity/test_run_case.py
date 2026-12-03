import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('parity_run', ROOT / 'test/parity/run.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class RunCaseTest(unittest.TestCase):
    def test_one_case_is_a_validated_catalog_without_a_generator(self):
        probes = runner.load('probe_for_test', 'probe-capabilities.py')
        path = ROOT / 'test/parity/cases/metal-add-small.json'
        args = SimpleNamespace(case=path, catalog=None, cell=[])
        catalog, cases, source_hash = runner.selected_cases(args, probes)
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0]['id'], 'metal/f32/add/small_dense')
        self.assertEqual(catalog['cases'], cases)
        self.assertEqual(len(source_hash), 64)

    def test_case_file_rejects_a_list_and_catalog_filter_rejects_missing_id(self):
        probes = runner.load('probe_for_test', 'probe-capabilities.py')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'case.json'
            path.write_text(json.dumps([{'id': 'metal/f32/add/small_dense'}]))
            with self.assertRaisesRegex(ValueError, 'one JSON object'):
                runner.selected_cases(SimpleNamespace(case=path, catalog=None, cell=[]), probes)
            catalog = ROOT / 'test/parity/catalogs/metal-regression-smoke.json'
            with self.assertRaisesRegex(ValueError, 'absent from input'):
                runner.selected_cases(SimpleNamespace(case=None, catalog=catalog, cell=['metal/f32/nope/small']), probes)

    def test_run_saves_peer_samples_and_compares_a_prior_run(self):
        probes = runner.load('probe_for_test', 'probe-capabilities.py')
        case = ROOT / 'test/parity/cases/metal-add-small.json'
        cell = 'metal/f32/add/small_dense'
        imported = SimpleNamespace(
            import_probe=lambda path, ids: {cell: {'probe_contract': {}, 'peer_context': {}}},
            import_benchmark=lambda path, outcomes: None)

        def measure(binary, selected, iterations, samples, rounds, target, kind):
            return {'correctness': {'passed': True, 'max_abs_error': 0, 'tolerance': 0.001},
                    'affon_samples_ms': [1.0, 1.1, 1.2],
                    'peer_samples_ms': [0.9, 1.0, 1.1], 'ratio_of_medians': 1.1}

        def load(name, path):
            if path == 'probe-capabilities.py':
                return probes
            if path == 'import-coverage-evidence.py':
                return imported
            return SimpleNamespace(one=measure)

        def subprocess_run(command, check):
            if 'probe-capabilities.py' in str(command[1]):
                catalog = json.loads(Path(command[command.index('--catalog') + 1]).read_text())
                Path(command[command.index('--output') + 1]).write_text(json.dumps({
                    'binary_sha256': 'a' * 64, 'catalog_sha256': 'b' * 64,
                    'cases': [{'id': catalog['cases'][0]['id'], 'status': 'correct',
                               'maximum_error': 0, 'tolerance': 0.001}]}))
            else:
                Path(command[command.index('--output') + 1]).write_text('# Report\n')

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            binary = base / 'affon'
            binary.write_bytes(b'binary')
            def args(output, baseline=None):
                return SimpleNamespace(case=case, catalog=None, cell=[], binary=binary,
                                       output_dir=output, iterations=10, samples=3,
                                       rounds=2, baseline=baseline, timing_factor=1.5)
            with patch.dict('sys.modules', {'torch': SimpleNamespace(__version__='2.0')}), \
                    patch.object(runner, 'load', side_effect=load), \
                    patch.object(runner, 'target_for', return_value='same-target'), \
                    patch.object(runner.subprocess, 'run', side_effect=subprocess_run):
                runner.run(args(base / 'first'))
                runner.run(args(base / 'second', base / 'first'))
            result = json.loads((base / 'second/manifest.json').read_text())
            self.assertEqual(result['peer_version'], '2.0')
            self.assertEqual(result['cells'][0]['operator_peer_ratio'], 1.1)
            self.assertEqual(json.loads((base / 'second/operator_peer/metal__f32__add__small_dense.json').read_text())['affon_samples_ms'], [1.0, 1.1, 1.2])
            self.assertEqual(json.loads((base / 'second/regression.json').read_text())['timing_suspects'], 0)


if __name__ == '__main__':
    unittest.main()
