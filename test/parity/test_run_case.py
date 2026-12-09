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
    def case_file(self, device):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / 'case.json'
        path.write_text(json.dumps({'id': f'{device}/f32/add/small_dense',
                                    'op': 'add', 'dtype': 'f32',
                                    'shape': [2, 4], 'layout': 'dense'}))
        return path

    def test_one_case_is_a_validated_catalog_without_a_generator(self):
        probes = runner.load('probe_for_test', 'probe-capabilities.py')
        path = self.case_file('metal')
        args = SimpleNamespace(case=path, catalog=None, cell=[])
        selection = runner.selected_cases(args, probes)
        self.assertEqual(len(selection.cases), 1)
        self.assertEqual(selection.cases[0]['id'], 'metal/f32/add/small_dense')
        self.assertEqual(selection.catalog['cases'], selection.cases)
        self.assertEqual(selection.mode, 'single')
        self.assertEqual(selection.catalog_case_count, 1)
        self.assertEqual(selection.selected_case_count, 1)
        self.assertEqual(len(selection.catalog_sha256), 64)

    def test_catalog_filter_records_full_and_selected_counts(self):
        probes = runner.load('probe_for_test', 'probe-capabilities.py')
        case = json.loads(self.case_file('cpu').read_text())
        second = {**case, 'id': 'cpu/f32/add/second_dense'}
        with tempfile.TemporaryDirectory() as directory:
            catalog = Path(directory) / 'catalog.json'
            catalog.write_text(json.dumps({'schema_version': 1, 'suite': 'affon_capability_probes',
                                           'cases': [case, second]}))
            selection = runner.selected_cases(
                SimpleNamespace(case=None, catalog=catalog, cell=[case['id']]), probes)
        self.assertEqual(selection.mode, 'filtered')
        self.assertEqual(selection.catalog_case_count, 2)
        self.assertEqual(selection.selected_case_count, 1)

    def test_case_file_rejects_a_list_and_catalog_filter_rejects_missing_id(self):
        probes = runner.load('probe_for_test', 'probe-capabilities.py')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'case.json'
            path.write_text(json.dumps([{'id': 'metal/f32/add/small_dense'}]))
            with self.assertRaisesRegex(ValueError, 'one JSON object'):
                runner.selected_cases(SimpleNamespace(case=path, catalog=None, cell=[]), probes)
            catalog = Path(directory) / 'catalog.json'
            catalog.write_text(json.dumps({'schema_version': 1, 'suite': 'affon_capability_probes',
                                           'cases': [json.loads(self.case_file('metal').read_text())]}))
            with self.assertRaisesRegex(ValueError, 'absent from input'):
                runner.selected_cases(SimpleNamespace(case=None, catalog=catalog, cell=['metal/f32/nope/small']), probes)

    def test_run_saves_peer_samples_and_compares_a_prior_run(self):
        probes = runner.load('probe_for_test', 'probe-capabilities.py')
        case = self.case_file('metal')
        cell = 'metal/f32/add/small_dense'
        def measure(binary, selected, iterations, samples, rounds, target, kind):
            return {'cell_id': cell, 'kind': kind,
                    'correctness': {'passed': True, 'max_abs_error': 0, 'tolerance': 0.001},
                    'affon_samples_ms': [1.0, 1.1, 1.2],
                    'peer_samples_ms': [0.9, 1.0, 1.1], 'ratio_of_medians': 1.1}

        def load(name, path):
            if path == 'probe-capabilities.py':
                return probes
            return SimpleNamespace(one=measure)

        def subprocess_run(command, check, **kwargs):
            if 'probe-capabilities.py' in str(command[1]):
                catalog = json.loads(Path(command[command.index('--catalog') + 1]).read_text())
                Path(command[command.index('--output') + 1]).write_text(json.dumps({
                    'binary_sha256': 'a' * 64, 'catalog_sha256': 'b' * 64,
                    'cases': [{'id': catalog['cases'][0]['id'], 'status': 'correct',
                               'maximum_error': 0, 'tolerance': 0.001}]}))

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
                    patch.object(runner, 'capture_source_identity', return_value={
                        'affon': {'commit': 'a' * 40, 'dirty': False},
                        'tensor': {'commit': 'b' * 40, 'dirty': False},
                        'cyna': {'version': 'cyna test', 'executable_sha256': 'c' * 64},
                    }), \
                    patch.object(runner, 'target_for', return_value='same-target'), \
                    patch.object(runner.subprocess, 'run', side_effect=subprocess_run):
                runner.run(args(base / 'first'))
                runner.run(args(base / 'second', base / 'first'))
            result = json.loads((base / 'second/result.json').read_text())
            self.assertEqual(result['schema_version'], 2)
            self.assertTrue(result['recorded_at'].endswith('Z'))
            self.assertEqual(result['selection_mode'], 'single')
            self.assertEqual(result['catalog_case_count'], 1)
            self.assertEqual(result['selected_case_count'], 1)
            self.assertEqual(result['timing_protocol'],
                             runner.TIMING_PROTOCOL)
            self.assertEqual(result['provenance']['timestamp_source'], 'exact')
            self.assertEqual(result['provenance']['source_identity'], 'exact')
            self.assertEqual(result['peer_version'], '2.0')
            self.assertEqual(result['timing']['operator_peer']['ratio'], 1.1)
            self.assertEqual(result['timing']['operator_peer']['report']['affon_samples_ms'], [1.0, 1.1, 1.2])
            self.assertTrue(result['comparison']['comparable'])
            self.assertFalse(result['comparison']['timing']['operator_peer']['suspect'])
            self.assertEqual([p.name for p in (base / 'second').iterdir()], ['result.json'])

    def test_numerical_failure_skips_timing_and_saves_result(self):
        probes = runner.load('probe_for_test', 'probe-capabilities.py')
        case = self.case_file('cpu')
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            binary = base / 'affon'
            binary.write_bytes(b'binary')
            args = SimpleNamespace(case=case, catalog=None, cell=[], binary=binary,
                                   output_dir=base / 'failed', iterations=2, samples=3,
                                   rounds=2, baseline=None, timing_factor=1.5)

            def subprocess_run(command, check, **kwargs):
                Path(command[command.index('--output') + 1]).write_text(json.dumps({
                    'binary_sha256': 'a' * 64,
                    'cases': [{'id': 'cpu/f32/add/small_dense', 'status': 'incorrect'}]}))

            def load(name, path):
                if path == 'probe-capabilities.py':
                    return probes
                self.fail('timing peer was loaded after numerical failure')

            with patch.dict('sys.modules', {'torch': SimpleNamespace(__version__='2.0')}), \
                    patch.object(runner, 'load', side_effect=load), \
                    patch.object(runner, 'capture_source_identity', return_value={}), \
                    patch.object(runner, 'target_for', return_value='same-target'), \
                    patch.object(runner.subprocess, 'run', side_effect=subprocess_run):
                with self.assertRaises(SystemExit) as stopped:
                    runner.run(args)
            self.assertEqual(stopped.exception.code, 1)
            result = json.loads((base / 'failed/result.json').read_text())
            self.assertFalse(result['passed'])
            self.assertEqual(result['timing']['operator_peer']['status'], 'skipped')

    def test_catalog_uses_one_result_per_case_and_continues_after_failure(self):
        case = json.loads((self.case_file('cpu')).read_text())
        second = {**case, 'id': 'cpu/f32/add/second_dense'}
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            catalog = base / 'catalog.json'
            catalog.write_text(json.dumps({'schema_version': 1,
                                           'suite': 'affon_capability_probes',
                                           'cases': [case, second]}))
            binary = base / 'affon'
            binary.write_bytes(b'binary')
            args = SimpleNamespace(case=None, catalog=catalog, cell=[], binary=binary,
                                   output_dir=base / 'batch', iterations=2, samples=3,
                                   rounds=2, baseline=None, timing_factor=1.5)
            def fake_run(args, selected, destination, baseline, selection, source):
                result = {'passed': selected['id'] == case['id']}
                (destination / 'result.json').write_text(json.dumps(result))
                return result
            with patch.object(runner, 'capture_source_identity', return_value={}), \
                    patch.object(runner, 'run_one', side_effect=fake_run) as calls:
                with self.assertRaises(SystemExit) as stopped:
                    runner.run(args)
            self.assertEqual(stopped.exception.code, 1)
            index = json.loads((base / 'batch/index.json').read_text())
            self.assertEqual(index['schema_version'], 2)
            self.assertEqual(index['catalog_case_count'], 2)
            self.assertEqual(index['selected_case_count'], 2)
            self.assertEqual(index['selection_mode'], 'catalog')
            self.assertEqual(len(index['cases']), 2)
            self.assertEqual(index['cases'][0]['result'],
                             'cpu/f32/add/small_dense/result.json')
            self.assertEqual(index['cases'][1]['passed'], False)
            self.assertEqual(calls.call_count, 2)
            self.assertEqual(sorted(p.name for p in (base / 'batch').iterdir()),
                             ['cpu', 'index.json'])

    def test_changed_peer_version_prevents_timing_comparison(self):
        previous = {'case_sha256': 'same', 'target': 'host', 'peer_engine': 'pytorch',
                    'peer_version': '2.0', 'measurement': {}, 'passed': True,
                    'timing': {'operator_peer': {'status': 'passed', 'ratio': 1.0},
                               'program_peer': {'status': 'passed', 'ratio': 1.0}}}
        current = {**previous, 'peer_version': '2.1'}
        comparison = runner.compare_one(previous, current, 1.5)
        self.assertFalse(comparison['comparable'])
        self.assertEqual(comparison['mismatched'], ['peer_version'])
        self.assertEqual(comparison['timing'], {})
        current = {**previous, 'timing': {
            **previous['timing'],
            'operator_peer': {'status': 'passed', 'ratio': 1.0,
                              'report': {'contract': {'timing_scope': 'changed'}}}}}
        comparison = runner.compare_one(previous, current, 1.5)
        self.assertEqual(comparison['mismatched'], ['operator_peer_contract'])


class PeerStabilityTest(unittest.TestCase):
    def case_file(self, device):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / 'case.json'
        path.write_text(json.dumps({'id': f'{device}/f32/add/small_dense',
                                    'op': 'add', 'dtype': 'f32',
                                    'shape': [2, 4], 'layout': 'dense'}))
        return path

    def benchmark(self):
        path = ROOT / 'test/parity/reference/benchmark-cells-pytorch.py'
        spec = importlib.util.spec_from_file_location('peer_stability_bench', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_spread_thresholds_map_to_verdicts(self):
        bench = self.benchmark()
        # Per-round ratio of Affon median to peer median; spread is max/min.
        def rows(ratios):
            return [{'affon_samples_ms': [r * 0.01], 'peer_samples_ms': [0.01]}
                    for r in ratios]
        self.assertEqual(bench.peer_stability(rows([1.0, 1.0, 1.0]))['verdict'], 'stable')
        self.assertEqual(bench.peer_stability(rows([1.0, 1.25]))['verdict'], 'stable')
        self.assertEqual(bench.peer_stability(rows([1.0, 1.5]))['verdict'], 'marginal')
        self.assertEqual(bench.peer_stability(rows([1.0, 3.6]))['verdict'], 'unstable')
        self.assertEqual(bench.peer_stability(rows([1.0]))['verdict'], 'insufficient')
        self.assertIsNone(bench.peer_stability(rows([1.0]))['spread_factor'])
        self.assertEqual([round(value, 6) for value in
                          bench.peer_stability(rows([1.0, 3.6]))['round_ratios']], [1.0, 3.6])

    def test_run_one_records_stability_and_bumps_protocol(self):
        self.assertEqual(runner.TIMING_PROTOCOL, 'device-completion-no-readback-v2')
        probes = runner.load('probe_for_test', 'probe-capabilities.py')
        case = self.case_file('metal')
        cell = 'metal/f32/add/small_dense'
        stability = {'round_ratios': [1.1, 1.2], 'spread_factor': 1.09, 'verdict': 'stable'}

        def measure(binary, selected, iterations, samples, rounds, target, kind):
            return {'cell_id': cell, 'kind': kind,
                    'correctness': {'passed': True, 'max_abs_error': 0, 'tolerance': 0.001},
                    'affon_samples_ms': [1.0, 1.1], 'peer_samples_ms': [0.9, 1.0],
                    'ratio_of_medians': 1.1, 'peer_stability': stability, 'device_state': None}

        def load(name, path):
            if path == 'probe-capabilities.py':
                return probes
            return SimpleNamespace(one=measure)

        def subprocess_run(command, check, **kwargs):
            if 'probe-capabilities.py' in str(command[1]):
                catalog = json.loads(Path(command[command.index('--catalog') + 1]).read_text())
                Path(command[command.index('--output') + 1]).write_text(json.dumps({
                    'binary_sha256': 'a' * 64, 'catalog_sha256': 'b' * 64,
                    'cases': [{'id': catalog['cases'][0]['id'], 'status': 'correct',
                               'maximum_error': 0, 'tolerance': 0.001}]}))

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            binary = base / 'affon'
            binary.write_bytes(b'binary')
            args = SimpleNamespace(case=case, catalog=None, cell=[], binary=binary,
                                   output_dir=base / 'out', iterations=10, samples=3,
                                   rounds=2, baseline=None, timing_factor=1.5)
            with patch.dict('sys.modules', {'torch': SimpleNamespace(__version__='2.0')}), \
                    patch.object(runner, 'load', side_effect=load), \
                    patch.object(runner, 'capture_source_identity', return_value={
                        'affon': {'commit': 'a' * 40, 'dirty': False},
                        'tensor': {'commit': 'b' * 40, 'dirty': False},
                        'cyna': {'version': 'cyna test', 'executable_sha256': 'c' * 64},
                    }), \
                    patch.object(runner, 'target_for', return_value='same-target'), \
                    patch.object(runner.subprocess, 'run', side_effect=subprocess_run):
                runner.run(args)
            result = json.loads((base / 'out/result.json').read_text())
            self.assertEqual(result['timing']['operator_peer']['peer_stability'], stability)
            self.assertIsNone(result['timing']['operator_peer']['device_state'])
            self.assertEqual(result['timing_protocol'], 'device-completion-no-readback-v2')


if __name__ == '__main__':
    unittest.main()
