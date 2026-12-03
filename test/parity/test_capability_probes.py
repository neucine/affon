import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("capability_probes", ROOT / "test/parity/reference/probe-capabilities.py")
probes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probes)


class CapabilityProbeTest(unittest.TestCase):
    def test_small_catalog_and_independent_formula(self):
        add = {'id': 'cpu/f32/add/small_dense', 'op': 'add',
               'dtype': 'f32', 'shape': [2, 4], 'layout': 'dense'}
        catalog = {'schema_version': 1, 'suite': 'affon_capability_probes',
                   'cases': [add]}
        self.assertEqual(probes.validate_catalog(catalog), [add])
        self.assertEqual(probes.expected(add)[:2], [1.5, 1.75])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            probes.validate_catalog({**catalog, 'cases': [add, add]})

    def test_one_hot_reference_handles_layouts(self):
        one_hot = {'id': 'metal/f32/one_hot/small', 'op': 'one_hot',
                   'dtype': 'f32', 'shape': [1, 2], 'classes': 3}
        self.assertEqual(probes.expected_shape(one_hot), [1, 2, 3])
        self.assertEqual(probes.expected(one_hot), [1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        offset = {**one_hot, 'id': 'metal/f32/one_hot/small/offset_b1_n2_c3'}
        self.assertEqual(probes.expected(offset), [0.0, 1.0, 0.0, 0.0, 0.0, 1.0])


if __name__ == '__main__':
    unittest.main()
