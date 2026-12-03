"""Guard the permanent parity layout and its navigable artifact index."""
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[3]
PARITY = ROOT / 'test/parity'


class ParityLayoutTest(unittest.TestCase):
    def test_index_covers_catalogs_and_retained_manifests(self):
        spec = importlib.util.spec_from_file_location('parity_index', PARITY / 'history/index.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        index = module.render()
        self.assertNotIn('Generator', index)
        self.assertEqual(len(module.catalog_rows()), len(list((PARITY / 'history/catalogs').glob('*.json'))))
        for batch, count, complete in module.batch_rows():
            self.assertIn(batch.name, index)
            self.assertLessEqual(complete, count)
            self.assertEqual(count, len(json.loads((batch / 'manifest.json').read_text())['cells']))


if __name__ == '__main__':
    unittest.main()
