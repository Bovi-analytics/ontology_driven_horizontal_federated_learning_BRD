"""
test_phase1.py - Phase 1 validation tests

Covers the configurable seams added in Phase 1:
  - fl_config.from_env()                        env-var loading, defaults, type coercion
  - fl_config.load_global_categories(pkl_path)  custom pkl path routing
  - FLClient(output_dir=...)                    lab_dir resolved from override
  - create_clients(output_dir_base=...)         per-lab dirs built from base
  - build_features_for_lab(output_dir=...)      signature and default
  - build_graph(output_dir=...)                 signature and default

No network calls, no real training - all I/O is in tempdir or patched out.
"""

import inspect
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_categories_pkl(directory, countries=None, pathogens=None,
                           tests=None, breeds=None, samples=None):
    """Write a minimal categorical_classes.pkl to directory."""
    cats = {
        'country_classes':  countries or ['Belgium', 'France'],
        'pathogen_classes': pathogens or ['BRSV', 'BCoV'],
        'test_classes':     tests     or ['ELISA'],
        'breed_classes':    breeds    or ['Holstein'],
        'sample_classes':   samples   or ['Nasal'],
    }
    path = Path(directory) / 'categorical_classes.pkl'
    with open(path, 'wb') as f:
        pickle.dump(cats, f)
    return path, cats


def _write_lab_arrays(directory, n_train=20, n_val=5, feat_dim=39):
    """Write the minimum numpy arrays needed for create_clients to accept a lab."""
    d = Path(directory)
    np.save(d / 'X_train.npy', np.zeros((n_train, feat_dim), dtype=np.float32))
    np.save(d / 'X_val.npy',   np.zeros((n_val,   feat_dim), dtype=np.float32))
    np.save(d / 'y_train.npy', np.zeros(n_train, dtype=np.float32))
    np.save(d / 'y_val.npy',   np.zeros(n_val,   dtype=np.float32))


# ---------------------------------------------------------------------------
# Test from_env()
# ---------------------------------------------------------------------------

class TestFromEnv(unittest.TestCase):

    _ENV_KEYS = [
        'LAB_ID', 'POD_URL', 'ONTOLOGY_URL', 'FL_SERVER_URL',
        'OUTPUT_DIR', 'LOCAL_EPOCHS', 'POLL_INTERVAL',
    ]

    def setUp(self):
        for k in self._ENV_KEYS:
            os.environ.pop(k, None)

    tearDown = setUp

    def _cfg(self):
        from fl_config import from_env
        return from_env()

    def test_defaults_use_localhost(self):
        cfg = self._cfg()
        self.assertEqual(cfg['lab_id'], 1)
        self.assertIn('localhost:3001', cfg['pod_url'])
        self.assertIn('localhost:3001', cfg['ontology_url'])
        self.assertIn('localhost:7071', cfg['fl_server_url'])

    def test_defaults_hyperparameters(self):
        cfg = self._cfg()
        self.assertEqual(cfg['local_epochs'], 10)
        self.assertEqual(cfg['poll_interval'], 300)

    def test_lab_id_customises_default_pod_url(self):
        os.environ['LAB_ID'] = '4'
        cfg = self._cfg()
        self.assertEqual(cfg['lab_id'], 4)
        self.assertIn('3004', cfg['pod_url'])
        self.assertIn('Lab4', cfg['pod_url'])

    def test_explicit_pod_url_overrides_default(self):
        os.environ['POD_URL'] = 'http://css:3000/mylab/data.ttl'
        self.assertEqual(self._cfg()['pod_url'], 'http://css:3000/mylab/data.ttl')

    def test_fl_server_url_override(self):
        os.environ['FL_SERVER_URL'] = 'https://prod.azurewebsites.net/api/fl_server'
        self.assertIn('prod', self._cfg()['fl_server_url'])

    def test_local_epochs_coerced_to_int(self):
        os.environ['LOCAL_EPOCHS'] = '5'
        self.assertIsInstance(self._cfg()['local_epochs'], int)
        self.assertEqual(self._cfg()['local_epochs'], 5)

    def test_custom_output_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.environ['OUTPUT_DIR'] = str(Path(tmp) / 'lab1')
            cfg = self._cfg()
            self.assertEqual(cfg['output_dir'], Path(tmp) / 'lab1')

    def test_global_output_dir_derived_from_output_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.environ['OUTPUT_DIR'] = str(Path(tmp) / 'lab2')
            cfg = self._cfg()
            self.assertEqual(cfg['global_output_dir'], Path(tmp) / 'global')

    def test_return_type_is_dict(self):
        self.assertIsInstance(self._cfg(), dict)

    def test_all_expected_keys_present(self):
        expected = {
            'lab_id', 'pod_url', 'ontology_url', 'fl_server_url',
            'output_dir', 'global_output_dir', 'local_epochs',
            'poll_interval',
            'fl_config_url', 'pod_base_url', 'weight_exchange',
            'continuous_rounds', 'round_delay', 'early_stop_patience',
            'local_early_stop_patience',
        }
        self.assertEqual(set(self._cfg().keys()), expected)


# ---------------------------------------------------------------------------
# Test load_global_categories(pkl_path=...)
# ---------------------------------------------------------------------------

class TestLoadGlobalCategories(unittest.TestCase):

    def test_custom_pkl_path_is_loaded(self):
        from fl_config import load_global_categories
        with tempfile.TemporaryDirectory() as tmp:
            pkl_path, _ = _write_categories_pkl(tmp)
            dim = load_global_categories(pkl_path=pkl_path)
            # 12 lookback + 2 seasonal + 2 countries + 2 pathogens + 1 test + 1 breed + 1 sample
            self.assertEqual(dim, 12 + 2 + 2 + 2 + 1 + 1 + 1)

    def test_module_globals_set_after_load(self):
        import fl_config
        with tempfile.TemporaryDirectory() as tmp:
            pkl_path, cats = _write_categories_pkl(tmp)
            fl_config.load_global_categories(pkl_path=pkl_path)
            self.assertEqual(fl_config.GLOBAL_COUNTRIES,    cats['country_classes'])
            self.assertEqual(fl_config.GLOBAL_PATHOGENS,    cats['pathogen_classes'])
            self.assertEqual(fl_config.GLOBAL_TESTS,        cats['test_classes'])
            self.assertEqual(fl_config.GLOBAL_BREEDS,       cats['breed_classes'])
            self.assertEqual(fl_config.GLOBAL_SAMPLE_TYPES, cats['sample_classes'])

    def test_missing_pkl_raises_file_not_found(self):
        from fl_config import load_global_categories
        with self.assertRaises(FileNotFoundError):
            load_global_categories(pkl_path='/nonexistent/path/cats.pkl')

    def test_none_falls_back_to_default_path(self):
        """pkl_path=None uses the module-default path; passes if built, raises if not."""
        from fl_config import load_global_categories, GLOBAL_OUTPUT_DIR
        default = GLOBAL_OUTPUT_DIR / 'categorical_classes.pkl'
        if default.exists():
            dim = load_global_categories(pkl_path=None)
            self.assertIsInstance(dim, int)
            self.assertGreater(dim, 0)
        else:
            with self.assertRaises(FileNotFoundError):
                load_global_categories(pkl_path=None)


# ---------------------------------------------------------------------------
# FLClient output_dir parameter
# ---------------------------------------------------------------------------

class TestFLClientOutputDir(unittest.TestCase):
    """
    FLClient.__init__ calls _load_data() and optim.Adam() after setting lab_dir.
    Patch both so the test never touches disk or the PyTorch optimiser.
    """

    def _make_client(self, lab_id=1, output_dir=None):
        from fl_client import FLClient
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        with patch.object(FLClient, '_load_data', return_value=None), \
             patch('fl_client.HybridGCNGRU') as MockModel, \
             patch('fl_client.optim.Adam') as MockAdam:
            MockModel.return_value = MagicMock()
            MockAdam.return_value = MagicMock()
            client = FLClient(
                lab_id=lab_id,
                device=torch.device('cpu'),
                edge_index=edge_index,
                node_to_id={},
                num_nodes=1,
                output_dir=output_dir,
            )
        return client

    def test_default_lab_dir_is_fl_outputs_labN(self):
        import fl_client
        client = self._make_client(lab_id=2)
        expected = Path(fl_client.__file__).parent / 'fl_outputs' / 'lab2'
        self.assertEqual(client.lab_dir, expected)

    def test_custom_output_dir_overrides_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = self._make_client(output_dir=tmp)
            self.assertEqual(client.lab_dir, Path(tmp))

    def test_custom_output_dir_accepts_path_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = self._make_client(output_dir=Path(tmp))
            self.assertEqual(client.lab_dir, Path(tmp))

    def test_custom_output_dir_accepts_string(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = self._make_client(output_dir=str(tmp))
            self.assertEqual(client.lab_dir, Path(tmp))


# ---------------------------------------------------------------------------
# Test create_clients output_dir_base parameter
# ---------------------------------------------------------------------------

class TestCreateClientsOutputDirBase(unittest.TestCase):

    def _run_create_clients(self, lab_ids, output_dir_base):
        from fl_client import create_clients
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        with patch('fl_client.FLClient._load_data', return_value=None), \
             patch('fl_client.HybridGCNGRU') as MockModel, \
             patch('fl_client.optim.Adam') as MockAdam:
            MockModel.return_value = MagicMock()
            MockAdam.return_value = MagicMock()
            return create_clients(
                device=torch.device('cpu'),
                edge_index=edge_index,
                node_to_id={},
                num_nodes=1,
                lab_ids=lab_ids,
                output_dir_base=output_dir_base,
            )

    def test_custom_base_constructs_correct_lab_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            lab1_dir = Path(tmp) / 'lab1'
            lab1_dir.mkdir()
            _write_lab_arrays(lab1_dir)

            clients = self._run_create_clients(lab_ids=[1], output_dir_base=tmp)

            self.assertIn(1, clients)
            self.assertEqual(clients[1].lab_dir, lab1_dir)

    def test_labs_without_data_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            lab1_dir = Path(tmp) / 'lab1'
            lab1_dir.mkdir()
            _write_lab_arrays(lab1_dir)

            clients = self._run_create_clients(lab_ids=[1, 2], output_dir_base=tmp)

            self.assertIn(1, clients)
            self.assertNotIn(2, clients)

    def test_default_base_uses_fl_outputs(self):
        import fl_client
        expected_base = Path(fl_client.__file__).parent / 'fl_outputs'
        clients = self._run_create_clients(lab_ids=[1], output_dir_base=None)
        if 1 in clients:
            self.assertEqual(clients[1].lab_dir, expected_base / 'lab1')


# ---------------------------------------------------------------------------
# Signatures - all new output_dir params exist and default to None
# ---------------------------------------------------------------------------

class TestSignatures(unittest.TestCase):

    def test_build_features_has_output_dir_param(self):
        from feature_builder import build_features_for_lab
        params = inspect.signature(build_features_for_lab).parameters
        self.assertIn('output_dir', params)
        self.assertIsNone(params['output_dir'].default)

    def test_build_graph_has_output_dir_param(self):
        from graph_builder import build_graph
        params = inspect.signature(build_graph).parameters
        self.assertIn('output_dir', params)
        self.assertIsNone(params['output_dir'].default)

    def test_fl_client_has_output_dir_param(self):
        from fl_client import FLClient
        params = inspect.signature(FLClient.__init__).parameters
        self.assertIn('output_dir', params)
        self.assertIsNone(params['output_dir'].default)

    def test_create_clients_has_output_dir_base_param(self):
        from fl_client import create_clients
        params = inspect.signature(create_clients).parameters
        self.assertIn('output_dir_base', params)
        self.assertIsNone(params['output_dir_base'].default)

    def test_load_global_categories_has_pkl_path_param(self):
        from fl_config import load_global_categories
        params = inspect.signature(load_global_categories).parameters
        self.assertIn('pkl_path', params)
        self.assertIsNone(params['pkl_path'].default)


if __name__ == '__main__':
    unittest.main(verbosity=2)
