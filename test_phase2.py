"""
test_phase2.py - Phase 2 sidecar unit tests

Covers every method in fl_sidecar.Sidecar:
  - __init__              config is read from from_env()
  - _ensure_categories    loads from pkl cache or fetches from ontology
  - _ensure_graph         loads from file cache or calls build_graph
  - _fetch_global_weights handles success, missing weights, and network errors
  - _submit_weights       happy path, retry logic, exhausted retries
  - on_data_changed       orchestration: early exits and happy path
  - _poll_loop            startup trigger, ETag change detection
  - _subscribe_websocket  raises when no WebSocket channel found in Link headers
  - _run_async            falls back to polling when WebSocket fails

No network calls, no real training, no real CSS - everything is patched or
written to a temporary directory.

Patch targets: deferred imports inside Sidecar methods are imported at their
source module (e.g. 'feature_builder.fetch_categories_from_ontology'), not as
'fl_sidecar.X', because they are not module-level names in fl_sidecar.py.
"""

import asyncio
import base64
import io
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_categories_pkl(directory):
    """Write a minimal categorical_classes.pkl and return (path, dict)."""
    cats = {
        'country_classes':  ['Belgium', 'France'],
        'pathogen_classes': ['BRSV', 'BCoV'],
        'test_classes':     ['ELISA'],
        'breed_classes':    ['Holstein'],
        'sample_classes':   ['Nasal'],
        'feature_dim':      21,
    }
    path = Path(directory) / 'categorical_classes.pkl'
    with open(path, 'wb') as f:
        pickle.dump(cats, f)
    return path, cats


def _make_graph_pt(directory):
    """Write a minimal graph_structure.pt and return (path, dict)."""
    graph = {
        'num_nodes': 4,
        'edge_index': torch.zeros((2, 4), dtype=torch.long),
        'node_to_id': {},
        'id_to_node': {},
    }
    path = Path(directory) / 'graph_structure.pt'
    torch.save(graph, path)
    return path, graph


def _fake_weights_b64():
    """Return a base64-encoded minimal state dict (same format as fl_server)."""
    from fl_sidecar import _encode_weights
    return _encode_weights({'w': torch.zeros(2)})


def _make_sidecar(tmp=None, extra_env=None):
    """
    Create a Sidecar with a controlled environment.

    If tmp is given OUTPUT_DIR is pointed there and global_output_dir is
    set to tmp/global (created automatically).
    """
    from fl_sidecar import Sidecar

    env = {
        'LAB_ID':        '1',
        'POD_URL':       'http://localhost:3000/lab1/data.ttl',
        'ONTOLOGY_URL':  'http://localhost:3000/ontology.rdf',
        'FL_SERVER_URL': 'http://localhost:7071/api/fl_server',
        'LOCAL_EPOCHS':  '2',
        'POLL_INTERVAL': '60',
    }
    if extra_env:
        env.update(extra_env)
    if tmp:
        env['OUTPUT_DIR'] = str(Path(tmp) / 'lab1')

    with patch.dict(os.environ, env, clear=False):
        sidecar = Sidecar()

    if tmp:
        sidecar.global_output_dir = Path(tmp) / 'global'
        sidecar.global_output_dir.mkdir(parents=True, exist_ok=True)

    return sidecar


# ---------------------------------------------------------------------------
# __init__ / config
# ---------------------------------------------------------------------------

class TestSidecarInit(unittest.TestCase):

    def test_lab_id_read_from_env(self):
        self.assertEqual(_make_sidecar(extra_env={'LAB_ID': '3'}).lab_id, 3)

    def test_pod_url_read_from_env(self):
        s = _make_sidecar(extra_env={'POD_URL': 'http://css:3000/mylab/data.ttl'})
        self.assertEqual(s.pod_url, 'http://css:3000/mylab/data.ttl')

    def test_local_epochs_read_from_env(self):
        self.assertEqual(_make_sidecar(extra_env={'LOCAL_EPOCHS': '5'}).local_epochs, 5)

    def test_graph_data_initially_none(self):
        self.assertIsNone(_make_sidecar()._graph_data)

    def test_last_etag_initially_none(self):
        self.assertIsNone(_make_sidecar()._last_etag)

    def test_global_output_dir_derived_from_output_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = _make_sidecar(tmp=tmp)
            self.assertEqual(s.global_output_dir, Path(tmp) / 'global')


# ---------------------------------------------------------------------------
# _ensure_categories
# ---------------------------------------------------------------------------

class TestEnsureCategories(unittest.TestCase):

    def test_loads_from_pkl_when_cache_exists(self):
        import feature_builder as fb
        with tempfile.TemporaryDirectory() as tmp:
            s = _make_sidecar(tmp=tmp)
            _, cats = _make_categories_pkl(s.global_output_dir)

            s._ensure_categories()

            self.assertEqual(fb.GLOBAL_COUNTRIES,    cats['country_classes'])
            self.assertEqual(fb.GLOBAL_PATHOGENS,    cats['pathogen_classes'])
            self.assertEqual(fb.GLOBAL_TESTS,        cats['test_classes'])
            self.assertEqual(fb.GLOBAL_BREEDS,       cats['breed_classes'])
            self.assertEqual(fb.GLOBAL_SAMPLE_TYPES, cats['sample_classes'])
            self.assertEqual(fb.FEATURE_DIM,         cats['feature_dim'])

    def test_does_not_call_ontology_when_cache_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = _make_sidecar(tmp=tmp)
            _make_categories_pkl(s.global_output_dir)

            # Patch at the source module - _ensure_categories imports it there
            with patch('feature_builder.fetch_categories_from_ontology') as mock_fetch:
                s._ensure_categories()
                mock_fetch.assert_not_called()

    def test_fetches_from_ontology_when_no_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = _make_sidecar(tmp=tmp)
            fake_cats = {
                'country_classes': ['Ireland'], 'pathogen_classes': ['BCoV'],
                'test_classes': ['ELISA'], 'breed_classes': ['Holstein'],
                'sample_classes': ['Nasal'], 'feature_dim': 18,
            }
            with patch('feature_builder.fetch_categories_from_ontology', return_value=fake_cats):
                s._ensure_categories()

            self.assertTrue((s.global_output_dir / 'categorical_classes.pkl').exists())

    def test_saves_pkl_after_ontology_fetch(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = _make_sidecar(tmp=tmp)
            fake_cats = {
                'country_classes': ['France'], 'pathogen_classes': ['BRSV'],
                'test_classes': ['PCR'], 'breed_classes': ['Limousin'],
                'sample_classes': ['Blood'], 'feature_dim': 19,
            }
            with patch('feature_builder.fetch_categories_from_ontology', return_value=fake_cats):
                s._ensure_categories()

            with open(s.global_output_dir / 'categorical_classes.pkl', 'rb') as f:
                saved = pickle.load(f)
            self.assertEqual(saved['country_classes'], ['France'])


# ---------------------------------------------------------------------------
# _ensure_graph
# ---------------------------------------------------------------------------

class TestEnsureGraph(unittest.TestCase):

    def test_loads_from_file_when_cache_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = _make_sidecar(tmp=tmp)
            _, graph = _make_graph_pt(s.global_output_dir)
            self.assertEqual(s._ensure_graph()['num_nodes'], graph['num_nodes'])

    def test_does_not_call_build_graph_when_file_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = _make_sidecar(tmp=tmp)
            _make_graph_pt(s.global_output_dir)

            with patch('graph_builder.build_graph') as mock_build:
                s._ensure_graph()
                mock_build.assert_not_called()

    def test_calls_build_graph_when_no_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = _make_sidecar(tmp=tmp)
            fake_graph = {
                'num_nodes': 2,
                'edge_index': torch.zeros((2, 2), dtype=torch.long),
            }
            with patch('graph_builder.build_graph', return_value=fake_graph) as mock_build:
                result = s._ensure_graph()
                mock_build.assert_called_once_with(
                    ontology_url=s.ontology_url,
                    output_dir=s.global_output_dir,
                    http=s.http,
                )
            self.assertEqual(result['num_nodes'], 2)

    def test_in_memory_cache_prevents_repeated_disk_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = _make_sidecar(tmp=tmp)
            _make_graph_pt(s.global_output_dir)

            with patch('fl_sidecar.torch.load', wraps=torch.load) as mock_load:
                s._ensure_graph()
                s._ensure_graph()
                self.assertEqual(mock_load.call_count, 1)


# ---------------------------------------------------------------------------
# _fetch_global_weights
# ---------------------------------------------------------------------------

class TestFetchGlobalWeights(unittest.TestCase):

    def _resp(self, payload, raise_on_status=False):
        r = MagicMock()
        r.json.return_value = payload
        if raise_on_status:
            r.raise_for_status.side_effect = Exception('HTTP error')
        return r

    def test_returns_decoded_weights_on_success(self):
        s = _make_sidecar()
        r = self._resp({'success': True, 'weights': _fake_weights_b64()})
        with patch('fl_sidecar.requests.get', return_value=r):
            result = s._fetch_global_weights()
        self.assertIsNotNone(result)
        self.assertIn('w', result)

    def test_returns_none_when_server_has_no_weights(self):
        s = _make_sidecar()
        with patch('fl_sidecar.requests.get', return_value=self._resp({'success': False})):
            self.assertIsNone(s._fetch_global_weights())

    def test_returns_none_on_network_error(self):
        s = _make_sidecar()
        with patch('fl_sidecar.requests.get', side_effect=Exception('timeout')):
            self.assertIsNone(s._fetch_global_weights())

    def test_calls_correct_endpoint(self):
        s = _make_sidecar()
        with patch('fl_sidecar.requests.get', return_value=self._resp({'success': False})) as m:
            s._fetch_global_weights()
            self.assertIn('action=get_global', m.call_args[0][0])


# ---------------------------------------------------------------------------
# _submit_weights
# ---------------------------------------------------------------------------

class TestSubmitWeights(unittest.TestCase):

    _W = {'w': torch.zeros(2)}
    _M = {'val_r2': 0.5, 'val_mae': 0.1, 'val_rmse': 0.2}

    def _ok_resp(self):
        r = MagicMock()
        r.json.return_value = {'status': 'ok'}
        return r

    def _fail_resp(self):
        r = MagicMock()
        r.raise_for_status.side_effect = Exception('server error')
        return r

    def test_success_on_first_attempt(self):
        s = _make_sidecar()
        with patch('fl_sidecar.requests.post', return_value=self._ok_resp()) as m, \
             patch('fl_sidecar.time.sleep'):
            result = s._submit_weights(self._W, n_samples=10, metrics=self._M)
        self.assertEqual(result, {'status': 'ok'})
        self.assertEqual(m.call_count, 1)

    def test_retries_on_failure_and_succeeds(self):
        s = _make_sidecar()
        with patch('fl_sidecar.requests.post',
                   side_effect=[self._fail_resp(), self._fail_resp(), self._ok_resp()]), \
             patch('fl_sidecar.time.sleep'):
            result = s._submit_weights(self._W, n_samples=10, metrics=self._M)
        self.assertEqual(result, {'status': 'ok'})

    def test_returns_none_after_all_retries_exhausted(self):
        s = _make_sidecar()
        with patch('fl_sidecar.requests.post', return_value=self._fail_resp()), \
             patch('fl_sidecar.time.sleep'):
            self.assertIsNone(s._submit_weights(self._W, n_samples=10, metrics=self._M))

    def test_calls_correct_endpoint(self):
        s = _make_sidecar()
        with patch('fl_sidecar.requests.post', return_value=self._ok_resp()) as m, \
             patch('fl_sidecar.time.sleep'):
            s._submit_weights(self._W, n_samples=10, metrics=self._M)
            self.assertIn('action=submit_weights', m.call_args[0][0])

    def test_payload_contains_lab_id_and_n_samples(self):
        s = _make_sidecar()
        with patch('fl_sidecar.requests.post', return_value=self._ok_resp()) as m, \
             patch('fl_sidecar.time.sleep'):
            s._submit_weights(self._W, n_samples=42, metrics=self._M)
            payload = m.call_args[1]['json']
        self.assertEqual(payload['lab_id'], 1)
        self.assertEqual(payload['n_samples'], 42)


# ---------------------------------------------------------------------------
# on_data_changed (async)
# ---------------------------------------------------------------------------

class TestOnDataChanged(unittest.IsolatedAsyncioTestCase):

    def _make(self, tmp):
        return _make_sidecar(tmp=tmp)

    async def test_skips_round_when_no_training_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = self._make(tmp)
            s._ensure_categories = MagicMock()
            s._rebuild_features  = MagicMock(return_value={'n_train': 0})
            s._ensure_graph      = MagicMock()
            s._submit_weights    = MagicMock()

            await s.on_data_changed()

            s._ensure_graph.assert_not_called()
            s._submit_weights.assert_not_called()

    async def test_skips_round_when_graph_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = self._make(tmp)
            s._ensure_categories = MagicMock()
            s._rebuild_features  = MagicMock(return_value={'n_train': 20})
            s._ensure_graph      = MagicMock(return_value=None)
            s._submit_weights    = MagicMock()

            await s.on_data_changed()

            s._submit_weights.assert_not_called()

    async def test_happy_path_calls_all_steps_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = self._make(tmp)
            _make_categories_pkl(s.global_output_dir)

            graph = {
                'num_nodes': 4,
                'edge_index': torch.zeros((2, 4), dtype=torch.long),
                'node_to_id': {},
            }
            s._ensure_categories    = MagicMock()
            s._rebuild_features     = MagicMock(return_value={'n_train': 20})
            s._ensure_graph         = MagicMock(return_value=graph)
            s._fetch_global_weights = MagicMock(return_value=None)
            s._submit_weights       = MagicMock(return_value={'status': 'ok'})
            s._is_fl_activated      = MagicMock(return_value=True)
            s.weight_exchange       = 'direct'

            mock_client = MagicMock()
            mock_client.train_local.return_value = {
                'weights': {'w': torch.zeros(2)}, 'n_samples': 20,
                'val_r2': 0.55, 'val_mae': 0.1, 'val_rmse': 0.15,
            }

            # Patch at source modules - these are deferred imports inside on_data_changed
            with patch('fl_config.load_global_categories', return_value=21), \
                 patch('fl_client.FLClient', return_value=mock_client):
                await s.on_data_changed()

            s._ensure_categories.assert_called_once()
            s._rebuild_features.assert_called_once()
            s._ensure_graph.assert_called_once()
            mock_client.train_local.assert_called_once()
            self.assertEqual(mock_client.train_local.call_args.kwargs['local_epochs'], s.local_epochs)
            s._submit_weights.assert_called_once()

    async def test_global_weights_set_on_client_when_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = self._make(tmp)
            _make_categories_pkl(s.global_output_dir)

            graph = {
                'num_nodes': 4,
                'edge_index': torch.zeros((2, 4), dtype=torch.long),
                'node_to_id': {},
            }
            fake_weights = {'w': torch.zeros(2)}

            s._ensure_categories    = MagicMock()
            s._rebuild_features     = MagicMock(return_value={'n_train': 20})
            s._ensure_graph         = MagicMock(return_value=graph)
            s._fetch_global_weights = MagicMock(return_value=fake_weights)
            s._submit_weights       = MagicMock(return_value=None)
            s._is_fl_activated      = MagicMock(return_value=True)
            s.weight_exchange       = 'direct'

            mock_client = MagicMock()
            mock_client.train_local.return_value = {
                'weights': fake_weights, 'n_samples': 20,
                'val_r2': 0.5, 'val_mae': 0.1, 'val_rmse': 0.2,
            }
            mock_client.evaluate.return_value = {'r2': 0.5, 'mae': 0.1, 'rmse': 0.2}

            with patch('fl_config.load_global_categories', return_value=21), \
                 patch('fl_client.FLClient', return_value=mock_client):
                await s.on_data_changed()

            mock_client.set_weights.assert_called_once_with(fake_weights)

    async def test_pipeline_error_does_not_propagate(self):
        """A crash inside the pipeline must not kill the sidecar process."""
        with tempfile.TemporaryDirectory() as tmp:
            s = self._make(tmp)
            s._ensure_categories = MagicMock(side_effect=RuntimeError('ontology down'))
            await s.on_data_changed()  # must not raise


# ---------------------------------------------------------------------------
# _poll_loop (async)
# ---------------------------------------------------------------------------

class TestPollLoop(unittest.IsolatedAsyncioTestCase):

    def _head(self, etag):
        r = MagicMock()
        r.headers = {'ETag': etag}
        return r

    async def test_triggers_once_on_startup(self):
        s = _make_sidecar()
        s.on_data_changed = AsyncMock()
        s._is_fl_activated = MagicMock(return_value=True)
        sleep_calls = [0]

        async def mock_sleep(_):
            sleep_calls[0] += 1
            if sleep_calls[0] >= 1:
                raise asyncio.CancelledError()

        with patch('fl_sidecar.requests.head', return_value=self._head('etag1')), \
             patch('fl_sidecar.asyncio.sleep', side_effect=mock_sleep):
            try:
                await s._poll_loop()
            except asyncio.CancelledError:
                pass

        s.on_data_changed.assert_called_once()

    async def test_triggers_again_on_etag_change(self):
        s = _make_sidecar()
        s.on_data_changed = AsyncMock()
        s._is_fl_activated = MagicMock(return_value=True)

        # Initial head -> etag1 (baseline), first poll -> etag2 (change)
        head_responses = iter([self._head('etag1'), self._head('etag2')])
        sleep_calls = [0]

        async def mock_sleep(_):
            sleep_calls[0] += 1
            if sleep_calls[0] >= 2:
                raise asyncio.CancelledError()

        with patch('fl_sidecar.requests.head', side_effect=head_responses), \
             patch('fl_sidecar.asyncio.sleep', side_effect=mock_sleep):
            try:
                await s._poll_loop()
            except asyncio.CancelledError:
                pass

        # startup call + change call
        self.assertEqual(s.on_data_changed.call_count, 2)

    async def test_does_not_trigger_when_etag_unchanged(self):
        s = _make_sidecar()
        s.on_data_changed = AsyncMock()
        s._is_fl_activated = MagicMock(return_value=True)
        sleep_calls = [0]

        async def mock_sleep(_):
            sleep_calls[0] += 1
            if sleep_calls[0] >= 2:
                raise asyncio.CancelledError()

        with patch('fl_sidecar.requests.head', return_value=self._head('etag1')), \
             patch('fl_sidecar.asyncio.sleep', side_effect=mock_sleep):
            try:
                await s._poll_loop()
            except asyncio.CancelledError:
                pass

        s.on_data_changed.assert_called_once()


# ---------------------------------------------------------------------------
# _subscribe_websocket (async)
# ---------------------------------------------------------------------------

class TestSubscribeWebSocket(unittest.IsolatedAsyncioTestCase):

    async def test_raises_when_no_websocket_channel_in_link_headers(self):
        s = _make_sidecar()
        r = MagicMock()
        r.headers = {'Link': '<http://example.com>; rel="self"'}
        with patch('fl_sidecar.requests.head', return_value=r):
            with self.assertRaises(RuntimeError):
                await s._subscribe_websocket()

    async def test_raises_when_link_header_absent(self):
        s = _make_sidecar()
        r = MagicMock()
        r.headers = {}
        with patch('fl_sidecar.requests.head', return_value=r):
            with self.assertRaises(RuntimeError):
                await s._subscribe_websocket()


# ---------------------------------------------------------------------------
# _run_async (async)
# ---------------------------------------------------------------------------

class TestRunAsync(unittest.IsolatedAsyncioTestCase):

    async def test_falls_back_to_poll_loop_when_websocket_fails(self):
        s = _make_sidecar()
        s._subscribe_websocket = AsyncMock(side_effect=RuntimeError('no WS'))
        s._poll_loop           = AsyncMock()
        await s._run_async()
        s._poll_loop.assert_called_once()

    async def test_does_not_call_poll_loop_when_websocket_succeeds(self):
        s = _make_sidecar()
        s._subscribe_websocket = AsyncMock()
        s._poll_loop           = AsyncMock()
        await s._run_async()
        s._poll_loop.assert_not_called()


if __name__ == '__main__':
    unittest.main(verbosity=2)
