"""
test_phase4.py - Phase 4 live integration tests

These tests run against the live system (Docker containers must be up).
They validate the four Phase 4 criteria from the sidecar plan:

  Test 1 - Functional equivalence: CSS serves TTL, sidecar builds features,
            model trains, weights are submitted
  Test 2 - Privacy boundary: only base64 weight tensors leave the sidecar;
            raw TTL and feature arrays do not
  Test 3 - Fault tolerance: weight submission retries survive transient failures
  Test 4 - Lab isolation: two sidecars run independently without interfering

Run after start-fl.ps1 (or docker compose up), once the convergence loop has finished:
  python -m unittest test_phase4 -v

Settings (environment variables):
  POD_BASE       http://localhost   (lab N's pod is POD_BASE:300N)
  FL_SERVER_URL  http://localhost:7071/api/fl_server
Pod tests log in with the lab and server identities in fl_identities.json.

Tests that need Docker but can't find it are skipped automatically.
Tests that need CSS but CSS isn't running are skipped automatically.
Weight encoding tests always run - they need no infrastructure.
"""

import base64
import io
import os
import subprocess
import time
import unittest
from pathlib import Path

import numpy as np
import requests
import torch

REPO = Path(__file__).parent

# One Community Solid Server per laboratory (docker-compose.yml): lab N on port 300N.
POD_BASE      = os.environ.get('POD_BASE', 'http://localhost')
FL_SERVER_URL = os.environ.get('FL_SERVER_URL', 'http://localhost:7071/api/fl_server')
POLL_INTERVAL = int(os.environ.get('POLL_INTERVAL', '10'))
IDENTITIES    = REPO / 'fl_identities.json'


def pod(lab):
    return f'{POD_BASE}:300{lab}'


def raw_ttl(lab):
    return f'{pod(lab)}/RDFoutputCattleSampleLab{lab}.ttl'


def ontology(lab):
    return f'{pod(lab)}/ontology/LiveStockHealthOntology.rdf'


def fl_config(lab):
    return f'{pod(lab)}/fl/config.ttl'


def _session(kind, lab):
    """Authenticated session as a lab's agent ('labs') or the server ('server')."""
    import json
    from solid_auth import SolidSession
    cred = json.loads(IDENTITIES.read_text())[kind][str(lab)]
    return SolidSession(cred['idp'], cred['id'], cred['secret'])


# ---------------------------------------------------------------------------
# Infrastructure availability probes (used in skipUnless decorators)
# ---------------------------------------------------------------------------

def _css_available():
    try:
        requests.head(pod(1), timeout=5)
        return IDENTITIES.exists()
    except Exception:
        return False


def _fl_server_available():
    try:
        requests.get(f"{FL_SERVER_URL}?action=status", timeout=5)
        return True
    except Exception:
        return False


def _docker_available():
    try:
        result = subprocess.run(['docker', 'info'], capture_output=True, timeout=30)
        return result.returncode == 0
    except Exception:
        return False


def _container(lab_id):
    """Name of the running sidecar container for lab_id (compose adds a project prefix)."""
    try:
        result = subprocess.run(
            ['docker', 'ps', '--filter', f'name=sidecar-lab{lab_id}',
             '--filter', 'status=running', '--format', '{{.Names}}'],
            capture_output=True, text=True, timeout=10,
        )
        names = [n.strip() for n in result.stdout.splitlines()
                 if n.strip().endswith(f'sidecar-lab{lab_id}') or f'sidecar-lab{lab_id}-' in n]
        return names[0] if names else None
    except Exception:
        return None


def _sidecar_running(lab_id=1):
    return _container(lab_id) is not None


CSS_UP    = _css_available()
FL_UP     = _fl_server_available()
DOCKER_UP = _docker_available()


# ---------------------------------------------------------------------------
# Test 1 - Pods: connectivity, file serving, and access control
# ---------------------------------------------------------------------------

@unittest.skipUnless(CSS_UP, "Pods not running or fl_identities.json missing - run start-fl.ps1")
class TestCSSConnectivity(unittest.TestCase):
    """Each laboratory's pod is up, serves its files to its own agent, and refuses everyone else."""

    @classmethod
    def setUpClass(cls):
        cls.agent1 = _session('labs', 1)
        cls.agent2 = _session('labs', 2)
        cls.server1 = _session('server', 1)

    def test_all_pods_reachable(self):
        for lab in range(1, 7):
            with self.subTest(lab=lab):
                self.assertLess(requests.get(pod(lab), timeout=10).status_code, 500)

    def test_lab_agent_reads_own_raw_data(self):
        resp = self.agent1.get(raw_ttl(1), timeout=60)
        self.assertEqual(resp.status_code, 200, "Lab 1 agent cannot read its own data")
        self.assertTrue('@prefix' in resp.text or '<http' in resp.text,
                        "Lab 1 response does not look like Turtle RDF")

    def test_lab2_agent_reads_own_raw_data(self):
        self.assertEqual(self.agent2.get(raw_ttl(2), timeout=60).status_code, 200)

    def test_lab_agent_reads_ontology(self):
        self.assertEqual(self.agent1.get(ontology(1), timeout=30).status_code, 200)

    def test_raw_data_is_non_empty(self):
        self.assertGreater(len(self.agent1.get(raw_ttl(1), timeout=60).text), 100)

    def test_lab_agent_can_update_own_data(self):
        """The lab's own agent may write to its pod (same content written back)."""
        body = self.agent1.get(raw_ttl(1), timeout=60).content
        resp = self.agent1.put(raw_ttl(1), data=body, headers={'Content-Type': 'text/turtle'}, timeout=120)
        self.assertIn(resp.status_code, (200, 201, 204, 205))

    def test_anonymous_request_is_refused(self):
        self.assertIn(requests.get(raw_ttl(1), timeout=30).status_code, (401, 403))

    def test_server_identity_cannot_read_raw_data(self):
        self.assertIn(self.server1.get(raw_ttl(1), timeout=30).status_code, (401, 403))

    def test_server_identity_can_read_fl_folder(self):
        self.assertEqual(self.server1.get(fl_config(1), timeout=30).status_code, 200)

    def test_other_lab_agent_is_refused(self):
        self.assertIn(self.agent2.get(raw_ttl(1), timeout=30).status_code, (401, 403))


# ---------------------------------------------------------------------------
# Test 2 - Privacy boundary: weight encoding
# The sidecar only sends base64-encoded numpy arrays to the FL server.
# This test verifies the encoding contains no raw data fields.
# ---------------------------------------------------------------------------

class TestPrivacyBoundary(unittest.TestCase):
    """
    Verify that the weight payload format contains only model tensors.
    No raw TTL content, no feature arrays, no metadata should be present.
    Always runs - no Docker needed.
    """

    def _make_state_dict(self):
        return {
            'layer.weight': torch.randn(4, 4),
            'layer.bias':   torch.zeros(4),
        }

    def test_encode_decode_round_trip(self):
        """Weights survive encode -> decode intact."""
        from fl_sidecar import _encode_weights, _decode_weights
        sd = self._make_state_dict()
        recovered = _decode_weights(_encode_weights(sd))
        for key in sd:
            self.assertTrue(
                torch.allclose(sd[key], recovered[key]),
                f"Weight mismatch for key '{key}' after encode/decode"
            )

    def test_encoded_payload_is_valid_base64(self):
        """Encoded weights must be a valid base64 string."""
        from fl_sidecar import _encode_weights
        encoded = _encode_weights(self._make_state_dict())
        self.assertIsInstance(encoded, str)
        # Will raise if not valid base64
        base64.b64decode(encoded)

    def test_encoded_payload_contains_no_raw_ttl(self):
        """
        The base64 payload must not contain Turtle RDF keywords.
        This is a sanity check that raw pod data is never included in the payload.
        """
        from fl_sidecar import _encode_weights
        encoded = _encode_weights(self._make_state_dict())
        decoded_bytes = base64.b64decode(encoded).decode('latin-1')
        self.assertNotIn('@prefix', decoded_bytes)
        self.assertNotIn('hasPathogen', decoded_bytes)
        self.assertNotIn('hasCountry', decoded_bytes)

    def test_payload_keys_match_model_parameter_names(self):
        """Decoded dict keys must match the original state dict keys exactly."""
        from fl_sidecar import _encode_weights, _decode_weights
        sd = self._make_state_dict()
        recovered = _decode_weights(_encode_weights(sd))
        self.assertEqual(set(sd.keys()), set(recovered.keys()))

    def test_submit_payload_structure(self):
        """
        The payload sent to the FL server must contain lab_id, weights,
        n_samples, and metrics - nothing else that could leak raw data.
        """
        from fl_sidecar import _encode_weights, Sidecar
        import unittest.mock as mock

        captured = {}

        def fake_post(url, json=None, timeout=None):
            captured['payload'] = json
            r = mock.MagicMock()
            r.json.return_value = {'status': 'ok'}
            return r

        with mock.patch.dict(os.environ, {
            'LAB_ID': '1', 'POD_URL': 'http://x', 'ONTOLOGY_URL': 'http://x',
            'FL_SERVER_URL': 'http://x', 'LOCAL_EPOCHS': '1',
            'POLL_INTERVAL': '60',
        }):
            s = Sidecar()

        with mock.patch('fl_sidecar.requests.post', side_effect=fake_post), \
             mock.patch('fl_sidecar.time.sleep'):
            s._submit_weights(
                weights={'w': torch.zeros(2)},
                n_samples=10,
                metrics={'val_r2': 0.5, 'val_mae': 0.1, 'val_rmse': 0.2},
            )

        payload = captured['payload']
        allowed_keys = {'lab_id', 'weights', 'n_samples', 'metrics'}
        self.assertEqual(set(payload.keys()), allowed_keys,
                         f"Payload contains unexpected keys: {set(payload.keys()) - allowed_keys}")


# ---------------------------------------------------------------------------
# Test 3 - Fault tolerance: FL server failure handling
# ---------------------------------------------------------------------------

class TestFaultTolerance(unittest.TestCase):
    """
    Verify the sidecar recovers gracefully from FL server failures.
    These tests run without Docker - they unit-test the retry behaviour.
    """

    def _make_sidecar(self):
        import unittest.mock as mock
        with mock.patch.dict(os.environ, {
            'LAB_ID': '1', 'POD_URL': 'http://x', 'ONTOLOGY_URL': 'http://x',
            'FL_SERVER_URL': 'http://x', 'LOCAL_EPOCHS': '1',
            'POLL_INTERVAL': '60',
        }):
            return __import__('fl_sidecar').Sidecar()

    def test_submit_retries_on_server_error(self):
        import unittest.mock as mock
        from fl_sidecar import Sidecar

        s = self._make_sidecar()
        ok_resp = mock.MagicMock()
        ok_resp.json.return_value = {'status': 'ok'}
        fail_resp = mock.MagicMock()
        fail_resp.raise_for_status.side_effect = Exception('503')

        with mock.patch('fl_sidecar.requests.post',
                        side_effect=[fail_resp, fail_resp, ok_resp]), \
             mock.patch('fl_sidecar.time.sleep'):
            result = s._submit_weights(
                {'w': torch.zeros(2)}, 10,
                {'val_r2': 0.5, 'val_mae': 0.1, 'val_rmse': 0.2}
            )
        self.assertIsNotNone(result, "Submission should succeed on third attempt")

    def test_sidecar_does_not_crash_when_server_unreachable(self):
        """The sidecar process must survive total FL server unavailability."""
        import unittest.mock as mock

        s = self._make_sidecar()
        with mock.patch('fl_sidecar.requests.post',
                        side_effect=Exception('Connection refused')), \
             mock.patch('fl_sidecar.time.sleep'):
            # Must not raise
            result = s._submit_weights(
                {'w': torch.zeros(2)}, 10,
                {'val_r2': 0.5, 'val_mae': 0.1, 'val_rmse': 0.2}
            )
        self.assertIsNone(result)

    def test_fetch_weights_returns_none_when_server_down(self):
        import unittest.mock as mock

        s = self._make_sidecar()
        with mock.patch('fl_sidecar.requests.get',
                        side_effect=Exception('Connection refused')):
            result = s._fetch_global_weights()
        self.assertIsNone(result)

    def test_pipeline_continues_with_random_init_when_server_down(self):
        """If global weights are unavailable, training uses random init - not a crash."""
        import unittest.mock as mock
        from fl_sidecar import Sidecar

        s = self._make_sidecar()
        # Simulate server returning no weights
        s._fetch_global_weights = mock.MagicMock(return_value=None)

        mock_client = mock.MagicMock()
        mock_client.train_local.return_value = {
            'weights': {'w': torch.zeros(2)},
            'n_samples': 10,
            'val_r2': 0.4, 'val_mae': 0.1, 'val_rmse': 0.2,
        }
        graph = {
            'num_nodes': 4,
            'edge_index': torch.zeros((2, 4), dtype=torch.long),
            'node_to_id': {},
        }
        s._ensure_categories = mock.MagicMock()
        s._rebuild_features  = mock.MagicMock(return_value={'n_train': 20})
        s._ensure_graph      = mock.MagicMock(return_value=graph)
        s._submit_weights    = mock.MagicMock(return_value=None)
        s._is_fl_activated   = mock.MagicMock(return_value=True)   # pod has opted in
        s.weight_exchange    = 'direct'

        import asyncio, tempfile, pickle
        with tempfile.TemporaryDirectory() as tmp:
            s.global_output_dir = Path(tmp)
            cats = {
                'country_classes': ['Belgium'], 'pathogen_classes': ['BRSV'],
                'test_classes': ['ELISA'], 'breed_classes': ['Holstein'],
                'sample_classes': ['Nasal'],
            }
            with open(Path(tmp) / 'categorical_classes.pkl', 'wb') as f:
                pickle.dump(cats, f)

            with mock.patch('fl_config.load_global_categories', return_value=21), \
                 mock.patch('fl_client.FLClient', return_value=mock_client):
                # Must complete without raising
                asyncio.run(s.on_data_changed())

        # set_weights must NOT have been called - random init was used
        mock_client.set_weights.assert_not_called()
        mock_client.train_local.assert_called_once()


# ---------------------------------------------------------------------------
# Test 4 - Lab isolation: sidecars run independently
# ---------------------------------------------------------------------------

@unittest.skipUnless(DOCKER_UP, "Docker not available")
class TestLabIsolation(unittest.TestCase):
    """Verify sidecar containers run independently and don't interfere."""

    def test_lab1_container_is_running(self):
        self.assertTrue(_sidecar_running(1), "sidecar-lab1 not running - run start-fl.ps1")

    def test_lab2_container_is_running(self):
        self.assertTrue(_sidecar_running(2), "sidecar-lab2 not running - run start-fl.ps1")

    def test_lab1_and_lab2_are_separate_containers(self):
        """Each lab must be a distinct container, not the same one."""
        c1, c2 = _container(1), _container(2)
        self.assertIsNotNone(c1)
        self.assertIsNotNone(c2)
        self.assertNotEqual(c1, c2)

    def _env(self, lab_id, name):
        result = subprocess.run(
            ['docker', 'exec', _container(lab_id), 'python', '-c',
             f'import os; print(os.environ.get("{name}", ""))'],
            capture_output=True, text=True, timeout=15,
        )
        return result.stdout.strip()

    def test_lab1_env_is_isolated_from_lab2(self):
        """Each container must have its own LAB_ID set correctly."""
        for lab_id in (1, 2):
            self.assertEqual(self._env(lab_id, 'LAB_ID'), str(lab_id))

    def test_lab1_output_dir_is_isolated_from_lab2(self):
        """Each container must write to its own output directory."""
        for lab_id in (1, 2):
            self.assertEqual(self._env(lab_id, 'OUTPUT_DIR'), f'/app/fl_outputs/lab{lab_id}')

    @unittest.skipUnless(CSS_UP, "Pods not running")
    def test_uploading_lab1_data_does_not_affect_lab2(self):
        """Updating lab1's data must not change lab2's resource."""
        a1, a2 = _session('labs', 1), _session('labs', 2)
        etag_before = a2.head(raw_ttl(2), timeout=30).headers.get('ETag')
        body = a1.get(raw_ttl(1), timeout=60).content
        a1.put(raw_ttl(1), data=body, headers={'Content-Type': 'text/turtle'}, timeout=120)
        etag_after = a2.head(raw_ttl(2), timeout=30).headers.get('ETag')
        self.assertEqual(etag_before, etag_after,
                         "Lab2's ETag changed when only lab1 was updated - isolation failure")


# ---------------------------------------------------------------------------
# Live trigger test - update the data and observe the sidecar respond
# ---------------------------------------------------------------------------

@unittest.skipUnless(CSS_UP and DOCKER_UP, "Pods or Docker not running")
class TestDataChangeTrigger(unittest.TestCase):
    """
    Write lab 1's data back to its pod (new ETag) and verify the sidecar
    detects the change and runs its pipeline. Run after the convergence loop
    has finished, when the sidecar watches its pod (post-convergence watch).
    """

    def test_sidecar_detects_data_change(self):
        name = _container(1)
        if not name:
            self.skipTest("sidecar-lab1 not running")
        since = time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(time.time() - 2))
        a1 = _session('labs', 1)
        body = a1.get(raw_ttl(1), timeout=60).content
        a1.put(raw_ttl(1), data=body, headers={'Content-Type': 'text/turtle'}, timeout=120)
        deadline = time.time() + POLL_INTERVAL + 60
        logs = ''
        while time.time() < deadline:
            r = subprocess.run(['docker', 'logs', '--since', since, name],
                               capture_output=True, text=True, timeout=15,
                               encoding='utf-8', errors='replace')
            logs = r.stdout + r.stderr
            if 'Data change detected' in logs or 'data changed' in logs.lower():
                break
            time.sleep(5)
        self.assertTrue('Data change detected' in logs or 'data changed' in logs.lower(),
                        f"sidecar-lab1 did not react to the data change within {POLL_INTERVAL + 60}s")

    def test_sidecar_log_shows_training_completed(self):
        name = _container(1)
        if not name:
            self.skipTest("sidecar-lab1 not running")
        result = subprocess.run(['docker', 'logs', name], capture_output=True, text=True, timeout=30,
                                encoding='utf-8', errors='replace')
        self.assertIn('Training complete', result.stdout + result.stderr,
                      "sidecar-lab1 logs do not show a completed training round")


if __name__ == '__main__':
    print(f"Pods available:      {CSS_UP}    ({pod(1)} ... {pod(6)})")
    print(f"FL server available: {FL_UP}    ({FL_SERVER_URL})")
    print(f"Docker available:    {DOCKER_UP}")
    print()
    unittest.main(verbosity=2)
