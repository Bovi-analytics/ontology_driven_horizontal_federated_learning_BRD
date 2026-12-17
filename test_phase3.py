"""
test_phase3.py - Phase 3 containerisation tests

Tests what can be validated without a running Docker daemon:
  - Dockerfile    correct base image, all source files copied, ENV defaults, CMD
  - docker-compose.yml  CSS healthcheck, file-storage flag, sidecar conditions,
                        restart policies, shared global volume, bridge network
  - .dockerignore  excludes large/sensitive paths that must not enter the image
  - setup_data.sh  executable, creates correct directory structure, handles
                   missing TTL files without crashing

Docker-runtime tests (build, run, networking) are out of scope here - they
require a running daemon and are covered by the manual validation checklist
in the project README / Phase 3 docs.
"""

import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).parent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _read(filename):
    return (REPO / filename).read_text()


def _compose():
    with open(REPO / 'docker-compose.yml') as f:
        return yaml.safe_load(f)


SIDECAR_NAMES = [f'sidecar-lab{i}' for i in range(1, 7)]
CSS_NAMES = [f'css{i}' for i in range(1, 7)]


# ---------------------------------------------------------------------------
# Dockerfile
# ---------------------------------------------------------------------------

class TestDockerfile(unittest.TestCase):

    def setUp(self):
        self.lines = _read('Dockerfile').splitlines()
        self.text  = _read('Dockerfile')

    def test_uses_python_311(self):
        from_lines = [l for l in self.lines if l.startswith('FROM')]
        self.assertTrue(any('python:3.11' in l for l in from_lines),
                        "Dockerfile must use python:3.11 base image")

    def test_workdir_is_app(self):
        self.assertIn('WORKDIR /app', self.text)

    def test_all_source_files_copied(self):
        required = [
            'fl_sidecar.py', 'fl_client.py', 'feature_builder.py',
            'graph_builder.py', 'model.py', 'fl_config.py',
            'fl_server.py', 'requirements.txt',
        ]
        for f in required:
            self.assertIn(f'COPY {f}', self.text,
                          f"Dockerfile must COPY {f}")

    def test_requirements_copied_before_source(self):
        req_line   = next(i for i, l in enumerate(self.lines) if 'COPY requirements.txt' in l)
        first_src  = next(i for i, l in enumerate(self.lines) if 'COPY fl_sidecar.py' in l)
        self.assertLess(req_line, first_src,
                        "requirements.txt must be copied before source for layer caching")

    def test_env_lab_id_default(self):
        self.assertIn('ENV LAB_ID=1', self.text)

    def test_env_pod_url_default(self):
        self.assertIn('ENV POD_URL=', self.text)

    def test_env_ontology_url_default(self):
        self.assertIn('ENV ONTOLOGY_URL=', self.text)

    def test_env_fl_server_url_default(self):
        self.assertIn('ENV FL_SERVER_URL=', self.text)

    def test_entrypoint_is_python(self):
        self.assertIn('ENTRYPOINT ["python"]', self.text)

    def test_cmd_runs_sidecar(self):
        self.assertIn('CMD ["fl_sidecar.py"]', self.text)

    def test_output_directory_created(self):
        self.assertIn('mkdir', self.text,
                      "Dockerfile must pre-create fl_outputs directory")

    def test_system_deps_installed(self):
        self.assertIn('apt-get install', self.text)
        self.assertIn('gcc', self.text)


# ---------------------------------------------------------------------------
# docker-compose.yml
# ---------------------------------------------------------------------------

class TestDockerCompose(unittest.TestCase):

    def setUp(self):
        self.cfg      = _compose()
        self.services = self.cfg['services']
        self.sidecars = {k: v for k, v in self.services.items()
                         if k not in CSS_NAMES}

    # CSS services (one per lab - css1..css6)
    def test_css_services_exist(self):
        for name in CSS_NAMES:
            self.assertIn(name, self.services, f"{name} not defined")

    def test_css_uses_community_server_image(self):
        for name in CSS_NAMES:
            self.assertIn('community-server', self.services[name]['image'],
                          f"{name} must use the community-server image")

    def test_css_has_file_storage_flag(self):
        for name in CSS_NAMES:
            cmd = self.services[name].get('command', [])
            self.assertIn('-f', cmd,
                          f"{name} must use -f /data to enable file-based storage")

    def test_css_mounts_per_lab_data_directory(self):
        for i, name in enumerate(CSS_NAMES, start=1):
            volumes = self.services[name].get('volumes', [])
            self.assertTrue(any(f'./data/lab{i}:/data' in str(v) for v in volumes),
                            f"{name} must mount ./data/lab{i}:/data")

    def test_css_exposes_per_lab_port(self):
        for i, name in enumerate(CSS_NAMES, start=1):
            ports = self.services[name].get('ports', [])
            self.assertTrue(any(f'300{i}' in str(p) for p in ports),
                            f"{name} must expose port 300{i}")

    def test_css_has_healthcheck(self):
        for name in CSS_NAMES:
            self.assertIn('healthcheck', self.services[name],
                          f"{name} must have a healthcheck so sidecars wait until it is ready")

    def test_css_healthcheck_has_required_fields(self):
        for name in CSS_NAMES:
            hc = self.services[name]['healthcheck']
            for field in ('test', 'interval', 'timeout', 'retries', 'start_period'):
                self.assertIn(field, hc, f"{name} healthcheck missing '{field}'")

    def test_css_on_fl_net(self):
        for name in CSS_NAMES:
            self.assertIn('fl-net', self.services[name].get('networks', []),
                          f"{name} must be on fl-net")

    # Sidecar services
    def test_all_six_sidecar_services_defined(self):
        for name in SIDECAR_NAMES:
            self.assertIn(name, self.services, f"{name} not defined")

    def test_sidecars_wait_for_css_healthy(self):
        for i, name in enumerate(SIDECAR_NAMES, start=1):
            dep = self.services[name].get('depends_on', {})
            self.assertIsInstance(dep, dict,
                f"{name}: depends_on must use long form with condition")
            self.assertEqual(dep.get(f'css{i}', {}).get('condition'), 'service_healthy',
                f"{name}: must wait for css{i} condition: service_healthy")

    def test_sidecars_have_restart_policy(self):
        for name in SIDECAR_NAMES:
            self.assertEqual(self.services[name].get('restart'), 'unless-stopped',
                f"{name}: must have restart: unless-stopped")

    def test_sidecars_have_correct_lab_id(self):
        for i, name in enumerate(SIDECAR_NAMES, start=1):
            env = {e.split('=')[0]: e.split('=')[1]
                   for e in self.services[name]['environment']}
            self.assertEqual(env['LAB_ID'], str(i),
                f"{name}: LAB_ID must be {i}")

    def test_sidecars_have_poll_interval(self):
        for name in SIDECAR_NAMES:
            env_keys = [e.split('=')[0] for e in self.services[name]['environment']]
            self.assertIn('POLL_INTERVAL', env_keys,
                f"{name}: must set POLL_INTERVAL")

    def test_sidecars_pod_url_reaches_css(self):
        """POD_URL must route to this lab's own CSS at localhost:300N
        (used with extra_hosts: localhost:host-gateway)."""
        for i, name in enumerate(SIDECAR_NAMES, start=1):
            env = {e.split('=')[0]: e.split('=')[1]
                   for e in self.services[name]['environment']}
            pod_url = env['POD_URL']
            self.assertIn(f'localhost:300{i}', pod_url,
                f"{name}: POD_URL must route to css{i} at localhost:300{i} (got {pod_url})")

    def test_sidecars_ontology_url_reaches_css(self):
        """ONTOLOGY_URL must route to this lab's own CSS at localhost:300N."""
        for i, name in enumerate(SIDECAR_NAMES, start=1):
            env = {e.split('=')[0]: e.split('=')[1]
                   for e in self.services[name]['environment']}
            ontology_url = env['ONTOLOGY_URL']
            self.assertIn(f'localhost:300{i}', ontology_url,
                f"{name}: ONTOLOGY_URL must route to css{i} at localhost:300{i} (got {ontology_url})")

    def test_sidecars_have_per_lab_output_volume(self):
        for i, name in enumerate(SIDECAR_NAMES, start=1):
            volumes = self.services[name].get('volumes', [])
            self.assertTrue(any(f'lab{i}-outputs' in str(v) for v in volumes),
                f"{name}: must mount lab{i}-outputs volume")

    def test_all_sidecars_share_global_outputs_volume(self):
        for name in SIDECAR_NAMES:
            volumes = self.services[name].get('volumes', [])
            self.assertTrue(any('global-outputs' in str(v) for v in volumes),
                f"{name}: must mount shared global-outputs volume")

    def test_sidecars_on_fl_net(self):
        for name in SIDECAR_NAMES:
            self.assertIn('fl-net', self.services[name].get('networks', []),
                f"{name}: must be on fl-net")

    def test_sidecars_output_dir_points_inside_container(self):
        for i, name in enumerate(SIDECAR_NAMES, start=1):
            env = {e.split('=')[0]: e.split('=')[1]
                   for e in self.services[name]['environment']}
            self.assertEqual(env['OUTPUT_DIR'], f'/app/fl_outputs/lab{i}',
                f"{name}: OUTPUT_DIR must be /app/fl_outputs/lab{i}")

    # Volumes and network
    def test_named_volumes_declared(self):
        volumes = self.cfg.get('volumes', {})
        for i in range(1, 7):
            self.assertIn(f'lab{i}-outputs', volumes)
        self.assertIn('global-outputs', volumes)

    def test_fl_net_uses_bridge_driver(self):
        networks = self.cfg.get('networks', {})
        self.assertIn('fl-net', networks)
        self.assertEqual(networks['fl-net'].get('driver'), 'bridge')

    def test_sidecars_build_from_local_dockerfile(self):
        for name in SIDECAR_NAMES:
            self.assertEqual(self.services[name].get('build'), '.',
                f"{name}: must build from local Dockerfile")


# ---------------------------------------------------------------------------
# .dockerignore
# ---------------------------------------------------------------------------

class TestDockerignore(unittest.TestCase):

    def setUp(self):
        self.text = _read('.dockerignore')

    def test_excludes_fl_outputs(self):
        self.assertIn('fl_outputs/', self.text,
                      "Must exclude fl_outputs/ - large numpy arrays not needed in image")

    def test_excludes_data_directory(self):
        self.assertIn('data/', self.text,
                      "Must exclude data/ - CSS data served at runtime, not baked in")

    def test_excludes_pycache(self):
        self.assertIn('__pycache__/', self.text)

    def test_excludes_pyc_files(self):
        self.assertIn('*.pyc', self.text)

    def test_excludes_git_directory(self):
        self.assertIn('.git/', self.text)

    def test_excludes_ttl_files(self):
        self.assertIn('*.ttl', self.text,
                      "Must exclude *.ttl - data files served by CSS, not image")

    def test_excludes_rdf_files(self):
        self.assertIn('*.rdf', self.text,
                      "Must exclude *.rdf - ontology served by CSS, not image")


# ---------------------------------------------------------------------------
# setup_data.sh
# ---------------------------------------------------------------------------

class TestSetupDataScript(unittest.TestCase):

    SCRIPT = REPO / 'setup_data.sh'

    def test_script_exists(self):
        self.assertTrue(self.SCRIPT.exists())

    def test_script_is_executable(self):
        mode = self.SCRIPT.stat().st_mode
        self.assertTrue(mode & stat.S_IXUSR,
                        "setup_data.sh must be executable (chmod +x)")

    def test_script_has_bash_shebang(self):
        first_line = self.SCRIPT.read_text().splitlines()[0]
        self.assertIn('bash', first_line)

    def test_script_references_all_six_labs(self):
        text = self.SCRIPT.read_text()
        # Script uses a loop: for lab in 1 2 3 4 5 6 - check all six numbers appear
        for i in range(1, 7):
            self.assertIn(str(i), text,
                          f"setup_data.sh loop must include lab {i}")

    def test_script_references_ontology(self):
        self.assertIn('ontology', self.SCRIPT.read_text())

    def test_script_references_correct_css_url_path(self):
        text = self.SCRIPT.read_text()
        # Per-lab layout: data/lab${lab}/RDFoutputCattleSampleLab${lab}.ttl
        self.assertIn('lab${lab}', text)
        self.assertIn('RDFoutputCattleSampleLab', text)

    def test_script_creates_correct_directory_structure(self):
        """Run the script in a temp environment and verify it creates ./data correctly."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Copy script and provide fake source TTL + RDF files
            import shutil
            script_copy = tmp_path / 'setup_data.sh'
            shutil.copy(self.SCRIPT, script_copy)
            script_copy.chmod(script_copy.stat().st_mode | stat.S_IXUSR)

            # Create fake source files the script will copy
            for i in range(1, 3):  # only labs 1-2 for speed
                (tmp_path / f'lab{i}.ttl').write_text(f'# fake lab{i} TTL')
            (tmp_path / 'ontology.rdf').write_text('# fake ontology')

            result = subprocess.run(
                ['bash', str(script_copy)],
                cwd=tmp_path,
                capture_output=True,
                text=True,
            )

            # Should exit cleanly even with missing labs 3-6
            self.assertEqual(result.returncode, 0,
                             f"setup_data.sh failed:\n{result.stderr}")

            # Verify the directory structure CSS expects
            self.assertTrue(
                (tmp_path / 'data/lab1/RDFoutputCattleSampleLab1.ttl').exists()
            )
            self.assertTrue(
                (tmp_path / 'data/lab2/RDFoutputCattleSampleLab2.ttl').exists()
            )
            # each lab's pod serves its own copy of the ontology
            self.assertTrue(
                (tmp_path / 'data/lab1/ontology/LiveStockHealthOntology.rdf').exists()
            )

    def test_script_does_not_crash_on_missing_ttl_files(self):
        """Script must complete (exit 0) even when source TTL files are absent."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            import shutil
            script_copy = tmp_path / 'setup_data.sh'
            shutil.copy(self.SCRIPT, script_copy)
            script_copy.chmod(script_copy.stat().st_mode | stat.S_IXUSR)

            result = subprocess.run(
                ['bash', str(script_copy)],
                cwd=tmp_path,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0,
                             "Script must not crash when source files are missing")


if __name__ == '__main__':
    unittest.main(verbosity=2)
