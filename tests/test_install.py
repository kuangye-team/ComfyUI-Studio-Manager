"""Check the pip-only speech installation and rollback without a network."""

import json
import os
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from studio_manager import install
from studio_manager.speech import runtime


class InstallerTests(unittest.TestCase):
    def setUp(self):
        prefix = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(sys, "prefix", str(prefix)))
        self.root = prefix / "studio-speech"

    def mock_installer(self, indexes=None, results=None):
        self.enterContext(patch.dict(os.environ))
        if indexes is None:
            os.environ.pop("STUDIO_PIP_INDEXES", None)
        else:
            os.environ["STUDIO_PIP_INDEXES"] = json.dumps(indexes)
        site = self.root.parent / "site"
        site.mkdir()
        self.host = self.root.parent / "host"
        self.host.mkdir()
        self.enterContext(
            patch.object(install.sysconfig, "get_path", return_value=str(self.host))
        )
        create = self.enterContext(patch.object(install.venv, "create"))
        self.enterContext(
            patch.object(install.subprocess, "check_output", return_value=str(site))
        )
        run = self.enterContext(
            patch.object(install.subprocess, "run", side_effect=results)
        )
        return create, run

    def test_pip_installs_all_engines_in_one_worker_environment(self):
        create, run = self.mock_installer()
        install.install(self.root)
        create.assert_called_once()
        libraries, engines, check = run.call_args_list
        metadata = Path(install.__file__).with_name("pyproject.toml")
        groups = tomllib.loads(metadata.read_text(encoding="utf-8"))["dependency-groups"]
        for requirement in groups["speech"]:
            self.assertIn(requirement, libraries.args[0])
        for requirement in groups["speech-engines"]:
            self.assertIn(requirement, engines.args[0])
        self.assertIn("--no-deps", engines.args[0])
        for command in run.call_args_list:
            self.assertEqual(command.args[0][0], runtime.interpreter())
            self.assertTrue(command.kwargs["check"])
            self.assertNotIn("env", command.kwargs)
            self.assertFalse(any("://" in str(arg) for arg in command.args[0]))
        self.assertEqual(check.args[0][-1], metadata.parent / "speech")

    def test_only_pip_and_torch_runtime_are_visible_before_speech_install(self):
        _, run = self.mock_installer()
        shared = {
            "pip",
            "torch",
            "torchaudio",
            "torchgen",
            "functorch",
            "triton",
            "nvidia",
            "cuda",
            "torch-2.10.0.dist-info",
            "nvidia_cublas_cu12-12.8.dist-info",
            "cuda_bindings-13.0.dist-info",
        }
        private = {
            "kernels",
            "huggingface_hub",
            "transformers",
            "tokenizers",
            "accelerate",
        }
        for name in shared | private | {f"{name}-1.0.dist-info" for name in private}:
            package = self.host / name
            package.mkdir()
            (package / "marker").touch()
        (self.host / "host.pth").write_text(str(self.host))
        install.install(self.root)
        site = self.root.parent / "site"
        self.assertEqual({item.name for item in site.iterdir()}, shared)
        for name in shared:
            self.assertTrue(
                (site / name / "marker").samefile(self.host / name / "marker")
            )
        libraries = run.call_args_list[0].args[0]
        self.assertIn("accelerate==1.12.0", libraries)
        self.assertFalse(any(str(arg).startswith("torchaudio==") for arg in libraries))

    def test_missing_torchaudio_uses_the_host_torch_version(self):
        _, run = self.mock_installer()
        install.install(self.root)
        libraries = run.call_args_list[0].args[0]
        self.assertIn(f"torchaudio=={install.version('torch')}", libraries)

    def test_failed_pip_group_tries_backups_and_reuses_the_working_source(self):
        first, second = (
            "https://first.invalid/simple/",
            "https://second.invalid/simple/",
        )
        failure = subprocess.CalledProcessError(1, "pip")
        create, run = self.mock_installer(
            [first, second], [failure, None, failure, None, None]
        )
        install.install(self.root)
        create.assert_called_once()
        libraries, retry, engines, retry_engines, check = run.call_args_list
        self.assertEqual(libraries.args, retry.args)
        self.assertNotIn("--no-deps", libraries.args[0])
        self.assertEqual(engines.args, retry_engines.args)
        self.assertIn("--no-deps", engines.args[0])
        for key in ("PIP_INDEX_URL", "UV_DEFAULT_INDEX", "UV_INDEX_URL"):
            self.assertEqual(
                [c.kwargs["env"][key] for c in run.call_args_list[:-1]],
                [first, second, second, first],
            )
        self.assertIn("-c", check.args[0])

    def test_exhausted_sources_propagate_the_last_pip_error(self):
        failure = subprocess.CalledProcessError(1, "pip")
        last = subprocess.CalledProcessError(2, "pip")
        _, run = self.mock_installer(
            ["https://first.invalid/", "https://second.invalid/"], [failure, last]
        )
        with self.assertRaises(subprocess.CalledProcessError) as error:
            install.install(self.root)
        self.assertIs(error.exception, last)
        self.assertEqual(run.call_count, 2)

    def test_import_errors_do_not_switch_sources(self):
        failure = subprocess.CalledProcessError(1, "import")
        _, run = self.mock_installer(
            ["https://first.invalid/", "https://second.invalid/"], [None, None, failure]
        )
        with self.assertRaises(subprocess.CalledProcessError) as error:
            install.install(self.root)
        self.assertIs(error.exception, failure)
        self.assertEqual(run.call_count, 3)

    def test_common_requirements_match_plugin_metadata(self):
        plugin = Path(install.__file__).parent
        requirements = (plugin / "requirements.txt").read_text().splitlines()
        metadata = tomllib.loads((plugin / "pyproject.toml").read_text())
        self.assertEqual(
            [s.replace('"', "'") for s in requirements if s and not s.startswith("#")],
            metadata["project"]["dependencies"],
        )

    def test_failed_reinstall_restores_previous_environment(self):
        self.root.mkdir()
        existing = self.root / "pyvenv.cfg"
        existing.write_text("working")

        def fail(root):
            root.mkdir()
            (root / "pyvenv.cfg").write_text("incomplete")
            raise RuntimeError("installation failed")

        with (
            patch.object(install, "_build", side_effect=fail),
            self.assertRaises(RuntimeError),
        ):
            install.install(self.root)
        self.assertEqual(existing.read_text(), "working")
