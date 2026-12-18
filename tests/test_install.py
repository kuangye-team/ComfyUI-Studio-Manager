"""Check the pip-only speech installation and rollback without a network."""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from studio_manager import install
from studio_manager.speech import runtime


class InstallerTests(unittest.TestCase):
    def setUp(self):
        prefix = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(sys, "prefix", str(prefix)))
        self.root = prefix / "studio-speech"

    def mock_installer(
        self, indexes=None, results=None, *, torch="2.8.0+cu128", audio="2.8.0+cu128"
    ):
        self.enterContext(patch.dict(os.environ))
        if indexes is None:
            os.environ.pop("STUDIO_PIP_INDEXES", None)
        else:
            os.environ["STUDIO_PIP_INDEXES"] = json.dumps(indexes)
        site = self.root.parent / "site"
        site.mkdir()
        self.host = self.root.parent / "host"
        self.host.mkdir()
        if audio:
            (self.host / "torchaudio").mkdir()
            (self.host / f"torchaudio-{audio}.dist-info").mkdir()
        versions = {"torch": torch, "torchaudio": audio}
        self.enterContext(
            patch.object(install, "version", side_effect=versions.__getitem__)
        )
        self.race = self.enterContext(patch.object(install, "_fastest_first"))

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
        groups = tomllib.loads(metadata.read_text(encoding="utf-8"))[
            "dependency-groups"
        ]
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
        self.assertIn("import torch, torchaudio", check.args[0][-2])
        self.race.assert_not_called()

    def test_only_pip_and_torch_runtime_are_visible_before_speech_install(self):
        _, run = self.mock_installer()
        shared = {
            "pip",
            "torch",
            "torchaudio",
            "torio",
            "torchgen",
            "functorch",
            "triton",
            "nvidia",
            "cuda",
            "torch-2.8.0+cu128.dist-info",
            "torchaudio-2.8.0+cu128.dist-info",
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
            package.mkdir(exist_ok=True)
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

    def test_missing_torchaudio_races_and_retries_separately_from_pypi(self):
        pypi = "https://pypi.invalid/simple/"
        failure = subprocess.CalledProcessError(1, "pip")
        _, run = self.mock_installer(
            [pypi], [failure, None, None, None, None], audio=None
        )
        official = "https://download.pytorch.org/whl/cu128"
        nju = "https://mirror.nju.edu.cn/pytorch/whl/cu128"
        sjtu = "https://mirror.sjtu.edu.cn/pytorch-wheels/cu128"
        self.race.return_value = [nju, official, sjtu]
        install.install(self.root)
        self.race.assert_awaited_once_with([official, nju, sjtu], "2.8.0+cu128")
        audio, retry, libraries, engines, _ = run.call_args_list
        self.assertEqual(audio.args, retry.args)
        self.assertEqual(audio.args[0][-2:], ["--no-deps", "torchaudio==2.8.0+cu128"])
        self.assertIn("torch==2.8.0+cu128", libraries.args[0])
        self.assertNotIn("torchaudio==2.8.0+cu128", libraries.args[0])
        self.assertEqual(
            [
                c.kwargs["env"]["PIP_INDEX_URL"]
                for c in (audio, retry, libraries, engines)
            ],
            [nju, official, pypi, pypi],
        )

    def test_mismatched_audio_is_not_linked_or_replaced_on_host(self):
        _, run = self.mock_installer(torch="2.8.0+cpu", audio="2.8.0+cu128")
        (self.host / "torio").mkdir()
        self.race.return_value = ["https://download.pytorch.org/whl/cpu"]
        install.install(self.root)
        self.assertTrue(
            all(url.endswith("/cpu") for url in self.race.await_args.args[0])
        )
        self.assertIn("torchaudio==2.8.0+cpu", run.call_args_list[0].args[0])
        self.assertEqual(list((self.root.parent / "site").glob("torchaudio*")), [])
        self.assertFalse((self.root.parent / "site" / "torio").exists())
        self.assertTrue((self.host / "torchaudio").is_dir())
        self.assertTrue((self.host / "torchaudio-2.8.0+cu128.dist-info").is_dir())

    def test_unqualified_build_uses_normal_pip_configuration(self):
        _, run = self.mock_installer(torch="2.8.0", audio=None)
        install.install(self.root)
        self.race.assert_not_called()
        audio = run.call_args_list[0]
        self.assertNotIn("env", audio.kwargs)
        self.assertEqual(audio.args[0][-2:], ["--no-deps", "torchaudio==2.8.0"])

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


class TorchSourceTests(unittest.IsolatedAsyncioTestCase):
    async def test_first_complete_compatible_wheel_wins_and_cancels_slow_source(self):
        tag = "cp312-cp312-manylinux_2_28_x86_64"
        wheel = f"torchaudio-2.8.0%2Bcu128-{tag}.whl"
        sample = b"PK\x03\x04" + bytes(128 * 1024 - 4)
        hosts = ["slow", "missing", "short", "html", "fast"]
        indexes = [f"https://{host}.invalid/cu128" for host in hosts]
        requested = set()
        stopped = asyncio.Event()

        async def serve(request):
            host = request.url.host.split(".")[0]
            if request.url.path.endswith("/torchaudio/"):
                links = '<a href="torchaudio-2.8.0%2Bcu128-cp312-cp312-win_amd64.whl">'
                if host != "missing":
                    links += f'<a href="../{wheel}#sha256=123">'
                return httpx.Response(200, text=links)
            self.assertEqual(request.url.raw_path, f"/cu128/{wheel}".encode())
            self.assertEqual(request.headers["Range"], "bytes=0-131071")
            self.assertEqual(request.headers["Accept-Encoding"], "identity")
            requested.add(host)
            if host == "slow":
                try:
                    await asyncio.Event().wait()
                finally:
                    stopped.set()
            data = {"short": sample[:-1], "html": b"<html>" + sample}.get(host, sample)
            return httpx.Response(206, stream=httpx.ByteStream(data))

        client = httpx.AsyncClient(transport=httpx.MockTransport(serve))
        with (
            patch.object(install, "sys_tags", return_value=[tag]),
            patch.object(httpx, "AsyncClient", return_value=client),
        ):
            ordered = await install._fastest_first(indexes, "2.8.0+cu128")
        self.assertEqual(ordered, [indexes[-1], *indexes[:-1]])
        self.assertEqual(requested, {"slow", "short", "html", "fast"})
        self.assertTrue(stopped.is_set())

    async def test_failed_or_timed_out_probes_preserve_configured_order(self):
        indexes = ["https://first.invalid/cpu", "https://second.invalid/cpu"]

        async def serve(request):
            if request.url.host == "first.invalid":
                raise httpx.ConnectError("unavailable")
            await asyncio.Event().wait()

        client = httpx.AsyncClient(transport=httpx.MockTransport(serve))
        with (
            patch.object(install, "PROBE_TIMEOUT", 0.05),
            patch.object(httpx, "AsyncClient", return_value=client),
        ):
            ordered = await install._fastest_first(indexes, "2.8.0+cpu")
        self.assertEqual(ordered, indexes)
