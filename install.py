"""ComfyUI installation hook for all Studio speech nodes."""

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
import venv
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.parse import unquote, urlsplit

import httpx
from packaging.tags import sys_tags

SAMPLE_SIZE = 128 * 1024
PROBE_TIMEOUT = 10


def _share_torch_runtime(source, site, torch):
    # Link only the existing PyTorch build, its native backends and pip.
    # Include wheel metadata so pip can satisfy the exact torch pin locally.
    packages = {
        "pip",
        "torch",
        "functorch",
        "torchgen",
        "triton",
        "pytorch_triton",
        "nvidia",
        "cuda",
    }
    # Never let pip replace an incompatible package through a host link.
    if (source / "torchaudio").is_dir():
        try:
            if version("torchaudio") == torch:
                # Some torchaudio wheels bundle torio as a sibling package.
                packages.update(("torchaudio", "torio"))
        except PackageNotFoundError:
            pass
    for entry in source.iterdir():
        name = entry.name
        if name.endswith(".dist-info"):
            name = name.partition("-")[0]
        if name not in packages and not name.startswith(("nvidia_", "cuda_")):
            continue
        if not entry.is_dir():
            continue
        target = site / entry.name
        if os.name == "nt":
            # No administrator privileges or Developer Mode required.
            shutil.copytree(entry, target, copy_function=os.link)
        else:
            target.symlink_to(entry, target_is_directory=True)


async def _probe_torchaudio(client, index, wheels):
    # Resolve a compatible wheel from each mirror, including its CDN redirects.
    try:
        page = await client.get(f"{index}/torchaudio/")
        page.raise_for_status()
        for href in re.findall(r"""href=["']([^"']+)["']""", page.text, re.I):
            filename = unquote(urlsplit(href).path.rsplit("/", 1)[-1])
            if filename in wheels:
                break
        else:
            return None
        headers = {"Range": f"bytes=0-{SAMPLE_SIZE - 1}", "Accept-Encoding": "identity"}
        async with client.stream(
            "GET", page.url.join(href), headers=headers
        ) as response:
            if response.status_code not in (200, 206):
                return None
            async for data in response.aiter_raw(SAMPLE_SIZE):
                if len(data) == SAMPLE_SIZE and data.startswith(b"PK\x03\x04"):
                    return index
                break
    except (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError):
        pass
    return None


async def _fastest_first(indexes, torch):
    if len(indexes) < 2:
        return indexes
    wheels = {f"torchaudio-{torch}-{tag}.whl" for tag in sys_tags()}
    async with httpx.AsyncClient(
        follow_redirects=True, timeout=PROBE_TIMEOUT
    ) as client:
        tasks = [
            asyncio.create_task(_probe_torchaudio(client, index, wheels))
            for index in indexes
        ]
        try:
            for result in asyncio.as_completed(tasks, timeout=PROBE_TIMEOUT):
                winner = await result
                if winner:
                    return [winner, *(i for i in indexes if i != winner)]
        except TimeoutError:
            pass
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    return indexes


def _install_packages(pip, packages, indexes):
    command = [*pip, *packages]
    if not indexes:
        # A manual installation uses the user's normal pip configuration.
        subprocess.run(command, check=True)
        return
    for position, index in enumerate(indexes):
        env = {
            **os.environ,
            "PIP_INDEX_URL": index,
            "UV_DEFAULT_INDEX": index,
            "UV_INDEX_URL": index,
        }
        try:
            subprocess.run(command, env=env, check=True)
        except subprocess.CalledProcessError:
            if position + 1 == len(indexes):
                raise
            continue
        # Try the working source first for the next dependency group.
        if position:
            indexes.insert(0, indexes.pop(position))
        return


def _build(root):
    indexes = json.loads(os.environ.get("STUDIO_PIP_INDEXES", "[]"))
    if not isinstance(indexes, list) or not all(
        isinstance(i, str) and i for i in indexes
    ):
        raise ValueError("Expected a list of package sources.")
    metadata = tomllib.loads(
        Path(__file__).with_name("pyproject.toml").read_text(encoding="utf-8")
    )
    groups = metadata["dependency-groups"]
    venv.create(root, symlinks=os.name != "nt")
    python = root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    site = Path(
        subprocess.check_output(
            [
                python,
                "-I",
                "-c",
                "import sysconfig; print(sysconfig.get_path('purelib'))",
            ],
            text=True,
        ).strip()
    )
    torch = version("torch")
    _share_torch_runtime(Path(sysconfig.get_path("purelib")), site, torch)
    requirements = [*groups["speech"], f"torch=={torch}"]
    pip = [
        python,
        "-I",
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--no-input",
    ]
    if not (site / "torchaudio").is_dir():
        channel = torch.partition("+")[2]
        audio_indexes = indexes
        if re.fullmatch(r"cu[0-9]+|cpu|rocm[0-9.]+|xpu", channel):
            sources = metadata["tool"]["studio"]["torch-indexes"]
            urls = [f"{url.rstrip('/')}/{channel}" for url in sources]
            audio_indexes = asyncio.run(_fastest_first(urls, torch))
        _install_packages(pip, ["--no-deps", f"torchaudio=={torch}"], audio_indexes)
    _install_packages(pip, requirements, indexes)
    # Skip the engines' demo UI, training, transcription and denoising stacks.
    _install_packages(pip, ["--no-deps", *groups["speech-engines"]], indexes)
    # Check the bundled Breeze modules in the same environment as worker.py.
    check = """
import sys
import torch, torchaudio
sys.path.insert(0, sys.argv[1])
from qwen_tts import Qwen3TTSModel, Qwen3TTSTokenizer
from voxcpm import VoxCPM
from breeze_infer.runtime import load_runtime
from breeze_infer.templates import prepare_inputs
"""
    speech = Path(__file__).with_name("speech").absolute()
    subprocess.run([python, "-I", "-c", check, speech], check=True)


def install(root):
    # Virtual environments contain absolute paths. Build in the final location
    # and restore the previous environment if any dependency fails to install.
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        previous = Path(tmp) / "previous"
        if root.exists():
            if root.is_symlink() or not (root / "pyvenv.cfg").is_file():
                raise FileExistsError(f"Another folder already exists at {root}.")
            root.rename(previous)
        try:
            _build(root)
        except BaseException:
            if root.exists():
                root.rename(Path(tmp) / "incomplete")
            if previous.exists():
                previous.rename(root)
            raise


if __name__ == "__main__":
    install(Path(sys.prefix) / "studio-speech")
