"""ComfyUI installation hook for all Studio speech nodes."""

import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
import venv
from importlib.metadata import version
from pathlib import Path


def _share_torch_runtime(source, site):
    # Link only the existing PyTorch build, its native backends and pip.
    # Include wheel metadata so pip can satisfy the exact torch pin locally.
    packages = {
        "pip",
        "torch",
        "torchaudio",
        "functorch",
        "torchgen",
        "triton",
        "pytorch_triton",
        "nvidia",
        "cuda",
    }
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
    groups = tomllib.loads(
        Path(__file__).with_name("pyproject.toml").read_text(encoding="utf-8")
    )["dependency-groups"]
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
    _share_torch_runtime(Path(sysconfig.get_path("purelib")), site)
    torch = version("torch")
    requirements = [*groups["speech"], f"torch=={torch}"]
    if not (site / "torchaudio").is_dir():
        requirements.append(f"torchaudio=={torch}")
    pip = [
        python,
        "-I",
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--no-input",
    ]
    _install_packages(pip, requirements, indexes)
    # Skip the engines' demo UI, training, transcription and denoising stacks.
    _install_packages(pip, ["--no-deps", *groups["speech-engines"]], indexes)
    # Check the bundled Breeze modules in the same environment as worker.py.
    check = """
import sys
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
