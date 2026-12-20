"""Instance location, policy, active sessions and job progress."""

import asyncio
import stat
import sys
import tomllib
from pathlib import Path

from .common import endpoint


def _project_version(folder):
    path = folder / "pyproject.toml"
    limit = 64 * 1024
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            return None
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
        if len(data) <= limit:
            project = tomllib.loads(data.decode("utf-8")).get("project")
            version = project.get("version") if isinstance(project, dict) else None
            if isinstance(version, str) and len(version) <= 64:
                return version.strip() or None
    except (OSError, ValueError, RecursionError):
        pass
    return None


def _plugin_versions(roots):
    versions = {}
    for root in map(Path, roots):
        for parent in (root, root / ".disabled"):
            try:
                for folder in parent.iterdir():
                    if folder.name.startswith(".") or folder.name == "__pycache__":
                        continue
                    key = folder.name.lower()
                    if key not in versions and (version := _project_version(folder)):
                        versions[key] = version
            except OSError:
                continue
    return versions


def _scene():
    for directory, scene in (
        ("/.autodl/MiniMax", "autodl-app"),
        ("/root/autodl-tmp", "autodl-container"),
    ):
        try:
            if Path(directory).is_dir():
                return scene
        except PermissionError:
            # A non-root process may not be able to traverse /root.
            continue
    return "standard"


def register(routes, folder_paths):
    # The data directory can be moved independently with --base-directory.
    directory = str(Path(folder_paths.__file__).resolve().parent)

    @routes.get("/studio-manager/instance")
    @endpoint
    async def instance(request):
        result = {"scene": _scene(), "directory": directory}
        if request.query.get("include") == "plugin_versions":
            roots = folder_paths.get_folder_paths("custom_nodes")
            result["plugin_versions"] = await asyncio.to_thread(_plugin_versions, roots)
        # Read only the running Manager's policy. Never import or start it here.
        core = sys.modules.get("comfyui_manager.glob.manager_core")
        if core is not None and hasattr(core, "get_config"):
            config = core.get_config()
            result["manager"] = {
                key: config.get(key) for key in ("network_mode", "security_level")
            }
        return result

    @routes.get("/studio-manager/active-client")
    @endpoint
    async def active_client(request):
        from server import PromptServer

        # ComfyUI reinserts a session at the end of sockets when it reconnects.
        sockets = PromptServer.instance.sockets
        latest = next(
            (sid for sid in reversed(sockets) if not sockets[sid].closed), None
        )
        return {"client_id": latest}

    @routes.get("/studio-manager/progress/{prompt_id}")
    @endpoint
    async def progress(request):
        from comfy_execution.progress import NodeState, get_progress_state

        registry = get_progress_state()
        if registry.prompt_id == request.match_info["prompt_id"]:
            for entry in reversed(tuple(registry.nodes.values())):
                node = entry.copy()
                if node["state"] == NodeState.Running and (
                    node["max"] > 1 or node["value"] > 0
                ):
                    return {"value": node["value"], "max": node["max"]}
        return {}
