"""One lifecycle for file downloads, incoming uploads and model installations."""

import asyncio
import errno
import threading
import uuid
from contextlib import ExitStack

from .providers import DownloadError, parse_source
from .sources import fastest, validate_alternatives
from .worker import TransferWorker, download_message


def public_task(task):
    """Report only operations that can safely run at this point."""
    task = task.copy()
    resumable = task.pop("_resumable", False)
    status = task["status"]
    actions = []
    if status == "queued" or (
        status == "running" and task["phase"] in ("testing", "download", "upload")
    ):
        actions.append("stop")
    if status in ("failed", "stopped") and resumable:
        actions.append("retry")
    if status in ("completed", "failed", "stopped") or (
        resumable and "stop" in actions
    ):
        actions.append("discard")
    task["actions"] = actions
    return task


def error_message(exc, phase):
    if isinstance(exc, DownloadError):
        return str(exc)
    if isinstance(exc, FileExistsError):
        return "A file or folder name conflicts with an existing item. Check the name and try again."
    if isinstance(exc, PermissionError):
        return "Could not write to the selected folder. Check its permissions."
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return "Not enough disk space."
    if phase in ("testing", "download"):
        # SDK errors may include signed URLs or private credentials.
        return download_message(exc)
    if phase == "upload":
        return "The upload is incomplete. Select the file again."
    if isinstance(exc, ValueError):
        return str(exc)
    return "The transfer could not finish. Check the destination and try again."


class Transfer:
    """Per-attempt state. Only the public task survives after cleanup."""

    def __init__(
        self, manager, kind, root, path, name, phase, *, task_id=None, body=None
    ):
        self.manager = manager
        self.library = manager.library
        self.scope = ExitStack()
        self.worker = TransferWorker()
        self.body = body
        self.done = threading.Event()
        self.sources = []
        self.order = []
        self.task = {
            "id": task_id or uuid.uuid4().hex,
            "kind": kind,
            "root": root,
            "path": path,
            "name": name,
            "phase": phase,
            "status": "queued",
            "received": 0,
            "total": body.length if body else None,
            "error": None,
        }

    def update(self, **changes):
        with self.manager.lock:
            self.worker.check()
            self.task.update(changes)

    def progress(self, received, total):
        self.update(received=received, total=total)

    def stop(self):
        self.worker.stop()
        if self.body:
            self.body.stop()

    def set_sources(self, primary, alternatives):
        if alternatives is None:
            return
        validate_alternatives(alternatives, primary.get("files"))
        if not alternatives:
            return
        self.sources = [primary, *alternatives]
        self.order = list(range(len(self.sources)))
        self.task["phase"] = "testing"
        self.task.pop("provider", None)
        if self.task.get("_resumable"):
            self.record["alternatives"] = alternatives

    def select_source(self):
        if self.sources:
            winner = asyncio.run(
                fastest(self.sources, self.manager.token_for, self.worker.check)
            )
            self.order.remove(winner)
            self.order.insert(0, winner)
            self.update(phase="download")

    def fetch(
        self,
        url,
        work,
        progress,
        sha256=None,
        *,
        direct=False,
        anonymous=False,
        member=None,
    ):
        if not self.sources:
            return self._fetch(url, work, progress, sha256, direct, anonymous)

        # Keep partial downloads isolated. A failed mirror may have different bytes
        # even when two servers report the same Last-Modified date.
        for index in self.order:
            self.worker.check()
            source = self.sources[index]
            url = source["files"][member] if member else source["url"]
            digest = sha256 if member else source.get("sha256")
            folder = work / f"source-{index}"
            folder.mkdir(mode=0o700, exist_ok=True)
            if folder.is_symlink():
                raise DownloadError("The temporary download folder is unavailable.")
            try:
                path = self._fetch(
                    url,
                    folder,
                    progress,
                    digest,
                    direct,
                    source.get("anonymous", False),
                )
            except DownloadError:
                self.worker.check()
                if index == self.order[-1]:
                    raise
                continue
            # Prefer the working source for the remaining files of a bundle.
            self.order.remove(index)
            self.order.insert(0, index)
            return path

    def _fetch(self, url, work, progress, sha256, direct, anonymous):
        token = None
        try:
            # A custom mirror must never inherit a provider SDK or its credentials.
            source = None if anonymous else parse_source(url)
        except DownloadError:
            # An archive endpoint need not be an individual file in a hub.
            if not direct:
                raise
            source = None
        if source and source.provider != "http":
            token = self.manager.token_for(source.provider)
        if self.sources:
            self.update(provider=source.provider if source else "http")
        path = self.worker.run(
            url, work, token, progress, sha256=sha256, direct=source is None
        )
        path = path.resolve(strict=True)
        if not path.is_relative_to(work) or not path.is_file():
            raise DownloadError("No complete download file found, please try again.")
        return path
