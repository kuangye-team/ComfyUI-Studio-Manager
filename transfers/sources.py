"""Compare small samples on the instance that will download the model."""

import asyncio
import re
from urllib.parse import urlsplit

SAMPLE_SIZE = 128 * 1024
PROBE_TIMEOUT = 10


def check_url(url):
    if not isinstance(url, str) or not url or len(url) > 16384:
        raise ValueError("Enter a download link for the file.")
    parts = urlsplit(url)
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.username is not None
    ):
        raise ValueError("Enter a valid download link for the file.")
    return parts


def validate_alternatives(alternatives, files=None):
    if not isinstance(alternatives, list):
        raise ValueError("Select a model source.")  # noqa: TRY004 -- invalid request payload
    for source in alternatives:
        if (
            not isinstance(source, dict)
            or not source
            or not isinstance(source.get("anonymous", False), bool)
        ):
            raise ValueError("Select a model source.")
        if files is None:
            if source.keys() - {"url", "anonymous", "sha256"} or not isinstance(
                source.get("sha256", ""), str
            ):
                raise ValueError("Select a model source.")
            check_url(source.get("url"))
        else:
            links = source.get("files")
            if (
                source.keys() - {"files", "anonymous"}
                or not isinstance(links, dict)
                or links.keys() != files.keys()
            ):
                raise ValueError("The model file requirement is invalid.")
            for url in links.values():
                check_url(url)


def sample_file(files):
    # Probe the same weight on each mirror, not a small config or a repository page.
    weights = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt")
    return next(
        (name for name in files if name.lower().endswith(weights)), next(iter(files))
    )


def probe_headers(url, anonymous, token_for):
    headers = {"Range": f"bytes=0-{SAMPLE_SIZE - 1}", "Accept-Encoding": "identity"}
    if anonymous:
        return headers
    parts = urlsplit(url)
    provider = {
        "huggingface.co": "huggingface",
        "modelscope.cn": "modelscope",
        "modelscope.ai": "modelscope",
    }.get(parts.netloc.lower())
    if provider and parts.scheme == "https":
        token = token_for(provider)
        if token:
            headers["Authorization"] = f"Bearer {token}"
    return headers


def sample_response(response):
    headers = response.headers
    if (
        headers.get("content-type", "")
        .lower()
        .startswith(("text/html", "application/json"))
    ):
        return False
    if headers.get("content-encoding", "identity").lower() != "identity":
        return False
    if response.status_code == 206:
        match = re.fullmatch(
            rf"bytes 0-{SAMPLE_SIZE - 1}/(\d+)", headers.get("content-range", "")
        )
        return match is not None and int(match[1]) >= SAMPLE_SIZE
    return response.status_code == 200


async def fastest(sources, token_for, check):
    import httpx

    member = sample_file(sources[0]["files"]) if "files" in sources[0] else None

    async def probe(index, source):
        url = source["files"][member] if member else source["url"]
        try:
            headers = probe_headers(url, source.get("anonymous", False), token_for)
            async with client.stream("GET", url, headers=headers) as response:
                if not sample_response(response):
                    return None
                async for data in response.aiter_raw(SAMPLE_SIZE):
                    invalid = (
                        b"<!doctype html",
                        b"<html",
                        b"version https://git-lfs.github.com/spec/",
                    )
                    if len(data) < SAMPLE_SIZE or data.lstrip().lower().startswith(
                        invalid
                    ):
                        return None
                    return index
        except (OSError, ValueError, httpx.HTTPError, httpx.InvalidURL):
            pass
        return None

    # Bound the whole race, cancel losing streams, and keep Stop responsive.
    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=PROBE_TIMEOUT,
        limits=httpx.Limits(max_connections=8),
    ) as client:
        pending = {
            asyncio.create_task(probe(i, source)) for i, source in enumerate(sources)
        }
        deadline = asyncio.get_running_loop().time() + PROBE_TIMEOUT
        try:
            while pending and asyncio.get_running_loop().time() < deadline:
                check()
                done, pending = await asyncio.wait(
                    pending, timeout=0.1, return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    winner = task.result()
                    if winner is not None:
                        return winner
        finally:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
    return 0
