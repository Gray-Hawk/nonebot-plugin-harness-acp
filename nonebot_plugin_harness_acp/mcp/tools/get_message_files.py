"""Retrieve selected message attachments into the local file cache.

Authorize the persisted message target before selecting the attachment or resolving
its route. Cache hits and stored URLs need no bot. A failed/missing URL can be
refreshed, then the expired reference recovered by the native attachment source.
Return only verified local metadata, never a signed download URL or partial path.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from nonebot import logger
from nonebot.adapters import Bot
from pydantic import BaseModel, Field

from ...core import qqtpc_api
from ...core.routing import CallerScope
from ...core.storage.file_cache import cached_file_size, is_file_sha256, verified_file_size

_MAX_REFS = 4


class FileRef(BaseModel):
    message_id: int = Field(..., description="DB 主键(get_recent_messages 返回的 id)")
    idx: int = Field(..., ge=0, description="该消息内的文件编号(0 起,独立编号不与图片共享)")


class GetMessageFilesInput(BaseModel):
    refs: list[FileRef] = Field(
        ..., min_length=1, max_length=_MAX_REFS, description="要取文件的 (message_id, idx) 引用,最多 4 个"
    )


class FileResult(BaseModel):
    message_id: int
    idx: int
    available: bool
    file_name: str | None = None
    local_path: str | None = None
    sha256: str | None = None
    actual_size: int | None = None
    reason: str | None = None
    """不可用原因:not_found(message_id 不存在或越权) / download_failed(下载失败)。"""
    error: str | None = None
    """可见错误说明(仅失败时);绝不携带半截路径。"""


class GetMessageFilesResult(BaseModel):
    results: list[FileResult]


def _find_row(rows: list[dict[str, Any]], idx: int) -> dict[str, Any] | None:
    for r in rows:
        if r["idx"] == idx:
            return r
    return None


def _resolve_cached(row: dict[str, Any], cache, sha: str) -> tuple[Path, int] | None:
    """Prefer the committed path, then try verified content-addressed aliases."""
    expected_size = row["actual_size"] if row["actual_size"] is not None else row["size"] or None
    path = Path(row["local_path"]) if row["local_path"] else None
    if path is not None:
        size = (cached_file_size(path, expected_size) if expected_size is not None
                else verified_file_size(path, sha, None))
        if size is not None:
            return path, size
    if is_file_sha256(sha):
        return cache.find_verified(sha, expected_size, exclude=path)
    return None


async def _try_download(downloader, url: str, file_name: str, expected_size: int, expected_sha256: str | None):
    """下载并折返回 (DownloadedFile | None, error | None)。"""
    try:
        kwargs = {"expected_sha256": expected_sha256} if expected_sha256 is not None else {}
        return await downloader.download(url, file_name, expected_size=expected_size, **kwargs), None
    except Exception as exc:
        if type(exc).__name__ == "FileDownloadError":
            return None, str(exc)
        return None, f"download error ({type(exc).__name__})"


async def get_message_files_impl(
    inp: GetMessageFilesInput,
    *,
    store,
    cache,
    downloader,
    bot_resolver,
    scope: CallerScope | None,
    milky_bot_resolver: Callable[[str], Bot | None] | None = None,
) -> GetMessageFilesResult:
    """按入参顺序取回文件;越权/不存在 → not_found,下载失败 → download_failed。"""
    mids = [r.message_id for r in inp.refs]
    targets = store.get_message_targets(mids)
    files_by_mid = store.get_message_files(mids)

    results: list[FileResult] = []
    for ref in inp.refs:
        mid, idx = ref.message_id, ref.idx
        target = targets.get(mid)
        if target is None or scope is None or not scope.allows_chat(target[0], group_id=target[1], user_id=target[2]):
            if target is not None:
                logger.warning(
                    f"[ACP MCP] get_message_files 越权 message_id 已按 not_found 处理: "
                    f"{mid} (caller: {'unresolved' if scope is None else scope.describe()})"
                )
            results.append(FileResult(message_id=mid, idx=idx, available=False, reason="not_found"))
            continue
        rows = files_by_mid.get(mid, [])
        row = _find_row(rows, idx)
        if row is None:
            results.append(FileResult(message_id=mid, idx=idx, available=False, reason="not_found"))
            continue
        results.append(await _fetch_one(
            mid, idx, row, rows, target, store, cache, downloader, bot_resolver, milky_bot_resolver,
        ))
    return GetMessageFilesResult(results=results)


async def _fetch_one(
    mid: int,
    idx: int,
    row: dict[str, Any],
    rows: list[dict[str, Any]],
    target: tuple[str, str | None, str],
    store,
    cache,
    downloader,
    bot_resolver,
    receiving_bot_resolver: Callable[[str], Bot | None] | None,
) -> FileResult:
    file_name = row["name"] or f"file_{mid}_{idx}"
    expected_size = row["actual_size"] if row["actual_size"] is not None else row["size"] or 0
    sha = row["sha256"]
    expected_sha = sha if sha and is_file_sha256(sha) else None

    def found(path: Path, digest: str, actual: int) -> FileResult:
        return FileResult(
            message_id=mid, idx=idx, available=True, file_name=file_name,
            local_path=str(path), sha256=digest, actual_size=actual,
        )

    async def committed() -> FileResult | None:
        winner = _find_row(store.get_message_files([mid]).get(mid, []), idx)
        if winner is not None and winner["sha256"]:
            hit = await asyncio.to_thread(_resolve_cached, winner, cache, winner["sha256"])
            if hit is not None:
                return found(hit[0], winner["sha256"], hit[1])
        return None

    previous = dict(previous_sha=sha, previous_path=row["local_path"])
    hit = await asyncio.to_thread(_resolve_cached, row, cache, sha) if sha else None
    if hit is not None:
        cached, actual = hit
        if str(cached) == row["local_path"] or store.update_file_download(
            mid, idx, sha256=sha, local_path=str(cached), actual_size=actual, **previous,
        ):
            return found(cached, sha, actual)
        winner = await committed()
        if winner is not None:
            return winner

    url, file_id, message_id = row["url"], row["file_id"], row["qq_message_id"]
    dl = None
    last_err: str | None = None
    verified_url: str | None = None
    attempted: set[str] = set()

    async def download(candidate: str, *, renewed_grant: bool = False):
        nonlocal dl, last_err, verified_url
        if candidate in attempted and not renewed_grant:
            return
        attempted.add(candidate)
        dl, last_err = await _try_download(downloader, candidate, file_name, expected_size, expected_sha)
        if dl is not None:
            verified_url = candidate if candidate != url else None

    if url:
        await download(url)

    if dl is None and (file_id or message_id):
        source = qqtpc_api.attachment_locator(
            target, row, bot_resolver=bot_resolver, receiving_bot_resolver=receiving_bot_resolver,
        )
        last_err = source.route_error or last_err
        grant = None
        if file_id and source.kind == "file":
            grant = await qqtpc_api.resolve_attachment_url(source, file_id, previous_url=url)
            last_err = grant.error or last_err
            if grant.url:
                await download(grant.url, renewed_grant=True)

        # Preserve the old migration boundary: an untyped row needs an ID
        # that identifies this attachment alone before native readback.
        if dl is None and (source.kind is not None or not any(
            other["idx"] != idx and other["file_id"] == file_id for other in rows
        )):
            refreshed = await qqtpc_api.recover_attachment_reference(source, file_id=file_id)
            if refreshed is not None:
                if refreshed.url:
                    await download(refreshed.url)
                if dl is None and refreshed.kind == "file" and (grant is None or not grant.url):
                    # Exact native readback can restore the platform's old ID
                    # mapping even when the file segment has no download URL.
                    recovered_grant = await qqtpc_api.resolve_attachment_url(
                        replace(source, kind="file"), file_id, previous_url=url,
                    )
                    last_err = recovered_grant.error or last_err
                    if recovered_grant.url:
                        await download(recovered_grant.url)

    if dl is None:
        err = last_err or "no downloadable url"
        if not store.update_file_failed(mid, idx, error=err):
            winner = await committed()
            if winner is not None:
                return winner
    elif store.update_file_download(
        mid, idx, sha256=dl.sha256, local_path=str(dl.path), actual_size=dl.size,
        url=verified_url, **previous,
    ):
        return found(dl.path, dl.sha256, dl.size)
    else:
        winner = await committed()
        if winner is not None:
            return winner
        err = "verified download could not be committed"
    return FileResult(
        message_id=mid, idx=idx, available=False, reason="download_failed",
        file_name=file_name, error=err,
    )
