"""Browse the group library or download one selected file.

The server injects the resolved bot and downloader. This tool authorizes the
request and paginates normalized rows or validates bytes via the shared
FileDownloader. Only committed local metadata is returned, never a signed URL.
"""

from __future__ import annotations

from nonebot import logger
from pydantic import BaseModel, Field

from ...core import platform_compat, qqtpc_api
from ...core.routing import CallerScope
from ...core.storage.file_downloader import FileDownloadError
from ..auth import scope_refusal


class BrowseGroupFilesInput(BaseModel):
    adapter: str = Field(..., description="Adapter name (lowercased), e.g. 'ob11'")
    group_id: str = Field(..., description="Group ID")
    folder_id: str | None = Field(
        default=None, description="指定子目录;None = 浏览根目录"
    )
    offset: int = Field(default=0, ge=0, description="分页起始偏移(0 起)")
    limit: int = Field(default=100, ge=1, le=200, description="每页条数上限 200")


class GroupFolderView(BaseModel):
    folder_id: str
    folder_name: str
    total_file_count: int | None = None
    create_time: int | None = None
    creator: int | None = None
    creator_name: str | None = None


class GroupFileView(BaseModel):
    file_id: str
    file_name: str
    file_size: int | None = None
    busid: int | None = None
    upload_time: int | None = None
    dead_time: int | None = None
    modify_time: int | None = None
    download_times: int | None = None
    uploader: int | None = None
    uploader_name: str | None = None


class BrowseGroupFilesResult(BaseModel):
    ok: bool
    error: str | None = None
    file_count: int | None = None
    """平台报告的文件总数，无法取得时留空。"""
    limit_count: int | None = None
    used_space: int | None = None
    total_space: int | None = None
    total: int = 0
    """本次列表(目录 + 文件)分页前的总条数。"""
    folders: list[GroupFolderView] = Field(default_factory=list)
    files: list[GroupFileView] = Field(default_factory=list)


class DownloadGroupFileInput(BaseModel):
    adapter: str = Field(..., description="Adapter name (lowercased), e.g. 'ob11'")
    group_id: str = Field(..., description="Group ID")
    file_id: str = Field(..., description="浏览结果里的 file_id")
    file_name: str = Field(default="group_file.bin", description="落地文件名")
    expected_size: int = Field(default=0, ge=0, description="预期大小(字节);0 = 不预检")
    busid: int | None = Field(default=None, description="浏览结果提供的 busid；未知时不传")


class DownloadGroupFileResult(BaseModel):
    ok: bool
    error: str | None = None
    file_name: str | None = None
    local_path: str | None = None
    size: int | None = None
    sha256: str | None = None


def _paginate(
    folders: list[GroupFolderView],
    files: list[GroupFileView],
    offset: int,
    limit: int,
) -> tuple[int, list[GroupFolderView], list[GroupFileView]]:
    """目录在前、文件在后合成一条序列,按 offset/limit 切片。"""
    folder_count = len(folders)
    end = offset + limit
    return (folder_count + len(files), folders[offset:end],
            files[max(0, offset - folder_count):max(0, end - folder_count)])


def _refusal(adapter: str, group_id: str, scope: CallerScope | None) -> str | None:
    refusal = scope_refusal(adapter, group_id, scope)
    if refusal is not None:
        return refusal
    if not platform_compat.capabilities(adapter).group_files:
        return f"group file library is unsupported on adapter {adapter!r}"
    return None


async def browse_group_files_impl(
    inp: BrowseGroupFilesInput,
    *,
    bot,
    scope: CallerScope | None,
) -> BrowseGroupFilesResult:
    """浏览群文件(只读)，以目录在前的顺序分页。"""
    refusal = _refusal(inp.adapter, inp.group_id, scope)
    if refusal is not None:
        return BrowseGroupFilesResult(ok=False, error=refusal)
    try:
        listing = await qqtpc_api.list_group_library(
            bot, adapter=inp.adapter, group_id=inp.group_id, folder_id=inp.folder_id,
        )
    except qqtpc_api.GroupLibraryLookupError as exc:
        return BrowseGroupFilesResult(ok=False, error=str(exc))

    folders = [GroupFolderView(**row) for row in listing.folders]
    files = [GroupFileView(**row) for row in listing.files]
    total, page_folders, page_files = _paginate(folders, files, inp.offset, inp.limit)
    return BrowseGroupFilesResult(
        ok=True, total=total, folders=page_folders, files=page_files, **listing.capacity,
    )


async def download_group_file_impl(
    inp: DownloadGroupFileInput,
    *,
    bot,
    scope: CallerScope | None,
    downloader,
) -> DownloadGroupFileResult:
    """按 file_id 下载已选文件，返回本地路径、大小与校验值。"""
    refusal = _refusal(inp.adapter, inp.group_id, scope)
    if refusal is not None:
        return DownloadGroupFileResult(ok=False, error=refusal)
    try:
        url = await qqtpc_api.resolve_group_file_url(
            bot, adapter=inp.adapter, group_id=inp.group_id, file_id=inp.file_id, busid=inp.busid,
        )
    except qqtpc_api.GroupLibraryLookupError as exc:
        return DownloadGroupFileResult(ok=False, error=str(exc))
    if not url:
        logger.warning(f"[MCP group_files] 未取得下载链接 group={inp.group_id} file={inp.file_id}")
        return DownloadGroupFileResult(ok=False, error="未取得下载链接")

    try:
        result = await downloader.download(
            url, file_name=inp.file_name, expected_size=inp.expected_size
        )
    except FileDownloadError as exc:
        logger.warning(f"[MCP group_files] download 校验失败: {exc}")
        return DownloadGroupFileResult(ok=False, error=str(exc))
    except Exception as exc:
        logger.warning(f"[MCP group_files] download 失败 ({type(exc).__name__})")
        return DownloadGroupFileResult(ok=False, error="下载失败(见 bot 日志)")
    if result is None:
        return DownloadGroupFileResult(ok=False, error="下载失败(无结果)")

    path = getattr(result, "path", None)
    if path is None:
        return DownloadGroupFileResult(ok=False, error="下载失败(无本地路径)")
    return DownloadGroupFileResult(
        ok=True,
        file_name=inp.file_name,
        local_path=str(path),
        size=getattr(result, "size", None),
        sha256=getattr(result, "sha256", None),
    )
