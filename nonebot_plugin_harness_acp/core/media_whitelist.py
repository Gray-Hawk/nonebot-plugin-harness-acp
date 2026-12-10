"""本部署补丁: 本地文件投递白名单校验 + 本地图片内联。

两个用途:
  1. inline_local_media_images —— 流式收口的 MEDIA:/本地图片路径 → data URL
     (补上游 _resolve_media_to_data_urls 只在非流式路径执行的缺口)。
  2. validate_local_file —— send_local_files(outbound) 上传群/私聊文件前的判定。

安全思路与上游 validate_media_delivery_path 相反: 上游是 denylist(凭据清单随版本
演进, 复刻必漂移), 插件侧是**白名单**——只有落在白名单根内的已存在普通文件才放行。
无法通过校验的路径不上传，也不生成成功提示。
默认只放行插件定制目录下的 scratch；其他目录由 media_config.yaml 的
media_allow_dirs 显式追加。不根据 Agent 的工作目录或缓存位置推断投递权限。
"""

from __future__ import annotations

import base64
import os
import re
from pathlib import Path

from nonebot import logger

from ..config import resolve_custom_dir
from .media_config import load_media_config
from .media_patterns import _MD_IMAGE_PATTERN, _MEDIA_TAG_PATTERN

# 图片内联的尺寸上限, 与上游 _MEDIA_DATA_URL_MAX_BYTES 对齐(5MB)。
_INLINE_IMAGE_MAX_BYTES = 5 * 1024 * 1024

_IMAGE_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}

# 出站媒体引用形态正则已收口至 core/media_patterns.py 单点定义：
# response_media 的提取与本模块的内联共用同一组正则。import 见文件头。


def allowed_roots() -> list[Path]:
    """逐次解析插件 scratch 和显式配置的投递目录。"""
    custom_dir = resolve_custom_dir()
    roots = [custom_dir / "scratch"] if custom_dir is not None else []
    extra = load_media_config().media_allow_dirs or ""
    for chunk in extra.split(os.pathsep):
        chunk = chunk.strip()
        if not chunk:
            continue
        roots.append(Path(os.path.expanduser(chunk)))
    resolved: list[Path] = []
    for r in roots:
        try:
            resolved.append(r.resolve(strict=False))
        except (OSError, RuntimeError, ValueError):
            continue
    return resolved


def is_image_path(raw_path: str | Path) -> bool:
    """图片扩展名判定：图片走图片消息通道，不能被当成文件上传发出去。"""
    return Path(str(raw_path)).suffix.lower() in _IMAGE_MIME


def resolve_local_file(raw_path: str, *, max_bytes: int) -> tuple[Path | None, str | None]:
    """白名单判定的可解释版本：返回 (path, None) 或 (None, 给调用方看的原因)。

    判定顺序固定：可解析 → 绝对路径 → 存在 → 普通文件 → 尺寸 → 白名单根。
    失败原因只描述本地事实；白名单根必须回报，否则模型无法知道该把文件放到哪里。
    """
    raw = (raw_path or "").strip()
    if not raw:
        return None, "empty path"
    try:
        p = Path(os.path.expanduser(raw.strip('"').strip("'")))
    except (OSError, RuntimeError, ValueError):
        return None, "path cannot be parsed"
    if not p.is_absolute():
        return None, "path must be absolute"
    try:
        resolved = p.resolve(strict=True)  # 解 symlink；不存在即失败
    except FileNotFoundError:
        return None, "file does not exist"
    except (OSError, RuntimeError, ValueError):
        return None, "path cannot be resolved"
    if not resolved.is_file():
        return None, "path is not a regular file"
    try:
        size = resolved.stat().st_size
    except OSError:
        return None, "file cannot be read"
    if size > max_bytes:
        return None, f"file is larger than the {max_bytes}-byte limit"
    roots = allowed_roots()
    for root in roots:
        if resolved == root or root in resolved.parents:
            return resolved, None
    allowed = os.pathsep.join(str(root) for root in roots) or "(none configured)"
    return None, f"path is outside the allowlisted roots: {allowed}"


def validate_local_file(raw_path: str, *, max_bytes: int) -> Path | None:
    """白名单判定的布尔薄壳：调用方只需要放行/拒绝时用（判定见 resolve_local_file）。"""
    return resolve_local_file(raw_path, max_bytes=max_bytes)[0]


def _image_to_data_url(path: Path) -> str | None:
    mime = _IMAGE_MIME.get(path.suffix.lower())
    if mime is None:
        return None
    try:
        b64 = base64.b64encode(path.read_bytes()).decode()
    except OSError:
        return None
    return f"data:{mime};base64,{b64}"


def inline_local_media_images(text: str) -> str:
    """把文本里的本地图片引用(MEDIA:/path 与 ![..](/path))换成 data:image URL。

    只处理白名单内、≤5MB、图片扩展名的引用; 其余(白名单外/非图片/不存在/超限)
    原样保留——下游 extract_response_media 会把它们收成 file_paths 或换占位符,
    行为与现状一致。已是 http(s)/data: 的引用不动。
    """
    if not text or ("MEDIA:" not in text and "](" not in text):
        return text

    def _convert(ref: str) -> str | None:
        if ref.startswith(("http://", "https://", "data:")):
            return None
        p = validate_local_file(ref, max_bytes=_INLINE_IMAGE_MAX_BYTES)
        if p is None:
            return None
        return _image_to_data_url(p)

    def _md_repl(m: re.Match) -> str:
        url = _convert(m.group(2))
        return f"![{m.group(1)}]({url})" if url else m.group(0)

    def _tag_repl(m: re.Match) -> str:
        # 包成 markdown 图片形态,与非流式上游 _resolve_media_to_data_urls 的
        # ![image](data:...) 输出对齐:裸 data: URL 不匹配 extract_response_media
        # 的 _MD_IMAGE_PATTERN/_MEDIA_TAG_PATTERN,会原样留在文本里发进群。
        url = _convert(m.group(1))
        return f"![image]({url})" if url else m.group(0)

    try:
        out = _MD_IMAGE_PATTERN.sub(_md_repl, text)
        out = _MEDIA_TAG_PATTERN.sub(_tag_repl, out)
        return out
    except Exception:
        logger.warning("[ACP] 本地图片内联异常, 返回原文", exc_info=True)
        return text
