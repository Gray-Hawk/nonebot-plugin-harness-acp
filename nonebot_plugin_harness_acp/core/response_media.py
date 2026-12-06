"""Extract outbound text and media from a completed assistant reply."""
from __future__ import annotations

import re

from .media_patterns import _MD_IMAGE_PATTERN, _MEDIA_TAG_PATTERN
from .media_whitelist import inline_local_media_images

# 输出被截断时 markdown 图片可能停在 base64 中途,没有闭合 `)`。半截 base64
# 解出来是坏图,平台要么拒收要么显示破图,还会把“上游截断了回复”伪装成“发图成功”,
# 所以只留占位、不投递(投递前的合法性最终判定在 outbound._parse_image_data_url)。
_TRUNCATED_MD_IMAGE_PATTERN = re.compile(r"!\[[^\]]*\]\(data:image/[\w.+-]+;base64,[A-Za-z0-9+/=\s]*$")
_TRUNCATED_IMAGE_PLACEHOLDER = "[图片传输不完整]"


def extract_response_media(text: str) -> tuple[str, list[str], list[str]]:
    """从 Agent 回复中提取 markdown 图片 / MEDIA: 标签 URL,返回 (清洗后文本, URL 列表, 本地文件路径列表)。

    入口先把白名单内的本地**图片**路径内联成 data:image(补齐只在部分上游
    路径执行的内联步骤, 幂等);此后两种标签同一套分流规则:
    http(s) 与 data:image/…;base64 进媒体列表;
    本地路径进入 file_paths 供 send_local_files 按白名单上传，标签不进入正文；
    非图片 data: 载荷直接去掉。
    """
    text = inline_local_media_images(text)
    media_urls: list[str] = []
    file_paths: list[str] = []

    def _collect(ref: str) -> str:
        # data:image/…;base64 是 api_server 对本地生成图片(≤5MB)的内联形态,
        # 与 http(s) 同样要进 media 列表;解码与合法性校验在 outbound 侧做。
        if ref.startswith(("http://", "https://", "data:image/")):
            media_urls.append(ref)
        elif not ref.startswith("data:"):
            file_paths.append(ref)
        return ""

    def _md_image_repl(m: re.Match) -> str:
        return _collect(m.group(2))

    def _media_tag_repl(m: re.Match) -> str:
        return _collect(m.group(1))

    cleaned = _MD_IMAGE_PATTERN.sub(_md_image_repl, text)
    cleaned = _MEDIA_TAG_PATTERN.sub(_media_tag_repl, cleaned)
    cleaned = _TRUNCATED_MD_IMAGE_PATTERN.sub(_TRUNCATED_IMAGE_PLACEHOLDER, cleaned)

    return cleaned.strip(), media_urls, file_paths
