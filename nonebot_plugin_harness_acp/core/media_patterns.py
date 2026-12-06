"""出站媒体引用形态正则（单一来源）。

上游内联收口 media_whitelist.inline_local_media_images 与下游提取
response_media.extract_response_media 必须对同一组形态匹配；任何一侧放宽/收紧
而另一侧不动，就会导致不一致（例如整段 base64 当普通文本发出）。

无依赖小模块，供 media_whitelist、response_media 等模块共同导入，避免循环引用。
"""

from __future__ import annotations

import re

# `![alt](ref)` markdown 图片引用
_MD_IMAGE_PATTERN = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
# `MEDIA:ref` 标签形态
_MEDIA_TAG_PATTERN = re.compile(r"MEDIA:(\S+)")
