"""Validate outbound standard content without reading or resolving resources."""
from __future__ import annotations

import base64
import binascii
from collections.abc import Sequence
import re
from urllib.parse import urlsplit

from .rpc import ACPRequestError

_URI = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:(?:[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=\-]|%[A-Fa-f0-9]{2})+")


def _uri(value) -> bool:
    if not isinstance(value, str) or not _URI.fullmatch(value):
        return False
    try:
        parsed = urlsplit(value)
        if parsed.scheme in ('http', 'https'):
            return bool(parsed.hostname) and (parsed.port is None or parsed.port > 0)
        return True
    except ValueError:
        return False


def _text(value) -> bool:
    return isinstance(value, str) and bool(value)


def _binary(value) -> bool:
    if not _text(value):
        return False
    try:
        return bool(base64.b64decode(value, validate=True))
    except (binascii.Error, ValueError):
        return False


def _valid(block: dict) -> bool:
    kind = block['type']
    if kind == 'text':
        return _text(block.get('text'))
    if kind == 'image':
        return (_binary(block.get('data')) and _text(block.get('mimeType'))
                and (block.get('uri') is None or _uri(block['uri'])))
    if kind == 'resource_link':
        size = block.get('size')
        return (_uri(block.get('uri')) and _text(block.get('name'))
                and (size is None or type(size) is int and size >= 0)
                and all(block.get(k) is None or isinstance(block[k], str) for k in ('mimeType', 'description', 'title')))
    if kind == 'resource':
        resource = block.get('resource')
        if not isinstance(resource, dict) or not _uri(resource.get('uri')):
            return False
        if resource.get('mimeType') is not None and not isinstance(resource['mimeType'], str):
            return False
        return ((_text(resource['text']) if 'text' in resource else _binary(resource.get('blob')))
                and not ('text' in resource and 'blob' in resource))
    return False


def prompt_blocks(blocks: Sequence[dict], allowed: set[str]) -> list[dict]:
    if not isinstance(blocks, Sequence) or not blocks:
        raise ACPRequestError(-32602, 'ACP prompt content must not be empty')
    if not all(isinstance(b, dict) and isinstance(b.get('type'), str) and b['type'] in allowed for b in blocks):
        raise ACPRequestError(-32602, 'Unsupported ACP prompt content')
    if not all(_valid(b) for b in blocks):
        raise ACPRequestError(-32602, 'Invalid ACP prompt content')
    return list(blocks)
