"""The live session interface shared by ACP transports inside NB."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Protocol

from .rpc import ACPError
from .session import Session

CLIENT_INFO = {'name': 'nonebot-acp-client', 'version': '0.1.0'}
UpdateCallback = Callable[[str, dict], None]
PermissionCallback = Callable[[str, dict], Awaitable[str | None]]


class PromptNotSubmitted(ACPError):
    """The client rejected the input locally without sending a prompt."""


class HarnessClient(Protocol):
    """Insertion acknowledgements and live updates are separate from foreground completion."""

    @property
    def sessions(self) -> Mapping[str, Session]: ...

    @property
    def supports_resume(self) -> bool: ...

    @property
    def supports_close(self) -> bool: ...

    @property
    def supports_system_prompt(self) -> bool: ...

    @property
    def supports_images(self) -> bool: ...
    @property
    def disconnected(self) -> bool: ...
    async def wait_disconnected(self) -> None: ...

    async def new_session(self, cwd: str, *, system_prompt: str = '') -> str: ...
    async def list_sessions(self, *, cwd: str | None = None, cursor: str | None = None) -> dict: ...
    async def resume_session(self, session_id: str, cwd: str, *, system_prompt: str = '') -> None: ...
    async def close_session(self, session_id: str) -> None: ...
    async def prompt(self, session_id: str, blocks: Sequence[dict], *, idempotency_key: str | None = None,
                     on_inserted: Callable[[str], None] | None = None) -> str: ...
    async def cancel(self, session_id: str) -> None: ...
    async def close(self) -> None: ...


def report_update(callback: UpdateCallback | None, session_id: str, event: dict) -> None:
    if callback is not None:
        try:
            callback(session_id, event)
        except Exception as exc:
            asyncio.get_running_loop().call_exception_handler({
                'message': 'ACP update callback failed', 'exception': exc,
            })


async def permission_result(callback: PermissionCallback | None, session_id: str, params: dict) -> dict:
    options = params.get('options')
    ids = set()
    selectable = set()
    if isinstance(options, list):
        for entry in options:
            if not isinstance(entry, dict) or not isinstance(entry.get('optionId'), str) or entry['optionId'] in ids:
                return {'outcome': {'outcome': 'cancelled'}}
            option_id = entry['optionId']
            ids.add(option_id)
            if entry.get('kind') in ('allow_once', 'allow_always', 'reject_once', 'reject_always'):
                selectable.add(option_id)
    selected = await callback(session_id, params) if callback is not None and selectable else None
    if isinstance(selected, str) and selected in selectable:
        return {'outcome': {'outcome': 'selected', 'optionId': selected}}
    return {'outcome': {'outcome': 'cancelled'}}


def validate_key(key: str | None) -> None:
    if key is not None and (not isinstance(key, str) or not 1 <= len(key) <= 255):
        raise ACPError('Invalid ACP idempotency key')
