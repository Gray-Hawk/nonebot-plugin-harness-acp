"""Shared JSON-RPC connection; a transport carries one UTF-8 JSON text at a time."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
from typing import Any, Awaitable, Callable, Protocol


def valid_id(value: Any) -> bool:
    return type(value) in (str, int)  # bool is not an ACP integer ID.


def _reject_constant(value: str) -> None:
    raise ValueError(value)  # NaN and infinities are not JSON.


class ACPError(Exception):
    """An ACP operation could not be completed."""


class ACPDisconnected(ACPError):
    """No response can be assumed after loss of the connection."""


class ACPTimeout(ACPError):
    """The request's outcome was not observed before the deadline."""


class ACPRequestError(ACPError):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.data = data


class TextTransport(Protocol):
    async def receive(self) -> str | None: ...
    async def send(self, text: str) -> None: ...
    async def close(self) -> None: ...

@dataclass
class _InboundPermission:
    action: asyncio.Future
    session_id: Any
    cancellation: dict
    cancelled: bool = False
    responder: asyncio.Task | None = None

    def cancel(self) -> None:
        self.cancelled = True
        self.action.cancel()


class RPC:
    def __init__(self, transport: TextTransport, timeout: float, *, first_request_id: int = 0,
                 allow_null_reverse_id: bool = False) -> None:
        self.transport = transport
        self.timeout = timeout
        self._pending: dict[int, tuple[asyncio.Future, Callable[[Any], None] | None,
                                       Callable[[ACPRequestError], None] | None]] = {}
        self._next_id = first_request_id
        self._allow_null_reverse_id = allow_null_reverse_id
        self.disconnected = asyncio.Event()
        self.on_notification: Callable[[str, dict], None] | None = None
        self.on_disconnect: Callable[[], None] | None = None
        self.on_permission: Callable[[dict], Awaitable[dict]] | None = None
        self.on_elicitation: Callable[[dict], Awaitable[dict]] | None = None
        self._inbound: dict[str | int | None, _InboundPermission] = {}
        self._responders: set[asyncio.Task] = set()
        self._reader = asyncio.create_task(self._read())

    async def _send(self, **message: Any) -> None:
        if self.disconnected.is_set():
            raise ACPDisconnected('ACP connection closed')
        try:
            await self.transport.send(json.dumps({'jsonrpc': '2.0', **message}, allow_nan=False))
        except (ConnectionError, OSError):
            raise ACPDisconnected('ACP connection closed') from None

    async def notify(self, method: str, params: dict) -> None:
        await self._send(method=method, params=params)

    def cancel_session_permissions(self, session_id: str) -> list[asyncio.Task]:
        responders = []
        for permission in self._inbound.values():
            if permission.session_id == session_id:
                permission.cancel()
                if permission.responder is not None:
                    responders.append(permission.responder)
        return responders

    async def call(self, method: str, params: dict, *, cancel_request: bool = True,
                   on_result: Callable[[Any], None] | None = None,
                   on_error: Callable[[ACPRequestError], None] | None = None) -> Any:
        request_id = self._next_id
        self._next_id += 1
        reply = asyncio.get_running_loop().create_future()
        self._pending[request_id] = (reply, on_result, on_error)
        try:
            await self._send(id=request_id, method=method, params=params)
            return await asyncio.wait_for(reply, self.timeout)
        except asyncio.TimeoutError:
            if method != 'initialize' and cancel_request:
                await self._cancel_outbound(request_id)
            raise ACPTimeout(f'ACP {method} response timed out') from None
        except asyncio.CancelledError:
            if method != 'initialize' and cancel_request:
                await self._cancel_outbound(request_id)
            raise
        finally:
            self._pending.pop(request_id, None)
            if reply.done() and not reply.cancelled():
                reply.exception()
            else:
                reply.cancel()

    async def _cancel_outbound(self, request_id: int) -> None:
        try:
            await asyncio.wait_for(self.notify('$/cancel_request', {'requestId': request_id}), self.timeout)
        except (ACPDisconnected, asyncio.TimeoutError):
            pass

    async def _read(self) -> None:
        try:
            while (text := await self.transport.receive()) is not None:
                try:
                    message = json.loads(text, parse_constant=_reject_constant)
                except (ValueError, RecursionError):
                    await self._error(None, -32700, 'Parse error')
                    continue
                await self._dispatch(message)
        except (ACPDisconnected, ConnectionError, OSError):
            pass
        finally:
            self.disconnected.set()
            if self.on_disconnect is not None:
                self.on_disconnect()
            for permission in self._inbound.values():
                permission.cancel()
            for reply, _, _ in self._pending.values():
                if not reply.done():
                    reply.set_exception(ACPDisconnected('ACP connection closed'))

    async def _error(self, request_id: Any, code: int, message: str) -> None:
        await self._send(id=request_id, error={'code': code, 'message': message})

    def _valid_reverse_id(self, value: Any) -> bool:
        return valid_id(value) or (value is None and self._allow_null_reverse_id)

    async def _respond_permission(self, request_id: str | int | None, permission: _InboundPermission) -> None:
        try:
            result = permission.cancellation
            try:
                selected = await permission.action
            except ACPRequestError as exc:
                if not permission.cancelled:
                    await self._error(request_id, exc.code, str(exc))
                    return
            except (asyncio.CancelledError, Exception):
                pass
            else:
                if not permission.cancelled:
                    result = selected
            await self._send(id=request_id, result=result)
        except ACPDisconnected:
            pass
        finally:
            self._inbound.pop(request_id, None)

    async def _dispatch(self, frame: Any) -> None:
        if not isinstance(frame, dict):
            await self._error(None, -32600, 'Invalid request')
            return
        has_id = 'id' in frame
        request_id: Any = frame.get('id')
        has_result, has_error = 'result' in frame, 'error' in frame
        if 'method' in frame:
            if ((has_id and not self._valid_reverse_id(request_id)) or frame.get('jsonrpc') != '2.0'
                    or not isinstance(frame['method'], str) or has_result or has_error):
                if has_id:
                    await self._error(request_id if valid_id(request_id) else None, -32600, 'Invalid request')
            elif has_id:
                if request_id in self._inbound:
                    return  # Sender MUST NOT reuse an ID still awaiting a response.
                handler, cancellation = {
                    'session/request_permission': (self.on_permission, {'outcome': {'outcome': 'cancelled'}}),
                    'elicitation/create': (self.on_elicitation, {'action': 'cancel'}),
                }.get(frame['method'], (None, None))
                if handler is None:
                    await self._error(request_id, -32601, 'Method not found')
                elif not isinstance(frame.get('params'), dict):
                    await self._error(request_id, -32602, 'Invalid params')
                else:
                    params = frame['params']
                    permission = _InboundPermission(asyncio.ensure_future(handler(params)), params.get('sessionId'), cancellation)
                    self._inbound[request_id] = permission
                    task = asyncio.create_task(self._respond_permission(request_id, permission))
                    permission.responder = task
                    self._responders.add(task)
                    task.add_done_callback(self._responders.discard)
            elif isinstance(frame.get('params'), dict):
                if frame['method'] == '$/cancel_request':
                    cancelled_id = frame['params'].get('requestId')
                    if ('requestId' in frame['params'] and self._valid_reverse_id(cancelled_id)
                            and (permission := self._inbound.get(cancelled_id)) is not None):
                        permission.cancel()
                elif self.on_notification is not None:
                    self.on_notification(frame['method'], frame['params'])
            return
        if has_result or has_error:
            if not valid_id(request_id) or frame.get('jsonrpc') != '2.0' or has_result == has_error:
                return  # Never respond to a (possibly malformed) response.
            pending = self._pending.get(request_id) if type(request_id) is int else None
            if pending is None:
                return
            reply, on_result, on_error = pending
            if reply.done():
                return
            if has_error:
                error = frame['error']
                if (isinstance(error, dict) and type(error.get('code')) is int
                        and isinstance(error.get('message'), str)):
                    exc = ACPRequestError(error['code'], error['message'], error.get('data'))
                    if on_error is not None:
                        on_error(exc)
                    reply.set_exception(exc)
            elif isinstance(frame['result'], dict) or frame['result'] is None:
                try:
                    if on_result is not None:
                        on_result(frame['result'])
                except ACPError as exc:
                    reply.set_exception(exc)
                else:
                    reply.set_result(frame['result'])
            return
        await self._error(request_id if valid_id(request_id) else None, -32600, 'Invalid request')

    async def close(self) -> None:
        self._reader.cancel()
        await asyncio.gather(self._reader, return_exceptions=True)
        try:
            await self.transport.close()
        finally:
            await asyncio.gather(*self._responders, return_exceptions=True)
