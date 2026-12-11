"""Standard initialize over stdio, followed by exactly one versioned adapter.

The pinned Python SDK has versioned clients but no dual-version client router.
Use its JSON-RPC connection and initialize schemas for the bootstrap, then
hand the stream to NB's existing receive-ordered RPC dispatcher.
"""
from __future__ import annotations

import asyncio
import json
import os
import signal
from collections.abc import Mapping, Sequence

from ..contract import CLIENT_INFO
from ..rpc import ACPDisconnected, ACPError, ACPTimeout, RPC, _reject_constant
from ..v2 import V2Client

_MAX_FRAME = 8 * 1024 * 1024


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate ACP initialize property')
    return result


class _Stdio:
    def __init__(self, process, timeout):
        self.process = process
        self.timeout = timeout
        self._closing = None

    async def receive(self):
        try:
            line = await self.process.stdout.readline()
            if not line:
                return None
            if not line.endswith(b'\n') or len(line) > _MAX_FRAME:
                raise ValueError
            return line.decode('utf-8')
        except (ValueError, UnicodeError):
            raise ACPDisconnected('Invalid ACP stdio frame') from None

    async def send(self, text):
        line = (text + '\n').encode('utf-8')
        if len(line) > _MAX_FRAME:
            raise ACPError('ACP stdio frame exceeds limit')
        self.process.stdin.write(line)
        try:
            await asyncio.wait_for(self.process.stdin.drain(), self.timeout)
        except asyncio.TimeoutError:
            raise ACPTimeout('ACP stdio write timed out') from None

    async def close(self):
        if self._closing is None:
            self._closing = asyncio.create_task(self._reap())
        await asyncio.shield(self._closing)

    async def _reap(self):
        self.process.stdin.close()
        # Drain buffered data while reaping, otherwise process.wait() can wait
        # for a paused pipe even after the child is gone.
        async def drain():
            while await self.process.stdout.read(65536):
                pass

        reader = asyncio.create_task(drain())
        try:
            try:
                await asyncio.wait_for(self.process.wait(), 0.5)
            except asyncio.TimeoutError:
                pass
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await self.process.wait()
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)


class _InitializeTransport:
    """One response; SDK stops reading before ownership of the pipe transfers."""
    def __init__(self, pipe):
        self.pipe = pipe
        self.request_id = None
        self.received = False
        self.bad_response = False

    async def send(self, frame):
        if frame.get('method') == 'initialize':
            self.request_id = frame['id']
            await self.pipe.send(json.dumps(frame, allow_nan=False))

    async def receive(self):
        if self.received:
            await asyncio.Future()  # Interrupted by the SDK close; do not read the next frame.
        self.received = True
        try:
            text = await self.pipe.receive()
            if text is None:
                return None
            frame = json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_unique_object)
            if (not isinstance(frame, dict) or frame.get('jsonrpc') != '2.0'
                    or type(frame.get('id')) is not int or frame['id'] != self.request_id
                    or 'method' in frame or ('result' in frame) == ('error' in frame)):
                raise ValueError
            if 'error' in frame:
                error = frame['error']
                if (not isinstance(error, dict) or type(error.get('code')) is not int
                        or not isinstance(error.get('message'), str)):
                    raise ValueError
            return frame
        except (ACPDisconnected, ValueError, RecursionError):
            self.bad_response = True
            return None

    async def close(self):
        # Lifecycle belongs to the negotiated client, not the SDK bootstrap.
        pass


def _dump(model):
    return model.model_dump(mode='json', by_alias=True, exclude_unset=True, exclude_none=True)


async def _initialize(pipe, requested, timeout, *, elicitation_form=False):
    try:
        from acp import meta as v1_meta, schema as v1
        from acp.connection import Connection
        from acp.exceptions import RequestError
        from acp.experimental import v2
        from pydantic import ValidationError
    except ImportError:
        raise ACPError('ACP stdio requires the [acp-stdio] optional dependency') from None

    async def unexpected(_method, _params, _notification):
        raise RequestError.invalid_request()

    transport = _InitializeTransport(pipe)
    v1_capabilities = {'plan': {}}
    if elicitation_form:
        v1_capabilities['elicitation'] = {'form': {}}
    v2_capabilities = {'elicitation': {'form': {}}} if elicitation_form else {}
    request = (v2.schema.InitializeRequest(protocol_version=2, info=CLIENT_INFO, capabilities=v2_capabilities)
               if requested == 2 else v1.InitializeRequest(
                   protocol_version=1, client_info=CLIENT_INFO, client_capabilities=v1_capabilities,
               ))
    async with Connection(unexpected, transport) as conn:
        try:
            raw = await asyncio.wait_for(conn.send_request(v1_meta.AGENT_METHODS['initialize'], _dump(request)), timeout)
        except asyncio.TimeoutError:
            raise ACPTimeout('ACP initialize timed out') from None
        except ConnectionError:
            if transport.bad_response:
                raise ACPError('Invalid ACP initialize response') from None
            raise ACPDisconnected('ACP agent closed during initialize') from None
        except RequestError as exc:
            # -32022 means no supported version <= requested, NOT v1 support.
            raise ACPError(f'ACP initialize rejected ({exc.code})') from None
    selected = raw.get('protocolVersion') if isinstance(raw, dict) else None
    if type(selected) is not int or not 1 <= selected <= requested:
        raise ACPError('Invalid or unsupported ACP protocol version')
    try:
        if selected == 1 and ('capabilities' in raw or 'info' in raw):
            raise ValueError  # A v2 response mislabeled as v1 is not a downgrade declaration.
        if selected == 2 and not isinstance(raw.get('info'), dict):
            raise ValueError
        model = v2.schema.InitializeResponse if selected == 2 else v1.InitializeResponse
        caps = 'capabilities' if selected == 2 else 'agentCapabilities'
        if caps in raw and not isinstance(raw[caps], dict):
            raise ValueError
        hello = _dump(model.model_validate(raw, strict=True))
        if selected == 2:
            # agent-client-protocol 1.1.0 predates the beta.4 v2 capability.
            # Recover only its standard object marker, not arbitrary SDK extras.
            session = raw.get(caps, {}).get('session')
            if isinstance(session, dict) and isinstance(session.get('systemPrompt'), dict):
                hello['capabilities']['session']['systemPrompt'] = {}
        return selected, hello
    except (ValidationError, ValueError):
        raise ACPError('Invalid ACP initialize capabilities or identity') from None


async def _spawn(argv, cwd, env, timeout):
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv, cwd=cwd, env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            limit=_MAX_FRAME, start_new_session=True,
        )
    except (OSError, ValueError):
        raise ACPDisconnected('ACP stdio Agent failed to start') from None
    return _Stdio(proc, timeout)


def connection_factory(argv: Sequence[str], cwd: str, overrides: Mapping[str, str], *, elicitation_form=False,
                       mcp_server: dict | None = None):
    argv = tuple(argv)
    # Do not pass NB's credentials or configuration into a separate program.
    env = {'PATH': os.defpath, 'LANG': 'C.UTF-8', **overrides}
    selected_version = None

    async def connect(_url, *, timeout, bearer, on_update, on_permission,
                      _prompt_fingerprints, _foreground_permissions_only,
                      _capture_permission, _on_attachment_retired):
        nonlocal selected_version
        pipe = await _spawn(argv, cwd, env, timeout)
        try:
            version, hello = await _initialize(pipe, 2, timeout, elicitation_form=elicitation_form)
            if selected_version is not None and version != selected_version:
                raise ACPError('ACP version changed across reconnect; restart the configured client explicitly')
            if version == 1:
                # Legacy agents need not implement repeat initialize on one
                # connection. The fresh pipe receives the actual v1 capabilities.
                await pipe.close()
                pipe = await _spawn(argv, cwd, env, timeout)
                _, hello = await _initialize(pipe, 1, timeout, elicitation_form=elicitation_form)
                from .v1_stdio import V1Client
                # 每个存活子进程拥有独立 _uncertain：进程活着时的超时／取消继续锁定，
                # 旧进程彻底退出重建新进程后允许新消息 resume（绝不自动重放旧消息）。
                client = V1Client(RPC(pipe, timeout, first_request_id=1, allow_null_reverse_id=True), hello, on_update,
                                  on_permission, _capture_permission, _on_attachment_retired,
                                  elicitation_form=elicitation_form, mcp_server=mcp_server)
                selected_version = 1
                return client
            client = V2Client(RPC(pipe, timeout, first_request_id=1), on_update, on_permission,
                              _prompt_fingerprints=_prompt_fingerprints,
                              _foreground_permissions_only=_foreground_permissions_only,
                              _capture_permission=_capture_permission, _on_attachment_retired=_on_attachment_retired,
                              elicitation_form=elicitation_form, mcp_server=mcp_server)
            client.capabilities = hello.get('capabilities', {})
            selected_version = 2
            return client
        except BaseException:
            await pipe.close()
            raise

    return connect
