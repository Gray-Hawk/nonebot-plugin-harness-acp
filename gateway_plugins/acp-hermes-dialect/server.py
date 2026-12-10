"""Private JSON-RPC WebSocket on the launch API-server listener."""
import asyncio
import hmac
from functools import partial

from aiohttp import WSMsgType, web
from gateway.platforms._shared import get_scoped_secret
from hermes_cli.auth import has_usable_secret

from . import control, turn_context
from .events import EventTransport
from .standard import standard_dispatch
from .native import NativeConnection
from .rpc import RpcError, invalid, receive
from .system_prompt import FIXED_LAYOUT

PATH = '/acp/hermes-dialect'
STANDARD_PATH = '/acp'
PROTOCOL = 'hermes-acp-dialect-v1'
DIALECT = {'dialect': 'hermes-acp-dialect', 'dialectVersion': 1}
DIALECT_KEY = 'nousresearch.com/hermesDialect'


def wire(app, adapter, *, prompts=None, editor_context=None, insertions=None):
    if any(resource.canonical == PATH for resource in app.router.resources()):
        return
    # Every approval this bridge answers is settled by a timer on this gateway loop.
    from . import session_always
    session_always.bind_loop()
    sockets = set()
    if prompts is not None:
        prompts.adapter = adapter

    async def handle(request):
        return await websocket(request, adapter.gateway_runner, sockets, prompts=prompts)

    async def standard(request):
        return await websocket(request, adapter.gateway_runner, sockets, prompts=prompts, standard=True,
                               editor_context=editor_context, insertions=insertions)

    async def shutdown(_app):
        await asyncio.gather(*(ws.close(code=1001, message=b'gateway shutdown', drain=False) for ws in tuple(sockets)))

    app.router.add_get(PATH, handle, allow_head=False)
    app.router.add_get(STANDARD_PATH, standard, allow_head=False)
    app.on_shutdown.append(shutdown)


async def websocket(request, runner, sockets, *, prompts=None, standard=False, editor_context=None, insertions=None):
    token = get_scoped_secret('ACP_HERMES_DIALECT_TOKEN', '')
    auth = request.headers.getall('Authorization', [])
    if not has_usable_secret(token, min_length=32):
        raise web.HTTPServiceUnavailable(text='Hermes dialect credential is not configured')
    if len(auth) != 1 or not hmac.compare_digest(auth[0].encode(), f'Bearer {token}'.encode()):
        raise web.HTTPUnauthorized(headers={'WWW-Authenticate': 'Bearer'})
    # Bounded inline ACP images plus at most 64KiB of request sidecar and JSON overhead.
    ws = web.WebSocketResponse(protocols=() if standard else (PROTOCOL,), heartbeat=30, timeout=3, max_msg_size=4 * 1024 * 1024)
    if not standard and ws.can_prepare(request).protocol != PROTOCOL:
        raise web.HTTPBadRequest(text=f'WebSocket subprotocol {PROTOCOL} is required')
    await ws.prepare(request)
    sockets.add(ws)
    mode = None
    transport = EventTransport(ws)
    native = NativeConnection(runner, transport, prompts=prompts, editor=standard)

    async def dispatch(method, params, *, notification):
        nonlocal mode
        if method == 'initialize':
            requested = initialization_mode(params)
            if notification or requested is None:
                raise invalid('dialect_required', expected=DIALECT)
            if mode is not None and requested != mode:
                raise invalid('dialect_already_initialized')
            native.connect()
            layouts = [FIXED_LAYOUT] if prompts is not None and prompts.available else []
            extension = {'systemPromptLayouts': layouts}
            if requested == 'preview':
                extension['imagePrompt'] = True
                if layouts:
                    extension['pushReceiptRefs'] = True
                    offered = params.get('capabilities', {}).get('_meta')
                    offered = offered.get(DIALECT_KEY) if isinstance(offered, dict) else None
                    if isinstance(offered, dict) and offered.get('pushReceiptHandoff') is True:
                        extension['pushReceiptHandoff'] = True
            if turn_context.available():
                extension['hermesContext'] = True
                if await asyncio.to_thread(control.available):
                    extension['submitControl'] = True
            if requested == 'preview' and turn_context.continuation_available():
                extension['continuation'] = True
            native_caps = {
                'sessionNew': True, 'textPrompt': True, 'nativeEvents': True, 'liveResume': True,
                'sessionClose': True, 'cancel': True, 'admissionReceipt': True,
                'nativeApproval': True, 'nativeClarify': True,
            }
            session_caps = {'session': {'systemPrompt': {}}} if layouts else {}
            mode = requested
            native.preview_capabilities = {**extension, 'systemPrompt': bool(layouts)} if mode == 'preview' else None
            transport.preview = mode == 'preview'
            transport.submit_control = extension.get('submitControl') is True
            if mode == 'preview':
                return {'protocolVersion': 2, 'info': {'name': 'hermes-agent', 'version': '1'},
                        'capabilities': {**session_caps, '_meta': {
                            DIALECT_KEY: {**DIALECT, **native_caps, **extension},
                        }}}
            return {**DIALECT, 'standardAcpV2': False,
                    'agentCapabilities': {'_meta': {'hermesDialect': extension}}, 'capabilities': {
                        **native_caps, **session_caps, **({'systemPromptLayouts': layouts} if layouts else {}),
                    }}
        if mode is None:
            raise RpcError(-32000, 'Initialize this connection first', reason='not_initialized')
        handler = common.get(method) or (preview if mode == 'preview' else legacy).get(method)
        if handler is None:
            raise RpcError(-32601, 'Method not found')
        if notification:
            raise invalid('rpc_id_required')
        return await handler(params)

    common = {'session/new': native.new, 'session/resume': native.resume, 'session/close': native.close}
    preview = {'_hermes/submit': native.prompt, '_hermes/cancel': native.cancel, '_hermes/receipt': native.receipt,
               '_hermes/continue': native.continue_turn,
               '_hermes/approval/respond': partial(native.respond, kind='approval'),
               '_hermes/clarify/respond': partial(native.respond, kind='clarify')}
    legacy = {'session/prompt': native.prompt, 'session/cancel': native.cancel, 'session/receipt': native.receipt,
              'hermes/approval/respond': partial(native.respond, kind='approval'),
              'hermes/clarify/respond': partial(native.respond, kind='clarify')}
    if standard:
        return await standard_dispatch(ws, native, transport, sockets, prompts, editor_context, insertions)
    try:
        async for message in ws:
            if message.type is not WSMsgType.TEXT:
                continue
            reply = await receive(message.data, dispatch)
            if reply is not None and not await transport.send(reply):
                break
    finally:
        try:
            await native.disconnect()
        finally:
            sockets.discard(ws)
    return ws


def initialization_mode(params):
    if params == DIALECT and type(params['dialectVersion']) is int:
        return 'legacy'
    version, info, meta = (params.get(key) for key in ('protocolVersion', 'info', '_meta'))
    capability = meta.get(DIALECT_KEY) if isinstance(meta, dict) else None
    if (type(version) is int and version == 2 and isinstance(info, dict)
            and all(isinstance(info.get(key), str) and info[key] for key in ('name', 'version'))
            and isinstance(params.get('capabilities', {}), dict)
            and capability == DIALECT and type(capability['dialectVersion']) is int):
        return 'preview'
    return None
