"""Small JSON-RPC 2.0 envelope; the dialect accepts named method parameters only."""
import json
import logging
import math

from persistence.core.errors import AuthorityRefusal, PersistenceError


logger = logging.getLogger(__name__)


class RpcError(Exception):
    def __init__(self, code, message, **data):
        self.body = {'code': code, 'message': message}
        if data:
            self.body['data'] = data
        super().__init__(message)


def error(rpc_id, fault):
    return {'jsonrpc': '2.0', 'id': rpc_id, 'error': fault.body}


def invalid(reason, **data):
    return RpcError(-32602, 'Invalid params', reason=reason, **data)


def native_error(exc):
    data = {'reason': exc.reason, **{key: getattr(exc, key) for key in ('field', 'detail') if getattr(exc, key)}}
    code = -32602 if exc.reason == 'invalid_params' else -32000
    return RpcError(code, 'Hermes refused the operation', **data)


def storage_error(exc):
    """A storage failure is not a refusal: report it as Hermes's own taxonomy names it."""
    cause = getattr(exc, 'cause', None) or 'unavailable'
    return RpcError(-32000, 'Hermes storage is unavailable', reason='storage_unavailable', detail=cause)


def reject_constant(value):
    raise ValueError(f'Not a JSON number: {value}')


def valid_id(value):
    return value is None or type(value) in (int, str) or (type(value) is float and math.isfinite(value))


async def one(frame, dispatch):
    if (not isinstance(frame, dict) or frame.get('jsonrpc') != '2.0'
            or not isinstance(frame.get('method'), str) or not valid_id(frame.get('id'))):
        return error(None, RpcError(-32600, 'Invalid Request'))
    rpc_id = frame.get('id')
    notification = 'id' not in frame
    params = frame.get('params', {})
    try:
        if not isinstance(params, dict):
            raise invalid('named_params_required')
        result = await dispatch(frame['method'], params, notification=notification)
        reply = {'jsonrpc': '2.0', 'id': rpc_id, 'result': result}
    except RpcError as exc:
        reply = error(rpc_id, exc)
    except AuthorityRefusal as exc:
        reply = error(rpc_id, native_error(exc))
    except PersistenceError as exc:
        logger.warning('Hermes storage refused a dialect RPC: %s', exc)
        reply = error(rpc_id, storage_error(exc))
    except Exception:
        logger.exception('Unexpected Hermes dialect RPC failure')
        reply = error(rpc_id, RpcError(-32603, 'Internal error'))
    return None if notification else reply


async def receive(text, dispatch):
    try:
        frame = json.loads(text, parse_constant=reject_constant)
    except (ValueError, RecursionError):
        return error(None, RpcError(-32700, 'Parse error'))
    if isinstance(frame, list) and frame:
        replies = [reply for request in frame if (reply := await one(request, dispatch)) is not None]
        return replies or None
    return await one(frame, dispatch)
