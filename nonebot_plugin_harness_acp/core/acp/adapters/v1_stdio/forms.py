"""Bounded, local ACP form rendering for the IM admin approval route."""
import json
import math
import re

from ...rpc import ACPRequestError, _reject_constant


async def answer_form(params, callback, sid):
    if params.get('mode') != 'form':
        raise ACPRequestError(-32602, 'Only ACP form elicitation is supported')
    if callback is None or params.get('requestId') is not None:
        return {'action': 'cancel'}
    try:
        preview, parse = prepare(params)
    except (ValueError, TypeError, RecursionError):
        return {'action': 'cancel'}
    result = await callback(sid, {'form_answer': parse, 'form_preview': preview})
    if isinstance(result, dict):
        return {'action': 'accept', 'content': result}
    return {'action': 'decline' if result == 'decline' else 'cancel'}

_MAX_JSON = 4096
_TYPES = {'string', 'number', 'integer', 'boolean', 'array'}
_FIELDS = {'type', 'title', 'description', 'default', 'enum', 'oneOf', 'items', 'anyOf', 'const',
           'minLength', 'maxLength', 'minimum', 'maximum', 'minItems', 'maxItems', 'format', '_meta'}
_NAME = re.compile(r'[\w.-]{1,48}\Z')
_SENSITIVE = re.compile(r'password|secret|credential|token|api.?key|authorization|cookie|密码|令牌|密钥', re.I)


def _prop(part, depth=0):
    if not isinstance(part, dict) or depth > 4 or set(part) - _FIELDS:
        raise ValueError('Unsupported form property')
    result = {}
    for key, value in part.items():
        if key in ('oneOf', 'anyOf'):
            if not isinstance(value, list) or not 1 <= len(value) <= 30:
                raise ValueError('Unsupported form choices')
            result[key] = [_prop(item, depth + 1) for item in value]
        elif key == 'items':
            result[key] = _prop(value, depth + 1)
        elif key == 'format':
            if value not in ('date', 'date-time', 'email', 'uri'):
                raise ValueError('Unsupported form format')
            result[key] = value
        elif key not in ('_meta', 'default'):
            result[key] = value
    return result


def prepare(params):
    """Return a preview and validation closure; never resolve arbitrary schema refs or regexes."""
    from jsonschema import Draft202012Validator, FormatChecker
    from jsonschema.exceptions import SchemaError

    schema, message = params.get('requestedSchema'), params.get('message')
    if (not isinstance(schema, dict) or not isinstance(message, str) or not message.strip()
            or schema.get('type', 'object') != 'object' or _SENSITIVE.search(message)
            or len(message) > 400):
        raise ValueError('Unsupported elicitation form')
    source = schema.get('properties') or {}
    required = schema.get('required') or []
    if (not isinstance(source, dict) or len(source) > 8 or not isinstance(required, list)
            or any(not isinstance(k, str) or k not in source for k in required)
            or set(schema) - {'type', 'properties', 'required', 'title', 'description', '_meta'}):
        raise ValueError('Unsupported elicitation form')
    if len(json.dumps(source, ensure_ascii=False)) > _MAX_JSON:
        raise ValueError('Form too large')
    props = {}
    for name, field in source.items():
        if (not _NAME.fullmatch(name) or not isinstance(field, dict) or not isinstance(field.get('type'), str)
                or field['type'] not in _TYPES
                or _SENSITIVE.search(name) or _SENSITIVE.search(str(field.get('title', '')))
                or _SENSITIVE.search(str(field.get('description', '')))):
            raise ValueError('Unsupported form field')
        props[name] = _prop(field)
    normalized = {'type': 'object', 'properties': props, 'required': required, 'additionalProperties': False}
    try:
        Draft202012Validator.check_schema(normalized)
    except SchemaError:
        raise ValueError('Invalid elicitation form') from None
    validate = Draft202012Validator(normalized, format_checker=FormatChecker()).is_valid

    def parse(text):
        if len(text) > _MAX_JSON:
            raise ValueError('Answer too large')
        def object_pairs(pairs):
            obj = dict(pairs)
            if len(obj) != len(pairs):
                raise ValueError('Duplicate JSON key')
            return obj
        def finite(raw):
            value = float(raw)
            if not math.isfinite(value):
                raise ValueError('Invalid JSON number')
            return value
        data = json.loads(text, parse_float=finite, parse_constant=_reject_constant, object_pairs_hook=object_pairs)
        if not validate(data):
            raise ValueError('Answer does not match form')
        return data

    fields = json.dumps(normalized, ensure_ascii=False, separators=(',', ':'))
    if len(fields) > 1000:
        raise ValueError('Form too large to display in IM')
    return f'{message}\n表单：{fields}\n请勿发送任何凭据或敏感数据。', parse
