"""Test-only transcript validator for standard ACP Preview payloads.

One instance per socket. Feed message text at the WebSocket boundary or decoded
objects for fixtures. Structural validation is not a lifecycle/conformance test.
"""
import argparse
from functools import cache
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re

from jsonschema import Draft202012Validator

# Public Preview fixtures are fetched separately; see tests/README.md.
SIDES = {'client': 'agent', 'agent': 'client'}
META_KEY = re.compile(r'[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+/[^\s/]+(?:/[^\s/]+)*')
TRACE_KEYS = {'traceparent', 'tracestate', 'baggage'}
class WireError(ValueError):
    pass


def need(condition, message):
    if not condition:
        raise WireError(message)


def pairs(entries):
    obj = {}
    for key, val in entries:
        need(key not in obj, 'duplicate JSON member')
        obj[key] = val
    return obj


def bad_constant(_):
    raise WireError('not a JSON constant')


@cache
def upstream():
    fixture_dir = os.environ.get('ACP_WIRE_SCHEMA_DIR')
    if not fixture_dir:
        raise FileNotFoundError('Set ACP_WIRE_SCHEMA_DIR to the pinned ACP Preview fixture directory')
    files = {}
    for name, digest in {
        'schema.json': '86dae71cce55d412b927383cb3838ea560bdbf683ea8903bede75785fc79c494',
        'meta.json': '5eac58a28615d399af1db8e3d636767a7e404f2df38c9668a1ba00b1989e0714',
    }.items():
        data = (Path(fixture_dir) / name).read_bytes()
        need(sha256(data).hexdigest() == digest, f'pin mismatch: {name}')
        files[name] = json.loads(data)
    schema, meta = files['schema.json'], files['meta.json']
    Draft202012Validator.check_schema(schema)
    for side in ('agent', 'client', 'protocol'):
        need(set(schema['x-methods'][side]) == set(meta[f'{side}Methods'].values()), f'{side} method inventory differs')
    return schema


@cache
def validator(ref):
    return Draft202012Validator({'$defs': upstream()['$defs'], '$ref': ref})


def shape(ref, data):
    error = next(validator(ref).iter_errors(data), None)
    if error is not None:
        # Do not echo user prompts, bearer values or arbitrary payloads on failure.
        location = '/'.join(map(str, error.absolute_path)) or '(root)'
        raise WireError(f'{ref} at {location}: failed {error.validator}')


def standard_metadata(value):
    """Sender-side policy for this harness, not a receiver's unknown-field rules."""
    if isinstance(value, list):
        for item in value:
            standard_metadata(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            if key == '_meta':
                need(item is None or isinstance(item, dict), 'invalid _meta')
                for name in item or {}:
                    need(name in TRACE_KEYS or META_KEY.fullmatch(name), 'unprefixed private _meta key on ACP lane')
            else:
                standard_metadata(item)


class StandardWire:
    def __init__(self):
        self.pending = {}

    def text(self, side, raw):
        need(isinstance(raw, str), 'not a WebSocket text message')
        try:
            frame = json.loads(raw, object_pairs_hook=pairs, parse_constant=bad_constant)
        except json.JSONDecodeError as exc:
            raise WireError(f'invalid JSON at column {exc.colno}') from None
        self.frame(side, frame)
        return frame

    def frame(self, side, frame):
        need(side in SIDES, 'expected sender client or agent')
        need(isinstance(frame, dict) and frame.get('jsonrpc') == '2.0', 'invalid JSON-RPC envelope')
        present = 'id' in frame
        ident = frame.get('id')
        need(ident is None or type(ident) in (str, int), 'invalid JSON-RPC id')
        if 'method' in frame:
            method = frame['method']
            need(type(method) is str and bool(method) and not {'result', 'error'} & frame.keys(), 'invalid method envelope')
            need(not present or ident is not None, 'null request id')
            key = (side, ident)
            need(not present or key not in self.pending, 'request id already pending in this direction')
            params = frame.get('params', {})
            need(isinstance(params, dict), 'params must be an object')
            self.call(side, method, params, present)
            if present:
                self.pending[key] = (method, params)
            return
        has_result, has_error = 'result' in frame, 'error' in frame
        need(present and has_result != has_error and 'params' not in frame, 'invalid response envelope')
        if has_error:
            shape('#/$defs/Error', frame['error'])
            need(type(frame['error']['code']) is int, 'error code is not an integer')
        if ident is None:
            need(has_error and frame['error']['code'] in (-32700, -32600), 'invalid null-id response')
            return
        key = (SIDES[side], ident)
        need(key in self.pending, 'orphan response')
        method, params = self.pending[key]
        if has_result:
            self.success(side, method, params, frame['result'])
        del self.pending[key]

    def method(self, receiver, method):
        table = upstream()['x-methods']
        method_info = table[receiver].get(method) or table['protocol'].get(method)
        need(method_info is not None or method.startswith('_') and META_KEY.fullmatch(method[1:]), f'unknown/reserved or wrong-direction method: {method}')
        return method_info

    def call(self, side, method, params, has_id):
        info = self.method(SIDES[side], method)
        if info is None:
            return  # Explicitly custom; application payload has no upstream schema.
        kind = 'request' if has_id else 'notification'
        need(kind in info, f'{method} is not a {kind}')
        shape(info[kind], params)
        standard_metadata(params)
        if method == 'session/prompt':
            need('requestId' not in params, 'private requestId on ACP prompt')

    def success(self, side, method, params, value):
        info = self.method(side, method)
        if info is not None:
            shape(info['result'], value)
            standard_metadata(value)

    def finish(self):
        need(not self.pending, 'unanswered requests')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('transcript', type=argparse.FileType(encoding='utf-8'))
    args = parser.parse_args()
    wire = StandardWire()
    count = 0
    try:
        for count, line in enumerate(args.transcript, 1):
            side, _, text = line.partition('\t')
            wire.text(side, text)
        need(count > 0, 'empty transcript')
        wire.finish()
    except (OSError, WireError) as exc:
        parser.exit(1, f'standard transcript, line {count}: {exc}\n')
    print(f'standard: {count} messages validated')


if __name__ == '__main__':
    main()
