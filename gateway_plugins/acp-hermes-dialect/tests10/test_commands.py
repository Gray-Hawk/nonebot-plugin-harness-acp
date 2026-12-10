"""The standard surface's command negotiation: declared by the backend, executed by Hermes.

The catalogue must never be a list this plugin owns: it is rebuilt from the live registry and
from Hermes's own command->mutation grammar, so a backend that declares different commands (or
none) changes what the session advertises. Dispatch hands the whole command to that same
grammar and the authority's mutation entry point.
"""
import asyncio
import json
import pathlib
import unittest
from unittest.mock import patch

from ._harness import Peer, runtime, socket, is_update
from ._plugin import module as plugin_module

from .test_standard_insertion import open_session, prompt

SCHEMA = pathlib.Path(__file__).resolve().parents[4] / 'spec' / 'schema' / 'v2' / 'schema.json'


def schema_validator(name):
    """The locked v2 schema's validator for one ``$defs`` entry, or ``None`` when absent."""
    if not SCHEMA.exists():
        return None
    from jsonschema import Draft202012Validator
    root = json.loads(SCHEMA.read_text(encoding='utf-8'))
    definition = dict(root['$defs'][name])
    definition['$defs'] = root['$defs']
    return Draft202012Validator({'$ref': f'#/$defs/{name}', '$defs': root['$defs']})


def command_definition(name, description='fixture command', aliases=(), hint=''):
    """A registry-definition stand-in with the fields the catalogue reads."""
    from hermes_cli.commands import CommandDef
    return CommandDef(name, description, 'Session', aliases=tuple(aliases), args_hint=hint)


def backend(registry, served):
    """Patch a different backend's declaration: its registry and its mutation grammar."""
    from hermes_cli import commands as registry_module
    from hermes_cli import gateway_mutations

    lookup = {name: definition for definition in registry
              for name in (definition.name, *definition.aliases)}

    def resolve(name):
        return lookup.get(str(name).lower().lstrip('/'))

    def slash_mutation(command, arg):
        canonical = str(command).lstrip('/')
        definition = resolve(canonical)
        if definition is None or definition.name not in served:
            raise gateway_mutations.GatewayClientError('unsupported_command')
        return 'compress', {'focus_topic': arg} if arg else {}

    return (patch.object(registry_module, 'COMMAND_REGISTRY', list(registry)),
            patch.object(registry_module, 'resolve_command', resolve),
            patch.object(gateway_mutations, 'slash_mutation', slash_mutation))


class CommandCatalogue(unittest.TestCase):
    def setUp(self):
        self.commands = plugin_module('commands')

    def names(self):
        return [entry['name'] for entry in self.commands.catalogue()]

    def test_catalogue_projects_the_live_registry(self):
        entries = self.commands.catalogue()
        names = self.names()
        # Hermes 1.0's own registry: /compress with its registered alias /compact, both real.
        self.assertIn('compress', names)
        self.assertIn('compact', names)
        for entry in entries:
            self.assertEqual(entry['type'], 'command', entry)
            self.assertTrue(entry['name'] and not any(ch.isspace() for ch in entry['name']), entry)
            self.assertTrue(entry['description'], entry)
            if 'input' in entry:
                self.assertEqual(entry['input']['type'], 'text', entry)
                self.assertTrue(entry['input']['hint'], entry)

    def test_catalogue_follows_a_different_backend(self):
        registry = [command_definition('alpha', 'alpha command', hint='[n]'),
                    command_definition('beta', 'beta command')]
        patches = backend(registry, {'alpha'})
        for patcher in patches:
            patcher.start()
        try:
            self.assertEqual(self.names(), ['alpha'])
        finally:
            for patcher in patches:
                patcher.stop()
        # The same code, a backend that serves one more command: the list follows, aliases too.
        patches = backend([*registry, command_definition('gamma', 'gamma command', aliases=('g',))],
                          {'alpha', 'gamma'})
        for patcher in patches:
            patcher.start()
        try:
            self.assertEqual(self.names(), ['alpha', 'gamma', 'g'])
        finally:
            for patcher in patches:
                patcher.stop()

    def test_catalogue_is_empty_when_the_backend_declares_nothing(self):
        patches = backend([], set())
        for patcher in patches:
            patcher.start()
        try:
            self.assertEqual(self.commands.catalogue(), [])
            self.assertIsNone(self.commands.parse('/compress'))
            self.assertIsNone(self.commands.parse('/alpha'))
        finally:
            for patcher in patches:
                patcher.stop()

    def test_parse_addresses_only_declared_commands(self):
        self.assertEqual(self.commands.parse('/compact here 3'), ('compact', 'here 3'))
        self.assertEqual(self.commands.parse('  /compress  '), ('compress', ''))
        # A path and an unknown word stay prompt text; they are not commands.
        self.assertIsNone(self.commands.parse('/tmp/x is wrong'))
        self.assertIsNone(self.commands.parse('/definitely-not-a-command'))
        self.assertIsNone(self.commands.parse('plain text'))


class CommandSession(unittest.IsolatedAsyncioTestCase):
    async def test_session_new_declares_commands_and_follows_up(self):
        async with runtime() as (client, _authority, _requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                await peer.call('initialize', {'protocolVersion': 2, 'info': {'name': 'fixture', 'version': '1'},
                                               'capabilities': {}})
                reply = await peer.call('session/new', {'cwd': '/tmp', 'mcpServers': []})
                declared = reply['result']['availableCommands']
                names = [entry['name'] for entry in declared]
                self.assertIn('compress', names)
                self.assertIn('compact', names)
                validator = schema_validator('NewSessionResponse')
                if validator is not None:
                    validator.validate(reply['result'])
                # After the reply, Hermes's own post-attach notice carries the same list.
                frame = await peer.wait(lambda frame: is_update(frame, 'available_commands_update'))
                self.assertEqual(frame['params']['update']['availableCommands'], declared)
                self.assertEqual(frame['params']['sessionId'], reply['result']['sessionId'])
                update_schema = schema_validator('AvailableCommandsUpdate')
                if update_schema is not None:
                    update_schema.validate(frame['params']['update'])

    async def test_resume_declares_the_same_commands(self):
        async with runtime() as (client, _authority, _requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                created = await peer.call('session/new', {'cwd': '/tmp', 'mcpServers': []})
                self.assertIn('availableCommands', created['result'])
                resumed = await peer.call('session/resume', {'sessionId': sid, 'cwd': '/tmp', 'mcpServers': []})
                self.assertIn('result', resumed, resumed)
                self.assertEqual(resumed['result']['availableCommands'],
                                 created['result']['availableCommands'])
                validator = schema_validator('ResumeSessionResponse')
                if validator is not None:
                    validator.validate(resumed['result'])

    async def test_compact_executes_through_hermes_and_reports_the_boundary(self):
        from persistence.conversation.messages import NewMessage
        async with runtime() as (client, authority, _requests, _release):
            store = authority.persistence
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                for index in range(30):
                    store.messages.append(sid, NewMessage(
                        role='user' if index % 2 == 0 else 'assistant',
                        content=f'history-{index} ' + 'padding row for a compressible transcript. ' * 12))
                reply = await peer.call('session/prompt', prompt(sid, 'key-compact', '/compact'), timeout=120)
                self.assertIn('result', reply, reply)
                receipt = reply['result']['messageId']
                running = await peer.wait(lambda frame: is_update(frame, 'state_update')
                                          and frame['params']['update'].get('state') == 'running')
                self.assertEqual(running['params']['sessionId'], sid)
                compaction = await peer.wait(lambda frame: is_update(frame, 'compaction_update'))
                update = compaction['params']['update']
                self.assertEqual(update['status'], 'completed', update)
                self.assertTrue(update['compactionId'])
                message = await peer.wait(lambda frame: is_update(frame, 'agent_message'))
                report = ''.join(block['text'] for block in message['params']['update']['content'])
                self.assertTrue(report.strip(), message)
                self.assertTrue(message['params']['update']['messageId'].startswith(receipt),
                                message['params']['update'])
                idle = await peer.wait(lambda frame: is_update(frame, 'state_update')
                                       and frame['params']['update'].get('state') == 'idle')
                self.assertEqual(idle['params']['update'].get('stopReason'), 'end_turn')
                if validator := schema_validator('SessionUpdate'):
                    validator.validate(idle['params']['update'])
            # Hermes's own compression ran: the transcript is now shorter than what was seeded.
            tip = store.lineage.tip(sid) or sid
            rows = list(store.messages.read_transcript(tip))
            self.assertLess(len(rows), 30, 'the seeded transcript was not compressed')

    async def test_undeclared_slash_stays_a_refused_prompt(self):
        async with runtime() as (client, _authority, _requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                reply = await peer.call('session/prompt', prompt(sid, 'key-slash', '/not-a-command'))
                self.assertNotIn('result', reply, reply)
                self.assertEqual(reply['error']['data'].get('reason'), 'invalid_text', reply)

    async def test_a_backend_without_commands_refuses_the_same_text(self):
        async with runtime() as (client, _authority, _requests, _release):
            async with socket(client) as ws:
                peer = Peer(ws)
                sid = await open_session(peer)
                patches = backend([], set())
                for patcher in patches:
                    patcher.start()
                try:
                    reply = await peer.call('session/prompt', prompt(sid, 'key-none', '/compact'))
                finally:
                    for patcher in patches:
                        patcher.stop()
                self.assertNotIn('result', reply, reply)
                self.assertEqual(reply['error']['data'].get('reason'), 'invalid_text', reply)


if __name__ == '__main__':
    unittest.main()
