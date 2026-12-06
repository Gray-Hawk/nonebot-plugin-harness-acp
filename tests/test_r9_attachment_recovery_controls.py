"""Offline controls for r9 attachment authority and cache integrity."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import httpx

from tests import test_qqtpc_files as f


from nonebot_plugin_harness_acp.core.message_buffer import BufferedMessage
from nonebot_plugin_harness_acp.core.message_origin import MessageOrigin


class AttachmentRecoveryControls(f.FileFixture):
    def record(self, *entries, group=f.GROUP):
        return self.store.append(BufferedMessage(
            ts=1700000000, adapter='onebotv11', group_id=str(group) if group else None,
            user_id=str(f.PEER), nickname='fixture', content='attachments',
            origin=MessageOrigin.human(), qq_message_id=str(f.MSG), file_entries=[{
                'kind': 'file', 'file_id': f.FILE_ID, 'name': f.NAME, 'size': len(f.DATA),
                'url': f.EXPIRED, 'qq_message_id': str(f.MSG), **entry,
            } for entry in entries],
        ))

    async def fetch(self, mid, idx=0, *, scope=f.SCOPE):
        resolver = Mock(return_value=self.bots['onebotv11'])
        result = (await f.get_message_files_impl(
            f.GetMessageFilesInput(refs=[dict(message_id=mid, idx=idx)]),
            store=self.store, cache=self.cache, downloader=self.downloader,
            bot_resolver=resolver, scope=scope,
        )).results[0]
        return result, resolver

    def row(self, mid):
        with closing(f.MessageStore(self.store._db_path)) as reopened:
            return reopened.get_message_files([mid])[mid][0]

    def stub_readback(self, *parts, grant=None, **overrides):
        self.stub('onebotv11', {
            ('get_group_file_url', (('file_id', f.FILE_ID), ('group_id', f.GROUP))): grant or {},

            ('get_msg', (('message_id', f.MSG),)): {
                'message_id': f.MSG, 'message_type': 'group', 'group_id': f.GROUP,
                'sender': {'user_id': f.PEER}, 'message': list(parts), **overrides,
            },
        })

    @staticmethod
    def part(file_id, url=None, **data):
        return {'type': 'file', 'data': {'file_id': file_id, 'url': url, 'name': f.NAME, **data}}

    async def test_typed_exact_match_selects_the_correct_same_name_file(self):
        mid = self.record({'file_id': f.NEW_ID}, {})
        self.stub_readback(self.part(f.NEW_ID, f.EXPIRED), self.part(f.FILE_ID, f.FRESH))
        result, _ = await self.fetch(mid, 1)
        self.assertTrue(result.available, result.error)
        rows = self.store.get_message_files([mid])[mid]
        self.assertEqual([(row['file_id'], row['url']) for row in rows],
                         [(f.NEW_ID, f.EXPIRED), (f.FILE_ID, f.FRESH)])

    async def test_typed_replacement_cannot_take_a_known_sibling_id(self):
        mid = self.record({}, {'file_id': f.NEW_ID})
        self.stub_readback(self.part(f.NEW_ID, f.FRESH))
        result, _ = await self.fetch(mid)
        self.assertFalse(result.available)
        self.assertEqual((self.row(mid)['file_id'], self.row(mid)['url']), (f.FILE_ID, f.EXPIRED))
        self.assertEqual(self.http, [f.EXPIRED])

    async def test_typed_duplicate_exact_ids_never_choose_a_positional_match(self):
        mid = self.record({})
        self.stub_readback(self.part(f.FILE_ID, f.FRESH), self.part(f.FILE_ID, f.FRESH))
        result, _ = await self.fetch(mid)
        self.assertFalse(result.available)
        self.assertEqual(self.http, [f.EXPIRED])

    async def test_group_grant_does_not_publish_candidate_on_wrong_size(self):
        mid = self.record({'size': len(f.DATA) + 1})
        self.stub_readback(grant={'url': f.FRESH})
        result, _ = await self.fetch(mid)
        self.assertFalse(result.available)
        self.assertIn('size mismatch', result.error)
        self.assertEqual((self.row(mid)['file_id'], self.row(mid)['url']), (f.FILE_ID, f.EXPIRED))

    async def test_legacy_private_recovery_requires_positive_native_owner(self):
        for sender in (None, f.PEER + 1, f.PEER):
            with self.subTest(sender=sender):
                mid = self.record({'kind': None}, group=None)
                self.http.clear()
                self.stub('onebotv11', {('get_msg', (('message_id', f.MSG),)): {
                    'message_id': f.MSG, 'message_type': 'private', 'sender': {'user_id': sender},
                    'message': [self.part(f.FILE_ID, f.FRESH)],
                }})
                result, _ = await self.fetch(mid)
                self.assertEqual(result.available, sender == f.PEER, result.error)
                self.assertEqual(self.http, [f.EXPIRED, f.FRESH] if sender == f.PEER else [f.EXPIRED])
                self.assertIsNone(self.row(mid)['kind'])

    async def test_legacy_group_exact_id_without_url_can_get_native_grant_after_readback(self):
        mid = self.record({'kind': None})
        self.stub_readback(self.part(f.FILE_ID), grant={'url': f.FRESH})
        result, _ = await self.fetch(mid)
        self.assertTrue(result.available, result.error)
        self.assertEqual([c.args[0] for c in self.apis['onebotv11'].await_args_list],
                         ['get_msg', 'get_group_file_url'])
        self.assertIsNone(self.row(mid)['kind'])

    async def test_legacy_group_rejects_unproved_message_type_or_scope_even_with_exact_id(self):
        mid = self.record({'kind': None})
        exact = self.part(f.FILE_ID, f.FRESH)
        cases = [
            ((exact,), {'message_id': None}), ((exact,), {'message_id': f.MSG + 1}),
            ((exact,), {'message_type': None}), ((exact,), {'group_id': None}),
            ((exact,), {'group_id': f.GROUP + 1}), ((exact,), {'sender': None}),
            ((exact,), {'sender': {'user_id': f.PEER + 1}}), ((exact, exact), {}),
            ((exact, {'type': 'video', 'data': {'file': f.FILE_ID, 'url': f.FRESH}}), {}),
            ((self.part(f.NEW_ID, f.FRESH),), {}),
        ]
        for segments, fields in cases:
            with self.subTest(segments=segments, fields=fields):
                self.http.clear()
                self.stub_readback(*segments, grant={'url': f.FRESH}, **fields)
                result, _ = await self.fetch(mid)
                self.assertFalse(result.available)
                self.assertEqual(self.http, [f.EXPIRED])
                self.assertEqual([c.args[0] for c in self.apis['onebotv11'].await_args_list], ['get_msg'])


    async def test_download_after_eviction_cannot_replace_committed_digest(self):
        mid = self.record({'url': f.FRESH})
        original, _ = await self.fetch(mid)
        self.assertTrue(original.available, original.error)
        path = Path(original.local_path)
        other = b'x' * len(f.DATA)
        path.unlink()  # eviction, not direct overwrite of private cache bytes
        self.serve = Mock(return_value=httpx.Response(200, content=other))
        self.stub('onebotv11', {})
        denied, resolver = await self.fetch(mid, scope=None)
        self.assertEqual(denied.reason, 'not_found')
        resolver.assert_not_called()
        self.serve.assert_not_called()

        result, _ = await self.fetch(mid)
        self.assertFalse(result.available)
        self.assertIsNone(result.local_path)
        self.assertIn('SHA-256 mismatch', result.error)
        self.assertEqual(self.row(mid)['sha256'], sha256(f.DATA).hexdigest())
        self.assertFalse(self.cache.path_for(sha256(other).hexdigest(), f.NAME).exists())


    async def test_sha_named_fallback_updates_path_to_valid_download_alias(self):
        mid = self.record({'url': f.FRESH})
        original, _ = await self.fetch(mid)
        source = Path(original.local_path)
        alias_mid = self.record({'url': f.FRESH, 'name': 'same-file.bin'})
        alias, _ = await self.fetch(alias_mid)
        self.assertTrue(alias.available, alias.error)
        self.assertEqual(alias.sha256, original.sha256)
        good = Path(alias.local_path)
        self.assertNotEqual(good, source)
        source.unlink()
        result, resolver = await self.fetch(mid)
        self.assertEqual((result.local_path, result.sha256, result.actual_size),
                         (str(good), original.sha256, len(f.DATA)))
        self.assertEqual(self.row(mid)['local_path'], str(good))
        self.assertEqual(self.http, [f.FRESH, f.FRESH])
        resolver.assert_not_called()
