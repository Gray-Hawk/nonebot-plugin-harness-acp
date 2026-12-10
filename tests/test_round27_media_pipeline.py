"""媒体内联三模式、例外名单、转发图与体积/抽帧边界（round-27 收口）。

全部用合成行与合成字节：没有平台、没有网络。每个用例断言可观察结果
（内联 URL 列表 / 注册图列表 / 帧数 / 是否重编码），不是配置回显。
"""
import asyncio
import base64
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tests import _bootstrap  # noqa: F401

from nonebot_plugin_harness_acp.core import image_inline
from nonebot_plugin_harness_acp.core.media_config import MediaConfig
from nonebot_plugin_harness_acp.core.qqtpc_inbound_media import ForwardNode, ForwardSegment
from nonebot_plugin_harness_acp.handlers import message_media

SELF = '999'


def row(uid, url, content=''):
    return SimpleNamespace(user_id=uid, image_urls=[url] if url else [], content=content)


def collect(cfg, window, current, user, addressed):
    return message_media._collect_inline_image_urls(
        cfg, window_msgs=window, current_image_urls=current,
        current_user_id=user, addressed_to_bot=addressed, self_id=SELF)


PLAIN = [row('u1', 'w1'), row('u2', 'w2'), row('u3', 'w3'), row('u4', 'w4')]
AT = [row('u1', 'w1'), row('u2', 'w2', f'@{SELF} 看这个'), row('u3', 'w3'), row('u4', 'w4')]


class InlineModes(unittest.TestCase):
    def test_off_mode_never_inlines(self):
        cfg = MediaConfig(mode='off', exemptions={'u1': 'semi', 'u9': 'semi'})
        self.assertEqual(collect(cfg, PLAIN, ['c1'], 'u9', True), [])
        self.assertEqual(collect(cfg, AT, ['c1'], 'u9', True), [])

    def test_full_mode_inlines_window_and_current_old_to_new(self):
        cfg = MediaConfig(mode='full')
        self.assertEqual(collect(cfg, PLAIN, ['c1'], 'u9', False), ['w4', 'w3', 'w2', 'w1', 'c1'])

    def test_semi_mode_requires_an_at_in_the_window(self):
        cfg = MediaConfig(mode='semi')
        self.assertEqual(collect(cfg, PLAIN, ['c1'], 'u9', False), [])
        self.assertEqual(collect(cfg, PLAIN, ['c1'], 'u9', True), ['w4', 'w3', 'w2', 'w1', 'c1'])
        self.assertEqual(collect(cfg, AT, ['c1'], 'u9', False), ['w4', 'w3', 'w2', 'w1', 'c1'])

    def test_semi_window_bounds_the_scan(self):
        # window_msgs 新→旧；窗口 = 开头 2N+1 条。@ 在第 4 条：N=1 看不到，N=2 看得到。
        far_at = [row('u1', 'w1'), row('u2', 'w2'), row('u3', 'w3'),
                  row('u4', 'w4', f'@{SELF}'), row('u5', 'w5')]
        self.assertEqual(collect(MediaConfig(mode='semi', semi_window=1), far_at, ['c1'], 'u9', False), [])
        self.assertEqual(collect(MediaConfig(mode='semi', semi_window=2), far_at, ['c1'], 'u9', False),
                         ['w5', 'w4', 'w3', 'w2', 'w1', 'c1'])
        # semi_window=0 → 窗口为空，只有当前消息被指名时才收它自己。
        self.assertEqual(collect(MediaConfig(mode='semi', semi_window=0), AT, ['c1'], 'u9', False), [])
        self.assertEqual(collect(MediaConfig(mode='semi', semi_window=0), AT, ['c1'], 'u9', True), ['c1'])

    def test_exemptions_narrow_per_user_under_full(self):
        cfg = MediaConfig(mode='full', exemptions={'u1': 'off', 'u2': 'semi'})
        self.assertEqual(collect(cfg, PLAIN, ['c1'], 'u9', False), ['w4', 'w3', 'c1'])
        self.assertEqual(collect(cfg, AT, ['c1'], 'u9', False), ['w4', 'w3', 'w2', 'c1'])

    def test_current_user_exemption(self):
        off = MediaConfig(mode='semi', exemptions={'u9': 'off'})
        self.assertEqual(collect(off, PLAIN, ['c1'], 'u9', True), ['w4', 'w3', 'w2', 'w1'])
        semi = MediaConfig(mode='full', exemptions={'u9': 'semi'})
        self.assertEqual(collect(semi, PLAIN, ['c1'], 'u9', False), ['w4', 'w3', 'w2', 'w1'])
        self.assertEqual(collect(semi, AT, ['c1'], 'u9', False), ['w4', 'w3', 'w2', 'w1', 'c1'])

    def test_forward_images_are_never_inlined(self):
        """转发图只注册、不自动内联：没有 image_urls 的消息在 full 下也不产生内联图。"""
        forwarded = [row('u1', '', '前文 [转发图#0]'), row('u2', '', f'@{SELF} 转发给你')]
        self.assertEqual(collect(MediaConfig(mode='full'), forwarded, [], 'u9', True), [])


class ForwardCap(unittest.TestCase):
    def snapshot(self, nodes, cap, *, number_base=0, max_chars=800, max_nodes=10):
        return message_media._ForwardSnapshot(
            nodes=tuple(nodes), number_base=number_base, image_cap=cap, file_idx_base=0,
            file_slots=None, max_nodes=max_nodes, max_chars=max_chars)

    def test_cap_truncates_and_dedupes_by_url(self):
        nodes = [ForwardNode('a', (ForwardSegment('image', url='u1'), ForwardSegment('image', url='u2'))),
                 ForwardNode('b', (ForwardSegment('image', url='u3'), ForwardSegment('image', url='u1')))]
        display, images, _videos = message_media._select_forward_display(self.snapshot(nodes, 2))
        self.assertEqual(images, ['u1', 'u2'])
        rendered = display.render()
        self.assertIn('[转发图#0]', rendered)
        self.assertIn('[转发图#1]', rendered)
        self.assertIn('[图片]', rendered)  # 超 cap 的那张只留占位

    def test_cap_is_configurable_and_zero_registers_nothing(self):
        nodes = [ForwardNode('a', (ForwardSegment('image', url='u1'),))]
        _display, images, _videos = message_media._select_forward_display(self.snapshot(nodes, 0))
        self.assertEqual(images, [])
        _display, images, _videos = message_media._select_forward_display(self.snapshot(nodes, 5))
        self.assertEqual(images, ['u1'])

    def test_forward_image_cap_config_reaches_the_snapshot_reader(self):
        async def run():
            with patch.object(message_media, 'load_media_config',
                              return_value=MediaConfig(forward_image_cap=4)), \
                 patch.object(message_media.qqtpc_api, 'find_forward_reference',
                              return_value=None):
                return await message_media._read_forward_snapshot(
                    None, SimpleNamespace(self_id='999'), adapter_name='onebotv11', number_base=0)
        snapshot = asyncio.run(run())
        self.assertEqual(snapshot.image_cap, 4)


def _png(width=8, height=8, frames=None, noise=False):
    from PIL import Image
    buffer = io.BytesIO()
    if frames:
        images = [Image.new('RGB', (width, height), color=(index * 20 % 255, 10, 10))
                  for index in range(frames)]
        images[0].save(buffer, format='GIF', save_all=True, append_images=images[1:], duration=40, loop=0)
    elif noise:
        import os
        Image.frombytes('RGB', (width, height), os.urandom(width * height * 3)).save(buffer, format='PNG')
    else:
        Image.new('RGB', (width, height), color=(10, 20, 30)).save(buffer, format='PNG')
    return buffer.getvalue()


class EncodeGates(unittest.TestCase):
    def test_still_under_and_over_the_fetch_gate(self):
        from nonebot_plugin_harness_acp.mcp.tools.get_message_images import _encode_outbound
        raw = _png()
        passthrough = asyncio.run(_encode_outbound(raw, 'image/png', 'image', MediaConfig()))
        self.assertEqual(passthrough, [(raw, 'image/png')])
        # 撞 fetch 门（门 = 重编码后的字节预算）→ 走梯度重编码，字节变了但仍有帧。
        noisy = _png(240, 240, noise=True)
        gate = max(len(noisy) * 3 // 4, 4096)
        squeezed = asyncio.run(_encode_outbound(noisy, 'image/png', 'image',
                                                MediaConfig(fetch_gate_bytes=gate)))
        self.assertTrue(squeezed)
        self.assertNotEqual(squeezed[0][0], noisy)
        self.assertLess(len(squeezed[0][0]), len(noisy))
        # 梯度压不进极小 cap → 明确缺席，不返回糊图。
        gone = asyncio.run(_encode_outbound(noisy, 'image/png', 'image',
                                            MediaConfig(fetch_gate_bytes=1, fetch_ladder=((4096, 95),))))
        self.assertIsNone(gone)

    def test_sticker_gate_passes_small_and_squeezes_large(self):
        from nonebot_plugin_harness_acp.mcp.tools.get_message_images import _encode_outbound
        raw = _png(16, 16)
        small = asyncio.run(_encode_outbound(raw, 'image/png', 'sticker',
                                             MediaConfig(sticker_gate_bytes=len(raw) + 1)))
        self.assertEqual(small, [(raw, 'image/png')])
        noisy = _png(240, 240, noise=True)
        gate = max(len(noisy) * 3 // 4, 4096)
        large = asyncio.run(_encode_outbound(noisy, 'image/png', 'sticker',
                                             MediaConfig(sticker_gate_bytes=1, fetch_gate_bytes=gate)))
        self.assertTrue(large)
        self.assertNotEqual(large[0][0], noisy)
        self.assertLess(len(large[0][0]), len(noisy))
        # 表情超过门且梯度也压不进 → 明确缺席。
        self.assertIsNone(asyncio.run(_encode_outbound(
            noisy, 'image/png', 'sticker', MediaConfig(sticker_gate_bytes=1, fetch_gate_bytes=1))))

    def test_gif_frame_cap_from_config(self):
        raw = _png(frames=5)
        frames_two = image_inline.encode_image_frames_bytes(raw, ((2048, 80),), 500_000, 2)
        self.assertIsNotNone(frames_two)
        self.assertEqual(len(frames_two), 2)
        frames_all = image_inline.encode_image_frames_bytes(raw, ((2048, 80),), 500_000, 10)
        self.assertIsNotNone(frames_all)
        self.assertGreater(len(frames_all), len(frames_two))
        self.assertLessEqual(len(frames_all), 5)

    def test_sample_frame_indices_is_even_and_includes_the_ends(self):
        self.assertEqual(image_inline.sample_frame_indices(3, 5), [0, 1, 2])
        picked = image_inline.sample_frame_indices(20, 5)
        self.assertEqual(len(picked), 5)
        self.assertEqual((picked[0], picked[-1]), (0, 19))
        self.assertEqual(picked, sorted(picked))
        self.assertEqual(image_inline.sample_frame_indices(0, 5), [])
        self.assertEqual(image_inline.sample_frame_indices(5, 0), [])


if __name__ == '__main__':
    unittest.main()
