"""Exercise the public NoneBot plugin startup hook and its real scheduled job."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

PROBE = '''
import asyncio
import nonebot
from nonebot.adapters.onebot.v11 import Adapter
nonebot.init()
driver = nonebot.get_driver()
driver.register_adapter(Adapter)
plugin = nonebot.load_plugin('nonebot_plugin_harness_acp')
assert plugin is not None
from nonebot_plugin_apscheduler import scheduler
async def main():
    assert scheduler.get_job('acp_idle_actions') is None
    await plugin.module._startup()
    matches = [j for j in scheduler.get_jobs() if j.id == 'acp_idle_actions']
    assert len(matches) == 1, matches
    assert matches[0].trigger.interval.total_seconds() == 60
    await plugin.module.mcp.stop_mcp_server()
    await plugin.module.mcp.stop_storage()
asyncio.run(main())
'''


class IdleStartupTests(unittest.TestCase):
    def test_nonebot_startup_registers_one_60_second_job(self):
        env = dict(os.environ, AGENT_ACP_BACKEND='standard', AGENT_ACP_URL='ws://127.0.0.1:1/acp',
                   AGENT_MCP_ENABLED='false', AGENT_MEMORY_ENABLED='false')
        result = subprocess.run([sys.executable, '-B', '-'], input=PROBE, capture_output=True, text=True,
                                env=env, cwd=Path('/tmp'), timeout=20)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
