"""Isolated MCP stdio listener wrapping the real NB MCP control registration handler."""
import runpy
import sys
from pathlib import Path

from fastmcp import FastMCP

ROOT = Path(__file__).resolve().parents[3]
# The flat workspace is not installed as a package; use its existing test bootstrap.
sys.path.insert(0, str(ROOT))
# NoneBot initializes a stdout logger; do not contaminate MCP's stdout transport.
protocol_stdout = sys.stdout
try:
    sys.stdout = sys.stderr
    runpy.run_path(str(ROOT / 'tests' / '_bootstrap.py'))
    from tests._acp_scopes import attached_scope
    from nonebot_plugin_hermes_adapter.mcp.tools.control import SubmitControlInput, submit_control_impl
finally:
    sys.stdout = protocol_stdout

mcp = FastMCP('nonebot-bridge')

@mcp.tool()
def submit_control(adapter: str, group_id: str, reply_to: str, not_final: bool) -> dict:
    return submit_control_impl(
        SubmitControlInput(adapter=adapter, group_id=group_id, reply_to=reply_to, not_final=not_final),
        # Exercise the retained Gateway projection with a validated fixture result.
        # NB no longer accepts the legacy dialect interface.
        scope=attached_scope(adapter, group_id), interface='acp-standard',
    ).model_dump()


if __name__ == '__main__':
    mcp.run()
