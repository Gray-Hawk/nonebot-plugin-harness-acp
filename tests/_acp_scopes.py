"""Synthetic credentials for tests that inject a standard tool result directly."""
from nonebot_plugin_harness_acp.core.routing import CallerScope
from nonebot_plugin_harness_acp.core.session import SessionManager


def attached_scope(adapter='onebotv11', group='7', user='42'):
    manager = SessionManager()
    route = (adapter, group is None, user, group)
    credential = manager.issue_acp_mcp('fixture-session-key', route, 0, '99')
    credential.session_id = 's'
    return CallerScope('acp', credential)
