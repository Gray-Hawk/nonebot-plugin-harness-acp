"""Project real NB MCP registration receipts, not arguments or model output."""
import json

SERVER = 'nonebot-bridge'
TOOL = 'mcp__nonebot_bridge__submit_control'
TOOLSET = 'mcp-nonebot-bridge'
BOOL_FIELDS = {'not_final', 'should_exit_active', 'pin_anchor'}
CONTROL_FIELDS = BOOL_FIELDS | {'reply_to', 'release_anchor', 'answer_anchor', 'anchor_merge'}
RECEIPT_FIELDS = {'ok', 'registered', 'scope', 'target_id', 'domain', 'fields', 'ignored_fields',
                  'pending', 'error', 'control'}


def available():
    from hermes_cli.config import load_config_readonly
    from hermes_cli.tools_config import _get_platform_tools
    from tools.mcp_tool_discovery import get_mcp_status
    from tools.registry import registry
    from tools.tool_search import load_config_readonly as tool_search_config

    # The deferred tool_call bridge cannot surface native start/complete IDs for the
    # nested side effect. Require a directly callable tool on the API-server surface.
    return (tool_search_config().enabled == 'off'
            and registry.get_toolset_for_tool(TOOL) == TOOLSET
            and bool({SERVER, TOOLSET} & _get_platform_tools(load_config_readonly(), 'api_server'))
            and any(item['name'] == SERVER and item['connected'] for item in get_mcp_status()))


def _decode(raw):
    if isinstance(raw, str) and len(raw) <= 16_384:
        try:
            raw = json.loads(raw)
        except (ValueError, RecursionError):
            return None
    return raw if isinstance(raw, dict) else None


def _receipt(raw):
    value = _decode(raw)
    if value and ('structuredContent' in value or 'result' in value):
        value = _decode(value.get('structuredContent', value.get('result')))
    if (value is None or not RECEIPT_FIELDS <= value.keys()
            or type(value['ok']) is not bool or type(value['registered']) is not bool
            or value['scope'] not in ('private', 'group')
            or not isinstance(value['target_id'], str) or not 0 < len(value['target_id']) <= 256
            or not isinstance(value['domain'], str) or not 0 < len(value['domain']) <= 256
            or type(value['pending']) is not int or value['pending'] != int(value['registered'])
            or (value['error'] is not None and not isinstance(value['error'], str))):
        return None
    for key in ('fields', 'ignored_fields'):
        fields = value[key]
        if (not isinstance(fields, list) or len(fields) > len(CONTROL_FIELDS)
                or not all(isinstance(field, str) and field in CONTROL_FIELDS for field in fields)
                or len(set(fields)) != len(fields)):
            return None
    controls = value['control']
    if (not isinstance(controls, dict) or set(controls) != set(value['fields'])
            or bool(controls) != value['registered']
            or set(controls).intersection(value['ignored_fields'])
            or (value['registered'] and (not value['ok'] or value['error'] is not None))):
        return None
    if any((arg is not True if name in BOOL_FIELDS else not isinstance(arg, str) or not arg)
           for name, arg in controls.items()):
        return None
    return {key: value[key] for key in RECEIPT_FIELDS}


def project_tool(payload):
    call_id = payload.get('tool_call_id')
    if (payload.get('tool_name') != TOOL or not isinstance(call_id, str) or not call_id):
        return None
    from tools.registry import registry
    if registry.get_toolset_for_tool(TOOL) != TOOLSET:
        return None
    if (result := _receipt(payload.get('result'))) is not None:
        return 'submit_control', {'tool_call_id': call_id, 'result': result}
    return None
