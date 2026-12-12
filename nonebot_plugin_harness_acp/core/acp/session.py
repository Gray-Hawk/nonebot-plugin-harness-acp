"""Live ACP session state; these are not NB business records."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import PurePosixPath, PureWindowsPath
from typing import Literal

from .rpc import ACPError


class ModelSelectionError(ACPError):
    """ACP 会话选模型失败（按协议实时能力校验，fail-closed）。"""

    def __init__(self, reason: Literal['unsupported', 'unavailable'], message: str) -> None:
        self.reason = reason
        super().__init__(message)


def _group_option_aliases(group_id: str, raw_value: str) -> tuple[str, set[str]]:
    """为折叠分组里的单个选项推导标准可读标签（提供商/模型）及精确匹配键集合。"""
    aliases = {raw_value}
    label = f"{group_id}/{raw_value}"
    if raw_value.startswith(f"{group_id}/"):
        label = raw_value
        aliases.add(raw_value[len(group_id) + 1:])
    else:
        aliases.add(label)
    if raw_value.startswith("[") and raw_value.endswith("]"):
        try:
            parsed = json.loads(raw_value)
        except ValueError:
            parsed = None
        if (isinstance(parsed, list) and len(parsed) == 2
                and all(isinstance(item, str) for item in parsed)
                and parsed[0] == group_id and parsed[1]):
            label = f"{group_id}/{parsed[1]}"
            aliases.add(label)
    return label, aliases


def resolve_model_config_value(option: dict, configured: str) -> tuple[str | None, list[str]]:
    """按对端实时广告的 ACP configOptions（单一扁平或折叠分组）精确解析目标 value。

    - 扁平列表：仅接受与 opt.value 精确相等的模型标识。
    - 折叠分组（带 groupId）：接受原始 opt.value，或标准的 ``groupId/模型`` 精确映射。
    """
    raw_options = option.get('options')
    if not isinstance(raw_options, list):
        return None, []
    is_grouped = any(
        isinstance(item, dict) and isinstance(item.get('groupId'), str) and isinstance(item.get('options'), list)
        for item in raw_options
    )
    if not is_grouped:
        flat_values = [
            item['value'] for item in raw_options
            if isinstance(item, dict) and isinstance(item.get('value'), str) and item['value']
        ]
        if configured in flat_values:
            return configured, flat_values
        return None, flat_values

    candidates: list[str] = []
    exact_raw: list[str] = []
    want_group, sep, want_sub = configured.partition('/')
    group_hits: list[str] = []
    for group in raw_options:
        if not isinstance(group, dict):
            continue
        group_id = group.get('groupId')
        sub_options = group.get('options')
        if not isinstance(group_id, str) or not isinstance(sub_options, list):
            continue
        for item in sub_options:
            if not isinstance(item, dict):
                continue
            val = item.get('value')
            if not isinstance(val, str) or not val:
                continue
            label, aliases = _group_option_aliases(group_id, val)
            candidates.append(label)
            if configured == val:
                exact_raw.append(val)
            elif sep and group_id == want_group and want_sub:
                if configured in aliases or val == want_sub:
                    group_hits.append(val)
    if len(exact_raw) == 1:
        return exact_raw[0], candidates
    if len(group_hits) == 1:
        return group_hits[0], candidates
    return None, candidates


async def apply_session_model(wire, sid: str, configured_model: str) -> None:
    """统一多后端选模型入口：留空不传，填写则按实时能力精确校验并切换（fail-closed）。"""
    model = (configured_model or '').strip()
    if not model:
        return
    extension = getattr(wire, 'extension', None)
    if extension is not None and 'model_select' in getattr(extension, 'capabilities', frozenset()):
        from .adapters.agy_stdio.client import ModelSelectionUnsupported, ModelUnavailable
        try:
            await extension.set_model(sid, model)
            return
        except ModelSelectionUnsupported as exc:
            raise ModelSelectionError('unsupported', str(exc)) from None
        except ModelUnavailable as exc:
            raise ModelSelectionError('unavailable', str(exc)) from None

    select = getattr(wire, 'set_config_option', None)
    if not callable(select):
        raise ModelSelectionError('unsupported', 'peer does not support model selection')
    session = wire.sessions.get(sid)
    if session is None:
        raise ModelSelectionError('unsupported', 'ACP session is not active for model selection')
    matches = [
        o for o in session.config_options
        if isinstance(o, dict) and o.get('category') == 'model' and o.get('type') == 'select'
    ]
    if len(matches) != 1:
        raise ModelSelectionError('unsupported', 'session did not advertise a unique model selector')
    option = matches[0]
    target_value, candidates = resolve_model_config_value(option, model)
    if target_value is None:
        hint = f" (available: {', '.join(candidates[:8])})" if candidates else ''
        raise ModelSelectionError('unavailable', f'session did not advertise configured model {model!r}{hint}')
    if option.get('currentValue') == target_value:
        return
    selected = await select(sid, option['configId'], target_value)
    if not any(
        isinstance(o, dict) and o.get('configId') == option['configId'] and o.get('currentValue') == target_value
        for o in selected
    ):
        raise ModelSelectionError('unavailable', f'session did not confirm configured model {model!r}')


def require_absolute(cwd: str) -> None:
    if not isinstance(cwd, str) or not (PurePosixPath(cwd).is_absolute() or PureWindowsPath(cwd).is_absolute()):
        raise ACPError('ACP cwd must be an absolute path on the Agent host')


@dataclass
class Session:
    state: str = 'idle'
    config_options: list[dict] = field(default_factory=list)
    available_commands: list[dict] = field(default_factory=list)
    _tool_previews: dict[str, dict] = field(default_factory=dict, repr=False)
    background_permission_ids: set[tuple[str, str]] = field(default_factory=set, repr=False)

    def apply_setup(self, result: dict) -> None:
        self.config_options = result.get('configOptions') or []
        self.available_commands = result.get('availableCommands') or []

    def apply_update(self, update: dict) -> None:
        kind = update.get('sessionUpdate')
        if kind == 'state_update':
            state = update.get('state')
            self.state = state if state in ('idle', 'running', 'requires_action') else 'unknown'
            background = update.get('background')
            # Missing/null is unknown. Only isolate IDs in the current snapshot.
            self.background_permission_ids.clear()
            if isinstance(background, list):
                for item in background:
                    if not isinstance(item, dict):
                        continue
                    field_name = {'tool_call': 'toolCallId', 'terminal': 'terminalId'}.get(str(item.get('type')))
                    if field_name is not None and isinstance(item.get(field_name), str):
                        self.background_permission_ids.add((field_name, item[field_name]))
        elif kind == 'available_commands_update':
            self.available_commands = update.get('availableCommands') or []
        elif kind == 'config_option_update':
            self.config_options = update.get('configOptions') or []

    def patch_tool_preview(self, patch: dict) -> dict:
        tool_id = patch.get('toolCallId')
        if not isinstance(tool_id, str):
            return {}
        previous = self._tool_previews.get(tool_id, {})
        # Save only fields shown in the operation preview, never opaque tool
        # payloads. Omitted fields retain their value; null/invalid values clear it.
        current = dict(previous)
        raw_input_keys = (
            'command', 'CommandLine', 'command_line',
            'cwd', 'Cwd',
            'path', 'Path', 'file_path', 'FilePath', 'TargetFile', 'target_file',
        )
        for key in ('title', 'name', 'kind', 'rawInput', 'locations'):
            if key not in patch:
                continue
            value = patch[key]
            if key == 'rawInput' and isinstance(value, dict):
                current[key] = {k: value[k] for k in raw_input_keys if isinstance(value.get(k), str)}
            elif key == 'locations' and isinstance(value, list):
                current[key] = [{'path': loc['path']} for loc in value if isinstance(loc, dict)
                                and isinstance(loc.get('path'), str)]
            elif key in ('title', 'name', 'kind') and isinstance(value, str):
                current[key] = value
            else:
                current.pop(key, None)
        if current:
            self._tool_previews[tool_id] = current
        else:
            self._tool_previews.pop(tool_id, None)
        return current
