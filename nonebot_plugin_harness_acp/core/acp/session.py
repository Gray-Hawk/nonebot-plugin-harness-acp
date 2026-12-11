"""Live ACP session state; these are not NB business records."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import PurePosixPath, PureWindowsPath

from .rpc import ACPError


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
