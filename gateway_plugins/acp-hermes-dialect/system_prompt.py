"""Session-lifetime append through Hermes' native system-prompt section extension."""
import re

from agent.safe_worker_policy import safe_worker_enabled
from gateway.session_authorities import active_authority
from hermes_state_runtime import RuntimeStoreError, list_session_admissions
from hermes_cli.plugins_dispatch import (
    MAX_SYSTEM_PROMPT_SECTION_CHARS, MAX_SYSTEM_PROMPT_SECTIONS_TOTAL_CHARS,
    PLUGIN_SECTIONS_END, PLUGIN_SECTIONS_START, format_system_prompt_section,
)

from .rpc import RpcError, invalid

SESSION_ID = re.compile(r'acpd-[0-9a-f]{32}')
SECTION_ID = '0.acp-hermes-dialect'
PROMPT_KEY = 'acp-hermes-dialect.systemPrompt.v1'
MAX_CHARS = MAX_SYSTEM_PROMPT_SECTION_CHARS
FIXED_LAYOUT = 'nb-runs-v1'
# Profile is not a client block. The client positions are a fixed contract,
# not classifications inferred from the prompt text.
PROFILE_ID = SECTION_ID + '.0-profile'
CLIENT_IDS = (SECTION_ID + '.1-core', SECTION_ID + '.2-guidance')
RESERVED = ('<!-- hermes-plugin-sections:', '<!-- hermes-plugin-section-chars:')


def parse_append(value, *, preview=False):
    if value is None:
        return None
    if (not isinstance(value, dict) or not {'mode', 'content'} <= value.keys()
            or value.keys() - {'mode', 'content', '_meta'}
            or value.get('_meta') is not None and not isinstance(value['_meta'], dict)):
        raise invalid('invalid_system_prompt', field='systemPrompt')
    if value['mode'] != 'append':
        raise invalid('unsupported_system_prompt_mode', field='systemPrompt.mode')
    blocks = value['content']
    if not isinstance(blocks, list) or not blocks:
        raise invalid('invalid_system_prompt_content', field='systemPrompt.content')
    meta = value.get('_meta') or {}
    layout_key = 'nousresearch.com/layout' if preview else 'layout'
    other_key = 'layout' if preview else 'nousresearch.com/layout'
    fixed = layout_key in meta
    if other_key in meta or (fixed and (meta[layout_key] != FIXED_LAYOUT or len(blocks) != len(CLIENT_IDS))):
        raise invalid('invalid_system_prompt_layout', field='systemPrompt.content')
    texts = []
    for i, block in enumerate(blocks):
        field = f'systemPrompt.content[{i}]'
        if (not isinstance(block, dict) or block.get('type') != 'text' or 'text' not in block
                or block.keys() - {'type', 'text', 'annotations', '_meta'}
                or any(block.get(key) is not None and not isinstance(block[key], dict)
                       for key in ('annotations', '_meta'))):
            raise invalid('invalid_system_prompt_content', field=field)
        text = block['text']
        if (not isinstance(text, str) or not text.strip() or '\x00' in text
                or (fixed and text != text.strip())
                or any(marker in text for marker in RESERVED)):
            raise invalid('invalid_system_prompt_text', field=field + '.text')
        try:
            text.encode('utf-8')
        except UnicodeEncodeError:
            raise invalid('invalid_unicode', field=field + '.text') from None
        texts.append(text)
    if fixed:
        return tuple(texts)
    text = '\n\n'.join(texts)
    if len(text) > MAX_CHARS:
        raise invalid('system_prompt_too_large', field='systemPrompt.content')
    return text.strip()


def check_fixed(profile, texts):
    sections = [*zip(CLIENT_IDS, texts, strict=True)]
    if profile:
        sections.insert(0, (PROFILE_ID, profile))
    if any(len(text) > MAX_CHARS for _, text in sections):
        raise invalid('system_prompt_too_large', field='systemPrompt.content')
    # Charge exactly what the native renderer charges, including framing and
    # separators. Without preflight, Hermes can skip a later section silently.
    rendered = '\n\n'.join(format_system_prompt_section(section_id, text)
                           for section_id, text in sections)
    if len(f'{PLUGIN_SECTIONS_START}\n{rendered}\n{PLUGIN_SECTIONS_END}') > MAX_SYSTEM_PROMPT_SECTIONS_TOTAL_CHARS:
        raise invalid('system_prompt_total_too_large', field='systemPrompt.content')


class SystemPrompts:
    def __init__(self, ctx):
        self.adapter = None
        self.sections = [ctx.register_system_prompt_section(SECTION_ID, self.render, max_chars=MAX_CHARS)]
        self.sections.extend(ctx.register_system_prompt_section(section_id, self.fixed_renderer(index),
                                                               max_chars=MAX_CHARS)
                             for index, section_id in enumerate((PROFILE_ID, *CLIENT_IDS)))

    @property
    def available(self):
        return all(section.active for section in self.sections) and not safe_worker_enabled()

    def record_for(self, info):
        if info['platform'] not in ('api_server', 'acp') or self.adapter is None:
            return {}
        authority = active_authority(self.adapter.gateway_runner)
        if authority is None:
            return {}
        sid = authority.logical_owner(info['session_id'])
        return self.saved(authority.db, sid)

    def render(self, info):
        return self.record_for(info).get('section', '')

    def fixed_renderer(self, index):
        def render(info):
            record = self.record_for(info)
            if record.get('layout') != FIXED_LAYOUT:
                return ''
            return (record['profile'], *record['client'])[index]
        return render

    @staticmethod
    def saved(db, sid):
        record = db.get_session_model_config_value(sid, PROMPT_KEY)
        if record is None:
            return {'client': None, 'section': ''}
        if isinstance(record, dict) and record.get('layout') == FIXED_LAYOUT:
            try:
                profile, client = record.get('profile'), record.get('client')
                if (set(record) != {'layout', 'profile', 'client'} or not isinstance(profile, str)
                        or profile != profile.strip() or '\x00' in profile
                        or any(marker in profile for marker in RESERVED) or not isinstance(client, list)):
                    raise ValueError
                profile.encode('utf-8')
                texts = parse_append({'mode': 'append', '_meta': {'layout': FIXED_LAYOUT}, 'content': [
                    {'type': 'text', 'text': text} for text in client
                ]})
                check_fixed(profile, texts)
            except (ValueError, RpcError):
                raise RuntimeStoreError('system_prompt_unavailable', field='systemPrompt') from None
            return record
        if (not isinstance(record, dict) or not isinstance(record.get('client'), str)
                or not isinstance(record.get('section'), str) or not record['section']
                or not record['section'].endswith(record['client'])):
            raise RuntimeStoreError('system_prompt_unavailable', field='systemPrompt')
        return record

    def require_available(self):
        if not self.available:
            raise RuntimeStoreError('system_prompt_unavailable', field='systemPrompt')

    @staticmethod
    def compose(authority, text, *, editor=False):
        # The API lane does not otherwise inject the gateway's configured personality overlay.
        profile_prompt = None if editor else authority.runner._load_ephemeral_system_prompt()
        if isinstance(text, tuple):
            profile = (profile_prompt or '').strip()
            if '\x00' in profile or any(marker in profile for marker in RESERVED):
                raise RuntimeStoreError('system_prompt_unavailable', field='systemPrompt')
            try:
                profile.encode('utf-8')
            except UnicodeEncodeError:
                raise RuntimeStoreError('system_prompt_unavailable', field='systemPrompt') from None
            check_fixed(profile, text)
            return {'layout': FIXED_LAYOUT, 'client': list(text), 'profile': profile}
        combined = '\n\n'.join(part for part in (profile_prompt, text) if part).strip()
        if len(combined) > MAX_CHARS:
            raise invalid('system_prompt_too_large', field='systemPrompt.content')
        if any(marker in combined for marker in RESERVED):
            raise RuntimeStoreError('system_prompt_unavailable', field='systemPrompt')
        return {'client': text, 'section': combined}

    def install(self, authority, ref, text, combined=None):
        self.require_available()
        sid, db = ref.session_id, authority.db
        if self.saved(db, sid)['client'] == (list(text) if isinstance(text, tuple) else text):
            return
        if list_session_admissions(db, session_id=sid):
            raise RuntimeStoreError('system_prompt_busy', field='systemPrompt')
        if combined is None:
            combined = self.compose(authority, text)
        # No in-flight work: request a native rebuild before publishing the new append. If the
        # metadata write fails the existing instructions remain in force; the refresh is harmless.
        target = authority.physical_target(ref)
        db.request_prompt_refresh(target)
        db.patch_session_model_config(sid, {PROMPT_KEY: combined})
        if self.saved(db, sid) != combined:
            raise RuntimeStoreError('system_prompt_unavailable', field='systemPrompt')