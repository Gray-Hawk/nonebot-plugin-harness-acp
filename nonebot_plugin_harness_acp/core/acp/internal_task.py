"""Run an independent text task using the existing standard ACP session client."""
from __future__ import annotations

from contextlib import asynccontextmanager
from uuid import uuid4

from .candidate import Candidate, CandidateFailed, CandidateRefusal
from .rpc import ACPError


class IndependentTaskUnsupported(CandidateRefusal):
    def __init__(self, code, reason):
        super().__init__(reason)
        self.code = code


def standard_candidate(config, timeout):
    """Use the same configured transport as chat, on a fresh connection."""
    if config.agent_acp_backend == 'standard_stdio':
        from .adapters.standard_stdio import connection_factory
        connect = connection_factory(config.agent_acp_argv, config.agent_acp_cwd,
                                     {k: v.get_secret_value() for k, v in config.agent_acp_env.items()})
        return Candidate('', config.agent_acp_cwd, timeout, '', standard_connect=connect)
    if config.agent_acp_backend == 'agy_stdio':
        # 独立记忆抽取复用同一个 AGY 适配器工厂，不回退 HTTP chat。
        # 这里**不传** agent：抽取是一次性纯 JSON 任务，不能带聊天人设（--agent 会把
        # § 信封与人格规则注入，导致 JSON 解析失败）。
        from .adapters.agy_stdio import connection_factory
        connect = connection_factory(config.agent_acp_argv, config.agent_acp_cwd,
                                     {k: v.get_secret_value() for k, v in config.agent_acp_env.items()})
        return Candidate('', config.agent_acp_cwd, timeout, '', connect=connect)
    if config.agent_acp_backend == 'standard':
        return Candidate(config.agent_acp_url, config.agent_acp_cwd, timeout,
                         config.agent_acp_bearer.get_secret_value())
    raise CandidateRefusal('Independent tasks require a standard ACP backend')


@asynccontextmanager
async def independent_session(config, timeout, *, model=''):
    candidate = standard_candidate(config, timeout)
    key = uuid4().hex
    sid = None
    try:
        wire = await candidate._connection()
        if not wire.supports_close:
            raise IndependentTaskUnsupported('extract_close_unsupported', 'peer did not advertise session/close')
        select = getattr(wire, 'set_config_option', None)
        extension = getattr(wire, 'extension', None)
        agy_model = extension is not None and 'model_select' in getattr(extension, 'capabilities', frozenset())
        if model and not (callable(select) or agy_model):
            raise IndependentTaskUnsupported('extract_model_selection_unsupported',
                                             'peer does not support model selection for AGENT_MEMORY_EXTRACT_MODEL')
        sid = await wire.new_session(candidate.cwd, system_prompt='')
        candidate._session_ids[key] = sid
        candidate._system_prompts[key] = ''
        if model:
            if agy_model:
                assert extension is not None
                # AGY：模型名只从当次 session/new 广告的 models.availableModels 校验，
                # 空广告与未广告模型都由适配器 fail-closed（不猜、不静默跳过）。
                from .adapters.agy_stdio.client import ModelSelectionUnsupported, ModelUnavailable
                try:
                    await extension.set_model(sid, model)
                except ModelSelectionUnsupported as exc:
                    raise IndependentTaskUnsupported('extract_model_selection_unsupported',
                                                     str(exc)) from None
                except ModelUnavailable as exc:
                    raise IndependentTaskUnsupported('extract_model_unavailable',
                                                     str(exc)) from None
            else:
                assert callable(select)
                matches = [o for o in wire.sessions[sid].config_options if isinstance(o, dict)
                           and o.get('category') == 'model' and o.get('type') == 'select']
                if len(matches) != 1:
                    raise IndependentTaskUnsupported('extract_model_selection_unsupported',
                                                     'session did not advertise a unique model selector')
                option = matches[0]
                if option.get('currentValue') != model:
                    if model not in {o.get('value') for o in option.get('options', []) if isinstance(o, dict)}:
                        raise IndependentTaskUnsupported('extract_model_unavailable',
                                                         'session did not advertise the configured extraction model')
                    selected = await select(sid, option['configId'], model)
                    if not any(isinstance(o, dict) and o.get('configId') == option['configId']
                               and o.get('currentValue') == model for o in selected):
                        raise IndependentTaskUnsupported('extract_model_unavailable',
                                                         'session did not confirm the configured extraction model')
        yield candidate, key
    finally:
        try:
            if sid is not None and not await candidate.clear_session(key, cancel=True):
                raise ACPError('Independent ACP session close was not confirmed')
        finally:
            await candidate.close()


async def run_text_task(config, text, timeout, *, model=''):
    async with independent_session(config, timeout, model=model) as (candidate, key):
        def completed(_sid, terminal, _input, _turn):
            if terminal.get('stopReason') != 'end_turn':
                raise CandidateFailed(None)

        reply, attachments = await candidate.chat(session_key=key, content=text, system_prompt='',
                                                   idempotency_key=key, on_completed=completed)
        if not reply.strip() or attachments:
            raise CandidateFailed(None)
        return reply
