"""Opt-in production host adapter. ACP observation and NB delivery are separate.

Only a matched completion may publish a local delivery, which is never an HTTP
execution identity. No replay of uncertain admissions and no fallback to HTTP.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
import json
import sqlite3
from urllib.parse import urlsplit
from uuid import uuid4

from nonebot import logger

from ...config import COMPAT_FIELDS
from ...memory.recall import BLOCK_HEADER
from .. import control_intent
from ..chat_config import load_chat_config
from ..chat_result import ChatResult
from ..media_whitelist import inline_local_media_images
from ..response_media import extract_response_media
from ..inflight import make_inflight_key
from ..delivery_ledger import DeliveryLedger, StaleGenerationError, make_scope_key
from ..delivery_plan import StreamDeliveryQueue, build_batch_plan, build_single_plan, units_from_decisions
from ..message_context import render_message_context_head
from ..reply_sections import MAX_BODY_CHARS, TextUnitsError, decisions_from_text
from ..session import session_manager
from .candidate import Candidate, CandidateDuplicate, CandidateFailed, CandidateInterrupted, CandidateRefusal, redact_acp_text
from .rpc import ACPError, ACPRequestError
from .v2 import V2Client


@dataclass
class _Request:
    control_key: tuple[str, str] | None
    before_control: list[dict] = field(default_factory=list)
    starts: dict = field(default_factory=dict)
    ready: control_intent.ControlQueue = field(default_factory=control_intent.ControlQueue)
    invalid_text: bool = False


def _accept_control_receipt(request, prefix, result):
    key = request.control_key
    domain, route = key
    scope, target_id = route.split(':', 1)
    if (result.get('ok') is not True or result.get('registered') is not True
            or result.get('scope') != scope or result.get('target_id') != target_id
            or result.get('domain') != domain or result.get('error') is not None):
        return
    if type(result.get('pending')) is not int or result['pending'] != 1:
        return
    fields = result.get('fields')
    values = result.get('control')
    if (not isinstance(values, dict) or not values
            or not all(isinstance(name, str) and type(value) in (str, bool)
                       for name, value in values.items())
            or not isinstance(fields, list) or not all(isinstance(name, str) for name in fields)
            or sorted(values) != sorted(fields)):
        return
    # The matched execution's MCP receipt is the only source of values.
    # Do not rehydrate it from tool arguments or a conversation registry.
    try:
        ctl = control_intent.build_control(**values)
    except (TypeError, ValueError):
        return
    if ctl != values:
        return
    if not _same_prefix(request.before_control, prefix):
        request.invalid_text = True
        return
    for decision in prefix[len(request.before_control):]:
        control_intent.bind_control(decision, key, queue=request.ready)
        request.before_control.append(decision)
    request.ready.register(key, ctl)


def _same_prefix(prefix, decisions):
    return len(prefix) <= len(decisions) and all(
        old['body'] == new['body'] for old, new in zip(prefix, decisions)
    )


def _standard_control_result(event):
    """工具终态里的回执：``rawOutput`` 优先，其次标准 ``content[0].content.text``。

    AGY 1.5.27 真机（``EVIDENCE/agy-mcp-control-probe/frames.json``）把工具返回值放在
    **JSON 字符串**形式的 ``rawOutput`` 里；标准 v2 也可能直接给 dict。两种都认，
    解析不出来就返回 None（绝不猜）。
    """
    if 'rawOutput' in event:
        raw = event['rawOutput']
        if isinstance(raw, dict):
            return raw
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
            except (ValueError, RecursionError):
                return None
            return parsed if isinstance(parsed, dict) else None
        return None
    content = event.get('content')
    if not isinstance(content, list) or len(content) != 1 or not isinstance(content[0], dict):
        return None
    block = content[0].get('content')
    if content[0].get('type') != 'content' or not isinstance(block, dict) or block.get('type') != 'text':
        return None
    try:
        return json.loads(block['text'])
    except (KeyError, TypeError, ValueError, RecursionError):
        return None


def _local_standard_mcp(config):
    if not config.agent_mcp_enabled:
        return None
    loopback = {'localhost', '127.0.0.1', '::1'}
    # Off-host installations supply MCP to their Agent separately. Do not
    # advertise a route that would point to another host's loopback.
    if (config.agent_mcp_host not in loopback or config.agent_acp_backend == 'standard'
            and urlsplit(config.agent_acp_url).hostname not in loopback):
        return None
    host = '[::1]' if config.agent_mcp_host == '::1' else config.agent_mcp_host
    endpoint = {'type': 'http', 'name': 'nonebot', 'url': f'http://{host}:{config.agent_mcp_port}/mcp'}
    return endpoint


def _text_only_content(content):
    if not isinstance(content, list) or not any(part.get('type') == 'image_url' for part in content):
        return content
    # Ingress already supplies semantic image/sticker text; frame captions only describe inline bytes.
    parts = [part for part in content if part.get('type') != 'image_url' and not part.get('image_frame')]
    if not any(part.get('type') == 'text' and part.get('text', '').strip() for part in parts):
        parts.append({'type': 'text', 'text': '[图片]'})
    return parts


class ProductionHost:
    def __init__(self, config):
        self.backend = config.agent_acp_backend
        bearer = config.agent_acp_bearer.get_secret_value()
        self._log_secrets = tuple(value for value in (bearer, *(v.get_secret_value() for v in config.agent_acp_env.values())) if value)
        options = {}
        mcp_server = _local_standard_mcp(config)
        if self.backend == 'standard_stdio':
            from .adapters.standard_stdio import connection_factory
            options['standard_connect'] = connection_factory(
                config.agent_acp_argv, config.agent_acp_cwd,
                {k: v.get_secret_value() for k, v in config.agent_acp_env.items()},
                elicitation_form=config.agent_acp_elicitation_form, mcp_server=mcp_server,
            )
        elif self.backend == 'agy_stdio':
            from .adapters.agy_stdio import connection_factory
            from ..mcp_tools import NBMCP_TOOL_NAMES
            options['connect'] = connection_factory(
                config.agent_acp_argv, config.agent_acp_cwd,
                {k: v.get_secret_value() for k, v in config.agent_acp_env.items()},
                model=config.agent_acp_model,
                mcp_server=mcp_server, mcp_tools=sorted(NBMCP_TOOL_NAMES),
            )
        elif self.backend == 'standard' and (config.agent_acp_elicitation_form or mcp_server is not None):
            options['standard_connect'] = partial(V2Client.connect, elicitation_form=config.agent_acp_elicitation_form,
                                                  mcp_server=mcp_server)
        if self.backend != 'agy_stdio' and config.agent_acp_model:
            options['model'] = config.agent_acp_model
        self.candidate = Candidate(config.agent_acp_url, config.agent_acp_cwd,
                                   config.agent_api_timeout, bearer, **options)
        self.mcp_server = mcp_server
        self.compat_mode = config.compat_mode
        self.compat_include = frozenset(config.compat_include)
        self._warned_no_system_prompt = False

    async def close(self):
        from .internal_task import aux_session_pool
        try:
            await aux_session_pool.close_all()
        finally:
            await self.candidate.close()

    async def health_check(self):
        try:
            client = await self.candidate._connection()
            return getattr(client, 'supports_sessions', client.supports_resume)
        except ACPError:
            return False

    def respond(self, run_id, request_id, choice):
        return self.candidate.respond(run_id, request_id, choice)

    async def cancel_current(self, session_key):
        return await self.candidate.cancel_current(session_key)

    async def steer(self, session_key, content):
        return await self.candidate.steer(session_key, content)

    async def chat(self, *, tracker: DeliveryLedger | None, session_key, content, prompt_blocks,
                   scope, approval_callback, activity_callback, project_policy=False,
                   memory_block='', memory_ingest=False, native_command=None,
                   turn_context=None, relay_parent=None, stream_callback=None):
        def refusal(reason, user_notice=''):
            logger.warning(f'[ACP] turn refused: {reason}')
            return ChatResult(raw_text='', parse_failed=True, parse_failed_reason=reason, is_local_refusal=True,
                              user_notice=user_notice)

        def stale():
            return ChatResult(raw_text='', is_stale_generation=True, is_local_refusal=True,
                              structured={'should_reply': False} if scope['expect_structured'] else None)

        if not prompt_blocks and not native_command:
            return refusal('missing ACP production prompt projection')
        if tracker is None or not scope['bot_self_id']:
            return refusal('missing durable delivery route')

        idem = f'acp-{uuid4().hex}'
        run_id = f'acp-delivery-{uuid4().hex}'
        scope_key = make_scope_key(scope['adapter'], scope['is_private'], scope['user_id'], scope['group_id'])
        parent_sid = None
        parent_wire = None
        if relay_parent is not None:
            parent = tracker.get_delivery(relay_parent)
            if (parent is None or parent['transport'] != 'standard' or parent['scope_key'] != scope_key
                    or parent['session_key'] != session_key or parent['delivery_generation'] != scope['delivery_generation']
                    or not tracker.is_delivery_current(relay_parent)):
                return refusal('ACP relay parent no longer owns the delivery route')
            parent_sid = parent['session_id']
            parent_wire = self.candidate.attached_peer(session_key, parent_sid) if parent_sid else None
            if parent_wire is None:
                return refusal('ACP relay parent is not attached and idle')
        try:
            tracker.register_intent(
                delivery_id=run_id, idempotency_key=idem, scope_key=scope_key, session_key=session_key,
                delivery_generation=scope['delivery_generation'] or 0, source_event_id=scope['source_event_id'],
                transport='standard',
            )
        except StaleGenerationError:
            return stale()
        except (sqlite3.Error, ValueError):
            return refusal('ACP delivery intent could not be persisted')

        def settle_intent(state):
            try:
                tracker.settle_intent(run_id, state)
            except sqlite3.Error:
                logger.warning('[ACP] could not settle local observation; no HTTP recovery will run')

        request = _Request(None)
        control_key = None
        published = False
        unobserved_state = 'unpublished'
        observation = None
        foreground = None
        explicit_content = False
        streamed_sink: list[dict] = []
        stream_queue: StreamDeliveryQueue | None = None
        stream_cancelled = False

        def attach_streamed(chat_result: ChatResult) -> ChatResult:
            if streamed_sink:
                chat_result.streamed_decisions = list(streamed_sink)
            elif stream_queue is not None and stream_queue.observed:
                chat_result.streamed_decisions = list(stream_queue.observed)
            if chat_result.streamed_decisions and not chat_result.run_id:
                chat_result.run_id = run_id
            return chat_result

        def observe(sid, terminal, receipt, matched):
            nonlocal observation, foreground
            foreground = matched
            observation = dict(session_id=sid, admission_id=None, prompt_id=receipt, execution_generation=None)

        try:
            wire = parent_wire or (None if native_command else await self.candidate._connection())
            if wire is not None and not wire.supports_images:
                content = _text_only_content(content)
            explicit_content = bool(native_command) or getattr(wire, 'plain_content', False)
            basic_standard = explicit_content or not wire.supports_system_prompt
            # 回执型控制要求传输真的能给出工具终态回执：标准 v2，或真机已证实
            # tool_call_update 携带 rawOutput 的 AGY（supports_tool_receipts）。
            receipts = isinstance(wire, V2Client) or bool(getattr(wire, 'supports_tool_receipts', False))
            standard_control = receipts and self.mcp_server is not None and scope['expect_structured']
            if standard_control:
                control_key = request.control_key = make_inflight_key(
                    scope['adapter'], scope['is_private'], scope['user_id'], scope['group_id'])
            if basic_standard:
                prompt_blocks = ''
                if not native_command and not wire.supports_system_prompt and not self._warned_no_system_prompt:
                    self._warned_no_system_prompt = True
                    logger.warning('[ACP] peer lacks systemPrompt; sending chat route as standard text without system policy')
            elif project_policy:
                guidance = ('\n\n【ACP 系统续跑】回执发送后需要继续时，先用 submit_control 登记 not_final。'
                            if standard_control else
                            '\n\n【当前 ACP 接入限制】不要设置 not_final；请在本轮完成任务或说明原因。')
                last = prompt_blocks[-1]
                prompt_blocks = [*prompt_blocks[:-1], {**last, 'text': last['text'] + guidance}]

            def on_standard_tool(sid, foreground, event):
                tool_id = (sid, event['toolCallId'])
                status = event.get('status')
                # 控制工具的识别同时认真机形态（call_mcp_tool + rawInput.ToolName）；
                # 识别不出来就只是普通工作工具，不参与控制登记。
                if status == 'in_progress' and control_intent.is_control_tool_payload(event):
                    try:
                        request.starts.setdefault(tool_id, (foreground, decisions_from_text(
                            '\n'.join(foreground.text_messages()))))
                    except TextUnitsError:
                        request.invalid_text = True
                elif status in ('completed', 'failed', 'cancelled'):
                    start = request.starts.pop(tool_id, None)
                    if start is not None and start[0] is foreground and status == 'completed':
                        result = _standard_control_result(event)
                        if isinstance(result, dict):
                            _accept_control_receipt(request, start[1], result)

            dynamic = {}
            if not native_command:
                sections = []
                if not wire.supports_system_prompt:
                    sections.append(render_message_context_head(adapter=scope['adapter'], is_private=scope['is_private'],
                                                                 user_id=scope['user_id'], group_id=scope['group_id']))
                turn_context = turn_context or {}
                dynamic = {key: value for key in COMPAT_FIELDS if (value := turn_context.get(key))}
                # Version 1 peers validate an exact four-field allowlist. Carry
                # current system context inside the existing taskNotes string.
                system_context = '\n\n'.join(turn_context[key].strip() for key in
                    ('requestClock', 'contextNotices', 'closingReminder') if turn_context.get(key))
                if isinstance(memory_block, str) and (memory_text := memory_block.strip()):
                    dynamic['memory'] = (memory_text if memory_text.partition('\n')[0] == BLOCK_HEADER else
                                         f'{BLOCK_HEADER}\n{memory_text}')
                if not self.compat_mode and getattr(wire, 'has_native_turn_clock', False):
                    # 独立适配器每轮自带隐藏时间且系统提示已固定正文规则，不降级套通用 v1
                    # 的系统上下文包装，也不注入冗余时钟／批尾提醒；仅当轮真有非空业务块时附送。
                    labels = {'recentReferences': '【近期引用与媒体索引】', 'taskNotes': '【NB 便签】', 'pinnedTasks': '【任务锚】'}
                    sections.extend(f'{labels[key]}\n{dynamic[key]}' if key in labels else dynamic[key]
                                    for key in COMPAT_FIELDS if key in self.compat_include and key in dynamic)
                    if notices := (turn_context.get('contextNotices') or '').strip():
                        sections.append(notices)
                    dynamic = {}
                elif self.compat_mode or not getattr(wire, 'supports_turn_context', False):
                    labels = {'recentReferences': '【近期引用与媒体索引】', 'taskNotes': '【NB 便签】', 'pinnedTasks': '【任务锚】'}
                    sections.extend(f'{labels[key]}\n{dynamic[key]}' if key in labels else dynamic[key]
                                    for key in COMPAT_FIELDS if key in self.compat_include and key in dynamic)
                    if system_context:
                        sections.append(f'【本轮系统上下文，非真人发言】\n{system_context}')
                    dynamic = {}
                elif system_context:
                    dynamic['taskNotes'] = '\n\n'.join(filter(None, (dynamic.get('taskNotes'), system_context)))
                if sections:
                    if isinstance(content, str):
                        content = [{'type': 'text', 'text': content}]
                    # Preserve the human block and separate adjacent text in downstream renderers.
                    if isinstance(content, list) and content:
                        content = [*content, *({'type': 'text', 'text': f'\n\n{text}\n\n'} for text in sections)]
            def issue_mcp():
                route = (scope['adapter'], scope['is_private'], scope['user_id'], scope['group_id'])
                return session_manager.issue_acp_mcp(session_key, route, scope['delivery_generation'] or 0,
                                                     scope['bot_self_id'])

            # 全局默认流式切分：凡是启用了结构化 § 信封的适配器（标准 ACP v2／v1／AGY）
            # 统一走公共切分器与 StreamDeliveryQueue，不再卡任何适配器扩展能力声明。
            can_stream = (
                stream_callback is not None
                and scope['expect_structured']
                and not basic_standard
                and not native_command
            )
            on_stream_unit = None
            on_tool_boundary = None
            if can_stream:
                interval_sec = getattr(stream_callback, 'interval_sec', None)
                if interval_sec is None:
                    interval_sec = load_chat_config().reply_segment_interval_sec
                stream_clock = getattr(stream_callback, 'clock', None)
                stream_sleep = getattr(stream_callback, 'sleep', None)
                stream_queue = StreamDeliveryQueue(
                    stream_callback, run_id, streamed_sink, interval_sec=interval_sec,
                    **({'clock': stream_clock} if callable(stream_clock) else {}),
                    **({'sleep': stream_sleep} if callable(stream_sleep) else {}),
                )
                stream_batch = 0
                stream_unit_index = 0

                def on_stream_unit(unit_decision: dict) -> None:
                    nonlocal stream_unit_index
                    if not isinstance(unit_decision, dict) or not unit_decision.get('should_reply'):
                        return
                    body = str(unit_decision.get('body') or '').strip()
                    if not body:
                        return
                    idx = stream_unit_index
                    stream_unit_index += 1
                    if idx < len(request.before_control):
                        # 控制边界回执已先登记过该位置的正文：复用同一决策对象，避免重复入队或误吃控制。
                        decision = request.before_control[idx]
                        if stream_queue is not None:
                            stream_queue.put(decision, batch=stream_batch)
                        return
                    decision = dict(unit_decision)
                    if control_key is not None:
                        control_intent.bind_control(decision, control_key, queue=request.ready)
                    else:
                        decision['_control_bound'] = True
                    decision['reply_to'] = control_intent.control_value(decision, 'reply_to')
                    if stream_queue is not None and stream_queue.put(decision, batch=stream_batch):
                        request.before_control.append(decision)

                def on_tool_boundary(event: dict) -> None:
                    nonlocal stream_batch
                    # 控制工具（submit_control）不切发送批，保持同批节奏与发送闸。
                    if control_intent.is_control_tool_payload(event):
                        return
                    if stream_queue is not None:
                        stream_queue.close_batch(stream_batch)
                        stream_batch += 1

            eval_permission = None
            if approval_callback is not None and not native_command:
                from ..approval_policy import evaluate_permission

                async def eval_permission(preview_text: str, perm_params: dict):
                    return await evaluate_permission(
                        session_key=session_key,
                        adapter_name=str(scope['adapter']),
                        is_private=bool(scope['is_private']),
                        user_id=str(scope['user_id']),
                        group_id=scope['group_id'],
                        preview_text=preview_text,
                        params=perm_params,
                    )

            try:
                raw, images = await self.candidate.chat(
                    session_key=session_key, content=content, system_prompt=prompt_blocks,
                    idempotency_key=idem, approval_callback=approval_callback, activity_callback=activity_callback,
                    on_completed=observe,
                    recover_compactions=memory_ingest,
                    **({'turn_context': dynamic} if dynamic else {}),
                    **({'issue_mcp': issue_mcp} if self.mcp_server is not None else {}),
                    **({'on_tool': on_standard_tool} if standard_control else {}),
                    **({'native_command': native_command} if native_command else {}),
                    **({'parent_session': parent_sid} if parent_sid else {}),
                    **({'on_unit': on_stream_unit} if on_stream_unit is not None else {}),
                    **({'on_tool_boundary': on_tool_boundary} if on_tool_boundary is not None else {}),
                    **({'permission_evaluator': eval_permission} if eval_permission is not None else {}),
                )
            except (CandidateInterrupted, StaleGenerationError):
                stream_cancelled = True
                raise
            finally:
                if stream_queue is not None:
                    await stream_queue.finish(cancelled=stream_cancelled)
            if images and not explicit_content:
                # Do not accept body-only delivery when the terminal is multimodal.
                unobserved_state = 'failed'
                return ChatResult(raw_text='', parse_failed=True, parse_failed_reason='acp_binary_output_unsupported')
            plan, components = None, ()
            if scope['expect_structured']:
                section_text = (raw if stream_queue is not None
                                else '\n'.join(foreground.text_messages())
                                if (standard_control or native_command) and foreground is not None
                                else raw)
                sectioned = (not basic_standard or (standard_control or native_command)
                             and section_text.lstrip('\r\n').startswith(('§\n', '§\r\n')))
                if not sectioned:
                    # A bare reply is a single body; do not interpret internal § signs.
                    body = raw.strip()
                    if len(body) > MAX_BODY_CHARS:
                        raise TextUnitsError('body_too_large')
                    decisions = [{'body': body, 'should_reply': True}] if body or images else []
                else:
                    decisions = decisions_from_text(section_text)
                if explicit_content:
                    if decisions:
                        decisions[0]['_acp_content'] = images
                if request.invalid_text or not _same_prefix(request.before_control, decisions):
                    unobserved_state = 'failed'
                    return ChatResult(raw_text='', parse_failed=True, parse_failed_reason='acp_control_boundary_changed')
                for index, old in enumerate(request.before_control):
                    decisions[index] = old
                for decision in decisions[len(request.before_control):]:
                    if control_key is not None:
                        control_intent.bind_control(decision, control_key, queue=request.ready)
                    else:
                        decision['_control_bound'] = True
                for decision in decisions:
                    decision['reply_to'] = control_intent.control_value(decision, 'reply_to')
                pairs = units_from_decisions(decisions)
                if pairs:
                    plan, components = build_batch_plan([unit for _, unit in pairs])
                result = ChatResult(raw_text=raw, terminal_decisions=decisions,
                                    streamed_decisions=list(streamed_sink) if streamed_sink else None,
                                    structured=decisions[0] if decisions else {'should_reply': False})
            else:
                cleaned, media, files = ((raw, images, []) if explicit_content else
                                         extract_response_media(inline_local_media_images(raw)))
                result = ChatResult(raw_text=cleaned, media_urls=media, file_paths=files)
                if cleaned or media or files:
                    plan, components = build_single_plan(cleaned, media, files)
            if observation is None:
                return refusal('ACP completion did not carry an execution observation')
            tracker.publish_delivery(delivery_id=run_id, plan=plan, components=components, **observation)
            published = True
            result.run_id = run_id
            current_wire = self.candidate._client
            if current_wire is not None:
                sid = observation['session_id']
                completed_fn = getattr(current_wire, 'completed_compactions', None)
                done = completed_fn(sid) if completed_fn is not None else ()
                if done:
                    # 压缩边界是呈递事实，与记忆摄取开关无关：完成态一律推进压缩下界，
                    # 关闭记忆时引用边界的判断同样准确。
                    session_manager.note_completed_compactions(
                        session_key, [cid for cid, _text in done]
                    )
                    if memory_ingest:
                        from ...memory.acp_sources import compaction_rows
                        result.acp_memory_sources = tuple(
                            compaction_rows(sid, cid, text) for cid, text in done
                        )
                else:
                    # 无标准 compaction_update 的适配器：
                    # 1) 用户显式执行控制命令轮（/compact）返回 end_turn 时推进压缩下界；
                    # 2) 普通轮次中观测到 usage_update 断崖回落（对端自动压缩）时同步推进下界
                    #    并向 handler 传递 auto_compacted，以立即触发压缩后记忆收集。
                    control_fn = getattr(current_wire, 'control_turn', None)
                    auto_fn = getattr(current_wire, 'consume_auto_compacted', None)
                    if native_command and callable(control_fn) and control_fn(sid):
                        if callable(auto_fn):
                            auto_fn(sid)
                        if session_manager.advance_context_floor_to_watermark(
                                scope['adapter'], scope['is_private'], scope['user_id'],
                                scope['group_id'], session_key=session_key):
                            logger.info('[ACP] 手动压缩已由对端确认，压缩下界推进到压缩前水位')
                    elif not native_command and callable(auto_fn) and auto_fn(sid):
                        result.auto_compacted = True
                        if session_manager.advance_context_floor_to_watermark(
                                scope['adapter'], scope['is_private'], scope['user_id'],
                                scope['group_id'], session_key=session_key):
                            logger.info('[ACP] 检测到对端上下文自动压缩，压缩下界已推进到压缩前水位')
            return result
        except CandidateRefusal as exc:
            return refusal(str(exc), str(exc) if explicit_content else '')
        except CandidateDuplicate:
            return ChatResult(raw_text='', is_interrupted=True, parse_failed=True)
        except CandidateInterrupted:
            unobserved_state = 'cancelled'
            return attach_streamed(ChatResult(raw_text='', is_interrupted=True, parse_failed=True))
        except StaleGenerationError:
            return attach_streamed(stale())
        except TextUnitsError as exc:
            unobserved_state = 'failed'
            return attach_streamed(ChatResult(raw_text='', parse_failed=True, parse_failed_reason=f'text_{exc.reason}'))
        except ACPRequestError as exc:
            redacted = ' '.join(redact_acp_text(str(exc), self._log_secrets).split())
            reason = redacted[:240]
            logger.warning(f'[ACP] turn rejected (code={exc.code}): {reason}; no fallback or replay')
            if native_command:
                return refusal('ACP native command rejected', f'ACP 命令被对端拒绝（{exc.code}）：{reason}')
            return attach_streamed(ChatResult(
                raw_text='', parse_failed=True, is_transport_error=True,
                transport_error_code=exc.code, transport_error_detail=redacted[:400],
            ))
        except (ACPError, sqlite3.Error, ValueError, OSError) as exc:
            if native_command and isinstance(exc, CandidateFailed):
                # Surface committed command diagnostics without marking the operation successful.
                unobserved_state = 'failed'
                return attach_streamed(ChatResult(raw_text='', parse_failed=True, user_notice=exc.output.strip()[:MAX_BODY_CHARS]))
            code = getattr(exc, 'code', None)
            redacted = ' '.join(redact_acp_text(str(exc), self._log_secrets).split())
            reason = redacted[:240]
            logger.warning(f'[ACP] turn failed ({type(exc).__name__}, code={code}): {reason}; no fallback or replay')
            return attach_streamed(ChatResult(
                raw_text='', parse_failed=True, is_transport_error=True,
                transport_error_code=code if isinstance(code, int) else None,
                transport_error_detail=redacted[:400],
            ))
        finally:
            if not published:
                settle_intent(unobserved_state)
