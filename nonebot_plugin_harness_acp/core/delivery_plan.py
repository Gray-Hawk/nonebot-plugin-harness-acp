"""Build and validate live NB delivery plans without reconstructing persisted output."""
from __future__ import annotations

import asyncio
from collections import deque
from contextlib import suppress
import hashlib
import json
from pathlib import Path
import time

from nonebot import logger

from .outbound import DeliveryContext


class TerminalPlanError(RuntimeError):
    """终态批量计划未落库：本轮零发送，不得回落 legacy。"""


def _sha256_json(value) -> str:
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _file_plan_entry(raw: str) -> dict:
    """有序文件计划：路径、文件名、大小与内容哈希（取不到时显式 None）。"""
    entry = {"path": str(raw), "name": Path(raw).name, "size": None, "sha256": None}
    try:
        data = Path(raw).read_bytes()
        entry["size"] = len(data)
        entry["sha256"] = hashlib.sha256(data).hexdigest()
    except OSError:
        pass
    return entry


def _text_unit(text: str) -> dict | None:
    """纯正文 output(旧接口／散文) → unit；空内容返回 None。"""
    from .response_media import extract_response_media
    from .reply_sections import TEXT_UNIT_KIND

    cleaned, media_urls, file_paths = extract_response_media(text)
    if not cleaned and not media_urls and not file_paths:
        return None
    return {
        "body": cleaned,
        # 轻量分类：当前只有正文；未来工具显示复用同一条发送入口，不另起通道。
        "kind": TEXT_UNIT_KIND,
        "media_urls": list(media_urls),
        "file_paths": list(file_paths),
        # 空 reply_to 统一用 ""，保证同一次投递计划的序列化口径一致。
        "reply_to": "",
    }


def _decision_unit(decision) -> dict | None:
    """单份结构化终态 → unit；静默／空 body／无内容返回 None。

    统一过滤与空字段口径。
    """
    if not isinstance(decision, dict) or not decision.get("should_reply"):
        return None
    body = str(decision.get("body") or "").strip()
    if '_acp_content' in decision:
        from .reply_sections import TEXT_UNIT_KIND
        media = list(decision['_acp_content'])
        unit = {"body": body, "kind": TEXT_UNIT_KIND, "media_urls": media, "file_paths": []} if body or media else None
    else:
        unit = _text_unit(body)
    if unit is None:
        return None
    unit["reply_to"] = str(decision.get("reply_to") or "")
    return unit


def units_from_decisions(decisions) -> list[tuple[dict, dict]]:
    """有序 ``(decision, unit)``：保留决策身份，handler 控制副作用按份对齐。"""
    pairs: list[tuple[dict, dict]] = []
    for decision in decisions or ():
        unit = _decision_unit(decision)
        if unit is not None:
            pairs.append((decision, unit))
    return pairs


def build_batch_plan(units: list[dict]) -> tuple[dict, list[dict]]:
    """(plan, components)：计划和组件由当前完整终态决定。

    units 每项：body / media_urls / file_paths / reply_to（均已清洗，不含附件回执）。
    """
    plan_units: list[dict] = []
    components: list[dict] = []
    for unit in units:
        entry, entry_components = _unit_plan_entry(unit, len(plan_units))
        plan_units.append(entry)
        components.extend(entry_components)
    return {"batch": True, "units": plan_units}, components


def build_single_plan(cleaned_text, media_urls, file_paths, *, reply_to=None,
                      reply_qq_message_id=None, reply_at_user_id=None):
    """Plan one non-section reply before calling the platform."""
    plan = {
        'cleaned_text': cleaned_text,
        'media_urls': [str(url) for url in (media_urls or ())],
        'files': [_file_plan_entry(path) for path in (file_paths or ())],
        'reply_to': reply_to,
        'reply_qq_message_id': str(reply_qq_message_id) if reply_qq_message_id is not None else None,
        'reply_at_user_id': str(reply_at_user_id) if reply_at_user_id is not None else None,
    }
    primary_keys = ('cleaned_text', 'media_urls', 'reply_qq_message_id', 'reply_at_user_id')
    components = [
        dict(component_id='primary', kind='primary',
             payload_sha256=_sha256_json({key: plan[key] for key in primary_keys})),
        dict(component_id='history', kind='history', payload_sha256=_sha256_json({'cleaned_text': cleaned_text})),
    ]
    components.extend(dict(component_id=f'file:{i}', kind='file', payload_sha256=_sha256_json(entry))
                      for i, entry in enumerate(plan['files']))
    return plan, components


def _context(tracker, run_id, component_id='primary'):
    return DeliveryContext(tracker=tracker, run_id=run_id, component_id=component_id,
                           generation_guard=lambda: tracker.is_delivery_current(run_id))


def _validate_observed_plan(tracker, run_id, plan):
    row = tracker.get_delivery(run_id) if tracker is not None and run_id else None
    canonical = json.dumps(plan, sort_keys=True, ensure_ascii=False)
    if row is None or row['expected_state'] not in ('ready', 'terminal') or row['plan_json'] != canonical:
        raise TerminalPlanError('Outbound payload does not match the observed delivery plan')


def observed_batch_contexts(*, tracker, run_id, units):
    plan, _ = build_batch_plan(units)
    _validate_observed_plan(tracker, run_id, plan)
    return [_context(tracker, run_id, entry['component_id']) for entry in plan['units']]


def append_stream_unit(*, tracker, run_id: str | None, unit: dict, session_id: str | None = None) -> tuple[int, DeliveryContext]:
    """流式即达份先落台账再发送；返回 (unit_index, DeliveryContext)。"""
    if tracker is None or not run_id:
        raise TerminalPlanError("no delivery ledger identity (tracker/run_id missing)")
    try:
        index = tracker.append_stream_unit(
            delivery_id=run_id,
            unit_builder=lambda i: _unit_plan_entry(unit, i),
            session_id=session_id,
        )
    except Exception as exc:
        raise TerminalPlanError(str(exc)) from exc
    return index, _context(tracker, run_id, f"primary:{index}")


class StreamDeliveryQueue:
    """单轮流式正文串行发送队列。

    - ``put`` 同步调用 ``callback.prepare`` 绑定控制与增量落账，再唤醒异步 worker 逐份发送；
    - 同一连续发送批内的相邻可见份按 ``interval_sec`` 节流；工作工具边界只切批号，不阻塞整轮；
    - 可见份入队时经 ``callback.set_busy(True)`` 合上发送闸，当前批封口且排空后解锁并触发
      ``callback.on_drained()`` 释放发送批期间暂存的 steer 输入；
    - 单份发送异常记 ``_live_delivery_failed`` 并继续处理后续份，不崩读帧循环；
    - ``finish`` 在正常收尾时封口末批并等待队列与释放任务排空，取消时中止等待并重置发送闸。
    """

    def __init__(
        self,
        callback,
        run_id: str,
        sink: list[dict] | None = None,
        *,
        interval_sec: float = 0.0,
        clock=time.monotonic,
        sleep=asyncio.sleep,
    ) -> None:
        self.callback = callback
        self.run_id = run_id
        self.sink = sink
        self.interval_sec = max(0.0, float(interval_sec or 0.0))
        self._clock = clock
        self._sleep = sleep
        self.pending: deque[tuple[dict, int]] = deque()
        self.observed: list[dict] = []
        self.task: asyncio.Task | None = None
        self.release_task: asyncio.Task | None = None
        self.last_batch: int | None = None
        self.last_at: float | None = None
        self.latest_batch: int = -1
        self.closed_through: int = -1
        self.busy: bool = False
        self.disabled = False

    def _busy(self, value: bool) -> None:
        self.busy = value
        hook = getattr(self.callback, "set_busy", None)
        if callable(hook):
            hook(value)

    def _wake(self) -> None:
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self._drain())

    def put(self, decision: dict, batch: int = 0) -> bool:
        if self.callback is None or self.disabled:
            return False
        prepare = getattr(self.callback, "prepare", None)
        if callable(prepare):
            try:
                prepare(decision, self.run_id)
            except Exception:
                # 增量落账失败：停用本轮即时外发，交给终态统一补发。
                self.disabled = True
                logger.warning(f"[ACP] 流式增量落账失败，本轮回退终态交付 run_id={self.run_id}", exc_info=True)
                return False
        self.observed.append(decision)
        self.pending.append((decision, batch))
        self.latest_batch = batch
        if str(decision.get("body") or "").strip():
            self._busy(True)
        self._wake()
        return True

    def close_batch(self, batch: int) -> None:
        self.closed_through = max(self.closed_through, batch)
        if self.busy:
            self._wake()

    async def _release(self, previous=None) -> None:
        if previous is not None:
            await previous
        hook = getattr(self.callback, "on_drained", None)
        if callable(hook):
            try:
                await hook()
            except Exception:
                logger.exception("[ACP] 发送批后输入释放失败，保留原接力槽")

    async def _drain(self) -> None:
        try:
            while self.pending:
                decision, batch = self.pending.popleft()
                visible = bool(str(decision.get("body") or "").strip())
                if visible and self.interval_sec > 0 and self.last_batch == batch and self.last_at is not None:
                    delay = self.interval_sec - (self._clock() - self.last_at)
                    if delay > 0:
                        await self._sleep(delay)
                try:
                    await self.callback(decision, self.run_id)
                except Exception:
                    decision["_live_delivery_failed"] = True
                    logger.exception(f"[ACP] 即时流式决策处理失败 run_id={self.run_id}")
                if self.sink is not None:
                    self.sink.append(decision)
                if visible:
                    self.last_batch, self.last_at = batch, self._clock()
            # 单个 chunk 暂时读空不是批结束：以工作工具／终态边界封批，防碎片间提前 steer。
            if self.busy and self.closed_through >= self.latest_batch:
                self._busy(False)
                self.release_task = asyncio.create_task(self._release(self.release_task))
        except BaseException:
            self._busy(False)
            raise

    async def finish(self, *, cancelled: bool = False) -> None:
        current = asyncio.current_task()
        if cancelled or (current is not None and current.cancelling()):
            for task in (self.task, self.release_task):
                if task is not None:
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
            self._busy(False)
        else:
            self.close_batch(self.latest_batch)
            if self.task is not None:
                await self.task
            if self.release_task is not None:
                await self.release_task


def settle_expected(*, tracker, run_id, expected_state, reason=None):
    """Close a local intent instead of initiating any platform send."""
    if tracker is None or not run_id:
        return
    try:
        tracker.set_expected_state(run_id, expected_state, cancel_reason=reason)
    except Exception as exc:
        logger.warning(f'[delivery] Could not settle id={run_id} ({expected_state}/{reason}): {exc}')


def _unit_plan_entry(unit: dict, index: int) -> tuple[dict, list[dict]]:
    """单份 unit → (plan unit, 该份的 primary/history/file 组件)。"""
    files = [_file_plan_entry(path) for path in unit.get("file_paths") or ()]
    media_urls = [str(url) for url in unit.get("media_urls") or ()]
    entry = {
        "component_id": f"primary:{index}",
        "history_component_id": f"history:{index}",
        "cleaned_text": unit.get("body") or "",
        "media_urls": media_urls,
        "files": files,
        "reply_to": str(unit.get("reply_to") or ""),
    }
    components = [
        {
            "component_id": f"primary:{index}",
            "kind": "primary",
            "payload_sha256": _sha256_json({
                "cleaned_text": entry["cleaned_text"],
                "media_urls": media_urls,
                "reply_to": entry["reply_to"],
            }),
        },
        {
            "component_id": f"history:{index}",
            "kind": "history",
            "payload_sha256": _sha256_json({"cleaned_text": entry["cleaned_text"]}),
        },
    ]
    for file_index, file_entry in enumerate(files):
        components.append({
            "component_id": f"file:{index}:{file_index}",
            "kind": "file",
            "payload_sha256": _sha256_json(file_entry),
        })
    return entry, components
