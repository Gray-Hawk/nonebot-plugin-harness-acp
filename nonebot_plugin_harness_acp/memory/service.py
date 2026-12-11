"""NB 进程内的长期记忆服务门面。

职责（design §5、§6、§8）：

* 生命周期：启动时打开权威库、绑定嵌入指纹与索引、恢复游标与未完成任务；
  关闭时先停新工作、再有界等待在途写入，最后关闭索引／嵌入／SQLite；
* **单写队列**：所有变更（抽取、嵌入、删除、纠正、重建、backfill）都由同一个
  worker 串行执行，CLI 与摘要工作器不会产生第二写者；
* 召回失败一律空置（模型未就绪、索引异常、超时都不影响聊天）；
* 管理变更全部走同一写队列，返回 JSON 友好结构（``memory/admin.py`` 契约）。
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .embedding import (
    DEFAULT_MODEL_NAME,
    DEFAULT_TIMEOUT_SECONDS,
    EmbeddingError,
    EmbeddingWorker,
    FastEmbedBackend,
    model_fingerprint,
)
from .extract import (
    DEFAULT_EXTRACT_TIMEOUT,
    DEFAULT_MIN_CONFIDENCE,
    ExtractionError,
    ExtractionPipeline,
    ExtractUnavailable,
    ModelFactExtractor,
)
from .ingest import MemoryIngestor, SummarySource
from .models import (
    FactKind,
    FactSource,
    FactStatus,
    Job,
    JobKind,
    JobStatus,
    MemoryStoreError,
)
from .recall import DEFAULT_POLICY, FtsHit, RecallPolicy, RecallResult, VectorHit, recall

try:  # 服务本身不依赖 NoneBot：离线脚本与测试可直接使用
    from nonebot import logger
except Exception:  # noqa: BLE001 - 无 NoneBot 时退化为标准日志
    logger = logging.getLogger("memory.service")

__all__ = [
    "MemoryService",
    "MemoryServiceConfig",
    "MemoryServiceError",
    "config_from_plugin_config",
    "default_embedding_cache_dir",
    "default_memory_data_dir",
    "logical_scope",
    "memory_service",
]

_QQTPC_TRANSPORTS = frozenset({"onebotv11", "onebotv12", "milky", "icqq"})
_FACTS_DB = "facts.db"
_RECOVERY_LIMIT = 8
# 关闭时有界等待在途原生写入的上限：NB 退出不能被一次慢 native 调用无限拖住。
_STOP_GRACE_SECONDS = 5.0
# 删除回执的有界容量：管理面只关心"这次删掉的向量有没有删成功"，
# 留最近若干条的最终态足够排障，不会把进程生命周期内的所有 fact_id 存着。
_DELETE_RECEIPT_LIMIT = 128
# 容量分层清理：可被 LRU 温和退库的“操作性”事实种类。
_LRU_FACT_KINDS = frozenset({FactKind.DECISION, FactKind.GROUP_EVENT})
# 受保护的核心事实种类：平时绝不因 LRU 盲删，只在长期零出现时才允许退库。
_PROTECTED_FACT_KINDS = frozenset({FactKind.PERSON, FactKind.PREFERENCE, FactKind.QUOTE})
_CAPACITY_LRU_REASON = "capacity_lru_cleanup"


class MemoryServiceError(RuntimeError):
    """服务未启动或状态不允许该操作。"""


def logical_scope(
    adapter_name: str | None, *, is_private: bool, user_id: str | None, group_id: str | None
) -> str:
    """canonical QQTPC 逻辑会话域（忽略 generation）。

    与 ``core.delivery_ledger.make_scope_key`` 同源：业务域 + private/group + 目标。
    内存模块保持独立，无 NoneBot 时退化成同一套本地规则。
    """
    try:  # 单源优先：运行期直接用会话层的唯一判定点
        from ..core.delivery_ledger import make_scope_key  # noqa: PLC0415 - 避免硬依赖

        return make_scope_key(adapter_name or "", is_private, str(user_id or ""), group_id)
    except Exception:  # noqa: BLE001 - 离线/测试环境没有插件包
        tag = str(adapter_name or "").strip().lower()
        domain = "qqtpc" if tag in _QQTPC_TRANSPORTS else tag
        scope = "private" if is_private else "group"
        scope_id = str(user_id or "") if is_private else str(group_id or "")
        return f"{domain}:{scope}:{scope_id}"


def default_memory_data_dir() -> Path | None:
    """本实例数据目录下的 ``memory/long_term/``；解析不出来返回 None。"""
    try:
        import nonebot_plugin_localstore as store  # noqa: PLC0415 - 运行期依赖

        try:
            root = store.get_plugin_data_dir()
        except Exception:
            from ..config import PLUGIN_MODULE_NAME  # noqa: PLC0415

            root = store.get_data_dir(PLUGIN_MODULE_NAME)
        return Path(root) / "memory" / "long_term"
    except Exception:  # noqa: BLE001 - 没有 localstore 时不猜目录
        return None


def default_embedding_cache_dir() -> Path:
    """本实例缓存目录下的 ``fastembed/``；无 localstore 时回退到当前用户 XDG 缓存目录。

    嵌入模型缓存按运行账号隔离，避免多实例共用 ``/tmp`` 全局目录触发权限冲突。
    """
    try:
        import nonebot_plugin_localstore as store  # noqa: PLC0415 - 运行期依赖

        try:
            root = store.get_plugin_cache_dir()
        except Exception:
            from ..config import PLUGIN_MODULE_NAME  # noqa: PLC0415

            root = store.get_cache_dir(PLUGIN_MODULE_NAME)
        return Path(root) / "fastembed"
    except Exception:  # noqa: BLE001 - 没有 localstore 时按当前用户缓存目录隔离
        base = Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache").expanduser()
        return base / "nonebot2" / "nonebot_plugin_harness_acp" / "fastembed"


@dataclass(frozen=True)
class MemoryServiceConfig:
    """启动期设置：功能开关与路径分离，路径本身绝不兼作开关。"""

    enabled: bool = False
    data_dir: Path | None = None
    model_name: str = DEFAULT_MODEL_NAME
    embedding_cache_dir: Path | None = None
    model_dim: int = 512
    embed_timeout: float = DEFAULT_TIMEOUT_SECONDS
    extract_model: str = ""
    extract_timeout: float = DEFAULT_EXTRACT_TIMEOUT
    min_confidence: float = DEFAULT_MIN_CONFIDENCE
    recall_policy: RecallPolicy = DEFAULT_POLICY
    recall_timeout: float = 1.5
    recovery_timeout: float = 5.0
    write_timeout: float = 30.0
    ingest_page_limit: int = 20
    admin_enabled: bool = False
    max_attempts: int = 5
    # 容量双水位：软线只触发后台整理，硬线才拒写新事实。
    soft_cleanup_threshold: int = 4800
    hard_capacity_limit: int = 5000
    protected_stale_days: int = 365
    # 跨域召回默认关闭：打开后也只在主人本人群聊发言时生效。
    cross_scope_enabled: bool = False


def config_from_plugin_config(plugin_config: Any) -> MemoryServiceConfig:
    """把启动配置里的记忆开关/路径/模型设置映射成服务配置。"""
    from ..config import resolve_aux_model  # noqa: PLC0415

    return MemoryServiceConfig(
        enabled=bool(getattr(plugin_config, "agent_memory_enabled", False)),
        data_dir=(
            Path(str(plugin_config.agent_memory_data_dir)).expanduser()
            if str(getattr(plugin_config, "agent_memory_data_dir", "") or "").strip()
            else None
        ),
        model_name=str(
            getattr(plugin_config, "agent_memory_embedding_model", DEFAULT_MODEL_NAME)
            or DEFAULT_MODEL_NAME
        ),
        embedding_cache_dir=(
            Path(str(plugin_config.agent_memory_embedding_cache_dir)).expanduser()
            if str(getattr(plugin_config, "agent_memory_embedding_cache_dir", "") or "").strip()
            else None
        ),
        extract_model=resolve_aux_model(plugin_config),
        admin_enabled=True,
        cross_scope_enabled=bool(
            getattr(plugin_config, "agent_memory_cross_scope_enabled", False)
        ),
    )


@dataclass
class _WriteOp:
    fn: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    future: asyncio.Future
    guard: Callable[[], None] | None = None


class MemoryService:
    """一个 NB 进程一个实例；所有写入串行，读取并发。"""

    def __init__(
        self,
        config: MemoryServiceConfig | None = None,
        *,
        store: Any = None,
        index: Any = None,
        embedding: Any = None,
        extractor: Any = None,
        extract_runner_factory: Callable[..., Any] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._config = config or MemoryServiceConfig()
        self._clock = clock
        self._store = store
        self._index = index
        self._embedding = embedding
        self._extractor = extractor
        self._extract_runner_factory = extract_runner_factory
        self._owns_store = store is None
        self._started = False
        self._ready = False
        self._index_error: str | None = None
        self._queue: asyncio.Queue[_WriteOp] | None = None
        self._writer: asyncio.Task | None = None
        # 写队列当前那一次原生调用是否已经收尾。stop() 用它判断“能不能安全关 shard”。
        self._inflight: threading.Event | None = None
        self._close_error: str | None = None
        self._index_failure: str | None = None
        self._degraded_reason: str | None = None
        self._admin: Any = None
        self._last_session: str | None = None
        self._last_scope: str | None = None
        # 删除回执只保留最近 N 条真实结果：旧实现用集合永久累积已删除 ID，
        # 进程跑久了就是无界内存；集合本身还被当成"结果"读，语义也不对。
        self._index_delete_results: OrderedDict[str, bool] = OrderedDict()
        self._pipeline: ExtractionPipeline | None = None
        # 容量整理单飞：同一时刻只允许一个后台清理任务，避免软阈值附近反复重入。
        self._cleanup_task: asyncio.Task | None = None
        self._cleanup_running = False

    # ------------------------------------------------------------ properties
    @property
    def config(self) -> MemoryServiceConfig:
        return self._config

    @property
    def started(self) -> bool:
        return self._started

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def store(self) -> Any:
        return self._store

    @property
    def embedding_fingerprint(self) -> str:
        return model_fingerprint(self._config.model_name, self._config.model_dim)

    @property
    def index_error(self) -> str | None:
        return self._index_error

    @property
    def close_error(self) -> str | None:
        """关闭期没能在界内收尾的事项（例如原生写入仍在跑，于是故意不关 shard）。"""
        return self._close_error

    # ------------------------------------------------------------- lifecycle
    async def start(
        self,
        config: MemoryServiceConfig | None = None,
        *,
        extract_runner_factory: Callable[..., Any] | None = None,
        source_resolver: Callable | None = None,
    ) -> None:
        if self._started:
            return
        if config is not None:
            self._config = config
        if extract_runner_factory is not None:
            self._extract_runner_factory = extract_runner_factory
        if not self._config.enabled:
            self._started = False
            logger.info("memory: disabled by configuration")
            return

        data_dir = self._config.data_dir or default_memory_data_dir()
        if data_dir is None:
            logger.warning("memory: data dir unavailable, service stays disabled")
            return
        data_dir = Path(data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        self._data_dir = data_dir

        if self._store is None:
            from .store import MemoryStore  # noqa: PLC0415 - 依赖隔离

            self._store = MemoryStore(data_dir / _FACTS_DB)
            self._owns_store = True
        if self._index is None:
            self._index = self._build_index(data_dir)
        if self._embedding is None:
            cache_dir = Path(
                self._config.embedding_cache_dir or default_embedding_cache_dir()
            ).expanduser()
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                logger.warning("memory: embedding cache dir unavailable ({}): {}", cache_dir, exc)
            self._embedding = EmbeddingWorker(
                FastEmbedBackend(self._config.model_name, cache_dir=str(cache_dir)),
                timeout_seconds=self._config.embed_timeout,
                dim=self._config.model_dim,
            )

        try:
            # 原生准备（首次建 generation、打开 shard）必须离开 NB 事件循环：
            # 大盘上一个冷启动就有几十毫秒的原生调用，直接跑在循环里会顶住所有网关请求。
            await asyncio.to_thread(
                self._index.ensure_model,
                self.embedding_fingerprint,
                self._config.model_dim,
            )
            self._index_error = None
        except Exception as exc:  # noqa: BLE001 - 索引异常时降级为 FTS-only，不阻断启动
            self._index_error = type(exc).__name__
            logger.warning(
                "memory: index unavailable ({}) — recall degrades to FTS-only",
                self._index_error,
            )

        # 抽取器只在注入 runner 工厂时才有实现；模型未配置/接入点不可用时留空，
        # EXTRACT 任务按 extractor_unavailable 保留重试（绝不误判摘要完成）。
        self._build_extractor()
        self._pipeline = (
            ExtractionPipeline(
                self._store,
                self._extractor,
                min_confidence=self._config.min_confidence,
                source_resolver=source_resolver,
                clock=self._clock,
                max_active=self._config.hard_capacity_limit,
            )
            if self._extractor is not None
            else None
        )

        self._queue = asyncio.Queue()
        self._writer = asyncio.create_task(self._write_loop(), name="memory-writer")
        self._started = True
        self._ready = True

        await self._recover_jobs()
        if self._config.admin_enabled:
            await self._start_admin()

    def _build_index(self, data_dir: Path) -> Any:
        from .index import FactIndex  # noqa: PLC0415 - qdrant-edge-py 懒加载

        return FactIndex(data_dir)

    def _build_extractor(self) -> None:
        """按注入的工厂构造抽取器；失败只关闭写入侧抽取，读取链不受影响。"""
        if self._extractor is not None or self._extract_runner_factory is None:
            return
        try:
            runner = self._extract_runner_factory(
                model=self._config.extract_model,
                timeout=float(self._config.extract_timeout),
            )
        except Exception as exc:  # noqa: BLE001 - 接入点解析失败不阻断启动
            logger.warning(
                "memory: extractor runner unavailable ({}) — extraction stays pending",
                type(exc).__name__,
            )
            return
        if runner is None:
            return
        self._extractor = ModelFactExtractor(runner)

    async def _start_admin(self) -> None:
        try:  # starlette/uvicorn 只在启用管理面时需要
            from .admin import AdminServer  # noqa: PLC0415

            server = AdminServer(self, self._data_dir)
            await server.start()
            self._admin = server
        except Exception as exc:  # noqa: BLE001 - 管理面失败不影响聊天与召回
            logger.warning("memory: admin server not started ({})", type(exc).__name__)

    async def _recover_jobs(self) -> None:
        """重启恢复：补齐缺失的抽取任务，并处理一次待办（有界等待）。"""
        try:
            self._enqueue_missing_extract_jobs()
        except Exception:  # noqa: BLE001 - 恢复失败不阻断启动
            logger.warning("memory: recovery scan failed", exc_info=True)
            return
        try:
            await asyncio.wait_for(
                self.drain_jobs(rounds=3, limit=_RECOVERY_LIMIT),
                timeout=float(self._config.recovery_timeout),
            )
        except asyncio.TimeoutError:
            logger.warning("memory: recovery drain timed out; tasks stay pending")

    def _enqueue_missing_extract_jobs(self) -> int:
        live = {JobStatus.PENDING, JobStatus.RUNNING, JobStatus.DONE}
        by_target: dict[str, list[Job]] = {}
        for job in self._store.list_jobs(kind=JobKind.EXTRACT):
            by_target.setdefault(job.target_id, []).append(job)
        added = 0
        for summary in self._store.pending_summaries(limit=500):
            target = f"{summary.session_id}#{summary.summary_row_id}"
            if any(job.status in live for job in by_target.get(target, ())):
                continue
            result = self._store.enqueue_job(
                JobKind.EXTRACT,
                target,
                event_key=(
                    f"extract:{target}:{summary.content_sha256}:resume{summary.attempts}"
                ),
            )
            if result.created:
                added += 1
                by_target.setdefault(target, []).append(result.job)
        return added

    async def stop(self) -> None:
        if not self._started:
            return
        self._started = False
        self._ready = False
        # 先收掉后台容量整理：它还会写权威库与索引，必须在关闭依赖之前停。
        cleanup = self._cleanup_task
        self._cleanup_task = None
        if cleanup is not None and not cleanup.done():
            cleanup.cancel()
            try:
                await cleanup
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        # 先停管理面（它也会调用本门面），再排空写队列。
        if self._admin is not None:
            try:
                await self._admin.stop()
            except Exception:  # noqa: BLE001 - 关闭失败不再抛出
                logger.warning("memory: admin stop failed", exc_info=True)
            self._admin = None
        await self._drain_queue()
        inflight = self._inflight
        if inflight is not None and not inflight.is_set():
            # 写队列已经放弃等待，但原生写入还在跑：等它收尾（等待发生在工作线程，
            # 事件循环照常可用）。等不到就**不关 shard**——在原生写还没退出时 close
            # 会和它抢同一代目录，还会把事件循环一起冻住。这里只记录、不假装成功。
            bound = float(self._config.write_timeout)
            grace = _STOP_GRACE_SECONDS if bound <= 0 else min(bound, _STOP_GRACE_SECONDS)
            finished = await asyncio.to_thread(inflight.wait, grace)
            if not finished:
                self._close_error = "inflight_write"
                logger.warning(
                    "memory: stop gave up waiting for an in-flight index write; "
                    "leaving the edge shard open instead of closing it under the writer"
                )
        if self._writer is not None:
            self._writer.cancel()
            try:
                await self._writer
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._writer = None
        if self._embedding is not None:
            try:
                await self._embedding.close(timeout=float(self._config.embed_timeout))
            except Exception:  # noqa: BLE001 - 关闭失败不再抛出
                logger.warning("memory: embedding close failed", exc_info=True)
        if self._index is not None and self._close_error is None:
            try:
                # 原生 close 同样离开事件循环：关闭一代 shard 也可能是一次慢 native 调用。
                await asyncio.to_thread(self._index.close)
            except Exception:  # noqa: BLE001
                logger.warning("memory: index close failed", exc_info=True)
        if self._owns_store and self._store is not None:
            try:
                self._store.close()
            except Exception:  # noqa: BLE001
                pass

    async def _drain_queue(self) -> None:
        """等写队列真正排空（含在途一项）：放一个哨兵并等它的 future。"""
        queue = self._queue
        writer = self._writer
        if queue is None or writer is None:
            return
        loop = asyncio.get_running_loop()
        done: asyncio.Future = loop.create_future()

        async def _sentinel() -> None:
            # 必须在事件循环线程里完成 future：从工作线程 set_result 不会唤醒等待者。
            if not done.done():
                done.set_result(None)

        await queue.put(_WriteOp(fn=_sentinel, args=(), kwargs={}, future=done))
        try:
            await asyncio.wait_for(
                asyncio.shield(done), timeout=float(self._config.write_timeout)
            )
        except (asyncio.TimeoutError, Exception):  # noqa: BLE001 - 收尾有界，失败不强杀
            pass

    # ------------------------------------------------------------ write queue
    async def _submit(
        self, fn: Callable[..., Any], *args: Any, timeout: float | None = None,
        guard: Callable[[], None] | None = None, **kwargs: Any
    ) -> Any:
        if not self._started or self._queue is None:
            raise MemoryServiceError("memory service is not started")
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        await self._queue.put(_WriteOp(fn=fn, args=args, kwargs=kwargs, future=future, guard=guard))
        bound = float(self._config.write_timeout if timeout is None else timeout)
        if bound <= 0:
            return await future
        return await asyncio.wait_for(asyncio.shield(future), timeout=bound)

    async def _write_loop(self) -> None:
        assert self._queue is not None
        retry_at = None
        while True:
            if self._queue.empty() and retry_at is not None and self._started:
                delay = retry_at - self._clock()
                try:
                    if delay <= 0:
                        raise asyncio.TimeoutError
                    op = await asyncio.wait_for(self._queue.get(), delay)
                except asyncio.TimeoutError:
                    # Same writer, same claim path; never start a second queue or worker.
                    future = asyncio.get_running_loop().create_future()
                    future.add_done_callback(self._log_retry_error)
                    op = _WriteOp(fn=self._process_jobs_sync, args=(8,), kwargs={}, future=future)
            else:
                op = await self._queue.get()
            try:
                if op.guard is not None:
                    op.guard()
                if asyncio.iscoroutinefunction(op.fn):
                    result = await op.fn(*op.args, **op.kwargs)
                else:
                    done = threading.Event()
                    self._inflight = done
                    try:
                        result = await asyncio.to_thread(
                            _run_sync_op, op.fn, op.args, op.kwargs, done
                        )
                    finally:
                        self._inflight = None
            except Exception as exc:  # noqa: BLE001 - 结果交回调用方
                if op.fn == self._process_jobs_sync:
                    retry_at = None
                if not op.future.done():
                    op.future.set_exception(exc)
            else:
                if op.fn == self._process_jobs_sync:
                    result, retry_at = result
                if not op.future.done():
                    op.future.set_result(result)

    @staticmethod
    def _log_retry_error(future: asyncio.Future) -> None:
        if not future.cancelled() and (exc := future.exception()) is not None:
            logger.warning('memory: idle retry failed ({})', type(exc).__name__)

    # ---------------------------------------------------------------- recall
    async def recall(
        self,
        query: str,
        *,
        scope: str,
        subject_id: str | None = None,
        policy: RecallPolicy | None = None,
        extra_shareable_scopes: Sequence[str] = (),
        cross_scope_subject_id: str | None = None,
    ) -> RecallResult:
        if not self._ready or self._store is None or self._embedding is None:
            return RecallResult(reason="not_ready")
        text = str(query or "").strip()
        if not text or not str(scope or "").strip():
            return RecallResult(reason="empty_query" if not text else "invalid_scope")
        extra = tuple(
            item for item in (str(raw or "").strip() for raw in extra_shareable_scopes) if item
        )
        cross_subject = str(cross_scope_subject_id or "").strip() or None
        try:
            result = await asyncio.wait_for(
                self._recall_inner(text, str(scope), subject_id, policy, extra, cross_subject),
                timeout=float(self._config.recall_timeout),
            )
        except asyncio.TimeoutError:
            return RecallResult(reason="timeout")
        except Exception as exc:  # noqa: BLE001 - 召回失败必须空置
            logger.info("memory: recall failed ({})", type(exc).__name__)
            return RecallResult(reason="error")
        await self._note_retrieved(result)
        return result

    async def _note_retrieved(self, result: RecallResult) -> None:
        """召回记账（LRU 清理的信号）：只记真正进了注入块的事实，失败不阻断召回。"""
        ids = [fact.fact_id for fact in result.facts if fact.fact_id]
        if not ids or self._store is None:
            return
        try:
            await asyncio.to_thread(self._store.note_recalled, ids, now=self._clock())
        except Exception as exc:  # noqa: BLE001 - 记账失败绝不影响召回结果
            logger.info("memory: recall accounting skipped ({})", type(exc).__name__)

    async def recall_block(
        self,
        query: str,
        *,
        scope: str,
        subject_id: str | None = None,
        extra_shareable_scopes: Sequence[str] = (),
        cross_scope_subject_id: str | None = None,
    ) -> str:
        result = await self.recall(
            query,
            scope=scope,
            subject_id=subject_id,
            extra_shareable_scopes=extra_shareable_scopes,
            cross_scope_subject_id=cross_scope_subject_id,
        )
        if not result.is_empty:
            self._last_scope = str(scope)
        return result.block

    async def _recall_inner(
        self,
        query: str,
        scope: str,
        subject_id: str | None,
        policy: RecallPolicy | None,
        extra_shareable_scopes: Sequence[str] = (),
        cross_scope_subject_id: str | None = None,
    ) -> RecallResult:
        active = policy or self._config.recall_policy
        depth = max(1, int(active.channel_depth))
        extras = tuple(item for item in extra_shareable_scopes if item and item != scope)
        cross_subject = str(cross_scope_subject_id or "").strip() or None
        # 其它群聊／私聊域：仅列举同平台域中带有当前发言者本人 shareable 事实的域。
        subject_scopes: list[str] = []
        if (
            cross_subject
            and ":" in scope
            and (subject_id is None or subject_id == cross_subject)
            and callable(getattr(self._store, "list_shareable_scopes_for_subject", None))
        ):
            domain_prefix = f"{scope.split(':', 1)[0]}:"
            subject_scopes = await asyncio.to_thread(
                self._store.list_shareable_scopes_for_subject,
                cross_subject,
                domain_prefix=domain_prefix,
                exclude_scopes=(scope, *extras),
            )
        fts_hits = list(
            await asyncio.to_thread(
                self._store.search, query, scope=scope, subject_id=subject_id, limit=depth
            )
        )
        for extra_scope in extras:
            # 本人私聊域只取 shareable：SQL 侧先收窄，绝不把 private 事实带进候选。
            fts_hits.extend(
                await asyncio.to_thread(
                    self._store.search,
                    query,
                    scope=extra_scope,
                    subject_id=subject_id,
                    limit=depth,
                    visibility="shareable",
                )
            )
        for other_scope in subject_scopes:
            # 其它群聊／私聊域必须同时锁死发言者 subject_id 与 shareable。
            fts_hits.extend(
                await asyncio.to_thread(
                    self._store.search,
                    query,
                    scope=other_scope,
                    subject_id=cross_subject,
                    limit=depth,
                    visibility="shareable",
                )
            )
        vector_hits: list[dict[str, Any]] = []
        degraded = ""
        if self._index is None:
            degraded = "vector_unavailable"
        elif self._index_error is not None:
            degraded = f"vector_unavailable:{self._index_error}"
        else:
            vectors = await self._embedding.embed([query])
            try:
                # 原生查询走工作线程：exact 检索本身很快，但大盘/冷盘上仍不能占住循环。
                vector_hits = list(
                    await asyncio.to_thread(
                        self._index.search,
                        scope,
                        vectors[0],
                        limit=depth,
                        subject_id=subject_id,
                    )
                )
                for extra_scope in extras:
                    vector_hits.extend(
                        await asyncio.to_thread(
                            self._index.search,
                            extra_scope,
                            vectors[0],
                            limit=depth,
                            subject_id=subject_id,
                            visibility="shareable",
                        )
                    )
                for other_scope in subject_scopes:
                    vector_hits.extend(
                        await asyncio.to_thread(
                            self._index.search,
                            other_scope,
                            vectors[0],
                            limit=depth,
                            subject_id=cross_subject,
                            visibility="shareable",
                        )
                    )
            except Exception as exc:  # noqa: BLE001 - 向量区故障必须上抛，绝不退化成 FTS-only
                self._index_failure = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "memory: vector channel failed ({}) — recall stays empty instead of "
                    "pretending an FTS-only result is complete",
                    type(exc).__name__,
                )
                raise
            # 查询真实成功：上一轮的失败痕迹必须清掉，否则 status 会把旧错误一直挂成现状。
            self._index_failure = None
        self._note_channel_state(degraded)
        ids = [hit.fact_id for hit in fts_hits] + [str(hit.get("fact_id") or "") for hit in vector_hits]
        records = await asyncio.to_thread(self._store.recall_records, ids)
        result = recall(
            query,
            scope=scope,
            facts=records,
            fts_hits=[FtsHit(fact_id=hit.fact_id, score=float(hit.score)) for hit in fts_hits],
            vector_hits=[
                VectorHit(
                    fact_id=str(hit.get("fact_id") or ""),
                    score=float(hit.get("score") or 0.0),
                    scope=str(hit.get("scope") or "") or None,
                )
                for hit in vector_hits
                if hit.get("fact_id")
            ],
            subject_id=subject_id,
            policy=active,
            extra_shareable_scopes=extras,
            cross_scope_subject_id=cross_subject,
        )
        return replace(result, degraded=degraded) if degraded else result

    def _note_channel_state(self, degraded: str) -> None:
        """降级只在状态切换时告警：既不刷屏，也不让“FTS-only”静默通过。"""
        if degraded == self._degraded_reason:
            return
        self._degraded_reason = degraded or None
        if degraded:
            logging.getLogger("memory.service").warning(
                "memory: recall degraded to FTS-only (%s) — vector channel unavailable",
                degraded,
            )
        else:
            logger.info("memory: vector channel recovered — recall is whole again")

    # ----------------------------------------------------------------- jobs
    async def process_jobs(self, *, limit: int = 10) -> dict[str, int]:
        """按任务类型处理一批待办；每种失败都只影响自己。"""
        if not self._started:
            raise MemoryServiceError("memory service is not started")
        counts = await self._submit(self._process_jobs_sync, int(limit))
        if counts.get("done", 0) > 0:
            # 写入之后才看水位：软阈值只触发后台整理，不改变本次写入的结果。
            self.schedule_capacity_cleanup()
        return counts

    async def drain_jobs(self, *, rounds: int = 4, limit: int = 8) -> dict[str, int]:
        """连续处理直到没有可立即取到的任务（抽取会派生嵌入任务）。"""
        total = {"done": 0, "failed": 0, "skipped": 0}
        for _ in range(max(1, int(rounds))):
            counts = await self.process_jobs(limit=limit)
            for key in total:
                total[key] += int(counts.get(key, 0))
            if int(counts.get("done", 0)) == 0:
                break
        return total

    def _process_jobs_sync(self, limit: int) -> tuple[dict[str, int], float | None]:
        counts = {"done": 0, "failed": 0, "skipped": 0}
        for job in self._store.claim_jobs(limit=max(1, int(limit)), now=self._clock()):
            try:
                self._run_job_sync(job)
            except ExtractUnavailable as exc:
                self._store.fail_job(job.job_id, error_code=exc.code, now=self._clock())
                counts["failed"] += 1
            except Exception as exc:  # noqa: BLE001 - 任务失败按退避重试
                self._store.fail_job(job.job_id, error_code=_error_code(exc), now=self._clock())
                counts["failed"] += 1
            else:
                self._store.complete_job(job.job_id, now=self._clock())
                counts["done"] += 1
        return counts, self._store.next_job_retry()

    def _run_job_sync(self, job: Job) -> None:
        if job.kind is JobKind.EXTRACT:
            if self._pipeline is None:
                raise ExtractUnavailable()
            summary = self._store.get_summary_by_target(job.target_id)
            if summary is None:
                raise MemoryServiceError("summary row vanished")
            asyncio.run(self._pipeline.process(summary))
            return
        if job.kind is JobKind.EMBED:
            self._embed_fact_sync(job.target_id)
            return
        if job.kind is JobKind.DELETE:
            self._delete_index_sync(job.target_id)
            return
        raise MemoryServiceError(f"unsupported job kind: {job.kind}")

    def _embed_fact_sync(self, fact_id: str) -> None:
        fact = self._store.get_fact(fact_id)
        if fact is None:
            self._delete_index_sync(fact_id)
            return
        if fact.status is not FactStatus.ACTIVE or fact.superseded_by:
            self._delete_index_sync(fact_id)
            return
        if self._index is None:
            raise MemoryServiceError("index unavailable")
        vectors = asyncio.run(self._embedding.embed([fact.text]))
        record = self._store.recall_records([fact_id]).get(fact_id)
        if record is None:
            raise MemoryServiceError("fact record vanished")
        self._index.upsert(record, vectors[0])
        self._store.mark_indexed(fact_id, embedding_fingerprint=self.embedding_fingerprint)

    def _delete_index_sync(self, fact_id: str) -> None:
        """删除派生索引里的点，并把**本次**结果记进有界回执。"""
        target = str(fact_id)
        deleted = True
        if self._index is None:
            deleted = False
        else:
            try:
                self._index.delete(target)
            except Exception as exc:  # noqa: BLE001 - 索引删除失败不影响权威库删除
                deleted = False
                logger.info("memory: index delete skipped ({})", type(exc).__name__)
        self._index_delete_results[target] = deleted
        while len(self._index_delete_results) > _DELETE_RECEIPT_LIMIT:
            self._index_delete_results.popitem(last=False)

    # ---------------------------------------------------------------- ingest
    def get_cursor_row_id(self, session_key: str) -> int | None:
        """读取本逻辑会话已提交的回采游标 row_id；未启动或尚无游标返回 None。"""
        if not self._started or self._store is None:
            return None
        row = self._store.get_cursor(session_key)
        return int(row.last_row_id) if row is not None else None

    def get_scope_cursor_row_id(self, logical_scope: str) -> int | None:
        """读取同一业务域跨世代已提交的最大回采游标 row_id；未启动或无记录返回 None。"""
        if not self._started or self._store is None:
            return None
        return self._store.max_scope_cursor(logical_scope)

    async def advance_cursor_only(
        self,
        session_key: str,
        *,
        logical_scope: str,
        last_row_id: int,
    ) -> None:
        """本批全是表情／空白无可抽取文本时，只推进游标、零模型调用。"""
        if not self._started or self._store is None:
            return
        await self._submit(
            self._store.advance_cursor,
            session_key,
            logical_scope=logical_scope,
            last_row_id=int(last_row_id),
        )

    async def ingest_session(
        self,
        session_key: str,
        *,
        logical_scope: str,
        source: SummarySource,
        limit_pages: int = 20,
    ) -> Any:
        """有界增量回采一个逻辑会话；失败只回落成报告里的错误码。"""
        if not self._started or self._store is None:
            raise MemoryServiceError("memory service is not started")
        from functools import partial

        ingestor = MemoryIngestor(
            self._store,
            session_id=session_key,
            logical_scope=logical_scope,
            source=source,
            page_limit=self._config.ingest_page_limit,
            max_pages=limit_pages,
            writer=partial(self._submit, guard=getattr(source, 'require_current', None)),
        )
        report = await ingestor.pull()
        self._last_session = str(session_key)
        self._last_scope = str(logical_scope)
        try:
            await self.drain_jobs(limit=8)
        except Exception:  # noqa: BLE001 - 抽取失败留给任务重试
            logger.info("memory: post-ingest drain failed", exc_info=True)
        return report

    # ----------------------------------------------------------------- admin
    async def status(self) -> dict[str, Any]:
        if self._store is None:
            return {
                "facts": {"total": 0, "active": 0, "quarantined": 0, "retracted": 0},
                "jobs": {"pending": 0, "failed": 0},
                "cursor": {"session_id": None, "last_summary_row_id": None},
                "model": {"fingerprint": self.embedding_fingerprint, "ready": False},
                "extractor": self._extractor_status(),
                "index": {"state": "disabled", "version": None},
            }
        return await asyncio.to_thread(self._status_sync)

    def _status_sync(self) -> dict[str, Any]:
        stats = self._store.stats()
        jobs = {
            status.value: count
            for status, count in self._store.job_counts().items()
        }
        cursor = None
        if self._last_session:
            row = self._store.get_cursor(self._last_session)
            if row is not None:
                cursor = {
                    "session_id": row.session_id,
                    "last_summary_row_id": row.last_row_id,
                }
        index_state = "ready" if self._ready and self._index_error is None else (
            f"error:{self._index_error}" if self._index_error else "not_ready"
        )
        version = None
        try:
            version = self._index.active_collection if self._index is not None else None
        except Exception:  # noqa: BLE001 - 索引未初始化
            version = None
        return {
            "facts": {
                "total": stats.active + stats.quarantined + stats.retracted,
                "active": stats.active,
                "quarantined": stats.quarantined,
                "retracted": stats.retracted,
                "indexed": stats.indexed,
            },
            "jobs": {
                "pending": jobs.get(JobStatus.PENDING.value, 0),
                "running": jobs.get(JobStatus.RUNNING.value, 0),
                "failed": jobs.get(JobStatus.DEAD.value, 0),
                "done": jobs.get(JobStatus.DONE.value, 0),
            },
            "cursor": cursor or {"session_id": None, "last_summary_row_id": None},
            "model": {
                "fingerprint": self.embedding_fingerprint,
                "ready": bool(self._ready and self._embedding is not None),
            },
            "extractor": self._extractor_status(),
            "index": {"state": index_state, "version": version, "last_error": self._index_failure},
            "summaries": stats.summaries,
        }

    def _extractor_status(self) -> dict[str, Any]:
        """抽取 runner 是否真的接上（生产接线可见性；不暴露提示词与正文）。"""
        return {
            "configured": self._extractor is not None,
            "model": str(self._config.extract_model or ""),
            "timeout": float(self._config.extract_timeout),
        }

    async def search(
        self, query: str, *, scope: str | None = None, limit: int = 5
    ) -> list[dict[str, Any]]:
        if not self._ready:
            return []
        target = str(scope or "").strip() or (self._last_scope or "")
        if not target:
            return []
        policy = replace(
            self._config.recall_policy,
            top_k=max(1, int(limit)),
            channel_depth=max(int(limit) * 4, 16),
        )
        result = await self.recall(query, scope=target, policy=policy)
        return [
            {
                "fact_id": fact.fact_id,
                "text": fact.text,
                "subject_name": fact.subject_name,
                "subject_id": fact.subject_id,
                "scope": target,
                "happened_at": fact.happened_at,
                "source_refs": list(fact.source_refs),
                "fused_score": fact.fused_score,
                "vector_similarity": fact.vector_similarity,
                "fts_score": fact.fts_score,
            }
            for fact in result.facts
        ]

    async def show(self, fact_id: str) -> dict[str, Any]:
        if self._store is None:
            raise LookupError("memory store is not available")
        data = await asyncio.to_thread(self._show_sync, str(fact_id))
        if data is None:
            raise LookupError(f"unknown fact: {fact_id}")
        return data

    def _show_sync(self, fact_id: str) -> dict[str, Any] | None:
        fact = self._store.get_fact(fact_id)
        if fact is None:
            return None
        sources = self._store.sources_for(fact_id)
        return {
            "fact": {
                "fact_id": fact.fact_id,
                "text": fact.text,
                "scope": fact.scope,
                "subject_id": fact.subject_id,
                "subject_name": "",
                "kind": fact.kind.value,
                "confidence": fact.confidence,
                "status": fact.status.value,
                "status_reason": fact.status_reason,
                "revision": fact.revision,
                "valid_from": fact.valid_from,
                "valid_to": fact.valid_to,
                "superseded_by": fact.superseded_by,
                "indexed_at": fact.indexed_at,
            },
            "sources": [
                {
                    "message_id": source.message_id,
                    "scope": source.scope,
                    "source_ts": source.source_ts,
                    "speaker_id": source.speaker_id,
                    "quoted_text": source.quoted_text,
                    "source_kind": source.source_kind,
                }
                for source in sources
            ],
            "index": {
                "state": "indexed" if fact.indexed_at else "pending",
                "version": fact.embedding_fingerprint,
            },
        }

    async def correct(
        self,
        fact_id: str,
        *,
        text: str,
        sources: Sequence[Mapping[str, Any]] | Sequence[FactSource] = (),
        note: str | None = None,
    ) -> dict[str, Any]:
        """纠正：新 revision 立刻替代旧事实；旧向量随任务退出索引。"""
        target = str(fact_id or "").strip()
        if not target:
            raise LookupError("fact_id is required")
        result = await self._submit(
            self._correct_sync, target, text=str(text), sources=tuple(sources or ())
        )
        await self.drain_jobs(limit=8)
        new_fact = result
        return {
            "fact_id": new_fact.fact_id,
            "revision": new_fact.revision,
            "status": new_fact.status.value,
            "superseded": [target],
            "note": None if note is None else str(note),
        }

    def _correct_sync(
        self, fact_id: str, *, text: str, sources: Sequence[Any]
    ) -> Any:
        fact = self._store.get_fact(fact_id)
        if fact is None:
            raise LookupError(f"unknown fact: {fact_id}")
        parsed = [_as_fact_source(item, default_scope=fact.scope) for item in sources]
        if not parsed:
            # 没有新来源时沿用旧来源：纠正的是正文而非证据。
            parsed = self._store.sources_for(fact_id)
        try:
            return self._store.revise_fact(fact_id, text=text, sources=tuple(parsed)).fact
        except MemoryStoreError as exc:
            # 权威库拒绝（已撤回/已替代）：按调用方错误处理，管理面映射 400。
            raise ValueError(str(exc)) from exc

    async def retract(self, fact_id: str, *, reason: str | None = None) -> dict[str, Any]:
        target = str(fact_id or "").strip()
        if not target:
            raise LookupError("fact_id is required")
        fact = await self._submit(self._retract_sync, target, reason=reason)
        await self.drain_jobs(limit=8)
        return {"fact_id": fact.fact_id, "status": fact.status.value}

    def _retract_sync(self, fact_id: str, *, reason: str | None) -> Any:
        fact = self._store.get_fact(fact_id)
        if fact is None:
            raise LookupError(f"unknown fact: {fact_id}")
        if fact.status is FactStatus.RETRACTED:
            # 已撤回：重复撤回是幂等的，不重置历史、不报错。
            return fact
        return self._store.retract_fact(fact_id, reason=reason)

    async def delete(self, fact_id: str) -> dict[str, Any]:
        target = str(fact_id or "").strip()
        if not target:
            raise LookupError("fact_id is required")
        deleted = await self._submit(self._delete_sync, target)
        if not deleted:
            raise LookupError(f"unknown fact: {target}")
        await self.drain_jobs(limit=8)
        return {
            "fact_id": target,
            "deleted": True,
            # 真实结果来自队列里的 DELETE 任务；None 表示本次没跑到（例如任务重试中）。
            "index_deleted": self._index_delete_results.pop(target, None),
        }

    def _delete_sync(self, fact_id: str) -> bool:
        return self._store.delete_fact(fact_id)

    # ------------------------------------------------------------- capacity
    def schedule_capacity_cleanup(self, *, exempt_scopes: Sequence[str] = ()) -> bool:
        """写入后按软阈值决定是否排一次后台整理；单飞，返回是否真的排上。

        只在事件循环线程调用。活跃事实数低于软阈值、已有任务在跑、或服务没启动时
        直接返回 False——阈值附近的高频写入不会堆出一串清理任务。
        """
        if not self._started or self._store is None:
            return False
        if self._cleanup_task is not None and not self._cleanup_task.done():
            return False
        counter = getattr(self._store, "active_count", None)
        if not callable(counter):
            return False
        try:
            active = int(counter())
        except Exception as exc:  # noqa: BLE001 - 水位读不到就不排任务
            logger.info("memory: capacity watermark unavailable ({})", type(exc).__name__)
            return False
        if active < max(1, int(self._config.soft_cleanup_threshold)):
            return False
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # 没有事件循环（同步脚本）：不排后台任务
            return False
        task = loop.create_task(
            self.run_capacity_cleanup(exempt_scopes=tuple(exempt_scopes or ()))
        )
        self._cleanup_task = task
        task.add_done_callback(self._log_cleanup_result)
        logger.info(
            "memory: capacity cleanup scheduled active={} soft={}",
            active,
            int(self._config.soft_cleanup_threshold),
        )
        return True

    async def wait_capacity_cleanup(self) -> None:
        """等待当前的整理任务收尾（测试与关闭路径用）；没有任务时立即返回。"""
        task = self._cleanup_task
        if task is None:
            return
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:  # 关闭时任务被取消不算失败
            raise
        except Exception:  # noqa: BLE001 - 整理失败不影响调用方
            pass

    @staticmethod
    def _log_cleanup_result(task: asyncio.Task) -> None:
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.warning("memory: capacity cleanup failed ({})", type(error).__name__)

    async def run_capacity_cleanup(
        self, *, exempt_scopes: Sequence[str] = (), now: float | None = None
    ) -> dict[str, Any]:
        """分层容量整理（可直接调用，便于验证软触发／硬拦／保护／豁免）。

        第一步（无损清冷数据）：过期活跃事实温和退库、超保留期的历史行与已完成
        任务／摘要删除；第二步：``decision``／``group_event`` 按最久未召回温和退库
        并登记向量删除；第三步：``person``／``preference``／``quote`` 平时绝不因 LRU
        删除，只有满 ``protected_stale_days`` 零出现才可以退库，豁免域里的核心事实
        永久保留。

        全部动作在工作线程里执行（SQLite 与原生索引都不占事件循环）；整理结果按
        数量与 ID 返回，不含正文。
        """
        if self._store is None:
            raise MemoryServiceError("memory store is not available")
        if self._cleanup_running:
            return {"skipped": "already_running"}
        self._cleanup_running = True
        try:
            report = await asyncio.to_thread(
                self._capacity_cleanup_sync, tuple(exempt_scopes or ()), now
            )
            if self._started:
                try:
                    # 退库会登记 DELETE 任务；顺手排空，让向量索引与权威库同步收敛。
                    await self.drain_jobs(limit=8)
                except Exception:  # noqa: BLE001 - 索引收敛留给任务重试
                    logger.info("memory: post-cleanup drain skipped", exc_info=True)
            return report
        finally:
            self._cleanup_running = False

    @staticmethod
    def _default_master_exempt_scopes() -> set[str]:
        """从显式 ``master_users`` 推导默认豁免私聊域，避免自动整理漏保主人核心记忆。"""
        scopes: set[str] = set()
        try:
            from ..core.user_lists import load_user_lists  # noqa: PLC0415 - 避免核心层硬依赖

            masters = load_user_lists().master_users or set()
        except Exception:  # noqa: BLE001 - 独立运行或配置不可用时保守退回空集
            return scopes
        for raw in masters:
            entry = str(raw or "").strip()
            if ":" not in entry:
                continue
            adapter, uid = entry.split(":", 1)
            adapter, uid = adapter.strip(), uid.strip()
            if not adapter or not uid:
                continue
            key = logical_scope(adapter, is_private=True, user_id=uid, group_id=None)
            if key:
                scopes.add(key)
        return scopes

    def _capacity_cleanup_sync(
        self, exempt_scopes: tuple[str, ...], now: float | None
    ) -> dict[str, Any]:
        stamp = float(now if now is not None else self._clock())
        soft = max(1, int(self._config.soft_cleanup_threshold))
        hard = max(soft, int(self._config.hard_capacity_limit))
        stale_seconds = max(0, int(self._config.protected_stale_days)) * 86400
        exempt = {str(scope) for scope in exempt_scopes if str(scope)}
        exempt.update(self._default_master_exempt_scopes())

        before = int(self._store.active_count())
        purged = self._store.purge_cold_history(now=stamp)

        # 整理目标：把活跃数压回软阈值以下（否则下一次写入又会立刻触发同一轮整理）。
        target = max(0, soft - 1)
        remaining = int(self._store.active_count())
        excess = max(0, remaining - target)
        retracted: list[str] = []
        protected = 0
        if excess:
            # 一次取齐当前活跃池（硬上限同量级），避免最老一批全是受保护项时漏扫后续可清理项。
            pool = self._store.oldest_active_facts(limit=max(remaining, 64), now=stamp)
            chosen: list[str] = []
            protected_candidates: list[Any] = []
            # 第二步先收可 LRU 的操作性事实，确保不会先误伤超期但仍可缓退的核心事实。
            for fact in pool:
                if fact.kind in _LRU_FACT_KINDS:
                    if len(chosen) < excess:
                        chosen.append(fact.fact_id)
                elif fact.kind in _PROTECTED_FACT_KINDS:
                    protected_candidates.append(fact)
            # 第三步仅在第二步仍未压回目标水位时，才按豁免域＋零出现年限兜底清理核心事实。
            for fact in protected_candidates:
                if len(chosen) >= excess:
                    break
                if fact.scope in exempt:
                    # 豁免域（如主人私聊的核心记忆）永久保留，不参与任何 LRU。
                    protected += 1
                    continue
                last_seen = fact.last_recalled_at or fact.updated_at or fact.created_at
                if stamp - float(last_seen) < stale_seconds:
                    protected += 1
                    continue
                chosen.append(fact.fact_id)
            retracted = self._store.retract_facts(
                chosen, reason=_CAPACITY_LRU_REASON, now=stamp
            )

        after = int(self._store.active_count())
        report = {
            "soft_threshold": soft,
            "hard_limit": hard,
            "target_active": target,
            "active_before": before,
            "active_after": after,
            "expired_retracted": purged["expired_retracted"],
            "history_deleted": purged["history_deleted"],
            "jobs_deleted": purged["jobs_deleted"],
            "summaries_deleted": purged["summaries_deleted"],
            "lru_retracted": retracted,
            "lru_protected": protected,
        }
        logger.info(
            "memory: capacity cleanup active={}->{} soft={} hard={} retracted={} protected={}",
            before,
            after,
            soft,
            hard,
            len(retracted),
            protected,
        )
        return report

    async def reindex(self) -> dict[str, Any]:
        """从 SQLite 全量重建派生索引：影子集合写满后切换，旧集合继续只读直到切换。

        这里刻意**没有 scope 参数**：``FactIndex.rebuild`` 是整集合切换，局部重建若只
        提交一个 scope 的点，切换后会静默丢掉其他 scope 的向量。需要局部修复就走 ``correct``／``delete``，
        不要为局部重建再发明一套合并协议。
        """
        if not self._ready or self._index is None or self._embedding is None:
            raise MemoryServiceError("memory index is not ready")
        result = await self._submit(
            self._reindex_sync, timeout=float(self._config.write_timeout)
        )
        # 整集合切换完成才说明向量区真的可用了：启动期的 state 损坏／指纹不符到此解除。
        # 失败会从 ``_submit`` 上抛、超时也不会走到这里，因此错误状态只保留在真实失败上。
        if isinstance(result, dict) and result.get("state") == "switched":
            self._index_error = None
        return result

    def _reindex_sync(self) -> dict[str, Any]:
        from .store import MAX_INDEXABLE_FACTS  # noqa: PLC0415 - 权威库按需导入

        try:
            previous = str(self._index.active_collection)
        except Exception:  # noqa: BLE001 - 首次重建前没有活动集合
            previous = ""
        # 上限与容量硬上限对齐；多取一条用来识别“可能还有更多”，绝不静默截断。
        limit = max(MAX_INDEXABLE_FACTS, int(self._config.hard_capacity_limit))
        facts = self._store.indexable_facts(limit=limit + 1)
        if len(facts) > limit:
            raise MemoryServiceError(
                f"reindex refused: active facts exceed the indexable cap ({limit}); "
                "run capacity cleanup before rebuilding"
            )
        records = self._store.recall_records([fact.fact_id for fact in facts])
        pending = [fact for fact in facts if fact.fact_id in records]
        vectors: list[list[float]] = []
        batch_size = 64
        for start in range(0, len(pending), batch_size):
            chunk = [fact.text for fact in pending[start : start + batch_size]]
            vectors.extend(asyncio.run(self._embedding.embed(chunk)))
        if len(vectors) != len(pending):
            raise MemoryServiceError("embedding count mismatch during reindex")
        points: list[tuple[dict[str, Any], list[float]]] = [
            (records[fact.fact_id], vector) for fact, vector in zip(pending, vectors)
        ]
        written = self._index.rebuild(
            points, fingerprint=self.embedding_fingerprint, vector_size=self._config.model_dim
        )
        # 影子集合已经原子切换：现在索引里就有这些向量，来源侧必须同步登记，
        # 否则 /v1/status 的 indexed 会偏小、jobs.pending 会虚高。
        indexed = self._store.mark_facts_indexed_and_complete_jobs(
            [fact.fact_id for fact in pending],
            embedding_fingerprint=self.embedding_fingerprint,
            now=self._clock(),
        )
        active = str(self._index.active_collection)
        logger.info(
            "memory: reindex done facts={} indexed={} collection={}", written, indexed, active
        )
        return {
            "state": "switched",
            "scope": None,  # 全量重建：没有 scope 概念，字段保留只为回执形状稳定
            "scope_mode": "full",
            "active_version": active,
            "previous_version": previous,
            "facts": written,
            "indexed": indexed,
        }

    async def backfill(self, *, dry_run: bool = True) -> dict[str, Any]:
        """历史摘要导入：dry-run 只报过滤口径，apply 真跑抽取流水线。"""
        if self._store is None:
            raise MemoryServiceError("memory service is not started")
        return await self._submit(
            self._backfill_sync, bool(dry_run), timeout=float(self._config.write_timeout)
        )

    # ----------------------------------------------------------- maintenance
    async def maintain(
        self, op: str, *, dry_run: bool = False, label: str = ""
    ) -> dict[str, Any]:
        """维护入口：完整性巡检／备份／从 SQLite 全量重建。

        全部经单写队列的工作线程执行（复用 ``_submit`` 的边界与错误传播）：巡检里的
        嵌入与原生查询、备份的 flush／复制、重建的整批写入都不会占住 NB 事件循环。
        返回的是维护模块的真实执行结果；失败以 :class:`MaintenanceError` 抛出，
        调用方不得把“函数返回了”当作备份／重建成功。
        """
        if not self._started:
            raise MemoryServiceError("memory service is not started")
        result = await self._submit(
            self._maintain_sync,
            str(op or ""),
            bool(dry_run),
            str(label or ""),
            timeout=float(self._config.write_timeout),
        )
        # 只有“真实、非 dry-run、完整成功”的 rebuild 才解除启动期留下的索引错误：
        # dry-run 返回 planned、上限拒绝返回 refused、失败直接上抛，都不会走到这里。
        if (
            str(op or "").strip().lower() == "rebuild"
            and not dry_run
            and isinstance(result, dict)
            and result.get("ok") is True
            and str(result.get("status") or "") == "switched"
        ):
            self._index_error = None
        return result

    def _maintain_sync(self, op: str, dry_run: bool, label: str) -> dict[str, Any]:
        from . import maintenance  # noqa: PLC0415 - 维护依赖懒加载

        name = str(op or "").strip().lower()
        if name not in {"inspect", "backup", "rebuild"}:
            raise ValueError(f"unknown maintenance op: {op!r}")
        if self._store is None or self._index is None:
            raise MemoryServiceError("memory maintenance requires both store and index")
        data_dir = getattr(self, "_data_dir", None)
        fingerprint = self.embedding_fingerprint
        facts, capped = maintenance.eligible_snapshot(self._store)
        eligible = None if capped else len(facts)
        probes = (
            maintenance.probe_facts(self._store, limit=8)
            if self._embedding is not None
            else []
        )
        if name == "inspect":
            return maintenance.inspect_index(
                self._index,
                probes=probes,
                embedding=self._embedding,
                expected_fingerprint=fingerprint,
                expected_vector_size=int(self._config.model_dim),
                eligible_facts=eligible,
            )
        if name == "backup":
            if data_dir is None:
                raise MemoryServiceError("memory data dir is unavailable for backup")
            return maintenance.backup(
                self._store,
                self._index,
                Path(data_dir) / "backups",
                label=label,
                probes=probes,
                embedding=self._embedding,
                expected_fingerprint=fingerprint,
                expected_vector_size=int(self._config.model_dim),
                dry_run=bool(dry_run),
            )
        if self._embedding is None:
            raise MemoryServiceError("memory rebuild requires the embedding pipeline")
        return maintenance.rebuild_from_store(
            self._store,
            self._index,
            self._embedding,
            fingerprint=fingerprint,
            vector_size=int(self._config.model_dim),
            dry_run=bool(dry_run),
        )

    def _backfill_sync(self, dry_run: bool) -> dict[str, Any]:
        from .ingest import structural_filter  # noqa: PLC0415 - 避免顶层循环

        scanned = accepted = excluded = quarantined = failed = 0
        by_reason: dict[str, int] = {}
        for summary in self._store.pending_summaries(limit=500):
            scanned += 1
            filtered = structural_filter(summary.content)
            for reason, count in filtered.reasons.items():
                by_reason[reason] = by_reason.get(reason, 0) + int(count)
            if not filtered.text.strip():
                excluded += 1
                continue
            if dry_run:
                accepted += 1
                continue
            if self._pipeline is None:
                raise MemoryServiceError("extractor is not configured")
            try:
                report = asyncio.run(self._pipeline.process(summary))
            except ExtractUnavailable:
                raise
            except ExtractionError:
                failed += 1
                continue
            accepted += 1
            quarantined += len(report.quarantined)
        return {
            "dry_run": dry_run,
            "scanned": scanned,
            "accepted": accepted,
            "excluded": excluded,
            "quarantined": quarantined,
            "failed": failed,
            "by_reason": by_reason,
        }


def _as_fact_source(raw: Any, *, default_scope: str) -> FactSource:
    """管理面入参 → 权威来源；缺 scope 时沿用事实自身的逻辑域。"""
    if isinstance(raw, FactSource):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError("source must be a mapping")
    data = dict(raw)
    data.setdefault("scope", default_scope)
    try:
        return FactSource(**data)
    except TypeError as exc:
        raise ValueError("unknown source field") from exc


def _run_sync_op(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    done: threading.Event,
) -> Any:
    """在工作线程里执行一次同步写操作，并在**真正返回后**标记收尾。

    事件要在原生调用结束之后置位：``stop()`` 靠它判断能不能安全关闭 shard
    （原生写入还没退出就 close，会和写线程抢同一代目录）。
    """
    try:
        return fn(*args, **kwargs)
    finally:
        done.set()


def _error_code(exc: BaseException) -> str:
    code = getattr(exc, "code", None)
    if isinstance(code, str) and code:
        return code
    return f"error:{type(exc).__name__}"


# 进程级单例：__init__ 负责启停，handlers 用于召回读取与摘要回采提交。
memory_service = MemoryService()
