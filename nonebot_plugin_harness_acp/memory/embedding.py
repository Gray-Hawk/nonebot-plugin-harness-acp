"""本地嵌入后端、稳定指纹与单工作线程异步封装。

读取链只做本地嵌入。模型加载是懒的：测试与 CLI 的只读命令都不应触发模型下载。
嵌入在工作线程里执行，调用方拿到的是有界的异步接口；超时和关闭都收敛成
:class:`EmbeddingError`，由召回层空置处理，不影响聊天。
"""

from __future__ import annotations

import asyncio
import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterable, Protocol, Sequence, runtime_checkable

__all__ = [
    "DEFAULT_MODEL_NAME",
    "EmbeddingBackend",
    "EmbeddingError",
    "EmbeddingWorker",
    "FastEmbedBackend",
    "model_fingerprint",
]

DEFAULT_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
DEFAULT_TIMEOUT_SECONDS = 10.0

_FINGERPRINT_SCHEMA = "embed-v1"


class EmbeddingError(RuntimeError):
    """嵌入不可用：未就绪、超时、被关闭或后端失败。"""


@runtime_checkable
class EmbeddingBackend(Protocol):
    """本地嵌入后端接口。``embed`` 必须按输入顺序返回向量。"""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:  # pragma: no cover - 协议
        ...

    def close(self) -> None:  # pragma: no cover - 协议
        ...


def model_fingerprint(
    model_name: str,
    dim: int,
    *,
    normalize: bool = True,
    version: str = "1",
) -> str:
    """模型＋维度＋归一化＋管线版本的稳定指纹（只含元信息，不含正文）。"""
    name = str(model_name or "").strip()
    if not name:
        raise ValueError("model_name is required")
    if int(dim) <= 0:
        raise ValueError("dim must be positive")
    payload = "|".join(
        [
            _FINGERPRINT_SCHEMA,
            name,
            str(int(dim)),
            "l2" if normalize else "none",
            str(version),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


class EmbeddingWorker:
    """单工作线程、有界超时的异步嵌入封装。

    单线程是刻意的：本地 ONNX 推理并发收益有限，串行化能让内存与延迟可控，
    也让关闭时的等待有界。任何一次失败都只影响本次调用。
    """

    def __init__(
        self,
        backend: EmbeddingBackend,
        *,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        dim: int | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._backend = backend
        self._timeout = float(timeout_seconds)
        self._dim = dim
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="memory-embed")
        self._closed = False
        self._close_lock = threading.Lock()

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def dim(self) -> int | None:
        return self._dim

    async def embed(self, texts: Iterable[str]) -> list[list[float]]:
        if self._closed:
            raise EmbeddingError("embedding worker is closed")
        batch = [str(text) for text in texts]
        if not batch:
            return []
        loop = asyncio.get_running_loop()
        try:
            raw = await asyncio.wait_for(
                loop.run_in_executor(self._executor, self._backend.embed, batch),
                timeout=self._timeout,
            )
        except asyncio.TimeoutError as exc:
            raise EmbeddingError(f"embedding timed out after {self._timeout:.3f}s") from exc
        except asyncio.CancelledError as exc:
            # 关闭时排队中的任务会被取消；这是可预期的停止，不是调用方被取消。
            if self._closed:
                raise EmbeddingError("embedding worker closed before inference ran") from exc
            raise
        except EmbeddingError:
            raise
        except Exception as exc:  # noqa: BLE001 - 后端异常统一收敛
            raise EmbeddingError(f"embedding backend failed: {type(exc).__name__}") from exc
        return self._coerce(raw, expected=len(batch))

    def _coerce(self, raw: Any, *, expected: int) -> list[list[float]]:
        try:
            rows = [list(row) for row in raw]
        except TypeError as exc:
            raise EmbeddingError("embedding backend returned a non-sequence") from exc
        if len(rows) != expected:
            raise EmbeddingError(
                f"embedding count mismatch: expected {expected}, got {len(rows)}"
            )
        vectors: list[list[float]] = []
        for row in rows:
            vector = [float(value) for value in row]
            if self._dim is not None and len(vector) != self._dim:
                raise EmbeddingError(
                    f"embedding dim mismatch: expected {self._dim}, got {len(vector)}"
                )
            if not vector:
                raise EmbeddingError("embedding backend returned an empty vector")
            vectors.append(vector)
        return vectors

    async def close(self, *, timeout: float | None = None) -> None:
        """关闭工作器：推理与后端释放串行，且对调用方事件循环有界。

        顺序必须是“等在途推理结束 → 释放后端”。早先的实现先 ``shutdown(wait=False)``
        再同步 ``backend.close()``，会把正在推理的模型从脚下抽走。
        等待放在独立线程里做，所以事件循环在等待期间照常可用；超时只是放弃等待，
        不承诺强杀本地推理（它仍会跑完并随后释放后端）。
        """
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        bound = self._timeout if timeout is None else float(timeout)
        bound = max(bound, 0.0)
        try:
            loop = asyncio.get_running_loop()
            finisher = loop.run_in_executor(None, self._shutdown)
            await asyncio.wait_for(asyncio.shield(finisher), timeout=bound)
        except asyncio.TimeoutError:
            pass
        except RuntimeError:
            # 事件循环已收尾：退化为同步收尾，保证后端仍被关闭。
            self._shutdown()

    def _shutdown(self) -> None:
        """串行收尾：先等在途推理结束，再关闭后端，最后释放线程池。"""
        try:
            self._executor.shutdown(wait=True, cancel_futures=True)
        except Exception:  # noqa: BLE001 - 收尾失败不再抛出
            pass
        close = getattr(self._backend, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001 - 关闭失败不再抛出
                pass


class FastEmbedBackend:
    """FastEmbed 本地后端：首次 embed 时才加载模型。

    ``close`` 只释放引用，不删除缓存；进程退出前不再有推理。
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        *,
        cache_dir: str | None = None,
        threads: int | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.threads = threads
        self._model: Any = None
        self._load_lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is not None:
                return self._model
            try:
                from fastembed import TextEmbedding  # noqa: PLC0415 - 懒加载
            except Exception as exc:  # noqa: BLE001 - 依赖缺失
                raise EmbeddingError("fastembed is not installed") from exc
            try:
                self._model = TextEmbedding(
                    model_name=self.model_name,
                    cache_dir=self.cache_dir,
                    threads=self.threads,
                )
            except Exception as exc:  # noqa: BLE001 - 模型不可用
                raise EmbeddingError(f"fastembed load failed: {type(exc).__name__}") from exc
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        model = self._ensure_model()
        try:
            return [[float(value) for value in vector] for vector in model.embed(list(texts))]
        except Exception as exc:  # noqa: BLE001 - 推理异常收敛
            raise EmbeddingError(f"fastembed inference failed: {type(exc).__name__}") from exc

    def close(self) -> None:
        self._model = None
