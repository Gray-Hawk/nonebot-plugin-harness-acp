"""真实嵌入技术冒烟：模型指标 + 暖态延迟 + 峰值内存，产出 JSON。

只做测量，不做结论：这里不评估召回质量，也不写生产数据。

运行命令示例::

    MEMORY_REAL_EMBEDDING=1 \
    MEMORY_MODEL_CACHE=$PWD/.model-cache \
    python -B scripts/real_embedding_smoke.py \
        --out /path/to/scratch/real-embedding-smoke.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_POINTS = (50, 95, 99)


def percentiles(samples: Sequence[float], points: Iterable[float] = DEFAULT_POINTS) -> dict[str, float]:
    """线性插值分位数（与 numpy ``percentile`` 的 linear 方式一致）。

    样本为空时抛 ``ValueError``：没有样本的 P95 是无意义的数字，不能返回 0 冒充。
    """
    values = sorted(float(s) for s in samples)
    if not values:
        raise ValueError("percentiles requires at least one sample")
    out: dict[str, float] = {}
    last = len(values) - 1
    for point in points:
        rank = (max(0.0, min(100.0, float(point))) / 100.0) * last
        low = int(rank)
        high = min(low + 1, last)
        weight = rank - low
        value = values[low] * (1.0 - weight) + values[high] * weight
        out[f"p{int(point) if float(point).is_integer() else point}"] = round(value, 6)
    return out


def summarize_latency(samples: Sequence[float]) -> dict[str, float]:
    """延迟摘要（毫秒口径由调用方决定，这里只做统计）。"""
    values = [float(s) for s in samples]
    if not values:
        raise ValueError("summarize_latency requires at least one sample")
    summary: dict[str, Any] = {
        "n": len(values),
        "min": round(min(values), 6),
        "mean": round(sum(values) / len(values), 6),
        "max": round(max(values), 6),
    }
    summary.update(percentiles(values))
    return summary


def batch_rows(items: Sequence[Any], *, batch_size: int, batches: int) -> list[list[Any]]:
    """切成恰好 ``batches`` 个满批次；语料不足直接报错，绝不产出空批次。"""
    if int(batch_size) <= 0 or int(batches) <= 0:
        raise ValueError("batch_size and batches must be positive")
    size = int(batch_size)
    needed = size * int(batches)
    pool = list(items)
    if len(pool) < needed:
        raise ValueError(f"corpus too small: need {needed} items, got {len(pool)}")
    return [pool[offset : offset + size] for offset in range(0, needed, size)]


def dir_bytes(path: Path | str) -> int:
    """目录下所有普通文件的逻辑字节数；目录不存在按 0 计。"""
    root = Path(path)
    if not root.exists():
        return 0
    total = 0
    for item in root.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                continue
    return total


def disk_bytes(path: Path | str) -> int:
    """真实占用字节数：按 inode 去重（同一文件的硬链接只算一次）。"""
    root = Path(path)
    if not root.exists():
        return 0
    seen: set[tuple[int, int]] = set()
    total = 0
    for item in root.rglob("*"):
        if not item.is_file():
            continue
        try:
            stat = item.stat()
        except OSError:
            continue
        key = (stat.st_dev, stat.st_ino)
        if key in seen:
            continue
        seen.add(key)
        total += int(getattr(stat, "st_blocks", 0)) * 512
    return total


# --------------------------------------------------------------------- probes
def _model_artifacts(cache: Path) -> dict[str, Any]:
    onnx = sorted(cache.rglob("model_optimized.onnx"))
    artifact = onnx[0] if onnx else None
    info: dict[str, Any] = {"onnx_path": None, "onnx_bytes": None, "snapshot": None}
    if artifact is not None:
        info["onnx_path"] = str(artifact.relative_to(cache))
        info["onnx_bytes"] = artifact.stat().st_size
        info["snapshot"] = artifact.parent.name
        config = artifact.parent / "config.json"
        if config.is_file():
            try:
                cfg = json.loads(config.read_text("utf-8"))
                info["config"] = {
                    "hidden_size": cfg.get("hidden_size"),
                    "max_position_embeddings": cfg.get("max_position_embeddings"),
                    "vocab_size": cfg.get("vocab_size"),
                    "num_hidden_layers": cfg.get("num_hidden_layers"),
                    "transformers_version": cfg.get("transformers_version"),
                }
            except (OSError, ValueError):
                info["config"] = None
        tokenizer = artifact.parent / "tokenizer.json"
        if tokenizer.is_file():
            info["tokenizer_bytes"] = tokenizer.stat().st_size
    return info


def _similarity(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    return dot / (na * nb) if na and nb else float("nan")


def _latency_rounds(
    backend: Any, *, singles: int, batch_size: int, batches: int, repeat: int
) -> dict[str, Any]:
    """暖态延迟：先 warmup，再跑 ``repeat`` 轮；每轮单独出分位数，并给出合并口径。

    单轮内的样本是连续的，轮次之间的差异反映机器噪声，所以两套数都留下。
    """
    corpus = [
        f"第{i}条群消息：今天聊的是周末聚餐和谁来带酒，顺便提到了搬家和显卡价格。"
        for i in range(singles)
    ]
    batch_corpus = [
        f"第{i}条群消息：今天聊的是周末聚餐和谁来带酒，顺便提到了搬家和显卡价格。"
        for i in range(batch_size * batches)
    ]
    rows = batch_rows(batch_corpus, batch_size=batch_size, batches=batches)
    for text in corpus[:5]:  # warmup：不计入分位数
        backend.embed([text])

    rounds: list[dict[str, Any]] = []
    pooled_single: list[float] = []
    pooled_batch: list[float] = []
    pooled_per_item: list[float] = []
    for _ in range(max(1, int(repeat))):
        single_ms: list[float] = []
        for text in corpus:
            start = time.perf_counter()
            backend.embed([text])
            single_ms.append((time.perf_counter() - start) * 1000.0)
        batch_ms: list[float] = []
        per_item_ms: list[float] = []
        for row in rows:
            start = time.perf_counter()
            backend.embed(row)
            elapsed = (time.perf_counter() - start) * 1000.0
            batch_ms.append(elapsed)
            per_item_ms.append(elapsed / len(row))
        rounds.append(
            {
                "single": summarize_latency(single_ms),
                "batch": summarize_latency(batch_ms),
                "batch_per_item": summarize_latency(per_item_ms),
            }
        )
        pooled_single.extend(single_ms)
        pooled_batch.extend(batch_ms)
        pooled_per_item.extend(per_item_ms)

    return {
        "singles_per_round": singles,
        "batches_per_round": batches,
        "batch_size": batch_size,
        "repeat": len(rounds),
        "warmup_runs": 5,
        "runs": rounds,
        "pooled": {
            "single": summarize_latency(pooled_single),
            "batch": summarize_latency(pooled_batch),
            "batch_per_item": summarize_latency(pooled_per_item),
        },
    }


def measure(
    *, cache: Path, singles: int, batch_size: int, batches: int, repeat: int = 1, allow_download: bool = False
) -> dict[str, Any]:
    from nonebot_plugin_harness_acp.memory.embedding import DEFAULT_MODEL_NAME, FastEmbedBackend, model_fingerprint  # noqa: PLC0415

    if allow_download:
        os.environ.pop("HF_HUB_OFFLINE", None)  # 显式允许：用于首次取证下载体积/耗时
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"  # 冒烟只允许用已有缓存，绝不偷偷下载
    cache.mkdir(parents=True, exist_ok=True)
    cache_before = dir_bytes(cache)

    t0 = time.perf_counter()
    backend = FastEmbedBackend(model_name=DEFAULT_MODEL_NAME, cache_dir=str(cache / "fastembed"))
    construct_s = time.perf_counter() - t0

    sample_text = "小糯米说他下周要搬到杭州去住"
    t1 = time.perf_counter()
    first_vector = backend.embed([sample_text])[0]
    first_infer_s = time.perf_counter() - t1
    dim = len(first_vector)

    report: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "machine": {
            "platform": platform.platform(),
            "kernel": platform.release(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "python_impl": platform.python_implementation(),
            "loadavg_at_start": [round(v, 2) for v in os.getloadavg()],
        },
        "model": {
            "name": DEFAULT_MODEL_NAME,
            "dim": dim,
            "fingerprint": model_fingerprint(DEFAULT_MODEL_NAME, dim),
            "construct_is_lazy_seconds": round(construct_s, 6),
            "first_embed_in_parent_seconds": round(first_infer_s, 4),
            "l2_norm_first_vector": round(sum(x * x for x in first_vector) ** 0.5, 6),
            "cache_dir": str(cache),
            "cache_logical_bytes": dir_bytes(cache),
            "cache_disk_bytes": disk_bytes(cache),
            "artifacts": _model_artifacts(cache),
        },
    }
    report["cold_start"] = _cold_start(cache, sample_text, allow_download=allow_download)
    report["download"] = {
        "allowed": allow_download,
        "cache_logical_bytes_before": cache_before,
        "cache_logical_bytes_after": dir_bytes(cache),
        "grew_bytes": dir_bytes(cache) - cache_before,
        "note": "allow_download 为真时，父进程首次 embed 的耗时里包含下载；否则只允许命中缓存",
    }
    report["latency_ms"] = _latency_rounds(
        backend, singles=singles, batch_size=batch_size, batches=batches, repeat=repeat
    )

    # 语义健康度：只做技术冒烟，不是质量结论。
    probe = backend.embed([sample_text, "糯米说他打算搬去杭州生活", "今天群里在讨论显卡的价格和矿卡风险", "The quick brown fox jumps over the lazy dog"])
    report["similarity_probe"] = {
        "zh_vs_paraphrase": round(_similarity(probe[0], probe[1]), 4),
        "zh_vs_unrelated": round(_similarity(probe[0], probe[2]), 4),
        "zh_vs_english": round(_similarity(probe[0], probe[3]), 4),
    }
    empty_vec = backend.embed([""])[0]
    report["empty_text"] = {
        "dim": len(empty_vec),
        "l2_norm": round(sum(x * x for x in empty_vec) ** 0.5, 6),
        "equals_whitespace": empty_vec == backend.embed(["   "])[0],
        "cos_to_zh": round(_similarity(empty_vec, first_vector), 4),
    }
    long_vec = backend.embed(["长期记忆测试" * 2500])[0]
    report["long_text"] = {
        "chars": 15000,
        "dim": len(long_vec),
        "l2_norm": round(sum(x * x for x in long_vec) ** 0.5, 6),
    }
    backend.close()

    report["machine"]["loadavg_at_end"] = [round(v, 2) for v in os.getloadavg()]
    report["peak_rss_kb"] = _child_peak_rss(cache, sample_text)
    return report


_CHILD = """
import json, os, resource, sys, time
sys.path.insert(0, os.environ["SMOKE_ROOT"])
os.environ["HF_HUB_OFFLINE"] = "1"
from nonebot_plugin_harness_acp.memory.embedding import DEFAULT_MODEL_NAME, FastEmbedBackend
backend = FastEmbedBackend(model_name=DEFAULT_MODEL_NAME, cache_dir=os.environ["SMOKE_CACHE"])
backend.embed(["预热一次，让模型与 onnx 会话常驻"])
texts = [os.environ["SMOKE_TEXT"] + str(i) for i in range(200)]
backend.embed(texts)
print(json.dumps({"ru_maxrss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "texts": len(texts)}))
"""


_COLD = """
import json, os, resource, sys, time
sys.path.insert(0, os.environ["SMOKE_ROOT"])
os.environ["HF_HUB_OFFLINE"] = "1"
from nonebot_plugin_harness_acp.memory.embedding import DEFAULT_MODEL_NAME, FastEmbedBackend
t_start = time.perf_counter()
backend = FastEmbedBackend(model_name=DEFAULT_MODEL_NAME, cache_dir=os.environ["SMOKE_CACHE"])
construct_s = time.perf_counter() - t_start
t_first = time.perf_counter()
vector = backend.embed([os.environ["SMOKE_TEXT"]])[0]
first_s = time.perf_counter() - t_first
t_second = time.perf_counter()
backend.embed([os.environ["SMOKE_TEXT"]])
second_s = time.perf_counter() - t_second
print(json.dumps({
    "construct_seconds": round(construct_s, 4),
    "first_embed_seconds": round(first_s, 4),
    "second_embed_seconds": round(second_s, 4),
    "dim": len(vector),
    "loaded_after_construct": False,
    "ru_maxrss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
}))
"""


def _run_child(script: str, cache: Path, text: str, *, offline: bool = True) -> dict[str, Any]:
    env = dict(os.environ)
    env.update(
        {
            "SMOKE_ROOT": str(ROOT),
            "SMOKE_CACHE": str(cache / "fastembed"),
            "SMOKE_TEXT": text,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
    else:
        env.pop("HF_HUB_OFFLINE", None)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "child.py"
        path.write_text(script, "utf-8")
        proc = subprocess.run(
            [sys.executable, "-B", str(path)],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
    if proc.returncode != 0:
        tail = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "child failed"
        return {"error": tail}
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        return {"error": "unparsable child output", "stdout": proc.stdout[-500:]}


def _cold_start(cache: Path, text: str, *, allow_download: bool = False) -> dict[str, Any]:
    """冷启动必须在干净子进程里量：父进程可能已经因其它探针加载过模型。"""
    payload = _run_child(_COLD, cache, text, offline=not allow_download)
    payload["note"] = "构造是懒加载（construct≈0），真实模型加载发生在首次 embed 里"
    return payload


def _child_peak_rss(cache: Path, text: str) -> dict[str, Any]:
    """峰值内存必须在干净子进程里量：父进程已含测量自身开销。"""
    payload = _run_child(_CHILD, cache, text)
    payload["note"] = "ru_maxrss 为子进程整个生命周期的峰值（含 onnx runtime 会话）"
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E0 real embedding smoke")
    parser.add_argument("--cache", default=os.environ.get("MEMORY_MODEL_CACHE", str(ROOT / ".model-cache")))
    parser.add_argument("--out", default=None, help="JSON 输出路径")
    parser.add_argument("--singles", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--batches", type=int, default=30)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="允许联网下载模型（首次取证用）；默认只允许命中已有缓存",
    )
    args = parser.parse_args(argv)

    if os.environ.get("MEMORY_REAL_EMBEDDING") != "1":
        print("refusing to run: set MEMORY_REAL_EMBEDDING=1 (real model download/load)", file=sys.stderr)
        return 2

    report = measure(
        cache=Path(args.cache),
        singles=args.singles,
        batch_size=args.batch_size,
        batches=args.batches,
        repeat=args.repeat,
        allow_download=args.allow_download,
    )
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", "utf-8")
        print(f"wrote {out}")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
