#!/usr/bin/env python3
"""离线维护验收入口：完整性巡检 / 备份 / 从 SQLite 权威库全量重建。

与进程内 ``MemoryService.maintain`` 同一套维护模块（``memory/maintenance.py``），
用于运维验收与排障；不启动 NoneBot、不写生产配置、不注册定时任务。

用法::

    # 只读巡检（默认不加载嵌入模型：结构与覆盖可查，向量探针标记为未请求）
    python scripts/memory_maintenance.py --data-dir <memory/long_term> --op inspect

    # 带真实嵌入的巡检（模型缓存需已就绪；HF_HUB_OFFLINE=1 可避免联网下载）
    python scripts/memory_maintenance.py --data-dir <dir> --op inspect --embedding fastembed

    # 备份到全新目录（已存在同名目录会递增后缀，绝不覆盖旧备份）
    python scripts/memory_maintenance.py --data-dir <dir> --op backup \
        --backup-root <backups-root> --label manual --embedding fastembed

    # 从 SQLite 全量重建（先 --dry-run 看计划）
    python scripts/memory_maintenance.py --data-dir <dir> --op rebuild --dry-run
    python scripts/memory_maintenance.py --data-dir <dir> --op rebuild --embedding fastembed

输出：单个 JSON 报告（stdout）。退出码：0 成功；1 结论不健康／未成功；2 用法错误；
3 维护动作抛错（错误信息写 stderr）。**没有 --yes**：这是离线验收入口，不做交互确认，
但也绝不启用生产调度。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # pragma: no cover - 直接运行脚本时的导入路径
    sys.path.insert(0, str(ROOT))

from nonebot_plugin_harness_acp.memory import maintenance  # noqa: E402
from nonebot_plugin_harness_acp.memory.embedding import (  # noqa: E402
    DEFAULT_MODEL_NAME,
    DEFAULT_TIMEOUT_SECONDS,
    EmbeddingWorker,
    FastEmbedBackend,
    model_fingerprint,
)
from nonebot_plugin_harness_acp.memory.index import FactIndex  # noqa: E402
from nonebot_plugin_harness_acp.memory.store import MemoryStore  # noqa: E402

EXIT_OK = 0
EXIT_UNHEALTHY = 1
EXIT_USAGE = 2
EXIT_ERROR = 3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="长期记忆派生索引维护验收（离线）")
    parser.add_argument("--data-dir", required=False, help="记忆数据目录（含 facts.db 与 index_state.json）")
    parser.add_argument(
        "--op",
        required=True,
        choices=["inspect", "backup", "rebuild"],
        help="inspect=只读巡检；backup=SQLite+Edge 备份；rebuild=从权威库全量重建",
    )
    parser.add_argument("--dry-run", action="store_true", help="只返回计划，不写备份、不切换索引")
    parser.add_argument("--backup-root", default="", help="备份根目录（缺省 <data-dir>/backups）")
    parser.add_argument("--label", default="", help="备份目录标签（可选）")
    parser.add_argument(
        "--embedding",
        choices=["none", "fastembed"],
        default="none",
        help="none=不加载模型（巡检不做向量探针，重建不可用）；fastembed=使用生产同款模型",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="嵌入模型名")
    parser.add_argument("--model-dim", type=int, default=512, help="嵌入维度")
    parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS, help="单次嵌入超时（秒）"
    )
    parser.add_argument("--probe-limit", type=int, default=8, help="已知探针条数")
    return parser


def _embedding(args: argparse.Namespace, injected: Any) -> Any:
    if injected is not None:
        return injected
    if args.embedding == "none":
        return None
    return EmbeddingWorker(
        FastEmbedBackend(args.model),
        timeout_seconds=float(args.timeout),
        dim=int(args.model_dim),
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    store: MemoryStore | None = None,
    index: FactIndex | None = None,
    embedding: Any = None,
) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else EXIT_USAGE

    data_dir = Path(args.data_dir).expanduser() if args.data_dir else None
    if (store is None or index is None) and data_dir is None:
        print("需要 --data-dir（或注入 store/index）", file=sys.stderr)
        return EXIT_USAGE
    if args.op == "rebuild" and not args.dry_run and embedding is None and args.embedding == "none":
        print(
            "rebuild 需要嵌入管线：加 --embedding fastembed（或注入 embedding）",
            file=sys.stderr,
        )
        return EXIT_USAGE

    owns_store = store is None
    owns_index = index is None
    pipe = _embedding(args, embedding)
    target_store = store or MemoryStore(Path(data_dir) / "facts.db")  # type: ignore[arg-type]
    target_index = index or FactIndex(Path(data_dir))  # type: ignore[arg-type]
    probes = (
        maintenance.probe_facts(target_store, limit=int(args.probe_limit))
        if pipe is not None and not (args.op == "rebuild" and args.dry_run)
        else []
    )
    fingerprint = model_fingerprint(str(args.model), int(args.model_dim))
    try:
        if args.op == "inspect":
            facts, capped = maintenance.eligible_snapshot(target_store)
            report = maintenance.inspect_index(
                target_index,
                probes=probes,
                embedding=pipe,
                expected_fingerprint=fingerprint,
                expected_vector_size=int(args.model_dim),
                eligible_facts=None if capped else len(facts),
            )
            code = EXIT_OK if report.get("usable") else EXIT_UNHEALTHY
        elif args.op == "backup":
            root = Path(args.backup_root).expanduser() if args.backup_root else Path(data_dir) / "backups"  # type: ignore[arg-type]
            report = maintenance.backup(
                target_store,
                target_index,
                root,
                label=str(args.label or ""),
                probes=probes,
                embedding=pipe,
                expected_fingerprint=fingerprint,
                expected_vector_size=int(args.model_dim),
                dry_run=bool(args.dry_run),
            )
            code = EXIT_OK if report.get("ok") else EXIT_UNHEALTHY
        else:
            report = maintenance.rebuild_from_store(
                target_store,
                target_index,
                pipe,
                fingerprint=fingerprint,
                vector_size=int(args.model_dim),
                dry_run=bool(args.dry_run),
            )
            code = EXIT_OK if report.get("ok") else EXIT_UNHEALTHY
    except maintenance.MaintenanceError as exc:
        print(f"维护动作失败：{exc}", file=sys.stderr)
        payload = dict(exc.report or {})
        payload.setdefault("op", args.op)
        payload.setdefault("ok", False)
        payload.setdefault("status", "failed")
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return EXIT_ERROR
    finally:
        if owns_index:
            try:
                target_index.close()
            except Exception:  # noqa: BLE001 - 关闭失败不影响报告
                pass
        if owns_store:
            try:
                target_store.close()
            except Exception:  # noqa: BLE001
                pass
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return code


if __name__ == "__main__":  # pragma: no cover - 脚本入口
    raise SystemExit(main())
