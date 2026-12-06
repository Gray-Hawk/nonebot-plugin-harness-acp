#!/usr/bin/env python3
"""一次性把 session_keys.db 的旧协议 internal_id 归一到 QQTPC 业务会话域。

只改 ``session_keys.internal_id`` 与 ``idle_paused.internal_id``：
``session_key`` / ``generation`` / ``updated_at`` 原样保留，**不碰** state.db、
消息库或任何转录。真实 adapter 不落库，运行时由当前 Bot 连接／事件／路由解析。

典型用法（OneBot 与 Milky 的旧会话映射冲突）：
    # 1. 先 dry-run，明确看到唯一冲突来自不迁移的 Milky 会话
    python3 scripts/migrate_session_domain.py --db <session_keys.db> --dry-run \
        --exclude 'milky+private+<USER_ID>'
    # 2. 显式排除那条小会话后执行；小会话原样保留（不收录、不删除）
    python3 scripts/migrate_session_domain.py --db <session_keys.db> \
        --exclude 'milky+private+<USER_ID>'

需要“先合并转录、再指向合并目标”的群用 --override：
    python3 scripts/migrate_session_domain.py --db <session_keys.db> \
        --exclude 'milky+group+<GROUP_ID>' \
        --override 'onebotv11+group+<GROUP_ID>=<合并后的 session_key>'

冲突（同一目标已有行／两种协议指向同一目标）时整批零写入并退出码 2——**dry-run
也一样**（dry-run 只报冲突不改库）；先 dry-run 确认，再用 ``--exclude``/``--override``
显式指定运维认可的目标后重跑。脚本可重放：已归一的库第二次运行计数为 0。

**本脚本只改 session_keys**：不会改写 ``user_lists``（admin/master/allow）与
``chat_config``；运行结束会在 stderr 打印核对清单。
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests import _bootstrap  # noqa: E402,F401  按真实包名导入本工作树

from nonebot_plugin_harness_acp.core.session import SESSION_DOMAIN_TRANSPORTS  # noqa: E402
from nonebot_plugin_harness_acp.core.storage.session_key_store import (  # noqa: E402
    SessionDomainMigrationConflict,
    SessionKeyStore,
)

# 归一后需运维核对的配置边界清单（只提示，不改写用户配置）。
_CONFIG_COVERAGE_CHECKLIST = """
[WARN] session_keys 已归一到 qqtpc 业务会话域，切协议前请确认以下边界（本脚本不会修改配置）：
  1) user_lists.yaml
     - admin_users / master_users / allow_users / allow_groups 在 QQTPC 同会话域内
       （onebotv11 / onebotv12 / milky / icqq / qqtpc）按会话域互认；跨官方 QQ 或其它平台仍需分别配置。
  2) chat_config.yaml
     - greet_on_join：Milky 入群事件当前未接线，greet_on_join=true 时 Milky 群不会触发入群迎新。

""".strip()


def _excludes(items: list[str]) -> tuple[str, ...]:
    out: list[str] = []
    for item in items:
        for part in str(item or "").split(","):
            part = part.strip()
            if part and part not in out:
                out.append(part)
    return tuple(out)


def _generation_of(session_key: str) -> int:
    """从本地派生 key 的 ``-gN`` 后缀取 generation；上游 uuid 视为 0。"""
    match = re.search(r"-g(\d+)$", session_key)
    return int(match.group(1)) if match else 0


def _overrides(items: list[str]) -> dict[str, tuple[str, int]]:
    out: dict[str, tuple[str, int]] = {}
    for item in items:
        old, sep, key = str(item or "").partition("=")
        old, key = old.strip(), key.strip()
        if not sep or not old or not key:
            raise SystemExit(f"--override expects OLD_INTERNAL_ID=SESSION_KEY, got {item!r}")
        out[old] = (key, _generation_of(key))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, help="session_keys.db 路径")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只算计划与冲突，不写库",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="INTERNAL_ID",
        help=(
            "显式排除的旧 internal_id（可多次/逗号分隔）；不收录、不删除。"
            "注意：排除行若没有同 scope 的 canonical 行，归一后该库会被 "
            "bind_store 判为未归一而失败关闭（宁可拒绝启动也不新建 key 接断历史）"
        ),
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="INTERNAL_ID=SESSION_KEY",
        help=(
            "定制归一目标（可多次）：先从上游合并转录，再把该旧行归一到指定 "
            "session_key；generation 从 key 的 -gN 后缀推断"
        ),
    )
    args = parser.parse_args(argv)

    db_path = Path(args.db).expanduser()
    if not db_path.is_file():
        print(f"session_keys.db not found: {db_path}", file=sys.stderr)
        return 1

    store = SessionKeyStore(db_path)
    try:
        try:
            report = store.migrate_session_domain(
                SESSION_DOMAIN_TRANSPORTS,
                dry_run=args.dry_run,
                exclude=_excludes(args.exclude),
                overrides=_overrides(args.override),
            )
        except SessionDomainMigrationConflict as exc:
            print(f"CONFLICT (zero writes): {exc}", file=sys.stderr)
            return 2
    finally:
        store.close()

    mode = "dry-run" if report.dry_run else "applied"
    if report.conflicts:
        # dry-run 也会带回冲突（此时 store 不抛异常）：冲突的计划不可执行，
        # 必须和真跑一样失败关闭，不能让 --dry-run 显示成成功。
        detail = ", ".join(f"{old} -> {new}" for old, new in report.conflicts)
        print(f"CONFLICT (zero writes): {detail}", file=sys.stderr)
        print(
            f"{mode}: conflicts={len(report.conflicts)} —— 冲突未解决前不可执行；"
            "确认来源后用 --exclude/--override 显式指定运维认可的目标",
            file=sys.stderr,
        )
        return 2
    print(
        f"{mode}: session_keys={report.session_keys_migrated} "
        f"idle_paused={report.idle_paused_migrated} "
        f"excluded={list(report.excluded)} "
        f"overrides={report.overrides_applied} "
        f"ignored_overrides={list(report.overrides_ignored)} "
        f"integrity_ok={report.integrity_ok}"
    )
    # QQ-09：本脚本只归一 session_keys；权限/交付配置仍按真实 adapter 配。
    # 这里只打印“归一后必须人工核对”的清单，不改任何配置、不改判定语义。
    print(_CONFIG_COVERAGE_CHECKLIST, file=sys.stderr)
    return 0 if report.integrity_ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
