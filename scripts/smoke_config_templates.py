"""注释 YAML 模板离线 smoke 测试。

跑法（离线，不 import nonebot，仅需 PyYAML）：
    cd <repo root> && python scripts/smoke_config_templates.py

覆盖：
  1. 公开范本逐字节等于渲染输出，启动键都可被 Config 读取；
  2. 68 目标键对账（19 env + 27 chat + 12 misc + 7 media + 3 user_lists，默认值一致）；
  3. 注释与空行（每个键上一行是注释，键间至少一个空行）；
  4. media 保留既有嵌套结构（mode/inline/fetch/sticker/forward_image_cap/exemptions）；
  5. user_lists 保留 private_allow（注释示例，不合并进 allow_users）并新增三键；
  6. .env 模板 19 键带注释。
"""

from __future__ import annotations

import re
from collections import Counter
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

import yaml  # noqa: E402

from nonebot_plugin_harness_acp.core import config_templates as ct  # noqa: E402

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("PASS " if cond else "FAIL ") + name + (f" | {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


# --------------------------------------------------------------------------- #
# 1. 核对公开范本与启动别名
# --------------------------------------------------------------------------- #

config_src = (_REPO_ROOT / "nonebot_plugin_harness_acp" / "config.py").read_text(encoding="utf-8")
config_aliases = {alias.upper() for alias in re.findall(r'alias="(agent_[a-z0-9_]+)"', config_src)}
missing_aliases = set(ct.TARGET_BY_FILE[".env"]) - config_aliases
check("范本的启动键都可被 Config 读取", config_aliases == set(ct.TARGET_BY_FILE[".env"]), f"缺 {sorted(missing_aliases)}")

check("公开 env 范本逐字节一致", (_REPO_ROOT / ".env.example").read_bytes() == ct.render_env_output({}).encode("utf-8"))
for filename, rendered in ct.TEMPLATES.items():
    example = _REPO_ROOT / filename.replace(".yaml", ".example.yaml")
    check(f"{example.name} 逐字节一致", example.read_bytes() == rendered.encode("utf-8"))

# --------------------------------------------------------------------------- #
# 2. 目标键对账
# --------------------------------------------------------------------------- #

check("目标键总数 68", len(ct.TARGET_KEYS) == 68, f"got {len(ct.TARGET_KEYS)}")
by_file = Counter(v["file"] for v in ct.TARGET_KEYS.values())
expect_files = {
    ".env": 19,
    "chat_config.yaml": 27,
    "misc_config.yaml": 12,
    "media_config.yaml": 7,
    "user_lists.yaml": 3,
}
check("68 键按文件分布", dict(by_file) == expect_files, str(by_file))
check(".env 规格 19 键", len(ct.ENV_SPEC) == 19, f"got {len(ct.ENV_SPEC)}")

# 每份 YAML 模板可解析，且目标键默认值一致
for fname in ("chat_config.yaml", "misc_config.yaml", "media_config.yaml", "user_lists.yaml"):
    doc = yaml.safe_load(ct.TEMPLATES[fname])
    check(f"{fname} 可解析为映射", isinstance(doc, dict))
    targets = ct.TARGET_BY_FILE[fname]
    missing = [k for k in targets if k not in doc]
    check(f"{fname} 目标键齐全", not missing, f"缺 {missing}")
    wrong = [
        k for k, spec in targets.items()
        if k in doc and doc[k] != spec["default"]
    ]
    check(f"{fname} 目标键默认值一致", not wrong, f"不符 {wrong}")

# --------------------------------------------------------------------------- #
# 3. 注释与空行
# --------------------------------------------------------------------------- #

_KEY_RE = re.compile(r"^[ \t]*[A-Za-z_][A-Za-z0-9_]*:")


def _comment_and_blank_ok(text: str) -> tuple[bool, str]:
    lines = text.splitlines()
    key_idxs = [
        i for i, l in enumerate(lines)
        if l.strip() and not l.lstrip().startswith("#") and _KEY_RE.match(l)
    ]
    for i in key_idxs:
        if i == 0 or not lines[i - 1].lstrip().startswith("#"):
            return False, f"第 {i + 1} 行键上一行不是注释: {lines[i]!r}"
    top_idxs = [i for i in key_idxs if lines[i] and not lines[i][0].isspace()]
    for a, b in zip(top_idxs, top_idxs[1:]):
        if not any(lines[j] == "" for j in range(a + 1, b)):
            return False, f"第 {a + 1} 与 {b + 1} 行键间无空行"
    return True, ""


for fname in ("chat_config.yaml", "misc_config.yaml", "media_config.yaml", "user_lists.yaml"):
    ok, detail = _comment_and_blank_ok(ct.TEMPLATES[fname])
    check(f"{fname} 逐键注释+键间空行", ok, detail)

# --------------------------------------------------------------------------- #
# 4. media 保留既有嵌套结构
# --------------------------------------------------------------------------- #

media = yaml.safe_load(ct.TEMPLATES["media_config.yaml"])
check("media mode 默认 semi", media.get("mode") == "semi")
check("media semi_window 默认 3", media.get("semi_window") == 3)
check(
    "media inline 嵌套结构保留",
    media.get("inline") == {"ladder": [[2048, 80], [1024, 70]], "max_bytes": 500_000, "gif_max_frames": 5},
    str(media.get("inline")),
)
check(
    "media fetch 嵌套结构保留",
    media.get("fetch") == {"gate_bytes": 2_000_000, "ladder": [[4096, 95], [4096, 70]], "gif_max_frames": 10},
    str(media.get("fetch")),
)
check("media sticker 嵌套结构保留", media.get("sticker") == {"gate_bytes": 200_000})
check("media forward_image_cap 保留", media.get("forward_image_cap") == 30)
check("media exemptions 保留(空)", media.get("exemptions") == {})

# --------------------------------------------------------------------------- #
# 5. user_lists 保留 private_allow 并新增三键
# --------------------------------------------------------------------------- #

ul_text = ct.TEMPLATES["user_lists.yaml"]
ul = yaml.safe_load(ul_text)
check("user_lists blacklist 保留", ul.get("blacklist") == {})
check("user_lists known_bots 保留", ul.get("known_bots") == [])
check("user_lists 新增 allow_users", "allow_users" in ul and ul["allow_users"] == [])
check("user_lists 新增 allow_groups", "allow_groups" in ul and ul["allow_groups"] == [])
check("user_lists 新增 admin_users", "admin_users" in ul and ul["admin_users"] == [])
check("private_allow 在模板中保留(注释示例,不写死空表)", "private_allow" in ul_text and "# private_allow:" in ul_text)
check("private_allow 不与 allow_users 合并(模板里两键分离)", "allow_users:" in ul_text and "# private_allow:" in ul_text)

# --------------------------------------------------------------------------- #
# 6. .env 模板 19 键
# --------------------------------------------------------------------------- #

env_keys = re.findall(r"^(AGENT_[A-Z_]+)=", ct.ENV_TEMPLATE, flags=re.M)
check(".env 模板 19 个 AGENT_* 键", len(env_keys) == 19, str(env_keys))
env_lines = ct.ENV_TEMPLATE.splitlines()
env_key_idxs = [i for i, l in enumerate(env_lines) if re.match(r"^AGENT_[A-Z_]+=", l)]
env_ok = all(i > 0 and env_lines[i - 1].lstrip().startswith("#") for i in env_key_idxs)
check(".env 逐键注释", env_ok)

print()
if FAILS:
    print(f"FAILED {len(FAILS)}: {FAILS}")
    sys.exit(1)
print("ALL PASS")
