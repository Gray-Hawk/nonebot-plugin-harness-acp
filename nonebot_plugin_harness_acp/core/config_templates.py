"""插件公开配置范本与当前键规格。

只依赖标准库与 PyYAML。渲染器只返回字符串，不写盘；手动重载不会重排或覆盖现有文件。
"""

from __future__ import annotations

import json
import re
from typing import Any

import yaml

# --------------------------------------------------------------------------- #
# 节点模型：定义逐键注释、空行及可选示例的排版。
# --------------------------------------------------------------------------- #


class _Header:
    """文件头注释块（原样多行，不加缩进）。"""

    def __init__(self, lines: list[str]):
        self.lines = lines


class _Section:
    """分节横幅（如“# ---- 私聊：2 键 ----”）。"""

    def __init__(self, title: str):
        self.title = title


class _Key:
    """一个扁平设置键。target=True 计入核心键清单；False 表示可选或嵌套配置。

    optional=True 且取值为 None 时，渲染成注释掉的示例行（用于 private_allow：
    未配置 = 回落管理员集合，模板不能写显式空表，否则把语义改成“拒绝所有人”）。
    """

    def __init__(
        self,
        name: str,
        default: Any,
        comment: list[str],
        *,
        type_: str = "str",
        target: bool = True,
        optional: bool = False,
        example: Any = None,
    ):
        self.name = name
        self.default = default
        self.comment = comment
        self.type = type_
        self.target = target
        self.optional = optional
        self.example = example


class _Group:
    """嵌套映射（media 的 inline / fetch / sticker）。children 均为 _Key。"""

    def __init__(self, name: str, comment: list[str], children: list[_Key]):
        self.name = name
        self.comment = comment
        self.children = children


# --------------------------------------------------------------------------- #
# 值渲染
# --------------------------------------------------------------------------- #


def _dump(value: Any) -> str:
    """把 Python 值渲染成 YAML 单行片段（列表用 flow 风格，字典用块风格）。

    PyYAML 6.0.x 对标量文档会额外附上显式文档结束符 ``...``，这里统一剥掉，
    否则模板会被解析成多文档导致 safe_load 报错。
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple, set)):
        return yaml.safe_dump(
            list(value), allow_unicode=True, default_flow_style=True, sort_keys=False
        ).strip()
    if isinstance(value, dict):
        return yaml.safe_dump(
            value, allow_unicode=True, default_flow_style=True, sort_keys=False
        ).strip()
    s = yaml.safe_dump(value, allow_unicode=True, default_flow_style=True)
    if s.endswith("...\n"):
        s = s[:-4]
    return s.strip()


def _comment_lines(lines: list[str], indent: int) -> list[str]:
    pad = "  " * indent
    return [pad + "# " + ln for ln in lines]


def _key_block(node: _Key, value: Any, indent: int) -> list[str]:
    pad = "  " * indent
    out = _comment_lines(node.comment, indent)
    if node.optional and value is None:
        example = node.example if node.example is not None else node.default
        out.append(f"{pad}# {node.name}: {_dump(example)}")
    else:
        out.append(f"{pad}{node.name}: {_dump(value)}")
    return out


def _group_block(node: _Group, values: dict, indent: int = 0) -> list[str]:
    pad = "  " * indent
    out = _comment_lines(node.comment, indent)
    out.append(f"{pad}{node.name}:")
    for child in node.children:
        out.append("")
        out.extend(_key_block(child, values.get(child.name, child.default), indent + 1))
    return out


def _yaml12_safe_loader():
    """构造 YAML 1.2 语义的安全加载器：on/off/yes/no 保持字符串，只认 true/false。

    迁移读既有 media/user YAML 必须用这个——PyYAML 默认 SafeLoader 走 YAML 1.1，
    会把 ``mode: off`` 强转成 False，重渲染后丢值（off 变 false）。
    """

    class Loader(yaml.SafeLoader):
        pass

    bool_tag = "tag:yaml.org,2002:bool"
    resolvers: dict[str, list] = {}
    for first, entries in Loader.yaml_implicit_resolvers.items():
        kept = [(tag, rx) for tag, rx in entries if tag != bool_tag]
        if kept:
            resolvers[first] = kept
    Loader.yaml_implicit_resolvers = resolvers
    Loader.add_implicit_resolver(
        bool_tag,
        re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
        list("tTfF"),
    )
    return Loader


def load_yaml(text: str):
    """YAML 1.2 语义安全加载（on/off/yes/no 不转布尔）。"""
    return yaml.load(text, Loader=_yaml12_safe_loader())


def render_yaml(spec: list[Any], values: dict) -> str:
    """按 spec 渲染带注释 YAML。values 为顶层取值（缺键回退 default）。"""
    blocks: list[list[str]] = []
    for node in spec:
        if isinstance(node, _Header):
            blocks.append(list(node.lines))
        elif isinstance(node, _Section):
            blocks.append([f"# ---- {node.title} ----"])
        elif isinstance(node, _Key):
            blocks.append(_key_block(node, values.get(node.name, node.default), 0))
        elif isinstance(node, _Group):
            blocks.append(_group_block(node, values.get(node.name, {}) if isinstance(values.get(node.name), dict) else {}))
    return "\n\n".join("\n".join(b) for b in blocks if b).rstrip() + "\n"


# --------------------------------------------------------------------------- #
# .env 规格（AGENT_ 前缀）
# --------------------------------------------------------------------------- #

ENV_SPEC: list[tuple[str, Any, str, list[str]]] = [
    (
        "AGENT_ACP_BACKEND", "", "str",
        [
            "必填，显式指定 ACP 后端传输类型，不设默认值：",
            "standard = 标准 ACP v2 WebSocket 服务；standard_stdio = 本地启动 ACP 子进程（支持 v2／v1）；",
            "agy_stdio = 本地 Antigravity CLI（agy acp）独立适配器：ACP v1 基础能力 + 适配器扩展（流式 §／steer／set_model）。",
            "重启生效。",
        ],
    ),
    (
        "AGENT_ACP_URL", "", "str",
        [
            "ACP WebSocket 服务地址（仅 standard 模式使用，如 ws://127.0.0.1:8080/acp；standard_stdio／agy_stdio 留空）。",
            "仅本机回环地址允许使用 ws://，远程主机必须使用 wss://。重启生效。",
        ],
    ),
    (
        "AGENT_ACP_CWD", "/", "str",
        [
            "传递给 Agent 会话的绝对工作目录路径（standard_stdio／agy_stdio 同时是子进程 cwd），启动新会话时作为 cwd 参数发送。重启生效。",
        ],
    ),
    (
        "AGENT_ACP_BEARER", "", "str",
        [
            "ACP WebSocket 鉴权 Bearer 凭据：",
            "远程 standard 必填，本机回环 standard 可留空，standard_stdio／agy_stdio 必须留空。重启生效。",
        ],
    ),
    (
        "AGENT_ACP_ARGV", [], "list",
        [
            "ACP 子进程启动命令（standard_stdio／agy_stdio 使用）：JSON 字符串数组，首项为可执行文件绝对路径，直接执行不经 shell。",
            "agy_stdio 形如 [\"/path/to/agy\", \"acp\", \"--process-per-session\"]。未显式传沙箱参数时跟随 AGY settings；可用 \"--sandbox\" 或 \"--sandbox=false\" 覆盖。\"--dangerously-skip-permissions\" 免审批（高风险）。重启生效。",
        ],
    ),
    (
        "AGENT_ACP_ENV", {}, "dict",
        [
            "ACP 子进程附加环境变量（standard_stdio／agy_stdio 使用）：JSON 对象映射；建议为 Agent 隔离独立 HOME 与凭据环境。重启生效。",
        ],
    ),
    (
        "AGENT_ACP_MODEL", "", "str",
        [
            "agy_stdio 的模型 id：经已实测的 session/set_model 选择，必须是对端 session/new 广告过的模型；留空用对端默认。不写死模型名，重启生效。",
        ],
    ),
    (
        "AGENT_ACP_AGENT", "", "str",
        [
            "agy_stdio 的人设名：作为 agy 命令行 `--agent <name>` 传入；留空用官方默认 agent。重启生效。",
        ],
    ),
    (
        "AGENT_ACP_ELICITATION_FORM", False, "bool",
        [
            "是否允许 standard_stdio 的 ACP v1 后端通过交互表单向用户发起有限非敏感询问；默认 false。重启生效。",
        ],
    ),
    (
        "AGENT_ACP_COMPAT_MODE", False, "bool",
        [
            "动态上下文兼容模式总开关：对端未广告 turnContext v1 扩展能力时会自动启用；设为 true 可强制启用。重启生效。",
        ],
    ),
    (
        "AGENT_ACP_COMPAT_INCLUDE", ["memory", "recentReferences", "taskNotes", "pinnedTasks"], "list",
        [
            "兼容模式下以独立正文块追加的动态上下文项列表（JSON 字符串数组）；可按需删减条目，缺省四项全开。重启生效。",
        ],
    ),
    (
        "AGENT_API_KEY",
        "",
        "str",
        [
            "内嵌 MCP Server 入站鉴权 Bearer 凭据，仅写在 .env 中，不写入 YAML；留空为无鉴权本机开发模式。重启生效。",
        ],
    ),
    (
        "AGENT_API_TIMEOUT",
        300,
        "int",
        [
            "上游单轮 ACP 请求的默认超时时间（秒），默认 300。重启生效。",
        ],
    ),
    (
        "AGENT_MCP_ENABLED",
        False,
        "bool",
        [
            "是否启动插件内嵌 MCP Server，供 Agent 反向调用拉消息、取图、取文件、主动推送与表情库等工具。重启生效。",
        ],
    ),
    (
        "AGENT_MCP_HOST",
        "127.0.0.1",
        "str",
        [
            "内嵌 MCP Server 监听地址，默认仅监听本机回环 127.0.0.1。重启生效。",
        ],
    ),
    (
        "AGENT_MCP_PORT",
        8643,
        "int",
        [
            "内嵌 MCP Server 监听端口，默认 8643。重启生效。",
        ],
    ),
    (
        "AGENT_PLUGIN_CUSTOM_DIR",
        "",
        "str",
        [
            "插件 YAML 配置文件、群档案与用户画像根目录；留空使用 localstore 默认插件数据目录。重启生效。",
        ],
    ),
    (
        "AGENT_MEMORY_ENABLED", False, "bool",
        [
            "是否启用可选长期向量记忆模块；默认 false，仅填写下方数据目录不会自动启用。重启生效。",
        ],
    ),
    (
        "AGENT_MEMORY_DATA_DIR", "", "str",
        [
            "长期向量记忆数据目录；留空默认使用 localstore 插件数据目录下的 memory/long_term（不随 AGENT_PLUGIN_CUSTOM_DIR 联动）。重启生效。",
        ],
    ),
    (
        "AGENT_MEMORY_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5", "str",
        [
            "长期向量记忆使用的文本嵌入模型名称或本地路径。重启生效。",
        ],
    ),
    (
        "AGENT_MEMORY_EMBEDDING_CACHE_DIR", "", "str",
        [
            "长期向量记忆嵌入模型的本地缓存目录；留空默认使用 localstore 插件缓存目录下的 fastembed（按运行账号隔离，避免共用 /tmp 缓存产生权限冲突）。重启生效。",
        ],
    ),
    (
        "AGENT_AUX_MODEL", "", "str",
        [
            "内部辅助轻量模型标识，统一供长期记忆后台抽取与 L2 智能审批等可选功能共用；留空按默认配置执行。重启生效。",
        ],
    ),
    (
        "AGENT_MEMORY_EXTRACT_MODEL", "", "str",
        [
            "历史兼容别名（优先读取 AGENT_AUX_MODEL）；新配置请直接填写 AGENT_AUX_MODEL。重启生效。",
        ],
    ),
    (
        "AGENT_MEMORY_CROSS_SCOPE_ENABLED", False, "bool",
        [
            "是否允许用户跨群聊／私聊召回本人名下的 shareable 非隐私记忆；默认 false（各会话域硬隔离）。",
            "打开后仅召回当前发言者本人在同平台域其它群／私聊中 visibility 为 shareable 的事实，private 零例外。重启生效。",
        ],
    ),
]

# --------------------------------------------------------------------------- #
# 四份 YAML 规格
# --------------------------------------------------------------------------- #

YAML_SPECS: dict[str, list[Any]] = {
    "chat_config.yaml": [
        _Header(
            [
                "# 插件聊天行为配置（chat_config.yaml）：私聊／群聊触发、防抖节流、闲置定时、主动巡查与转发。",
                "# 落位：<AGENT_PLUGIN_CUSTOM_DIR>/chat_config.yaml（未配置目录时落于 localstore 插件数据目录）。",
                "# 生效：启动时加载并支持管理员执行重载命令热更新；标明“重启生效”的键需重启 NoneBot。",
                "# 容错：整档校验失败时保留上一次有效快照，不会中断现有服务。",
            ]
        ),
        _Section("Gemini 严格模式（重启生效）"),
        _Key(
            "gemini_strict_mode",
            False,
            [
                "严格模式总开关：true = 只响应 user_lists.yaml 显式 master_users 中主人的私聊，其余私聊与全部群聊静默跳过；false = 保持现有行为。",
                "严格模式只认显式 master_users（缺省或空集时拒绝所有用户，不回退 admin_users）；入站消息、命令、通知、主动巡查与统一闲置扫描同口径。",
                "与系统提示词共用启动期快照：修改后需重启 NB 生效，/reload-config 不会热切换。",
            ],
            type_="bool",
        ),
        _Section("私聊触发"),
        _Key(
            "private_trigger",
            "all",
            [
                "私聊响应范围：all = 响应全部私聊用户；allowlist = 仅响应白名单用户（名单见 user_lists.yaml 的 allow_users）。",
            ],
            type_="str",
        ),
        _Section("群聊触发、活跃窗口与回复"),
        _Key(
            "group_trigger",
            "keyword",
            [
                "群聊激活方式：keyword = 命中关键词隐式激活 + @ 或引用回复激活；at = 仅 @ 或引用回复激活。",
                "填写非法值时回退为 keyword 并记录一次告警日志。",
            ],
            type_="str",
        ),
        _Key(
            "keywords",
            ["/ai"],
            [
                "group_trigger 为 keyword 时用于隐式激活群聊的关键词列表（区分大小写按实现规则匹配）。",
            ],
            type_="list",
        ),
        _Key(
            "anchor_max_age_sec",
            150,
            [
                "群聊任务锚的最长保留时间（秒），超时后自动释放，避免模型遗忘松锚导致上下文长期锁定。",
                "仅在 task_anchor_enabled 为 true 时生效。",
            ],
            type_="int",
        ),
        _Key(
            "task_anchor_enabled",
            True,
            [
                "群聊任务锚总开关：true = 开启委托锚跟踪并在提示词中注入任务锚说明与状态；",
                "false = 关闭锚操作与提示词注入（只隐藏不删历史锚记录，重新开启可恢复，且不影响 reply_to 与退窗控制）。",
            ],
            type_="bool",
        ),
        _Key(
            "reply_delay_for_bot_sec",
            0.0,
            [
                "针对已知 bot 账号（名单见 user_lists.yaml 的 known_bots）的最低回复延迟（秒），用于避免多 bot 刷屏互答。",
                "0 = 关闭；开启后即使普通防抖为 0，收到已知 bot 消息仍会按本值开窗等待。",
            ],
            type_="float",
        ),
        _Key(
            "long_reply_forward",
            True,
            [
                "群聊单条回复超出 misc_config.yaml 的 max_length 时是否自动转为合并转发完整发送；false 则直接截断。",
            ],
            type_="bool",
        ),
        _Key(
            "rate_limit_emoji_id",
            96,
            [
                "预留配置：上游触发限流（如 429）时贴在群聊触发消息上的 QQ 表情回应 ID（默认 96，冷汗），供后续限流降级反馈使用。",
            ],
            type_="int",
        ),
        _Key(
            "active_session_timeout_sec",
            0,
            [
                "群聊活跃窗口仅靠隐式发言续期时的最长总存活时间（秒）；0 = 不设上限，仅受下方滑动 TTL 约束。",
            ],
            type_="int",
        ),
        _Key(
            "active_session_ttl_sec",
            300,
            [
                "群聊活跃窗口的滑动过期时间（秒），窗口内有新交互即刷新倒计时。重启生效。",
            ],
            type_="int",
        ),
        _Key(
            "history_message_limit",
            10,
            [
                "每轮上下文默认附带的最近聊天记录条数上限，统一作用于增量补历史、关键词软上下文与主动巡查。",
                "MCP 主动拉消息工具的上限单独由 mcp_recent_limit_max 控制。",
            ],
            type_="int",
        ),
        _Section("公私共用防抖、节流与统一闲置定时"),
        _Key(
            "ignore_prefix",
            ["."],
            [
                "忽略前缀列表：以这些前缀开头的私聊或群聊消息不触发对话回复。",
            ],
            type_="list",
        ),
        _Key(
            "reply_debounce_sec",
            3.0,
            [
                "群聊与私聊共用的消息聚合防抖窗口（秒），默认 3.0；0 = 关闭普通防抖，收到后立即触发。",
                "群聊内同人续发不延长首窗，另一位真人插话会提前发车；私聊续发自动顺延，最长等待固定为本值 ×3（默认 9 秒）。",
            ],
            type_="float",
        ),
        _Key(
            "reply_segment_interval_sec",
            3.0,
            [
                "同一轮拆分出多条连续回复时，相邻两条消息之间的最小发送间隔（秒），默认 3.0；0 = 关闭间隔。",
                "首条回复立即发出，覆盖私聊、群聊与原生命令的多段输出，并在会话换代后自动停止等待。",
            ],
            type_="float",
        ),
        _Key(
            "session_idle_reset_sec",
            0,
            [
                "闲置定时清理（秒）：公私聊连续无活动超过本值后静默关闭并换代会话，0 = 关闭。",
                "与下方定时压缩、缓存保活共用启动自动注册的 60 秒统一闲置扫描器，按“清理 > 压缩 > 保活”仲裁，每拍最多执行一项。",
                "会话最后活动时间与动作资格持久化在 session_keys.db，重启后按原样恢复；清理后须有新对话才重新开放资格。",
            ],
            type_="int",
        ),
        _Key(
            "session_idle_reset_exempt",
            [],
            [
                "闲置定时清理豁免名单：私聊填 private:<用户id>，群聊填 group:<群号>（精确区分，空名单表示不豁免）。",
                "本名单以及 /delay、/resume 指令只控制定时清理，不影响定时压缩与缓存保活。",
            ],
            type_="list",
        ),
        _Key(
            "session_auto_compress_sec",
            0,
            [
                "闲置定时压缩（秒）：会话无活动超过本值后触发一次标准 ACP 原生压缩命令（仅对端广告支持时执行），0 = 关闭。",
                "共用统一 60 秒闲置扫描器；单次压缩完成后关闭本轮压缩资格，待下一次真实对话后再重新开放。",
            ],
            type_="int",
        ),
        _Key(
            "session_cache_keepalive_sec",
            0,
            [
                "闲置缓存保活（秒）：会话无活动达到间隔时向当前 ACP 会话发送一轮静默保活，用于维持上游前缀缓存，0 = 关闭。",
                "共用统一 60 秒闲置扫描器；保活不发送聊天消息，也不刷新用户最后活动时间，不影响定时清理与压缩计时。",
            ],
            type_="int",
        ),
        _Section("群聊主动巡查"),
        _Key(
            "proactive_interval_sec",
            0,
            [
                "群聊定时隐性巡查的基础检查间隔（秒），0 = 关闭；每 30 秒按最新配置检查，支持管理员热重载。",
            ],
            type_="int",
        ),
        _Key(
            "proactive_jitter_sec",
            0,
            [
                "每次定时巡查附加的随机抖动上限（秒），用于错开多群同时触发；0 = 不加随机偏移。",
            ],
            type_="int",
        ),
        _Key(
            "proactive_window_sec",
            300,
            [
                "每次定时巡查向前回看新消息的时间窗口（秒），默认 300；窗口内无新消息则不唤醒模型。",
            ],
            type_="int",
        ),
        _Key(
            "proactive_groups",
            [],
            [
                "参与主动巡查的群列表（格式为 <adapter>:<group_id>，同平台协议如 onebotv11／milky／qqtpc 互通匹配）。",
                "空列表 = 覆盖当前机器人已加入的全部允许群聊。",
            ],
            type_="list",
        ),
        _Section("工具上限、合并转发与入群通知"),
        _Key(
            "mcp_recent_limit_max",
            50,
            [
                "MCP 工具 get_recent_messages 单次最多返回的历史消息条数（群聊与私聊共用），默认 50。",
            ],
            type_="int",
        ),
        _Key(
            "forward_extract_max_nodes",
            10,
            [
                "解析收到的合并转发消息时，最多展开的子消息节点数，默认 10。",
            ],
            type_="int",
        ),
        _Key(
            "forward_extract_max_chars",
            800,
            [
                "解析收到的合并转发消息时，展开文本的总字符数上限，默认 800。",
            ],
            type_="int",
        ),
        _Key(
            "greet_on_join",
            False,
            [
                "群聊有新成员加入时是否触发一轮响应式判断，由模型自行决定是否发送欢迎语；默认 false。",
            ],
            type_="bool",
        ),
    ],
    "misc_config.yaml": [
        _Header(
            [
                "# 插件杂项配置（misc_config.yaml）：历史文本截断、输出长度、表情库、指令前缀与本地存储。",
                "# 落位：<AGENT_PLUGIN_CUSTOM_DIR>/misc_config.yaml（未配置目录时落于 localstore 插件数据目录）。",
                "# 生效：启动时加载并支持管理员热重载；标明“重启生效”的键需重启 NoneBot。",
            ]
        ),
        _Section("历史、输出与交互"),
        _Key(
            "history_text_max_chars",
            800,
            [
                "单条聊天记录在入库与拼装模型上下文时共用的最大字符数，默认 800（须为正整数，不支持 0 无限制）。",
            ],
            type_="int",
        ),
        _Key(
            "group_profile_enabled",
            True,
            [
                "是否启用群档案注入与用户画像读写路由，默认 true；关闭不影响反馈规则等其他功能。",
            ],
            type_="bool",
        ),
        _Key(
            "sticker_enabled",
            False,
            [
                "本地表情库总开关，默认 false；开启后注册表情检索与预览工具，并在回复中解析“表情=ID”标记。重启生效。",
            ],
            type_="bool",
        ),
        _Key(
            "max_length",
            4000,
            [
                "单条出站消息的最大字符数，默认 4000；超出后群聊按 chat_config.yaml 的 long_reply_forward 决定合并转发或截断。",
            ],
            type_="int",
        ),
        _Key(
            "transport_error_fallback_text",
            "",
            [
                "上游 ACP 通信发生传输错误时发给用户的提示文本；默认空串表示对用户保持静默（错误仍照常写入日志）。",
            ],
            type_="str",
        ),
        _Key(
            "help_menu_file",
            "",
            [
                "/help 菜单自定义头尾模板文件路径；中间命令清单由插件自动生成，留空使用内置菜单。",
            ],
            type_="str",
        ),
        _Key(
            "approval_expiry_sec",
            300,
            [
                "挂起的工具权限审批（/allow、/deny）有效期（秒），默认 300；超时自动作废。",
            ],
            type_="int",
        ),
        _Key(
            "prompt_timezone",
            "",
            [
                "注入模型上下文的时间戳时区（IANA 时区名，如 Asia/Shanghai）；留空使用运行主机本地时区。",
            ],
            type_="str",
        ),
        _Section("多机指令寻址与消息库存储"),
        _Key(
            "bot_name",
            "",
            [
                "多机器人同群共存时的指令寻址前缀（如填 nano 后可用 /nano clear 单独指定本实例）；留空不启用前缀。重启生效。",
            ],
            type_="str",
        ),
        _Key(
            "storage_db_path",
            "",
            [
                "消息与会话记录 SQLite 数据库文件路径；留空默认位于 localstore 插件数据目录下的 messages.db（不随自定义目录联动）。重启生效。",
            ],
            type_="str",
        ),
        _Key(
            "storage_message_retention_days",
            30,
            [
                "本地消息库保留天数，默认 30；超龄记录在定期维护清理时删除。",
            ],
            type_="int",
        ),
        _Key(
            "storage_message_max_rows",
            100_000,
            [
                "本地消息库最大保留行数，默认 100000；超出后按时间从最旧记录开始淘汰。",
            ],
            type_="int",
        ),
    ],
    "media_config.yaml": [
        _Header(
            [
                "# 媒体投送与本地文件配置（media_config.yaml）：图片内联策略、压缩梯度、缓存配额与本地文件上传边界。",
                "# 落位：<AGENT_PLUGIN_CUSTOM_DIR>/media_config.yaml（未配置目录时落于 localstore 插件数据目录）。",
                "# 生效：启动时加载并支持管理员热重载；标明“重启生效”的键需重启 NoneBot。",
                "# 容错：整档坏档时保留旧快照；单个字段格式异常时仅该字段回退默认值。",
            ]
        ),
        _Section("图片内联策略与压缩梯度"),
        _Key(
            "mode",
            "semi",
            [
                "图片自动内联总模式：full = 所有图片直接内联给模型；semi = 仅窗口内含 @ 机器人时内联；off = 全部降级为占位符（可按需用工具拉取）。",
            ],
            type_="str",
            target=False,
        ),
        _Key(
            "semi_window",
            3,
            [
                "semi 模式下的上下文窗口半径：当前消息前后各 N 条记录内出现 @ 机器人即允许内联图片，默认 3。",
            ],
            type_="int",
            target=False,
        ),
        _Group(
            "inline",
            ["自动内联图片的压缩梯度与体积上限（每级均从原图重新压缩，避免多次有损叠加）。"],
            [
                _Key("ladder", [[2048, 80], [1024, 70]], ["内联压缩梯度，格式为 [[最长边像素, JPEG 质量], ...]，从前到后依次尝试。"], type_="list", target=False),
                _Key("max_bytes", 500_000, ["内联单图压缩后的最大字节数，默认 500000；走完全部梯度仍超限时回退为占位符。"], type_="int", target=False),
                _Key("gif_max_frames", 5, ["自动内联动图时最多抽取的帧数，默认 5。"], type_="int", target=False),
            ],
        ),
        _Group(
            "fetch",
            ["模型通过 MCP 工具主动拉取图片时的体积门控与压缩梯度。"],
            [
                _Key("gate_bytes", 2_000_000, ["主动拉图直出阈值（字节），默认 2000000；原图不超过则原样返回，超过则走下方压缩梯度。"], type_="int", target=False),
                _Key("ladder", [[4096, 95], [4096, 70]], ["主动拉图超过阈值后的压缩梯度（独立于内联梯度）。"], type_="list", target=False),
                _Key("gif_max_frames", 10, ["主动拉取动图时最多抽取的帧数，默认 10。"], type_="int", target=False),
            ],
        ),
        _Group(
            "sticker",
            ["收藏表情图片体积门控。"],
            [
                _Key("gate_bytes", 200_000, ["表情图片直出阈值（字节），默认 200000；超过后自动按 fetch 梯度压缩。"], type_="int", target=False),
            ],
        ),
        _Key(
            "forward_image_cap",
            30,
            [
                "单条合并转发消息中最多登记的可拉取图片数量（按内容哈希去重），默认 30；合并转发里的图片不自动内联。",
            ],
            type_="int",
            target=False,
        ),
        _Key(
            "exemptions",
            {},
            [
                "按用户细化内联策略的例外映射：{用户id: off 或 semi}，全局生效；off = 永不自动内联（仍可按需拉图），semi = 收窄为半内联。",
            ],
            type_="dict",
            target=False,
        ),
        _Section("本地文件传输、收藏表情与图片缓存"),
        _Key(
            "media_allow_dirs",
            "",
            [
                "允许通过回复出站发送的额外本地文件／图片根目录白名单（使用系统路径分隔符分隔，如 Linux 冒号，支持 ~ 展开）。",
            ],
            type_="str",
        ),
        _Key(
            "local_file_max_mb",
            50,
            [
                "通过群文件或私聊文件上传本地文件时的单文件体积上限（MB），默认 50。",
            ],
            type_="int",
        ),
        _Key(
            "sticker_vision_enabled",
            False,
            [
                "是否自动抓取用户发送的收藏表情并内联给模型识别，默认 false（关闭时表情仍入库，需要时可由工具按需查看）。",
            ],
            type_="bool",
        ),
        _Key(
            "image_cache_dir",
            "",
            [
                "图片本地字节缓存目录；留空默认使用 localstore 插件缓存目录下的 images/（不随自定义目录联动）。重启生效。",
            ],
            type_="str",
        ),
        _Key(
            "image_cache_quota_mb",
            200,
            [
                "图片本地缓存总容量上限（MB），默认 200；超出后按最近访问时间从旧到新自动淘汰。重启生效。",
            ],
            type_="int",
        ),
        _Key(
            "image_fetch_timeout_s",
            10,
            [
                "单张图片下载的 HTTP 超时时间（秒），默认 10。重启生效。",
            ],
            type_="int",
        ),
        _Key(
            "image_fetch_max_attempts",
            2,
            [
                "单张图片下载的最大总尝试次数（含首次请求），默认 2。重启生效。",
            ],
            type_="int",
        ),
    ],
    "user_lists.yaml": [
        _Header(
            [
                "# 统一用户名单与权限配置（user_lists.yaml）：白名单、黑名单、已知 bot 与管理员／主人身份。",
                "# 落位：<AGENT_PLUGIN_CUSTOM_DIR>/user_lists.yaml（未配置目录时落于 localstore 插件数据目录）。",
                "# 生效：启动时加载并支持管理员热重载；坏档完整校验失败时保留旧快照。",
                "# 格式：账号与群号仅允许数字、字母、下划线与横线，非法条目会被自动跳过。",
            ]
        ),
        _Key(
            "blacklist",
            {},
            [
                "群聊静默黑名单：{群号: [用户id, ...]}，仅群聊生效，不影响私聊。",
                "名单内账号的消息不触发主动或显式回复，但仍照常入库并在活跃窗口上下文中可见。",
            ],
            type_="dict",
            target=False,
        ),
        _Key(
            "known_bots",
            [],
            [
                "已知机器人账号列表（裸用户 id，全局生效）。",
                "名单内账号的发言不钉群聊任务锚，并受 chat_config.yaml 的 reply_delay_for_bot_sec 延迟约束，仍可被正常回应。",
            ],
            type_="list",
            target=False,
        ),
        _Key(
            "private_allow",
            None,
            [
                "私聊主动推送白名单（裸用户 id，全局生效）：允许 Agent 通过 push_message 主动发送私聊的目标账号。",
                "与下方 allow_users（被动聊天白名单）语义独立，互不合并。",
                "不配置本键时默认回落为 admin_users 中的管理员账号；显式配置为 [] 表示禁止对任何人主动发私聊。按需取消注释填写。",
            ],
            type_="list",
            target=False,
            optional=True,
            example=[],
        ),
        _Key(
            "allow_users",
            [],
            [
                "私聊被动聊天白名单（复合 id 格式：<adapter>:<user_id>，如 onebotv11:10001）。",
                "仅当 chat_config.yaml 的 private_trigger 为 allowlist 时生效；同业务会话域协议（onebotv11／onebotv12／milky／icqq／qqtpc）自动互通。",
            ],
            type_="list",
        ),
        _Key(
            "allow_groups",
            [],
            [
                "允许响应的群聊白名单（复合 id 格式：<adapter>:<group_id>，同平台协议互通匹配）；空列表 = 允许全部群聊。",
            ],
            type_="list",
        ),
        _Key(
            "admin_users",
            [],
            [
                "管理员名单（复合 id 格式：<adapter>:<user_id>，同平台协议互通匹配），空列表默认拒绝所有管理操作。",
                "拥有配置重载、/clear、/delay、/resume、审批等高权限指令；热重载配置时先按旧名单鉴权，重载成功后再切换新名单。",
            ],
            type_="list",
        ),
        _Key(
            "master_users",
            None,
            [
                "可选：从 admin_users 中单独区分“主人”身份的子集（复合 id 格式：<adapter>:<user_id>）。",
                "不配置本键时，所有 admin_users 均按主人身份标注；显式配置后，表内标注为主人、其余管理员标注为管理员。",
                "本键只影响提示词中的身份称呼标注，不改变命令权限判定（权限统一看 admin_users）。",
            ],
            type_="list",
            target=False,
            optional=True,
            example=[],
        ),
    ],
    "approval_policy.yaml": [
        _Header([
            "# 三层工具审批策略配置（approval_policy.yaml）：L1 机械规则 → L2 独立辅助模型 → L3 人工 /allow 与 /deny。",
            "# 落位：<AGENT_PLUGIN_CUSTOM_DIR>/approval_policy.yaml（未配置该目录时用 localstore 插件数据目录）。",
            "# 加载：启动缓存 + 管理员 /reload-config 手动热载；L2 模型共用启动项 AGENT_AUX_MODEL。",
        ]),
        _Key(
            "enabled",
            True,
            [
                "三层审批策略总开关：true = 启用 L1/L2/L3 分层审批与 24h 会话记忆；false = 全部权限请求直通人工审批。",
            ],
            type_="bool",
        ),
        _Key(
            "master_private_auto_approve",
            True,
            [
                "显式 master_users 主人私聊是否由 L1 自动放行常规操作（默认开启）。",
            ],
            type_="bool",
        ),
        _Key(
            "master_private_block_destructive",
            True,
            [
                "主人私聊自动放行时，是否仍对极窄毁灭性命令（如 rm -rf /、写盘设备）保留 L3 人工确认。",
            ],
            type_="bool",
        ),
        _Key(
            "notify_masters_only",
            True,
            [
                "L3 人工审批通知是否仅发送给 user_lists.yaml 中显式配置的 master_users（默认开启；未配置 master_users 字段时兼容既有 admin_users）。",
            ],
            type_="bool",
        ),
        _Key(
            "l2_enabled",
            True,
            [
                "是否启用 L2 智能审批（复用 AGENT_AUX_MODEL）；关闭或未配置辅助模型时直接退回 L3 人工审批。",
            ],
            type_="bool",
        ),
        _Key(
            "l2_timeout_sec",
            15.0,
            [
                "L2 单次智能审单超时秒数；超时、报错或输出非合法 JSON 一律 fail-closed 转人工。",
            ],
            type_="float",
        ),
        _Key(
            "l2_session_idle_sec",
            120.0,
            [
                "同一业务会话内沿用同一个 L2 审批会话的空闲窗口秒数（默认 120 秒）；超期自动回收并起新会话。",
            ],
            type_="float",
        ),
        _Key(
            "l2_session_max_turns",
            10,
            [
                "单个 L2 审批会话最多连续复用的轮数上限，超过后自动轮换新会话。",
            ],
            type_="int",
        ),
        _Key(
            "session_grant_ttl_sec",
            86400.0,
            [
                "人工选择 session（同意本次会话）或 deny_all（拒绝本次会话全部）时的内存有效期秒数，默认 24 小时。",
            ],
            type_="float",
        ),
        _Key(
            "read_allow_dirs",
            [],
            [
                "L1 额外允许群聊自动只读放行的目录路径列表（默认已包含插件 scratch 与 media_allow_dirs）。",
            ],
            type_="list",
        ),
        _Key(
            "custom_rules",
            [],
            [
                "外置例外／超控规则（自然语言条目列表），原样注入 L2 智能审批提示词，支持 /reload-config 热载。",
            ],
            type_="list",
        ),
    ],
}

# --------------------------------------------------------------------------- #
# 目标态键规格（派生自 ENV_SPEC + YAML_SPECS，单一真源）
# --------------------------------------------------------------------------- #


def _build_target_keys() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for name, default, type_, _ in ENV_SPEC:
        out[name] = {"file": ".env", "default": default, "type": type_}
    for fname, spec in YAML_SPECS.items():
        for node in spec:
            if isinstance(node, _Key) and node.target:
                out[node.name] = {"file": fname, "default": node.default, "type": node.type}
    return out


TARGET_KEYS: dict[str, dict] = _build_target_keys()

# 按文件分组的目标键名单（对账用）
TARGET_BY_FILE: dict[str, dict[str, dict]] = {}
for _k, _v in TARGET_KEYS.items():
    TARGET_BY_FILE.setdefault(_v["file"], {})[_k] = _v


def render_default_template(filename: str) -> str:
    """渲染某份 YAML 的完整默认模板（缺档建档用）。"""
    spec = YAML_SPECS[filename]
    values = {}
    for node in spec:
        if isinstance(node, _Key):
            values[node.name] = node.default
        elif isinstance(node, _Group):
            values[node.name] = {c.name: c.default for c in node.children}
    return render_yaml(spec, values)


TEMPLATES: dict[str, str] = {fname: render_default_template(fname) for fname in YAML_SPECS}

# 固定导出常量名（运行加载器按名引用）
CHAT_CONFIG_TEMPLATE: str = TEMPLATES["chat_config.yaml"]
MISC_CONFIG_TEMPLATE: str = TEMPLATES["misc_config.yaml"]
MEDIA_CONFIG_TEMPLATE: str = TEMPLATES["media_config.yaml"]
USER_LISTS_TEMPLATE: str = TEMPLATES["user_lists.yaml"]
APPROVAL_POLICY_TEMPLATE: str = TEMPLATES["approval_policy.yaml"]


def _env_quote(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        return "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"
    if isinstance(value, dict):
        return json.dumps(json.dumps(value, ensure_ascii=False, separators=(",", ":")), ensure_ascii=False)
    text = str(value)
    if not text or re.fullmatch(r"[A-Za-z0-9_./:@+-]+", text):
        return text
    return json.dumps(text, ensure_ascii=False)


def render_env_output(overrides: dict[str, object]) -> str:
    """渲染现行 AGENT_* 启动项，保留原有注释和排版。"""
    blocks = [
        _comment_lines(comment, 0) + [f"{name}={_env_quote(overrides.get(name, default))}"]
        for name, default, _type, comment in ENV_SPEC
    ]
    return "\n\n".join("\n".join(block) for block in blocks) + "\n"


ENV_TEMPLATE: str = render_env_output({})
