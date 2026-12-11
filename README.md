# nonebot-plugin-harness-acp

面向 IM 的 NoneBot2 插件，聊天只通过 [ACP](https://agentclientprotocol.com/) 连接外部 Harness / Agent。聊天失败不切换到其他协议。

## 安装与加载

需要 Python `>= 3.10`、NoneBot2 `>= 2.3.0`，以及对应 IM 适配器（如 OneBot v11、Milky）。仓库根目录可直接执行 `pip install .`，也可从 GitHub 执行 `pip install git+https://github.com/Gray-Hawk/nonebot-plugin-harness-acp.git`；离线 wheel 安装见下文。正式分发构建请基于包含完整 MIT `LICENSE` 的源码树，本地空占位仅用于测试构建。

1. 在装好 `pip`、`setuptools>=61`、`wheel` 的独立构建环境中打包，输出目录须在源码树之外（见 [scripts/pack_wheel.py](scripts/pack_wheel.py)）：

```bash
/path/to/build-venv/bin/python scripts/pack_wheel.py --dist /path/to/dist
```

2. 在 Bot 的环境中安装生成的 wheel（分发名 `nonebot-plugin-harness-acp`，导入名 `nonebot_plugin_harness_acp`）。需要本地 stdio 或长期记忆时，对完整 wheel 路径追加 `acp-stdio`、`memory` extra（可逗号组合；路径不带空格，也不要对通配符加 `[extra]`）：

```bash
# 基础安装
/path/to/bot-venv/bin/pip install /path/to/dist/nonebot_plugin_harness_acp-0.1.0rc1-py3-none-any.whl

# 按需附加可选依赖（acp-stdio / memory 可单选或组合）
/path/to/bot-venv/bin/pip install '/path/to/dist/nonebot_plugin_harness_acp-0.1.0rc1-py3-none-any.whl[acp-stdio,memory]'
```

3. 在 NoneBot2 项目中加载插件——在 `pyproject.toml` 里声明，或在已有 Bot 启动脚本完成 `nonebot.init()` 与适配器注册后调用 `load_plugin`：

```toml
[tool.nonebot]
plugins = ["nonebot_plugin_harness_acp"]
```

```python
import nonebot

# 放在 nonebot.init() 与适配器注册之后
nonebot.load_plugin("nonebot_plugin_harness_acp")
```

## 配置 ACP 后端

启动项均使用 `AGENT_` 前缀环境变量（完整列表见 [.env.example](.env.example)，校验逻辑见 [config.py](nonebot_plugin_harness_acp/config.py)，修改后重启生效）。`AGENT_ACP_BACKEND` 必填，在两种模式中选一种：

- **`standard`**：连接标准 ACP v2 Preview 的 WebSocket `/acp` 端点。远程须用 `wss://` 且必填 `AGENT_ACP_BEARER`；本机回环（`localhost` / `127.0.0.1` / `::1`）允许 `ws://` 且可留空 bearer。并非所有 ACP Agent 都提供 WebSocket 监听。
- **`standard_stdio`**：拉起本地 stdio 子进程（需 `[acp-stdio]` extra）。填 JSON 数组 `AGENT_ACP_ARGV`（首项须为绝对可执行路径，无 shell）、绝对路径 `AGENT_ACP_CWD` 和可选显式 JSON 映射 `AGENT_ACP_ENV`，不要设置 `AGENT_ACP_URL` 或 `AGENT_ACP_BEARER`。握手优先尝试 v2，仅当对端有效选择 v1 时另起新进程做 v1 握手，不会在执行失败后换版重放。子进程不继承 NoneBot 环境变量（仅最低限度 `PATH`/`LANG` 加 `AGENT_ACP_ENV`），但它不是安全沙箱，建议为 Agent 指定独立的 `HOME` 与工作目录。

下面是本地 `standard_stdio` 的最小 `.env` 示例（以 [Dumbo `dsh-acp`](https://github.com/dumboai-studio/dsh-acp/tree/928b3e2fc6c221927014d2c15069af5e07b915f6) 为样式，请将路径与参数换成你实际使用的 Agent）：

```dotenv
AGENT_ACP_BACKEND=standard_stdio
AGENT_ACP_ARGV='["/path/to/node","/path/to/node_modules/@dumbo-ai/dsh-acp/dist/bin.js"]'
AGENT_ACP_CWD=/path/to/agent-workspace
AGENT_ACP_ENV='{"HOME":"/path/to/agent-home"}'
```

额外启动开关：`AGENT_MCP_ENABLED` 默认 `false`，按需开启后会在 `AGENT_MCP_HOST`:`AGENT_MCP_PORT` 启动内嵌 MCP server，供上游调用消息、文件与推送工具（重启生效）。

支持 `session.systemPrompt` 的 v2 对端接收标准 `append` 系统提示；不支持时在普通文本块提供平台与聊天目标，不把整套系统提示转入 `_meta`。逐轮时钟、系统通知和结尾提醒走已协商的 `turnContext`；否则写入独立的系统上下文文本块，可能进入对端转录。显式引用原文留在用户正文，引用索引不重复原文。不支持图片输入时仍会送达用户文字和图片／表情占位，不发送内联图。

## 首次启动、发消息与审批

运行时配置存放在 `AGENT_PLUGIN_CUSTOM_DIR`（未设置时使用 `nonebot-plugin-localstore` 默认插件数据目录）。首次启动会自动补齐四份核心 YAML（[chat_config.example.yaml](chat_config.example.yaml)、[user_lists.example.yaml](user_lists.example.yaml)、[misc_config.example.yaml](misc_config.example.yaml)、[media_config.example.yaml](media_config.example.yaml)）；另外两份可选文件（[wake_limits.example.yaml](wake_limits.example.yaml)、[feedback_rules.example.yaml](feedback_rules.example.yaml)）缺档时沿用内置默认、不会自动生成，需要自定义时按模板复制即可。

启动 NoneBot2 后即可验证并对话（指令前缀跟随 NoneBot 的 `COMMAND_START`，默认 `/`；若在 `misc_config.yaml` 设置了 `bot_name`，命令形态为 `/<bot_name> <命令>`）：

1. 先发 `/ping` 与 `/help`：`/ping` 只探测当前 ACP 接入点是否可达，不是完整对话能力认证；`/help` 按当前身份列出可用命令。
2. 发第一条消息：私聊默认直接响应（`private_trigger: all`）；群聊默认为 `group_trigger: keyword`，支持 `@`/引用机器人，或在消息本体文本中包含 `keywords` 子串（默认 `[/ai]`，不要求在句首，也不扫引用/转发文本）；改为 `group_trigger: at` 时仅认 `@`/引用、不看关键词。以 `ignore_prefix`（默认 `.`）开头的消息会被忽略。
3. 重置与管理：`/clear` 轮换当前业务会话映射并隔离旧回合投递，不删除历史消息或长期记忆，也不等同于确认远端 `close`；普通用户在群聊的本地 `/clear` 不享有管理员 `/stop` 取消远端回合的权限。管理员操作（如 `/stop`、`/reload-config`、`/acp-status`、`/allow`、`/deny`）仅对 `user_lists.yaml` 中的 `admin_users` 生效，默认空集拒绝全部管理操作；`{adapter}:{id}` 复合键按业务会话域匹配（`onebotv11` / `onebotv12` / `milky` / `icqq` / `qqtpc` 互认，官方 QQ 与其他平台各自隔离）。
4. 审批应答：ACP 权限请求按配置通过本地分层审批（L1/L2）或直接按同业务会话域私聊通知管理员（显式配置 `master_users` 时优先通知主人，否则回退 `admin_users`，受目标适配器私聊能力与隔离规则约束）。管理员须按提示回复 `/allow #<序号>`、`/allow all`、`/deny #<序号>` 或 `/deny all`；插件回复仅表示本地已记录选择，不等同于对端确认。在 `standard_stdio` 协商到 ACP v1 且开启 `AGENT_ACP_ELICITATION_FORM=true` 时，仅允许管理员在私聊里通过 `/allow #<序号> <JSON 对象>` 应答有限的非敏感表单，不用于收集凭据。

已绑定的标准 ACP 会话可以由管理员执行对端广告的原生斜杠命令，参数原样透传；未广告就不作为普通聊天发送。压缩等原生命令是否写入由对端决定，NB 不提供只读预览。

### 本地媒体与可选后台任务源

默认只放行插件定制目录下的 `scratch/`。跨进程共享的文件目录需在 `media_config.yaml` 的 `media_allow_dirs` 显式配置；跨主机请使用 Bot 可达的 HTTPS URL。

后台运行态默认未知，不探测任何外部数据目录。需要 MCP 查询现有后台任务登记时，可在 Bot 进程环境显式设置 `AGENT_RUNNING_KANBAN_DB` 或 `AGENT_RUNNING_DELEGATION_DB`，指向符合对应表结构的现有 SQLite 文件；设置后重启生效。两路只读，不创建数据库，不恢复自动汇报。

## 聊天行身份栏与结构化 `@`

渲染当前与最近聊天行时，插件按运行时事实动态标注身份，不依据昵称文本（见 [core/prompt_builder.py](nonebot_plugin_harness_acp/core/prompt_builder.py) 与 [tests/test_chat_identity_at.py](tests/test_chat_identity_at.py)）：

- 群聊行使用五类身份标签：`[我]`（当前 `bot.self_id`）、`[其他BOT]`（其他 bot 发言或 `known_bots`）、`[主人]`、`[管理员]`、`[普通用户]`，优先级为 `[我]` > `[其他BOT]` > 权限标签。私聊里自己发出的行标 `[我]`，对方省略身份栏与 speaker。
- `[主人]` 只是在 `admin_users` 子集内由可选 `master_users` 划分的展示标签（未设 `master_users` 时管理员均标为 `[主人]`，显式设 `[]` 则均标为 `[管理员]`）；权限判定始终只认 `admin_users`。
- `[有人@我]` 仅在**群聊**消息包含指向当前 `bot.self_id` 的结构化 `At` 段时出现，私聊不贴该提醒；`@全体`、`@他人`、正文手打 `@`、引用块里的历史 `@` 或无结构化记录的历史消息均不会触发。

## 长期记忆与 `agent-memory`

长期记忆默认关闭，须同时安装 `[memory]` extra 并在 `.env` 设置 `AGENT_MEMORY_ENABLED=true`；只填 `AGENT_MEMORY_DATA_DIR` 或 `AGENT_MEMORY_EMBEDDING_CACHE_DIR` 仅指定目录，不会启用。嵌入模型缓存默认落在 `<localstore 插件缓存目录>/fastembed`（按运行账号隔离，避免不同账号共用 `/tmp` 全局缓存产生权限冲突），也可通过 `AGENT_MEMORY_EMBEDDING_CACHE_DIR` 显式覆盖。

- **召回注入**：每轮现场召回；对端明确协商 `io.nonebot.harness-acp/turnContext` v1 时经 `_meta`，否则以独立标准文本块附加并可能进入用户转录。`AGENT_ACP_COMPAT_MODE=true` 可强制走文本，`AGENT_ACP_COMPAT_INCLUDE` 可选择附加类别。
- **摘要回采与抽取**：优先使用已完成的标准 ACP v2 摘要；没有可用摘要时，从 NB 自己的已提交消息回采。抽取使用独立标准 ACP 会话，不继承聊天工具；事实统一保存到 NB MemoryService。
- **本机管理 CLI**：wheel 附带 `agent-memory`（见 [cli.py](nonebot_plugin_harness_acp/cli.py)、[memory/cli.py](nonebot_plugin_harness_acp/memory/cli.py)、[memory/admin.py](nonebot_plugin_harness_acp/memory/admin.py)），通过同机 Unix socket（不监听 TCP，目录 `0700`、socket `0600`）访问运行中的 NoneBot2 进程，须用有权限的本机账号执行。默认 socket 在 `<localstore 插件数据目录>/memory/long_term/admin.sock`；非默认目录须通过 `--socket` 或 `AGENT_MEMORY_SOCKET` 指定。

| 协商结果 | 未指定抽取模型 | 设置 `AGENT_MEMORY_EXTRACT_MODEL` |
|---|---|---|
| stdio v1，未广告 `session/close` | 跳过抽取 | 跳过抽取 |
| stdio v1，广告 `session/close` | 使用对端默认模型 | 当前 v1 适配器不支持 `set_config_option`，跳过抽取 |
| v2 Preview，广告 `session` | 使用对端默认模型；`session/close` 属于基础会话方法 | 仅在对端提供唯一模型选择项且包含所配置模型时抽取 |

能力不满足时记录明确告警，不影响普通聊天。抽取只在远端确认关闭后提交事实；本地断开不算确认。

常用只读检查（先将 `search` 返回的真实 ID 赋给 `fact_id`，或直接传入带引号的 ID）：

```bash
agent-memory --help
agent-memory status
agent-memory search "关键词" --limit 5
agent-memory show "$fact_id"
```

此外还支持 `correct`、`retract`（两项立即提交），以及 `delete`、`reindex`、`backfill --apply` 与非 `--dry-run` 的 `maintain --op backup|rebuild`（这几项需交互确认或 `--yes`；`backfill --dry-run` 与 `maintain --op inspect` 为只读、无需确认）。初次启用无需执行任何写入命令。

## 可选网关外挂

`gateway_plugins/` 独立于 NB wheel，只需标准 ACP 的部署无需安装。外挂名称和适用的网关版本见 [外挂文档](gateway_plugins/README.md)。安装脚本要求显式指定目标，不探测本机的网关配置；在下例中，将目录名和路径替换为你的部署值：

```bash
python scripts/install_gateway_plugin.py <plugin-name> --plugins-dir /path/to/gateway/plugins
python scripts/install_gateway_plugin.py <plugin-name> --dest /path/to/gateway/plugins/<plugin-name>
```

两个目标参数二选一：`--plugins-dir` 指定外挂的父目录，`--dest` 指定单个外挂的完整目录。可附加 `--check` 只核对文件。外挂目录内的旧示例未随主插件调整，请使用上面的参数。脚本不会重启网关。

## 升级核对清单

- 切换分发名为 `nonebot-plugin-harness-acp`、导入名及 NoneBot 加载配置为 `nonebot_plugin_harness_acp`；不要把网关外挂混入 NB wheel。
- 手工核对 `.env`：设置 `AGENT_ACP_BACKEND`；WebSocket 填 `AGENT_ACP_URL`，非回环还需 `AGENT_ACP_BEARER`；stdio 填 `AGENT_ACP_ARGV` 和 `AGENT_ACP_CWD`。自定义 `feedback_rules.yaml` 须声明 `version: 2`。
- 媒体默认白名单仅含插件定制目录下的 `scratch/`；原有共享目录须在 `media_allow_dirs` 中显式列出。
- 新建或换代会话键以 `acp-` 开头。不要批量替换存量键；后台任务登记和离线回填各自只读兼容历史键。旧汇报信箱文件不再打开、写入或清理。

## 排查问题

- **启动校验失败**：对照 [config.py](nonebot_plugin_harness_acp/config.py) 检查 `AGENT_ACP_BACKEND` 与对应必填项，常见错误包括非回环用了 `ws://`、`standard_stdio` 混配 URL/bearer 或使用了相对路径。
- **`/ping` 失败或超时**：查 NoneBot2 日志中的 `[ACP]`；确认 `standard_stdio` 已装 `[acp-stdio]` 且可执行文件有权限，或确认 WebSocket 路径与 bearer 匹配。
- **消息或管理命令无响应**：检查消息是否命中 `ignore_prefix`、群聊触发模式与 `allow_groups`、管理员复合键 `admin_users` 是否同业务会话域，以及 `misc_config.yaml` 是否设置了 `bot_name` 前缀。
- **`agent-memory` 连不上**：确认 NoneBot2 在运行且已启用长期记忆；非默认目录显式传 `--socket` 或 `AGENT_MEMORY_SOCKET`，并核对本机账号对 socket 文件的权限。

## 离线测试

离线测试在独立隔离目录中运行，无需真实机器人账号或 Agent 凭据；其中协议校验用例使用公开下载的 ACP schema 夹具，涉及通信的用例仅使用本机回环：

- 插件、协议帧、打包与记忆测试：[tests/README.md](tests/README.md)
- 网关外挂隔离测试：[gateway_plugins/README.md#隔离测试](gateway_plugins/README.md#隔离测试)

离线套件用于验证本地装配与协议边界，不构成生产长跑验证、真实 QQ 全后端认证或 ACP TCK 认证。

## 许可证与归因

本项目采用 MIT 许可证，见 [LICENSE](https://github.com/Gray-Hawk/nonebot-plugin-harness-acp/blob/HEAD/LICENSE)。

- 本独立演进分支：Gray-Hawk
- 原项目作者：gsskk
