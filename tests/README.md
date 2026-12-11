# 离线测试

在一次性 Python 虚拟环境中安装待发布 wheel 的运行依赖即可开始测试。如需运行完整的协议与配置测试，还需安装 `agent-client-protocol>=1.1.0,<2`、`jsonschema>=4.18,<5`、`python-dotenv`、`nonebot-plugin-alconna`、`nonebot-adapter-onebot` 和 `nonebot-adapter-milky`。向量记忆测试需要安装 `memory` 可选依赖；涉及本地嵌入模型的用例在缺少可选模型夹具时会自动跳过。打包验证可使用独立的构建 venv（安装 `pip`、`setuptools>=61` 和 `wheel`），也可以直接装在测试 venv 中。整个测试过程不需要任何真实的机器人或 Agent 凭据。

测试前需从 [ACP v2 Preview 发布页](https://github.com/agentclientprotocol/agent-client-protocol/releases/tag/schema-v2.0.0-beta.4) 或其锁定的规范提交下载两份未经修改的公开夹具。用例在校验任何协议帧之前会先核对两份文件的 SHA-256；它们既不属于发布代码，也不是私有证据。

```sh
scratch=$(mktemp -d)
mkdir -p "$scratch"/{home,data,cache,config,custom,schema,frames}
base=https://raw.githubusercontent.com/agentclientprotocol/agent-client-protocol/840484ff59b3deb1314d1a74e351cd16ef052b30/schema/v2
curl -fLSs "$base/schema.json" -o "$scratch/schema/schema.json"
curl -fLSs "$base/meta.json" -o "$scratch/schema/meta.json"
```

在仓库根目录执行测试；请确保当前 shell 不含真实部署环境变量或 `.env` 文件，仅允许夹具服务使用本机回环（loopback）访问：

```sh
HOME="$scratch/home" XDG_DATA_HOME="$scratch/data" XDG_CACHE_HOME="$scratch/cache" \
XDG_CONFIG_HOME="$scratch/config" AGENT_PLUGIN_CUSTOM_DIR="$scratch/custom" \
ACP_WIRE_SCHEMA_DIR="$scratch/schema" ACP_WIRE_CAPTURE_DIR="$scratch/frames" \
RELEASE_BUILD_PYTHON=/path/to/build-venv/bin/python \
/path/to/test-venv/bin/python -B -m unittest discover -s tests -t . -v
```

测试目录与冒烟脚本中的号码、账号名、引用消息及凭据均为合成数据，切勿替换为真实 IM 样本。Schema 测试集仅校验选定的 Preview 协议帧，不构成 ACP TCK 认证。网关相关测试请见 [网关外挂测试](../gateway_plugins/README.md#隔离测试)。

在同一隔离环境运行 `python -B -m unittest -v tests.test_milky_file_transfer tests.test_video_file_ref` 可同时检查文件、视频与双协议重投，不需要连接真实 QQ 或 CDN。文件用例覆盖入库与 `m:id#fN` 呈递、同序号会话隔离、重投去重、通知先后次序、重开数据库后按原接收 bot 刷新 URL、权限拒绝及下载字节的 SHA-256。

`CommandReplayMatrixTests` 用同一组断言检查 OneBot v11 和 Milky 的群聊／私聊，覆盖同一个 Event 重投、同一平台 JSON 重新解析和文件持久查重。载荷用例经过真实适配器的 `json_to_event` 与 `Bot.handle_event`，按感知 → 命令 → 聊天的顺序运行真实 matcher。检查 `/clear`、`/stop`、`/acp-status`、`/reload-config`、`/allow`、`/deny` 的执行和回复次数，以及群聊 `/clear` 并发水位、权限、别名、引用、普通文本和缺少入库回执的首次命令。OneBot 用接收 bot、会话和平台消息 ID 确认重投；Milky 用接收 bot、场景、会话、发送者、序号、消息时间和原始消息段识别重投，不凭裸序号拦截其他消息。

引用用例还分别让首投或重投查询超时，并在聊天异步提取引用时并发重投同一载荷，核对命令和聊天不会对同一投递各执行一次。未触发聊天的群聊消息仍可在引用恢复后进入命令，但不会只因群聊后来开窗而作为聊天重投；不同 ID 的正常命令继续推进截断水位。
