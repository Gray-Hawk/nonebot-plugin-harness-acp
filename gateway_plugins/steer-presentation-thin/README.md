# 网关原生回合身份保护

沿用插件 ID `steer-presentation-thin`。本插件只保留共享回合围栏，不增加执行入口、
状态或恢复机制，也不为 ACP 开放中途 steer。

- **代际接管**：原生 owner-agent 路径在当前代际的 agent 接管前暂存 steer，仅由同代际
  `SessionAuthority.adopt_agent` 交付；不会把内容交给上一代缓存的 agent。Stop 和非
  owner-agent 路径保持上游处理。
- **自然轮持久化**：压缩重锚排除 steer；SQLite flush 和回合收尾不把自然轮的正文、
  时间或平台消息标识写进 steer 行。保留现有转录与重启恢复，使用上游 `steer_user_row`。
- **递归跟进**：共享 `TurnRunner` 不重用外层回合的多模态正文或显式历史，返回后恢复
  外层上下文。原生准入与历史照常；不改变已加载会话的协议能力。

插件启用时注册围栏，`api_server` 连接时幂等复验。

## 隔离测试

从仓库外的中立目录运行。用专用 Hermes 测试 venv、全新 `HERMES_HOME` 和下述公共说明：
参见[隔离测试](../README.md#隔离测试)。

```sh
/path/to/hermes-venv/bin/python -B -m unittest discover \
  -s /path/to/repo/gateway_plugins/steer-presentation-thin/tests -v
```
