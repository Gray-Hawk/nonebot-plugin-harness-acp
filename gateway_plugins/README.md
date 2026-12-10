# gateway_plugins — Hermes 网关侧用户插件

本目录存放**跑在 Hermes gateway 进程里**的用户插件（Hermes `$HERMES_HOME/plugins/<name>/`
布局）。它们与 nonebot 适配器包（本仓库根目录的 `nonebot_plugin_hermes_adapter` 源码）分开
发布：适配器是聊天桥，这些插件补的是网关自身缺的控制面。**不改 Hermes 上游核心文件。**

安装用仓库脚本，从本目录取源：

```bash
python scripts/install_gateway_plugin.py startup-recovery-thin
python scripts/install_gateway_plugin.py startup-recovery-thin --check
python scripts/install_gateway_plugin.py startup-recovery-thin --hermes-home /path/to/hermes-home --force
```

装完必须重启该实例的 gateway 进程才会加载（脚本不重启服务）。

## startup-recovery-thin

启动恢复的两处窄补丁（**不改 Hermes 上游文件**）：启动期 `collect_unheld_api_images` 在事件
循环上被跳过（worker 线程／删除会话路径仍执行原函数）；native 启动恢复的绑定阶段（pending
读取、路由遍历、压缩血缘）进 `asyncio.to_thread`，`recover_native_sessions` 仍回主事件循环
（以 PR #148062 head 为蓝本，已含该 PR 的内核自动 defer）。详见
[`startup-recovery-thin/README.md`](startup-recovery-thin/README.md)。

```bash
python scripts/install_gateway_plugin.py startup-recovery-thin
```


## 原生回合身份保护

插件 ID 沿用 `steer-presentation-thin`。只保留原生 owner-agent 的代际接管、自然轮转录的
持久化身份保护和递归跟进的输入隔离；沿用上游 steer 行格式，不为 ACP 开放中途 steer。详见
[`steer-presentation-thin/README.md`](steer-presentation-thin/README.md)。

```bash
python scripts/install_gateway_plugin.py steer-presentation-thin --check
```

## 隔离测试

使用匹配相应插件接口的 [Hermes 源码与依赖](https://github.com/NousResearch/hermes-agent)；与 NB 混合的夹具还需要安装 NB 测试依赖。在中立目录运行，给每套测试新建 `HOME`、`HERMES_HOME`、`XDG_DATA_HOME`、`XDG_CACHE_HOME`、`AGENT_PLUGIN_CUSTOM_DIR`，且只开放 loopback。不要加载任何既有配置、插件或凭据。方言套件要求 `HERMES_HOME` 形如 `/path/to/scratch/isolated.example/hermes`，父目录及 `hermes` 目录预创建。`PYTHONPATH` 首项指向 Hermes 源码，不要把 NB 扁平仓库设为 cwd。以 `acp-hermes-dialect` 为例：

```sh
/path/to/mixed-test-venv/bin/python -B -m unittest discover \
  -s /path/to/repo/gateway_plugins/acp-hermes-dialect/tests -v
```

对其他插件替换 `-s` 路径，每个目录独立启动进程。该套件不会验证对接真实 Agent 服务或 QQ。
