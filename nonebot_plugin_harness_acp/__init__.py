"""
NoneBot ACP bridge

通过 ACP 实现多平台 AI 聊天机器人。
"""

__version__ = "0.1.0rc1"

# NoneBot 加载器先注入 __plugin__。普通导入（如 CLI）不应初始化机器人。
if "__plugin__" in globals():
    from nonebot import get_driver, logger, require
    from nonebot.plugin import PluginMetadata, inherit_supported_adapters

    # 确保依赖的插件已加载
    require("nonebot_plugin_alconna")
    require("nonebot_plugin_apscheduler")
    require("nonebot_plugin_localstore")

    from .config import Config, acp_backend, plugin_config

    __plugin_meta__ = PluginMetadata(
        name="NoneBot ACP 聊天桥",
        description="通过 ACP 实现多平台 AI 聊天机器人",
        usage=(
            "在群聊中 @机器人 发送消息即可与 ACP Agent 对话。\n"
            "私聊直接发送消息即可。\n\n"
            "群聊唤起后，Bot 在配置的活跃窗口内关注相关消息并按需回复。\n\n"
            "命令：\n"
            "/clear：重置对话\n"
            "/ping：检查连接状态\n"
            "/help：显示帮助\n"
            "/acp-status：显示运行状态（管理员）"
        ),
        type="application",
        homepage="https://github.com/Gray-Hawk/nonebot-plugin-harness-acp",
        config=Config,
        supported_adapters=inherit_supported_adapters("nonebot_plugin_alconna"),
        extra={"author": "Gray-Hawk", "version": __version__},
    )

    # 配置完成后才注册响应器，且必须在插件加载上下文内注册。
    if plugin_config.agent_acp_backend is not None:
        from . import handlers  # noqa: F401


async def _startup():
    """启动序列:装配运行时单例 + 起 MCP server + 注册 cron。

    注意:不能在 on_startup 钩子里再追加 on_startup 钩子(已经在 startup phase 里),
    因此在启动钩子中直接等待 MCP 启动。
    on_shutdown 钩子仍可在此追加,因为 shutdown phase 还没到。
    """
    import os

    if plugin_config.agent_acp_backend is None:
        logger.warning("[ACP] 未设置 AGENT_ACP_BACKEND，已加载插件但不启动 ACP 运行时。")
        return

    _driver = get_driver()

    from .mcp import (
        init_runtime_state,
        start_mcp_server,
        start_storage,
        stop_mcp_server,
        stop_storage,
    )
    from .tasks import (
        register_expire_active_sessions,
        register_idle_actions,
        register_proactive_activation,
        register_storage_vacuum,
    )

    from .core.config_reload import initialize_runtime_config
    from .core.sticker_library import ensure_sticker_library_template, init_sticker_feature

    initialize_runtime_config()
    init_sticker_feature()
    ensure_sticker_library_template()
    init_runtime_state()
    await start_storage()
    if plugin_config.agent_memory_enabled:
        from .memory.extract import build_extract_runner
        from .memory.acp_sources import source_catalog
        from .memory.service import config_from_plugin_config, memory_service
        from . import mcp as runtime_mcp

        try:
            await memory_service.start(config_from_plugin_config(plugin_config),
                                       extract_runner_factory=build_extract_runner,
                                       source_resolver=lambda refs, scope: source_catalog(runtime_mcp.message_store, refs, scope))
        except Exception:
            logger.warning('[ACP] 长期记忆启动失败，按未启用继续', exc_info=True)
        _driver.on_shutdown(memory_service.stop)

    await start_mcp_server()
    _driver.on_shutdown(stop_mcp_server)
    _driver.on_shutdown(stop_storage)
    from .core.acp_client import acp_client

    _driver.on_shutdown(acp_client.close_acp)

    register_expire_active_sessions()
    register_idle_actions()
    register_storage_vacuum()
    register_proactive_activation()
    from .core.misc_config import load_misc_config

    _misc_cfg = load_misc_config()
    # 本部署补丁: 指令寻址前缀启用时启动期明示(前缀在 handlers/commands.py 注册期定型)
    if _misc_cfg.bot_name.strip():
        logger.info(
            f"[ACP] 指令寻址已启用: 本实例指令形如 "
            f"/{_misc_cfg.bot_name.strip().split()[0]} <命令>, 裸指令静默不执行"
        )

    # active_session_timeout_sec 应大于 TTL，配反了等效于窗口无法隐式续期
    from .core.chat_config import load_chat_config as _load_chat_config

    _chat_cfg = _load_chat_config()
    if 0 < _chat_cfg.active_session_timeout_sec <= _chat_cfg.active_session_ttl_sec:
        logger.warning(
            f"[ACP] active_session_timeout_sec({_chat_cfg.active_session_timeout_sec}) "
            f"<= active_session_ttl_sec({_chat_cfg.active_session_ttl_sec}):窗口实际只能活 {_chat_cfg.active_session_timeout_sec} 秒,"
            "隐式续期完全失效;若这是本意可忽略本警告"
        )

    # /help 菜单文件配了路径但读不到时,启动期先提醒;运行期仍会回退内置菜单
    if _misc_cfg.help_menu_file and not os.path.exists(
        os.path.expanduser(_misc_cfg.help_menu_file)
    ):
        logger.warning(
            f"[ACP] help_menu_file 指向的文件不存在: "
            f"{_misc_cfg.help_menu_file};/help 将回退内置菜单"
        )

    # 定制定居目录:配了但目录不存在时启动期提醒;各功能各自回退内置
    if plugin_config.agent_custom_dir and not os.path.isdir(
        os.path.expanduser(plugin_config.agent_custom_dir)
    ):
        logger.warning(
            f"[ACP] AGENT_PLUGIN_CUSTOM_DIR 指向的目录不存在: "
            f"{plugin_config.agent_custom_dir};定制功能将回退内置默认"
        )

    logger.info(f"[ACP] 聊天出口: ACP ({acp_backend()}); 交付: NB 本地账本")

    logger.info(
        "[ACP] NoneBot ACP 聊天桥已启动；"
        f"MCP: {'on ' + plugin_config.agent_mcp_host + ':' + str(plugin_config.agent_mcp_port) if plugin_config.agent_mcp_enabled else 'off'} | "
        "active_session: on"
    )


if "__plugin__" in globals():
    get_driver().on_startup(_startup)
