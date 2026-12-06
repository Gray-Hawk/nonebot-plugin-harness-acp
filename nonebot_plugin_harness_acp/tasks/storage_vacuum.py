"""定时清理：消息日志、图片缓存和已结束的投递记录。"""

from __future__ import annotations

import time

from nonebot import logger, require

require("nonebot_plugin_apscheduler")
from nonebot_plugin_apscheduler import scheduler

from .. import mcp as _mcp  # lazy access to runtime singletons
from ..core.misc_config import load_misc_config


def register_storage_vacuum() -> None:
    """每小时整点过 37 分跑一次。

    错峰避开 expire_active_sessions(那个跑秒级 interval),且 :37 是个安静时段
    (与各种整点报告 / 业务监控错开)。

    注:apscheduler 的 @scheduled_job 装饰器内部已经在 add_job 时硬编码
    replace_existing=True(base.py:560 的 positional True),如果我们再传一遍
    kwarg 会撞 `multiple values for argument` —— 启动直接挂。同样不要传 `replace_existing`。
    """

    @scheduler.scheduled_job("cron", minute=37, id="acp_storage_vacuum")
    async def _vacuum() -> None:
        misc_cfg = load_misc_config()
        retention_sec = misc_cfg.storage_message_retention_days * 86400
        now = time.time()
        msg_deleted = img_bytes_evicted = deliveries_deleted = 0
        if (store := _mcp.message_store) is not None:
            msg_deleted = store.vacuum(min_ts=int((now - retention_sec) * 1000),
                                       max_rows=misc_cfg.storage_message_max_rows)
        if (cache := _mcp.image_cache) is not None:
            img_bytes_evicted = cache.evict_if_over_quota()
        if (ledger := _mcp.delivery_ledger) is not None:
            deliveries_deleted = ledger.prune_delivery_ledger(retention_sec=retention_sec, now=now)['deliveries']
        if msg_deleted or img_bytes_evicted or deliveries_deleted:
            logger.info(f"[storage-vacuum] messages_deleted={msg_deleted} image_bytes_evicted={img_bytes_evicted} "
                        f"deliveries_deleted={deliveries_deleted}")
