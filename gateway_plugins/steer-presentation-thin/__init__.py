"""Install the native turn generation and persistence guards."""
from __future__ import annotations

import logging

from . import patches

logger = logging.getLogger(__name__)


def register(ctx):
    logger.info("Native turn guards: %s", patches.install().describe())

    def wire(native, adapter):
        # Recheck the same guards on connect without stacking wrappers.
        logger.info("Native turn guards at api_server connect: %s", patches.install().describe())

    ctx.register_platform_handler("api_server", wire)
