"""Explicit adapter names; importing this table never imports an implementation."""
from importlib import import_module

from types import ModuleType

from .rpc import ACPError

_ADAPTERS = {
    'v1_stdio': '.adapters.v1_stdio',

}


class AdapterUnavailable(ACPError):
    """An opted-in adapter is not installed or cannot be loaded."""


def load_adapter(name: str) -> ModuleType:
    try:
        path = _ADAPTERS[name]
    except KeyError:
        raise AdapterUnavailable(f'ACP adapter {name!r} is not registered') from None
    try:
        return import_module(path, __package__)
    except ImportError:
        raise AdapterUnavailable(f'ACP adapter {name!r} is unavailable') from None
