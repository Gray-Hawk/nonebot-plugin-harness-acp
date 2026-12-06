"""Optional Agent Client Protocol clients for the NoneBot adapter."""
from .contract import HarnessClient
from .registry import load_adapter
from .rpc import ACPDisconnected, ACPError, ACPRequestError, ACPTimeout
from .v2 import V2Client

__all__ = ['ACPDisconnected', 'ACPError', 'ACPRequestError', 'ACPTimeout', 'HarnessClient', 'V2Client']


def __getattr__(name: str):
    if name == 'V1Client':  # Keep the explicit compatibility import lazy.
        return load_adapter('v1_stdio').V1Client
    raise AttributeError(name)
