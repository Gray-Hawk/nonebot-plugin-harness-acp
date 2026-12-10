"""Import the candidate plugin for unit-level tests (no gateway, no process-wide state).

The runtime tests have the plugin loaded by Hermes' own loader as ``hermes_plugins.*``.
These helpers load the same files under a private name so a unit test can exercise the
registry/barrier objects without starting a gateway; they never touch the loaded instance.
"""
import importlib
import importlib.util
import pathlib
import sys

PLUGIN = pathlib.Path(__file__).resolve().parents[1]
NAME = 'acp_dialect_under_test'
_loaded = {}


def package():
    if NAME not in _loaded:
        spec = importlib.util.spec_from_file_location(
            NAME, PLUGIN / '__init__.py', submodule_search_locations=[str(PLUGIN)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[NAME] = module
        spec.loader.exec_module(module)
        _loaded[NAME] = module
    return _loaded[NAME]


def module(name):
    package()
    key = f'{NAME}.{name}'
    if key not in _loaded:
        _loaded[key] = importlib.import_module(key)
    return _loaded[key]


def insertion():
    return module('insertion')


def standard():
    return module('standard')
