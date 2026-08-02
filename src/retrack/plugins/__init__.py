"""Plugins: host your VST3s, and extend RETRACK itself in Python."""

from retrack.plugins.host import (
    LoadedPlugin,
    NativePluginLoader,
    PluginHost,
    PluginParameter,
    RetrackPlugin,
)
from retrack.plugins.scanner import (
    PLUGIN_SUFFIXES,
    PluginRegistry,
    ScannedPlugin,
    default_scan_paths,
    probe_plugin,
)

__all__ = [
    "PLUGIN_SUFFIXES",
    "LoadedPlugin",
    "NativePluginLoader",
    "PluginHost",
    "PluginParameter",
    "PluginRegistry",
    "RetrackPlugin",
    "ScannedPlugin",
    "default_scan_paths",
    "probe_plugin",
]
