"""Plugin System -- load user-extensible tools from a plugins directory."""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path
from typing import Optional

from .models.base import ToolSchema
from .tools.registry import ToolRegistry

logger = logging.getLogger("mnemosyne.plugins")


class PluginManager:
    """Discovers and loads plugins from a directory.

    Plugins are Python files in the plugins/ directory that export:
      - TOOL_SCHEMA: ToolSchema instance
      - handler(args: dict) -> str: async function

    Example plugin (plugins/calculator.py):
        from eternalcontext.models.base import ToolSchema

        TOOL_SCHEMA = ToolSchema(
            name="calculator",
            description="Evaluate a math expression",
            parameters={
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        )

        async def handler(args: dict) -> str:
            try:
                result = eval(args["expression"], {"__builtins__": {}}, {})
                return str(result)
            except Exception as e:
                return f"Error: {e}"
    """

    def __init__(self, plugins_dir: Path):
        self.plugins_dir = plugins_dir
        self.loaded: dict[str, dict] = {}

    def discover_and_load(self, registry: ToolRegistry) -> int:
        """Discover and load all plugins. Returns count loaded."""
        if not self.plugins_dir.exists():
            return 0

        count = 0
        for plugin_file in sorted(self.plugins_dir.glob("*.py")):
            if plugin_file.name.startswith("_"):
                continue
            try:
                loaded = self._load_plugin(plugin_file, registry)
                if loaded:
                    count += 1
            except Exception as e:
                logger.warning(f"Failed to load plugin {plugin_file.name}: {e}")

        if count > 0:
            logger.info(f"Loaded {count} plugins from {self.plugins_dir}")
        return count

    def _load_plugin(self, path: Path, registry: ToolRegistry) -> bool:
        """Load a single plugin file."""
        module_name = f"mnemosyne_plugin_{path.stem}"

        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            return False

        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)

        # Look for TOOL_SCHEMA and handler
        schema = getattr(module, "TOOL_SCHEMA", None)
        handler = getattr(module, "handler", None)

        if schema is None or handler is None:
            logger.debug(f"Plugin {path.name} missing TOOL_SCHEMA or handler")
            return False

        if not isinstance(schema, ToolSchema):
            logger.debug(f"Plugin {path.name} TOOL_SCHEMA is not a ToolSchema")
            return False

        registry.register(schema, handler)
        self.loaded[schema.name] = {"path": str(path), "schema": schema}
        logger.info(f"Loaded plugin: {schema.name} from {path.name}")
        return True

    def list_plugins(self) -> list[dict]:
        """List loaded plugins."""
        return [
            {"name": name, "path": info["path"], "description": info["schema"].description[:80]}
            for name, info in self.loaded.items()
        ]
