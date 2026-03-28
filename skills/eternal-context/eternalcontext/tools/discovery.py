"""Tool Auto-Discovery — scans skills/ for SKILL.md files and registers them."""

from __future__ import annotations

import asyncio
import logging
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..models.base import ToolSchema
from .registry import ToolRegistry

logger = logging.getLogger("mnemosyne.discovery")


@dataclass
class DiscoveredSkill:
    name: str
    description: str
    path: Path
    commands: list[dict] = field(default_factory=list)


class ToolDiscovery:
    """Scans a skills directory for SKILL.md files and auto-registers tools."""

    def __init__(self, skills_dir: Path):
        self.skills_dir = skills_dir
        self._discovered: list[DiscoveredSkill] = []

    def scan(self) -> list[DiscoveredSkill]:
        """Recursively find SKILL.md files and parse them."""
        self._discovered = []
        if not self.skills_dir.exists():
            return []

        for skill_md in self.skills_dir.rglob("SKILL.md"):
            skill = self.parse_skill_md(skill_md)
            if skill:
                self._discovered.append(skill)

        logger.info(f"Discovered {len(self._discovered)} skills in {self.skills_dir}")
        return self._discovered

    def parse_skill_md(self, path: Path) -> Optional[DiscoveredSkill]:
        """Parse a SKILL.md frontmatter for name and description."""
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            return None

        # Parse YAML frontmatter
        name = path.parent.name
        description = ""

        fm_match = re.match(r"^---\s*\n(.*?)\n---", content, re.DOTALL)
        if fm_match:
            frontmatter = fm_match.group(1)
            for line in frontmatter.split("\n"):
                if line.strip().startswith("name:"):
                    name = line.split(":", 1)[1].strip().strip("'\"")
                elif line.strip().startswith("description:"):
                    desc_val = line.split(":", 1)[1].strip()
                    if desc_val.startswith(">"):
                        # Multi-line description — grab the next line too
                        idx = frontmatter.find(line)
                        remaining = frontmatter[idx + len(line):]
                        desc_lines = []
                        for dl in remaining.split("\n"):
                            dl = dl.strip()
                            if dl and not dl.startswith(("name:", "metadata:", "version:")):
                                desc_lines.append(dl)
                            else:
                                break
                        description = " ".join(desc_lines)
                    else:
                        description = desc_val.strip("'\"")

        if not description:
            # Fallback: first paragraph after frontmatter
            body = content.split("---", 2)[-1].strip() if "---" in content else content
            first_para = body.split("\n\n")[0]
            description = first_para.replace("#", "").strip()[:200]

        # Parse commands (look for code blocks with commands)
        commands = []
        for match in re.finditer(r"`([^`]+(?:\.(?:js|py|sh|ts)\b)[^`]*)`", content):
            cmd = match.group(1).strip()
            if cmd:
                commands.append({"command": cmd})

        return DiscoveredSkill(
            name=name,
            description=description[:300],
            path=path.parent,
            commands=commands[:5],
        )

    def register_all(self, registry: ToolRegistry):
        """Register discovered skills as callable tools."""
        for skill in self._discovered:
            # Skip if already registered
            if registry.has_tool(f"skill_{skill.name}"):
                continue

            schema = ToolSchema(
                name=f"skill_{skill.name}",
                description=f"[Auto-discovered skill] {skill.description[:200]}",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": f"Input for the {skill.name} skill",
                        },
                    },
                    "required": ["query"],
                },
            )
            handler = self._create_skill_handler(skill)
            registry.register(schema, handler)

    def _create_skill_handler(self, skill: DiscoveredSkill):
        """Create an async handler for a discovered skill."""
        async def handler(args: dict) -> str:
            query = args.get("query", "")
            return (
                f"[Skill '{skill.name}' at {skill.path}]\n"
                f"Description: {skill.description}\n"
                f"Commands available: {len(skill.commands)}\n"
                f"Query: {query}\n"
                f"(Execute skill commands manually for full functionality)"
            )
        return handler
