"""Built-in Obsidian vault tools -- sync, export, import, search."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...models.base import ToolSchema

if TYPE_CHECKING:
    from ...agent import MnemosyneAgent


# ---------------------------------------------------------------------------
# Tool Schemas
# ---------------------------------------------------------------------------

SYNC_OBSIDIAN_SCHEMA = ToolSchema(
    name="sync_obsidian",
    description=(
        "Run a full bidirectional sync between Mnemosyne memory and the Obsidian vault. "
        "Exports knowledge graph, goals, identity, daily notes, mood journal, and memory index. "
        "Imports files from the Mnemosyne/Inbox folder and tagged notes."
    ),
    parameters={
        "type": "object",
        "properties": {},
    },
)

EXPORT_TO_OBSIDIAN_SCHEMA = ToolSchema(
    name="export_to_obsidian",
    description=(
        "Export specific memories matching a query to the Obsidian vault. "
        "Creates a markdown file in the Mnemosyne folder with the matching results."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query to find memories to export",
            },
        },
        "required": ["query"],
    },
)

IMPORT_FROM_OBSIDIAN_SCHEMA = ToolSchema(
    name="import_from_obsidian",
    description=(
        "Import a specific file from the Obsidian vault into Mnemosyne memory. "
        "The file is read, chunked, embedded, and stored as tier 2 memory entries."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": (
                    "Path to the markdown file to import, relative to the vault root "
                    "or an absolute path"
                ),
            },
        },
        "required": ["path"],
    },
)

SEARCH_VAULT_SCHEMA = ToolSchema(
    name="search_vault",
    description=(
        "Search the Obsidian vault for notes containing the query text. "
        "Returns matching file names and snippets."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Text to search for in vault notes",
            },
        },
        "required": ["query"],
    },
)

TOOL_SCHEMAS = [
    SYNC_OBSIDIAN_SCHEMA,
    EXPORT_TO_OBSIDIAN_SCHEMA,
    IMPORT_FROM_OBSIDIAN_SCHEMA,
    SEARCH_VAULT_SCHEMA,
]


# ---------------------------------------------------------------------------
# Handler factory
# ---------------------------------------------------------------------------

def create_obsidian_handlers(agent: MnemosyneAgent) -> list[tuple[ToolSchema, callable]]:
    """Create Obsidian tool handlers bound to the agent instance.

    Returns a list of (schema, handler) pairs ready for registration.
    The agent must have ``obsidian_sync`` initialised; if it is ``None``
    every handler returns an error message instead of raising.
    """

    def _get_sync():
        """Return the ObsidianSync instance or None."""
        return getattr(agent, "obsidian_sync", None)

    async def sync_obsidian(args: dict) -> str:
        sync = _get_sync()
        if sync is None:
            return "Obsidian sync is not enabled. Set obsidian.enabled=true and configure vault_path."
        result = await sync.full_sync()
        return f"Obsidian sync complete: {result}"

    async def export_to_obsidian(args: dict) -> str:
        query = args.get("query", "")
        if not query:
            return "Error: no query provided."
        sync = _get_sync()
        if sync is None:
            return "Obsidian sync is not enabled."

        # Run a memory search
        query_embedding = agent.embeddings.encode_one(query)
        results = await agent.retriever.retrieve(query, query_embedding, k=10)
        if not results:
            return "No matching memories found to export."

        export_data = [
            {
                "content": r.entry.content,
                "score": r.score,
                "source": r.source,
            }
            for r in results
        ]
        count = await sync.export_query_results(query, export_data)
        return f"Exported {len(export_data)} memories for query '{query}' to Obsidian vault."

    async def import_from_obsidian(args: dict) -> str:
        path_str = args.get("path", "")
        if not path_str:
            return "Error: no path provided."
        sync = _get_sync()
        if sync is None:
            return "Obsidian sync is not enabled."

        from pathlib import Path
        path = Path(path_str)
        # If relative, resolve against vault root
        if not path.is_absolute():
            path = sync.vault_path / path

        if not path.exists():
            return f"File not found: {path}"
        if path.suffix.lower() != ".md":
            return "Only .md files can be imported."

        success = await sync.import_file(path)
        if success:
            return f"Successfully imported {path.name} into Mnemosyne memory."
        return f"Import of {path.name} failed or produced no content."

    async def search_vault(args: dict) -> str:
        query = args.get("query", "")
        if not query:
            return "Error: no query provided."
        sync = _get_sync()
        if sync is None:
            return "Obsidian sync is not enabled."

        results = await sync.search_vault(query)
        if not results:
            return f"No vault notes found matching '{query}'."

        lines = [f"Found {len(results)} notes matching '{query}':"]
        for r in results:
            lines.append(f"  {r['path']}")
            if r.get("snippet"):
                lines.append(f"    ...{r['snippet'][:120]}...")
        return "\n".join(lines)

    return [
        (SYNC_OBSIDIAN_SCHEMA, sync_obsidian),
        (EXPORT_TO_OBSIDIAN_SCHEMA, export_to_obsidian),
        (IMPORT_FROM_OBSIDIAN_SCHEMA, import_from_obsidian),
        (SEARCH_VAULT_SCHEMA, search_vault),
    ]
