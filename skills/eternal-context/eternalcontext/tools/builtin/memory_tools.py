"""Built-in memory tools — recall, remember, forget."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...models.base import ToolSchema

if TYPE_CHECKING:
    from ...agent import EternalContextAgent


RECALL_SCHEMA = ToolSchema(
    name="recall",
    description="Search your memory for relevant information about a topic or question.",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "What to search for in memory",
            },
        },
        "required": ["query"],
    },
)

REMEMBER_SCHEMA = ToolSchema(
    name="remember",
    description="Store an important fact or piece of information in long-term memory.",
    parameters={
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "The information to remember",
            },
            "importance": {
                "type": "number",
                "description": "How important this is (0.0-1.0). Default 0.7",
            },
        },
        "required": ["text"],
    },
)

FORGET_SCHEMA = ToolSchema(
    name="forget",
    description="Remove specific information from memory.",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "What to forget / remove from memory",
            },
        },
        "required": ["query"],
    },
)


def create_memory_handlers(agent: EternalContextAgent) -> list[tuple[ToolSchema, callable]]:
    """Create memory tool handlers bound to the agent instance."""

    async def recall(args: dict) -> str:
        query = args.get("query", "")
        if not query:
            return "Error: No query provided."
        query_embedding = agent.embeddings.encode_one(query)
        results = await agent.retriever.retrieve(query, query_embedding, k=5)
        if not results:
            return "No relevant memories found."
        lines = []
        for r in results:
            lines.append(f"[{r.source}, score={r.score:.2f}] {r.entry.content[:300]}")
        return "\n".join(lines)

    async def remember(args: dict) -> str:
        text = args.get("text", "")
        importance = float(args.get("importance", 0.7))
        if not text:
            return "Error: No text to remember."
        embedding = agent.embeddings.encode_one(text)
        token_count = agent.embeddings.estimate_tokens(text)
        entry_id = await agent.store.add_entry(
            content=text,
            role="memory",
            importance=importance,
            embedding=embedding,
            token_count=token_count,
            session_id=agent.session_id,
        )
        return f"Remembered (entry #{entry_id}, importance={importance:.1f})."

    async def forget(args: dict) -> str:
        query = args.get("query", "")
        if not query:
            return "Error: No query provided."
        query_embedding = agent.embeddings.encode_one(query)
        results = await agent.retriever.retrieve(query, query_embedding, k=3)
        if not results:
            return "No matching memories found to forget."
        ids_to_delete = [r.entry.id for r in results if r.entry.id > 0]
        if ids_to_delete:
            await agent.store.delete_entries(ids_to_delete)
            return f"Forgot {len(ids_to_delete)} memory entries."
        return "No deletable entries found."

    return [
        (RECALL_SCHEMA, recall),
        (REMEMBER_SCHEMA, remember),
        (FORGET_SCHEMA, forget),
    ]
