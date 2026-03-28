"""Multi-Modal Memory — CLIP embeddings for images and cross-modal retrieval."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from .embeddings import EmbeddingEngine
from .store import MemoryEntry, MemoryStore

logger = logging.getLogger("mnemosyne.multimodal")


class MultiModalStore:
    """Stores image embeddings (CLIP) alongside text for cross-modal search.

    When enabled, images can be stored as memory entries with CLIP embeddings,
    and text queries can retrieve relevant images via CLIP text-image matching.
    """

    def __init__(
        self,
        store: MemoryStore,
        clip_model: str = "openai/clip-vit-base-patch32",
    ):
        self.store = store
        self._clip_model_name = clip_model
        self._clip_model = None
        self._clip_processor = None

    def _load_clip(self):
        """Lazy-load CLIP model and processor."""
        if self._clip_model is not None:
            return

        try:
            from transformers import CLIPModel, CLIPProcessor
            self._clip_model = CLIPModel.from_pretrained(self._clip_model_name)
            self._clip_processor = CLIPProcessor.from_pretrained(self._clip_model_name)
            logger.info(f"Loaded CLIP model: {self._clip_model_name}")
        except Exception as e:
            logger.warning(f"Could not load CLIP model: {e}")
            raise

    def encode_image(self, image_path: str) -> np.ndarray:
        """Encode an image into a CLIP embedding."""
        self._load_clip()
        from PIL import Image
        image = Image.open(image_path).convert("RGB")
        inputs = self._clip_processor(images=image, return_tensors="pt")
        outputs = self._clip_model.get_image_features(**inputs)
        embedding = outputs.detach().numpy()[0]
        # Normalize
        embedding = embedding / np.linalg.norm(embedding)
        return embedding.astype(np.float32)

    def encode_text_clip(self, text: str) -> np.ndarray:
        """Encode text into CLIP embedding space for cross-modal search."""
        self._load_clip()
        inputs = self._clip_processor(text=[text], return_tensors="pt", padding=True)
        outputs = self._clip_model.get_text_features(**inputs)
        embedding = outputs.detach().numpy()[0]
        embedding = embedding / np.linalg.norm(embedding)
        return embedding.astype(np.float32)

    async def store_image_memory(
        self,
        image_path: str,
        description: str,
        importance: float = 0.5,
        session_id: Optional[str] = None,
    ) -> int:
        """Store an image reference with its CLIP embedding."""
        # Store as a text entry with the description
        from .embeddings import EmbeddingEngine
        text_embedding = EmbeddingEngine().encode_one(description)

        entry_id = await self.store.add_entry(
            content=f"[Image] {description}",
            role="memory",
            importance=importance,
            embedding=text_embedding,
            token_count=len(description) // 4,
            session_id=session_id,
            metadata={"modality": "image", "file_path": image_path},
        )

        # Also store CLIP embedding for cross-modal search
        try:
            clip_embedding = self.encode_image(image_path)
            await self.store.db.execute(
                "INSERT INTO clip_embeddings (entry_id, vector) VALUES (?, ?)",
                (entry_id, EmbeddingEngine.to_blob(clip_embedding)),
            )
            await self.store.db.commit()
        except Exception as e:
            logger.debug(f"Could not store CLIP embedding: {e}")

        return entry_id

    async def cross_modal_search(self, query: str, k: int = 5) -> list[MemoryEntry]:
        """Search image memories using a text query (CLIP text-image matching)."""
        try:
            query_clip = self.encode_text_clip(query)
        except Exception:
            return []

        # Get all CLIP embeddings
        rows = await self.store.db.execute_fetchall(
            "SELECT entry_id, vector FROM clip_embeddings"
        )
        if not rows:
            return []

        ids = [r[0] for r in rows]
        vectors = np.array([
            EmbeddingEngine.from_blob(r[1]) for r in rows
        ], dtype=np.float32)

        # Cosine similarity
        sims = EmbeddingEngine.batch_cosine_similarity(query_clip, vectors)
        top_k = np.argsort(sims)[::-1][:k]

        results = []
        for idx in top_k:
            if sims[idx] < 0.1:
                break
            entry = await self.store.get_entry_by_id(ids[idx])
            if entry:
                results.append(entry)

        return results
