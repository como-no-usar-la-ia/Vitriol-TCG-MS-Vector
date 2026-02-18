"""BGE-M3 local embedding provider using sentence-transformers."""

import asyncio
import logging
from functools import partial

from vector_service.embeddings.base import EmbeddingProvider

logger = logging.getLogger(__name__)


class BGEM3Provider(EmbeddingProvider):
    """Local BGE-M3 embedding provider.

    Uses sentence-transformers to run BAAI/bge-m3 locally.
    Produces 1024-dimensional dense embeddings.
    """

    def __init__(self, model_name: str = "BAAI/bge-m3", cache_dir: str | None = None):
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._model = None

    def _load_model(self):
        if self._model is None:
            logger.info("Loading BGE-M3 model...", extra={"model": self._model_name})
            from sentence_transformers import SentenceTransformer

            kwargs = {"trust_remote_code": True}
            if self._cache_dir:
                kwargs["cache_folder"] = self._cache_dir

            self._model = SentenceTransformer(self._model_name, **kwargs)
            logger.info(
                "BGE-M3 model loaded",
                extra={
                    "model": self._model_name,
                    "dimensions": self._model.get_sentence_embedding_dimension(),
                },
            )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed documents with E5 'passage: ' prefix."""
        self._load_model()
        prefixed = [f"passage: {t}" for t in texts]
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None, partial(self._model.encode, prefixed, normalize_embeddings=True)
        )
        return [emb.tolist() for emb in embeddings]

    async def embed_single(self, text: str) -> list[float]:
        """Embed a search query with E5 'query: ' prefix."""
        self._load_model()
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None,
            partial(
                self._model.encode, [f"query: {text}"], normalize_embeddings=True
            ),
        )
        return embeddings[0].tolist()

    def get_dimensions(self) -> int:
        return 1024

    def get_model_name(self) -> str:
        return self._model_name
