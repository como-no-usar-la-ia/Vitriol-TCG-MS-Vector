"""GLM/Zhipu API embedding provider."""

import logging

import httpx

from vector_service.embeddings.base import EmbeddingProvider

logger = logging.getLogger(__name__)


class GLMProvider(EmbeddingProvider):
    """GLM/Zhipu cloud embedding provider.

    Uses the GLM embedding API for generating embeddings.
    """

    def __init__(
        self,
        api_key: str,
        api_url: str = "https://open.bigmodel.cn/api/paas/v4/embeddings",
        model_name: str = "embedding-3",
        dimensions: int = 1024,
    ):
        self._api_key = api_key
        self._api_url = api_url
        self._model_name = model_name
        self._dimensions = dimensions
        self._client = httpx.AsyncClient(timeout=60.0)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        results = []
        # GLM API may not support batch, process one at a time
        for text in texts:
            emb = await self.embed_single(text)
            results.append(emb)
        return results

    async def embed_single(self, text: str) -> list[float]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self._model_name,
            "input": text,
            "dimensions": self._dimensions,
        }

        response = await self._client.post(self._api_url, json=payload, headers=headers)
        response.raise_for_status()

        data = response.json()
        return data["data"][0]["embedding"]

    def get_dimensions(self) -> int:
        return self._dimensions

    def get_model_name(self) -> str:
        return f"glm/{self._model_name}"

    async def close(self) -> None:
        await self._client.aclose()
