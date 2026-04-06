"""Tests para embedding providers — GLM y BGE-M3."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


class TestGLMProvider:
    """Tests para GLMProvider (API HTTP)."""

    def test_get_model_name(self):
        """Model name incluye prefijo glm/."""
        from vector_service.embeddings.glm import GLMProvider

        with patch("vector_service.embeddings.glm.httpx.AsyncClient"):
            provider = GLMProvider(api_key="test-key")
        assert provider.get_model_name() == "glm/embedding-3"

    def test_get_dimensions(self):
        """Dimensions devuelve el valor configurado."""
        from vector_service.embeddings.glm import GLMProvider

        with patch("vector_service.embeddings.glm.httpx.AsyncClient"):
            provider = GLMProvider(api_key="test-key", dimensions=512)
        assert provider.get_dimensions() == 512

    @pytest.mark.asyncio
    async def test_embed_single_calls_api(self):
        """embed_single llama a la API y extrae el embedding."""
        import httpx

        from vector_service.embeddings.glm import GLMProvider

        def handler(request):
            return httpx.Response(
                200,
                json={"data": [{"embedding": [0.1, 0.2, 0.3]}]},
            )

        transport = httpx.MockTransport(handler)
        with patch("vector_service.embeddings.glm.httpx.AsyncClient"):
            provider = GLMProvider(api_key="test-key", dimensions=3)
        provider._client = httpx.AsyncClient(transport=transport)

        result = await provider.embed_single("test query")
        assert result == [0.1, 0.2, 0.3]
        await provider.close()

    @pytest.mark.asyncio
    async def test_embed_batch_calls_embed_single(self):
        """embed() procesa textos uno a uno via embed_single."""
        from vector_service.embeddings.glm import GLMProvider

        provider = GLMProvider(api_key="test-key")
        provider.embed_single = AsyncMock(side_effect=[[0.1], [0.2], [0.3]])

        result = await provider.embed(["a", "b", "c"])
        assert result == [[0.1], [0.2], [0.3]]
        assert provider.embed_single.call_count == 3
        await provider.close()

    @pytest.mark.asyncio
    async def test_api_error_raises(self):
        """Error HTTP de la API propaga la excepción."""
        import httpx

        from vector_service.embeddings.glm import GLMProvider

        def handler(request):
            return httpx.Response(401, json={"error": "unauthorized"})

        transport = httpx.MockTransport(handler)
        with patch("vector_service.embeddings.glm.httpx.AsyncClient"):
            provider = GLMProvider(api_key="bad-key")
        provider._client = httpx.AsyncClient(transport=transport)

        with pytest.raises(httpx.HTTPStatusError):
            await provider.embed_single("test")
        await provider.close()

    @pytest.mark.asyncio
    async def test_close_closes_client(self):
        """close() cierra el httpx client."""
        from vector_service.embeddings.glm import GLMProvider

        with patch("vector_service.embeddings.glm.httpx.AsyncClient"):
            provider = GLMProvider(api_key="test-key")
        provider._client = AsyncMock()
        await provider.close()
        provider._client.aclose.assert_called_once()


class TestBGEM3Provider:
    """Tests para BGEM3Provider (local sentence-transformers)."""

    def test_get_dimensions(self):
        """Dimensions siempre es 1024."""
        from vector_service.embeddings.bge_m3 import BGEM3Provider

        provider = BGEM3Provider()
        assert provider.get_dimensions() == 1024

    def test_get_model_name_default(self):
        """Model name por defecto es BAAI/bge-m3."""
        from vector_service.embeddings.bge_m3 import BGEM3Provider

        provider = BGEM3Provider()
        assert provider.get_model_name() == "BAAI/bge-m3"

    def test_get_model_name_custom(self):
        """Model name custom se respeta."""
        from vector_service.embeddings.bge_m3 import BGEM3Provider

        provider = BGEM3Provider(model_name="custom/model-v2")
        assert provider.get_model_name() == "custom/model-v2"

    def test_lazy_model_loading(self):
        """Modelo no se carga en __init__."""
        from vector_service.embeddings.bge_m3 import BGEM3Provider

        provider = BGEM3Provider()
        assert provider._model is None

    @pytest.mark.asyncio
    async def test_embed_adds_passage_prefix(self):
        """embed() agrega prefijo 'passage: ' a documentos."""
        from vector_service.embeddings.bge_m3 import BGEM3Provider

        provider = BGEM3Provider()

        mock_model = MagicMock()
        import numpy as np
        mock_model.encode.return_value = [np.array([0.1] * 1024)]
        provider._model = mock_model

        await provider.embed(["test doc"])

        # Verificar que se llamó con prefijo passage
        call_args = mock_model.encode.call_args[0][0]
        assert call_args == ["passage: test doc"]

    @pytest.mark.asyncio
    async def test_embed_single_adds_query_prefix(self):
        """embed_single() agrega prefijo 'query: ' a búsquedas."""
        from vector_service.embeddings.bge_m3 import BGEM3Provider

        provider = BGEM3Provider()

        mock_model = MagicMock()
        import numpy as np
        mock_model.encode.return_value = [np.array([0.5] * 1024)]
        provider._model = mock_model

        result = await provider.embed_single("search query")

        call_args = mock_model.encode.call_args[0][0]
        assert call_args == ["query: search query"]
        assert len(result) == 1024

    @pytest.mark.asyncio
    async def test_embed_triggers_model_load(self):
        """embed() carga el modelo si no está cargado."""
        from vector_service.embeddings.bge_m3 import BGEM3Provider

        provider = BGEM3Provider()

        with patch.object(provider, "_load_model") as mock_load:
            # _load_model no hará nada si no está cargado, pero verificamos que se llama
            mock_load.side_effect = AttributeError("no model")
            with pytest.raises(AttributeError):
                await provider.embed(["test"])
            mock_load.assert_called_once()
