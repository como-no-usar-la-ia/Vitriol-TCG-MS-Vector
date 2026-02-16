"""Tests for embedding providers."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from vector_service.embeddings.base import EmbeddingProvider
from vector_service.embeddings.factory import create_embedding_provider


class TestEmbeddingProviderInterface:
    """Test the abstract interface."""

    def test_cannot_instantiate_abstract(self):
        with pytest.raises(TypeError):
            EmbeddingProvider()


class TestFactory:
    """Test embedding provider factory."""

    @patch("vector_service.embeddings.bge_m3.BGEM3Provider")
    def test_create_bge_m3_provider(self, mock_cls):
        provider = create_embedding_provider(provider_name="bge-m3")
        mock_cls.assert_called_once_with(model_name="BAAI/bge-m3", cache_dir=None)

    @patch("vector_service.embeddings.glm.GLMProvider")
    def test_create_glm_provider(self, mock_cls):
        provider = create_embedding_provider(
            provider_name="glm",
            glm_api_key="test-key",
        )
        mock_cls.assert_called_once()

    def test_create_glm_without_key_raises(self):
        with pytest.raises(ValueError, match="GLM API key is required"):
            create_embedding_provider(provider_name="glm", glm_api_key="")

    def test_unknown_provider_raises(self):
        with pytest.raises(ValueError, match="Unknown embedding provider"):
            create_embedding_provider(provider_name="unknown")

    @patch("vector_service.embeddings.bge_m3.BGEM3Provider")
    def test_create_with_custom_model(self, mock_cls):
        create_embedding_provider(
            provider_name="bge-m3",
            model_name="custom/model",
            cache_dir="/tmp/cache",
        )
        mock_cls.assert_called_once_with(model_name="custom/model", cache_dir="/tmp/cache")
