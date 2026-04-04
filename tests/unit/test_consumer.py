"""Tests para NATS consumer — _process_message."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from vector_service.nats.consumer import CatalogResolvedConsumer

# get_db_session se importa al top-level del consumer, hay que patchear
# la referencia local: vector_service.nats.consumer.get_db_session
# VectorIndexer y get_provider se importan localmente en _process_message,
# así que se patchean en su módulo de origen.


def _make_msg(data: dict):
    """Crear mock de mensaje NATS."""
    msg = MagicMock()
    msg.data = json.dumps(data).encode()
    msg.ack = AsyncMock()
    msg.nak = AsyncMock()
    return msg


def _make_consumer():
    """Crear consumer sin JetStream real."""
    js = MagicMock()
    consumer = CatalogResolvedConsumer(js=js)
    consumer._game_registry = {MagicMock(): "mtg"}
    return consumer


def _mock_db_session():
    """Crear mock de get_db_session que devuelve una sesión mock."""
    mock_session = AsyncMock()
    mock_ctx = AsyncMock()
    mock_ctx.__aenter__ = AsyncMock(return_value=mock_session)
    mock_ctx.__aexit__ = AsyncMock(return_value=False)
    mock_fn = MagicMock(return_value=mock_ctx)
    return mock_fn


class TestProcessMessage:
    """Tests para CatalogResolvedConsumer._process_message."""

    @pytest.mark.asyncio
    async def test_valid_message_acks(self):
        """Mensaje válido se procesa y se hace ack."""
        consumer = _make_consumer()
        msg = _make_msg({
            "payload": {
                "card": {"catalog_item_id": "00000000-0000-0000-0000-000000000001"}
            }
        })

        with (
            patch("vector_service.nats.consumer.get_db_session", _mock_db_session()),
            patch("vector_service.services.indexer.VectorIndexer") as mock_cls,
            patch("vector_service.main.get_provider"),
            patch("vector_service.config.get_settings"),
        ):
            mock_indexer = AsyncMock()
            mock_indexer.index_card = AsyncMock(return_value={"created": 1, "updated": 0})
            mock_cls.return_value = mock_indexer

            await consumer._process_message(msg)

        msg.ack.assert_called_once()
        assert consumer._messages_processed == 1

    @pytest.mark.asyncio
    async def test_legacy_catalog_card_id_fallback(self):
        """Si no hay catalog_item_id, usa catalog_card_id (legacy)."""
        consumer = _make_consumer()
        msg = _make_msg({
            "payload": {
                "card": {"catalog_card_id": "00000000-0000-0000-0000-000000000002"}
            }
        })

        with (
            patch("vector_service.nats.consumer.get_db_session", _mock_db_session()),
            patch("vector_service.services.indexer.VectorIndexer") as mock_cls,
            patch("vector_service.main.get_provider"),
            patch("vector_service.config.get_settings"),
        ):
            mock_indexer = AsyncMock()
            mock_indexer.index_card = AsyncMock(return_value={"created": 1, "updated": 0})
            mock_cls.return_value = mock_indexer

            await consumer._process_message(msg)

        msg.ack.assert_called_once()
        assert consumer._messages_processed == 1

    @pytest.mark.asyncio
    async def test_missing_id_acks_and_skips(self):
        """Sin catalog_item_id ni catalog_card_id → ack y skip."""
        consumer = _make_consumer()
        msg = _make_msg({"payload": {"card": {}}})

        await consumer._process_message(msg)

        msg.ack.assert_called_once()
        assert consumer._messages_processed == 0

    @pytest.mark.asyncio
    async def test_invalid_uuid_acks_and_counts_failure(self):
        """UUID inválido → ValueError → ack para evitar retry loop."""
        consumer = _make_consumer()
        msg = _make_msg({
            "payload": {"card": {"catalog_item_id": "not-a-uuid"}}
        })

        await consumer._process_message(msg)

        msg.ack.assert_called_once()
        assert consumer._messages_failed == 1
        assert consumer._messages_processed == 0

    @pytest.mark.asyncio
    async def test_generic_exception_naks_with_delay(self):
        """Excepción genérica → nak con delay para reintento."""
        consumer = _make_consumer()
        msg = _make_msg({
            "payload": {
                "card": {"catalog_item_id": "00000000-0000-0000-0000-000000000003"}
            }
        })

        mock_ctx = AsyncMock()
        mock_ctx.__aenter__ = AsyncMock(side_effect=RuntimeError("DB down"))
        mock_ctx.__aexit__ = AsyncMock(return_value=False)
        mock_fn = MagicMock(return_value=mock_ctx)

        with patch("vector_service.nats.consumer.get_db_session", mock_fn):
            await consumer._process_message(msg)

        msg.nak.assert_called_once_with(delay=5)
        msg.ack.assert_not_called()
        assert consumer._messages_failed == 1

    @pytest.mark.asyncio
    async def test_malformed_json_acks_and_counts_failure(self):
        """JSON inválido → ValueError → ack + failure counter."""
        consumer = _make_consumer()
        msg = MagicMock()
        msg.data = b"not valid json{{{"
        msg.ack = AsyncMock()
        msg.nak = AsyncMock()

        await consumer._process_message(msg)

        msg.ack.assert_called_once()
        assert consumer._messages_failed == 1

    @pytest.mark.asyncio
    async def test_stop_sets_running_false(self):
        """stop() pone _running en False."""
        js = MagicMock()
        consumer = CatalogResolvedConsumer(js=js)
        consumer._running = True
        consumer._subscription = None
        await consumer.stop()
        assert consumer._running is False
