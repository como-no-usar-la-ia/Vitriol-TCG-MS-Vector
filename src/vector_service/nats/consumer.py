"""NATS JetStream consumer for evt.catalog.resolved.v1."""

import asyncio
import json
import logging
from datetime import datetime, timezone
from uuid import UUID

from nats.js import JetStreamContext
from nats.js.api import ConsumerConfig, AckPolicy, DeliverPolicy

from vector_service.config import get_settings
from vector_service.database import get_db_session

logger = logging.getLogger(__name__)

SUBJECT = "evt.catalog.resolved.v1"
STREAM = "S_EVT"
CONSUMER_NAME = "vector-indexer-consumer"


class CatalogResolvedConsumer:
    """JetStream consumer that indexes catalog items as they are resolved."""

    def __init__(
        self,
        js: JetStreamContext,
        consumer_name: str = CONSUMER_NAME,
    ) -> None:
        self._js = js
        self._consumer_name = consumer_name
        self._subscription = None
        self._running = False
        self._messages_processed = 0
        self._messages_failed = 0
        self._game_registry: dict = {}

    async def start(self) -> None:
        """Start the consumer."""
        settings = get_settings()

        config = ConsumerConfig(
            durable_name=self._consumer_name,
            filter_subject=SUBJECT,
            ack_policy=AckPolicy.EXPLICIT,
            max_deliver=settings.nats_max_deliver,
            ack_wait=settings.nats_ack_wait_seconds,
            deliver_policy=DeliverPolicy.ALL,
        )

        self._subscription = await self._js.pull_subscribe(
            subject=SUBJECT,
            durable=self._consumer_name,
            stream=STREAM,
            config=config,
        )

        # Cargar registry de juegos una vez al inicio para el dispatch del builder
        from sqlalchemy import select as sa_select
        from vector_service.db.models import Game
        async with get_db_session() as session:
            result = await session.execute(sa_select(Game))
            games = result.scalars().all()
            self._game_registry = {g.id: g.code for g in games}
        logger.info(f"Game registry loaded: {len(self._game_registry)} games")

        self._running = True
        logger.info(f"Consumer started for {SUBJECT} (stream: {STREAM})")

        while self._running:
            try:
                messages = await self._subscription.fetch(
                    batch=settings.consumer_fetch_size,
                    timeout=settings.consumer_timeout_ms / 1000.0,
                )
                if not self._running:
                    break
                for msg in messages:
                    if not self._running:
                        break
                    await self._process_message(msg)
                if not messages:
                    await asyncio.sleep(0.1)
                else:
                    await asyncio.sleep(0.05)
            except asyncio.TimeoutError:
                if not self._running:
                    break
                await asyncio.sleep(0.1)
                continue
            except Exception as e:
                logger.exception(f"Error fetching messages: {e}")
                if not self._running:
                    break
                await asyncio.sleep(1)

    async def stop(self) -> None:
        """Stop the consumer."""
        self._running = False
        if self._subscription:
            try:
                await self._subscription.unsubscribe()
            except Exception as e:
                logger.warning(f"Error unsubscribing: {e}")
        logger.info(
            "Consumer stopped",
            extra={
                "messages_processed": self._messages_processed,
                "messages_failed": self._messages_failed,
            },
        )

    async def _process_message(self, msg) -> None:
        """Process a single catalog resolved event."""
        try:
            envelope = json.loads(msg.data)
            payload = envelope.get("payload", {})
            card = payload.get("card", {})

            # Use catalog_item_id (new field) with fallback to catalog_card_id (legacy)
            catalog_item_id = card.get("catalog_item_id") or card.get("catalog_card_id")

            if not catalog_item_id:
                logger.warning("Message missing catalog_item_id, skipping")
                await msg.ack()
                return

            card_uuid = UUID(catalog_item_id)
            correlation_id = envelope.get("correlation_id", "unknown")

            logger.info(
                "Processing catalog resolved event",
                extra={
                    "catalog_item_id": catalog_item_id,
                    "correlation_id": correlation_id,
                },
            )

            async with get_db_session() as session:
                from vector_service.services.indexer import VectorIndexer
                from vector_service.main import get_provider

                provider = get_provider()
                settings = get_settings()

                indexer = VectorIndexer(
                    provider=provider,
                    game_registry=self._game_registry,
                    batch_size=1,
                    db_batch_size=settings.index_db_batch_size,
                )

                stats = await indexer.index_card(session, card_uuid)
                await session.commit()

            await msg.ack()
            self._messages_processed += 1
            logger.info(
                "Card indexed successfully",
                extra={
                    "catalog_item_id": catalog_item_id,
                    "stats": stats,
                    "correlation_id": correlation_id,
                },
            )

        except ValueError as e:
            # Bad data (invalid UUID, card not found) - ack to avoid retry loop
            logger.warning(f"Skipping message due to value error: {e}")
            await msg.ack()
            self._messages_failed += 1

        except Exception as e:
            self._messages_failed += 1
            logger.exception(f"Error processing message: {e}")
            await msg.nak(delay=5)
