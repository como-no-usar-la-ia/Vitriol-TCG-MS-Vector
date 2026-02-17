"""NATS client with connection management and JetStream."""

import logging

from mtcg_nats_common import BaseNatsService, NatsServiceManager

from vector_service.config import get_settings

logger = logging.getLogger(__name__)


class NatsService(BaseNatsService):
    """NATS service with JetStream for Vector Indexer Service."""

    MAX_RECONNECT_ATTEMPTS = None

    def __init__(self, max_reconnect_attempts: int | None = None) -> None:
        settings = get_settings()
        super().__init__(
            nats_url=settings.nats_url,
            nats_client_id=settings.nats_client_id,
            service_name="vector",
            max_reconnect_attempts=max_reconnect_attempts or self.MAX_RECONNECT_ATTEMPTS,
            reconnect_wait_seconds=settings.nats_reconnect_wait_seconds,
        )


_global_manager: NatsServiceManager | None = None


async def get_nats_service() -> NatsService:
    """Get NATS service from global manager."""
    global _global_manager
    if _global_manager is None:
        _global_manager = NatsServiceManager(service_factory=NatsService)
    return await _global_manager.get_service()


async def close_nats_service() -> None:
    """Close global NATS service."""
    global _global_manager
    if _global_manager is not None:
        await _global_manager.close()
        _global_manager = None


__all__ = ["NatsService", "get_nats_service", "close_nats_service"]
