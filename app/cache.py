from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Mapping

from redis.asyncio import Redis

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class PredictionCache:
    """Redis-backed score cache for recurring applicant or transaction profiles."""

    client: Redis | None
    ttl_seconds: int = 300
    key_prefix: str = "credit-risk-score"

    @classmethod
    def from_env(cls) -> "PredictionCache":
        redis_url = os.getenv("REDIS_URL")
        ttl_seconds = int(os.getenv("PREDICTION_CACHE_TTL_SECONDS", "300"))
        if not redis_url:
            LOGGER.info("redis_cache_disabled")
            return cls(client=None, ttl_seconds=ttl_seconds)

        client = Redis.from_url(redis_url, encoding="utf-8", decode_responses=True)
        return cls(client=client, ttl_seconds=ttl_seconds)

    async def get(self, profile: Mapping[str, Any]) -> dict[str, Any] | None:
        if self.client is None:
            return None

        key = self.cache_key(profile)
        try:
            payload = await self.client.get(key)
        except Exception:
            LOGGER.exception("redis_cache_get_failed", extra={"key": key})
            return None

        if payload is None:
            return None

        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            LOGGER.warning("redis_cache_payload_invalid", extra={"key": key})
            return None

        if not isinstance(parsed, dict):
            LOGGER.warning("redis_cache_payload_wrong_type", extra={"key": key})
            return None
        return parsed

    async def set(self, profile: Mapping[str, Any], score: Mapping[str, Any]) -> None:
        if self.client is None:
            return

        key = self.cache_key(profile)
        try:
            await self.client.set(key, json.dumps(score, sort_keys=True), ex=self.ttl_seconds)
        except Exception:
            LOGGER.exception("redis_cache_set_failed", extra={"key": key})

    async def close(self) -> None:
        if self.client is not None:
            await self.client.aclose()

    def cache_key(self, profile: Mapping[str, Any]) -> str:
        canonical = json.dumps(profile, sort_keys=True, separators=(",", ":"), default=str)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return f"{self.key_prefix}:{digest}"
