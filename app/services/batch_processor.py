import asyncio
import logging
from datetime import datetime, timezone

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import async_session_factory
from app.models import Batch, BatchStatus, ImageResult
from app.services.groq_client import GroqClient
from app.services.image_processor import process_single_image

logger = logging.getLogger(__name__)


async def process_batch(batch_id: str, images: list[tuple[str, bytes]]):
    semaphore = asyncio.Semaphore(settings.max_concurrent_groq_calls)
    groq_client = GroqClient()

    async with async_session_factory() as session:
        batch = await session.get(Batch, batch_id)
        if not batch:
            logger.error(f"Batch {batch_id} not found")
            return
        batch.status = BatchStatus.PROCESSING
        await session.commit()

    async def _process_one(filename: str, image_bytes: bytes):
        async with semaphore:
            return await process_single_image(groq_client, image_bytes, filename)

    tasks = [_process_one(name, data) for name, data in images]

    processed = 0
    try:
        for coro in asyncio.as_completed(tasks):
            parcel_results = await coro
            processed += 1

            async with async_session_factory() as session:
                for result in parcel_results:
                    image_result = ImageResult(
                        batch_id=batch_id,
                        filename=result.filename,
                        awb=result.awb,
                        weight=result.weight,
                        dimensions=result.dimensions,
                        status=result.status,
                        confidence=result.confidence,
                        parcel_index=result.parcel_index,
                        error_message=result.error_message,
                        processed_at=result.processed_at,
                    )
                    session.add(image_result)

                batch = await session.get(Batch, batch_id)
                batch.processed_images = processed
                await session.commit()

        async with async_session_factory() as session:
            batch = await session.get(Batch, batch_id)
            batch.status = BatchStatus.COMPLETED
            batch.completed_at = datetime.now(timezone.utc)
            await session.commit()

        logger.info(f"Batch {batch_id} completed: {processed}/{len(images)} images processed")

    except Exception as e:
        logger.exception(f"Batch {batch_id} failed")
        async with async_session_factory() as session:
            batch = await session.get(Batch, batch_id)
            if batch:
                batch.status = BatchStatus.FAILED
                batch.completed_at = datetime.now(timezone.utc)
                await session.commit()
