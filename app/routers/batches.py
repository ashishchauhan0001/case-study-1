import asyncio
import logging
from io import BytesIO

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from PIL import Image
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.config import settings
from app.database import get_db
from app.models import Batch, BatchStatus, ImageResult
from app.schemas import (
    BatchCreateResponse,
    BatchListResponse,
    BatchStatusResponse,
    BatchSummary,
    ImageResultResponse,
)
from app.services.batch_processor import process_batch
from app.utils.csv_export import generate_csv

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/batches", tags=["batches"])

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/jpg"}
MAX_IMAGE_BYTES = settings.max_image_size_mb * 1024 * 1024


def _validate_file(file: UploadFile) -> None:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"File '{file.filename}' has unsupported type '{file.content_type}'. Only JPG/PNG allowed.",
        )


@router.post("", status_code=201, response_model=BatchCreateResponse)
async def create_batch(
    files: list[UploadFile] = File(...),
    db: AsyncSession = Depends(get_db),
):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    for f in files:
        _validate_file(f)

    # Read all images into memory and validate sizes
    images: list[tuple[str, bytes]] = []
    for f in files:
        data = await f.read()
        if len(data) > MAX_IMAGE_BYTES:
            # Try to compress with Pillow
            try:
                img = Image.open(BytesIO(data))
                buf = BytesIO()
                img.save(buf, format="JPEG", quality=80, optimize=True)
                data = buf.getvalue()
                if len(data) > MAX_IMAGE_BYTES:
                    raise HTTPException(
                        status_code=400,
                        detail=f"File '{f.filename}' exceeds {settings.max_image_size_mb}MB even after compression.",
                    )
            except HTTPException:
                raise
            except Exception:
                raise HTTPException(
                    status_code=400,
                    detail=f"File '{f.filename}' exceeds {settings.max_image_size_mb}MB and could not be compressed.",
                )
        images.append((f.filename, data))

    batch = Batch(total_images=len(images), status=BatchStatus.PENDING)
    db.add(batch)
    await db.commit()
    await db.refresh(batch)

    # Fire-and-forget background processing
    asyncio.create_task(process_batch(batch.id, images))

    return BatchCreateResponse(
        batch_id=batch.id,
        status=batch.status,
        total_images=batch.total_images,
        created_at=batch.created_at,
    )


@router.get("/{batch_id}", response_model=BatchStatusResponse)
async def get_batch(batch_id: str, db: AsyncSession = Depends(get_db)):
    stmt = select(Batch).where(Batch.id == batch_id).options(selectinload(Batch.results))
    result = await db.execute(stmt)
    batch = result.scalar_one_or_none()

    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found.")

    return BatchStatusResponse(
        batch_id=batch.id,
        status=batch.status,
        total_images=batch.total_images,
        processed_images=batch.processed_images,
        created_at=batch.created_at,
        completed_at=batch.completed_at,
        results=[
            ImageResultResponse(
                id=r.id,
                filename=r.filename,
                awb=r.awb,
                weight=r.weight,
                dimensions=r.dimensions,
                status=r.status,
                confidence=r.confidence,
                parcel_index=r.parcel_index,
                error_message=r.error_message,
                processed_at=r.processed_at,
            )
            for r in batch.results
        ],
    )


@router.get("", response_model=BatchListResponse)
async def list_batches(
    skip: int = 0,
    limit: int = 20,
    db: AsyncSession = Depends(get_db),
):
    count_stmt = select(func.count()).select_from(Batch)
    total = (await db.execute(count_stmt)).scalar()

    stmt = select(Batch).order_by(Batch.created_at.desc()).offset(skip).limit(limit)
    result = await db.execute(stmt)
    batches = result.scalars().all()

    return BatchListResponse(
        batches=[
            BatchSummary(
                batch_id=b.id,
                status=b.status,
                total_images=b.total_images,
                processed_images=b.processed_images,
                created_at=b.created_at,
                completed_at=b.completed_at,
            )
            for b in batches
        ],
        total=total,
        skip=skip,
        limit=limit,
    )


@router.get("/{batch_id}/csv")
async def download_csv(batch_id: str, db: AsyncSession = Depends(get_db)):
    stmt = select(Batch).where(Batch.id == batch_id).options(selectinload(Batch.results))
    result = await db.execute(stmt)
    batch = result.scalar_one_or_none()

    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found.")

    if batch.status != BatchStatus.COMPLETED:
        raise HTTPException(
            status_code=400,
            detail=f"Batch is not completed yet. Current status: {batch.status}",
        )

    csv_content = generate_csv(batch.results)

    return StreamingResponse(
        iter([csv_content]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=batch_{batch_id}.csv"},
    )


@router.delete("/{batch_id}", status_code=204)
async def delete_batch(batch_id: str, db: AsyncSession = Depends(get_db)):
    batch = await db.get(Batch, batch_id)
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found.")

    await db.delete(batch)
    await db.commit()
