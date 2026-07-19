from datetime import datetime
from enum import Enum

from pydantic import BaseModel


class BatchStatusEnum(str, Enum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class ImageStatusEnum(str, Enum):
    SUCCESS = "SUCCESS"
    NO_PARCEL = "NO_PARCEL"
    LABEL_BLOCKED = "LABEL_BLOCKED"
    BLURRY_IMAGE = "BLURRY_IMAGE"
    MULTIPLE_PARCELS = "MULTIPLE_PARCELS"
    PARTIAL_PARCEL = "PARTIAL_PARCEL"
    EXTRACTION_FAILED = "EXTRACTION_FAILED"


class ImageResultResponse(BaseModel):
    id: str
    filename: str
    awb: str | None = None
    weight: str | None = None
    dimensions: str | None = None
    status: ImageStatusEnum
    confidence: float | None = None
    parcel_index: int | None = None
    error_message: str | None = None
    processed_at: datetime | None = None

    model_config = {"from_attributes": True}


class BatchCreateResponse(BaseModel):
    batch_id: str
    status: BatchStatusEnum
    total_images: int
    created_at: datetime

    model_config = {"from_attributes": True}


class BatchStatusResponse(BaseModel):
    batch_id: str
    status: BatchStatusEnum
    total_images: int
    processed_images: int
    created_at: datetime
    completed_at: datetime | None = None
    results: list[ImageResultResponse] = []

    model_config = {"from_attributes": True}


class BatchSummary(BaseModel):
    batch_id: str
    status: BatchStatusEnum
    total_images: int
    processed_images: int
    created_at: datetime
    completed_at: datetime | None = None

    model_config = {"from_attributes": True}


class BatchListResponse(BaseModel):
    batches: list[BatchSummary]
    total: int
    skip: int
    limit: int
