import enum
import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, Enum, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class BatchStatus(str, enum.Enum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class ImageStatus(str, enum.Enum):
    SUCCESS = "SUCCESS"
    NO_PARCEL = "NO_PARCEL"
    LABEL_BLOCKED = "LABEL_BLOCKED"
    BLURRY_IMAGE = "BLURRY_IMAGE"
    MULTIPLE_PARCELS = "MULTIPLE_PARCELS"
    PARTIAL_PARCEL = "PARTIAL_PARCEL"
    EXTRACTION_FAILED = "EXTRACTION_FAILED"


class Batch(Base):
    __tablename__ = "batches"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    status: Mapped[str] = mapped_column(Enum(BatchStatus), default=BatchStatus.PENDING)
    total_images: Mapped[int] = mapped_column(Integer, default=0)
    processed_images: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    results: Mapped[list["ImageResult"]] = relationship("ImageResult", back_populates="batch", cascade="all, delete-orphan")


class ImageResult(Base):
    __tablename__ = "image_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    batch_id: Mapped[str] = mapped_column(String(36), ForeignKey("batches.id", ondelete="CASCADE"))
    filename: Mapped[str] = mapped_column(String(255))
    awb: Mapped[str | None] = mapped_column(String(100), nullable=True)
    weight: Mapped[str | None] = mapped_column(String(50), nullable=True)
    dimensions: Mapped[str | None] = mapped_column(String(100), nullable=True)
    status: Mapped[str] = mapped_column(Enum(ImageStatus))
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    parcel_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    batch: Mapped["Batch"] = relationship("Batch", back_populates="results")
