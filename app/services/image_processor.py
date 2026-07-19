import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone

from app.services.groq_client import GroqClient, encode_image, get_mime_type

logger = logging.getLogger(__name__)


@dataclass
class ProcessedParcel:
    filename: str
    awb: str | None = None
    weight: str | None = None
    dimensions: str | None = None
    status: str = "EXTRACTION_FAILED"
    confidence: float | None = None
    parcel_index: int | None = None
    error_message: str | None = None
    processed_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


async def process_single_image(
    groq_client: GroqClient, image_bytes: bytes, filename: str
) -> list[ProcessedParcel]:
    try:
        image_base64 = encode_image(image_bytes)
        mime_type = get_mime_type(filename)

        detection = await groq_client.detect_parcel(image_base64, mime_type)
        status = detection.get("status", "EXTRACTION_FAILED")
        confidence = detection.get("confidence")

        if status not in ("SUCCESS", "MULTIPLE_PARCELS"):
            return [
                ProcessedParcel(
                    filename=filename,
                    status=status,
                    confidence=confidence,
                )
            ]

        extraction = await groq_client.extract_label(image_base64, mime_type)
        parcels_data = extraction.get("parcels", [])

        if not parcels_data:
            return [
                ProcessedParcel(
                    filename=filename,
                    status="EXTRACTION_FAILED",
                    confidence=confidence,
                    error_message="Extraction returned no parcel data",
                )
            ]

        results = []
        for i, parcel in enumerate(parcels_data):
            results.append(
                ProcessedParcel(
                    filename=filename,
                    awb=parcel.get("awb"),
                    weight=parcel.get("weight"),
                    dimensions=parcel.get("dimensions"),
                    status=status,
                    confidence=parcel.get("confidence", confidence),
                    parcel_index=i if len(parcels_data) > 1 else None,
                )
            )
        return results

    except Exception as e:
        logger.exception(f"Error processing {filename}")
        return [
            ProcessedParcel(
                filename=filename,
                status="EXTRACTION_FAILED",
                error_message=str(e)[:500],
            )
        ]
