from unittest.mock import AsyncMock, patch

import pytest

from app.services.image_processor import process_single_image, ProcessedParcel
from app.services.groq_client import GroqClient


@pytest.fixture
def groq_client():
    return GroqClient()


DUMMY_IMAGE = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100


class TestProcessSingleImage:
    @pytest.mark.asyncio
    async def test_success_single_parcel(self, groq_client):
        with patch.object(groq_client, "detect_parcel", new_callable=AsyncMock, return_value={
            "status": "SUCCESS", "parcel_count": 1, "confidence": 0.95,
        }), patch.object(groq_client, "extract_label", new_callable=AsyncMock, return_value={
            "parcels": [{"awb": "AWB123", "weight": "2kg", "dimensions": "20x10x5", "confidence": 0.9}]
        }):
            results = await process_single_image(groq_client, DUMMY_IMAGE, "test.jpg")

        assert len(results) == 1
        assert results[0].status == "SUCCESS"
        assert results[0].awb == "AWB123"
        assert results[0].weight == "2kg"
        assert results[0].parcel_index is None

    @pytest.mark.asyncio
    async def test_no_parcel(self, groq_client):
        with patch.object(groq_client, "detect_parcel", new_callable=AsyncMock, return_value={
            "status": "NO_PARCEL", "parcel_count": 0, "confidence": 0.99,
        }):
            results = await process_single_image(groq_client, DUMMY_IMAGE, "empty.jpg")

        assert len(results) == 1
        assert results[0].status == "NO_PARCEL"
        assert results[0].awb is None

    @pytest.mark.asyncio
    async def test_label_blocked(self, groq_client):
        with patch.object(groq_client, "detect_parcel", new_callable=AsyncMock, return_value={
            "status": "LABEL_BLOCKED", "parcel_count": 1, "confidence": 0.8,
        }):
            results = await process_single_image(groq_client, DUMMY_IMAGE, "blocked.jpg")

        assert len(results) == 1
        assert results[0].status == "LABEL_BLOCKED"

    @pytest.mark.asyncio
    async def test_blurry_image(self, groq_client):
        with patch.object(groq_client, "detect_parcel", new_callable=AsyncMock, return_value={
            "status": "BLURRY_IMAGE", "parcel_count": 0, "confidence": 0.7,
        }):
            results = await process_single_image(groq_client, DUMMY_IMAGE, "blurry.jpg")

        assert len(results) == 1
        assert results[0].status == "BLURRY_IMAGE"

    @pytest.mark.asyncio
    async def test_multiple_parcels(self, groq_client):
        with patch.object(groq_client, "detect_parcel", new_callable=AsyncMock, return_value={
            "status": "MULTIPLE_PARCELS", "parcel_count": 2, "confidence": 0.85,
        }), patch.object(groq_client, "extract_label", new_callable=AsyncMock, return_value={
            "parcels": [
                {"awb": "AWB1", "weight": "1kg", "dimensions": "10x10x10", "confidence": 0.8},
                {"awb": "AWB2", "weight": "2kg", "dimensions": "20x20x20", "confidence": 0.75},
            ]
        }):
            results = await process_single_image(groq_client, DUMMY_IMAGE, "multi.jpg")

        assert len(results) == 2
        assert results[0].parcel_index == 0
        assert results[1].parcel_index == 1
        assert results[0].awb == "AWB1"
        assert results[1].awb == "AWB2"

    @pytest.mark.asyncio
    async def test_extraction_returns_empty(self, groq_client):
        with patch.object(groq_client, "detect_parcel", new_callable=AsyncMock, return_value={
            "status": "SUCCESS", "parcel_count": 1, "confidence": 0.9,
        }), patch.object(groq_client, "extract_label", new_callable=AsyncMock, return_value={
            "parcels": []
        }):
            results = await process_single_image(groq_client, DUMMY_IMAGE, "fail.jpg")

        assert len(results) == 1
        assert results[0].status == "EXTRACTION_FAILED"

    @pytest.mark.asyncio
    async def test_exception_handling(self, groq_client):
        with patch.object(groq_client, "detect_parcel", new_callable=AsyncMock, side_effect=Exception("API down")):
            results = await process_single_image(groq_client, DUMMY_IMAGE, "error.jpg")

        assert len(results) == 1
        assert results[0].status == "EXTRACTION_FAILED"
        assert "API down" in results[0].error_message
