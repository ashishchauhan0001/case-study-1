import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.groq_client import GroqClient, encode_image, get_mime_type


class TestEncodeImage:
    def test_encode_image(self):
        result = encode_image(b"test data")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_get_mime_type_jpeg(self):
        assert get_mime_type("photo.jpg") == "image/jpeg"
        assert get_mime_type("photo.JPG") == "image/jpeg"

    def test_get_mime_type_png(self):
        assert get_mime_type("photo.png") == "image/png"
        assert get_mime_type("photo.PNG") == "image/png"

    def test_get_mime_type_default(self):
        assert get_mime_type("photo.bmp") == "image/jpeg"


class TestGroqClient:
    @pytest.mark.asyncio
    async def test_detect_parcel_success(self):
        client = GroqClient()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps({
            "status": "SUCCESS",
            "parcel_count": 1,
            "confidence": 0.95,
        })

        with patch.object(client._client.chat.completions, "create", new_callable=AsyncMock, return_value=mock_response):
            result = await client.detect_parcel("base64data")

        assert result["status"] == "SUCCESS"
        assert result["parcel_count"] == 1
        assert result["confidence"] == 0.95

    @pytest.mark.asyncio
    async def test_detect_parcel_no_parcel(self):
        client = GroqClient()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps({
            "status": "NO_PARCEL",
            "parcel_count": 0,
            "confidence": 0.99,
        })

        with patch.object(client._client.chat.completions, "create", new_callable=AsyncMock, return_value=mock_response):
            result = await client.detect_parcel("base64data")

        assert result["status"] == "NO_PARCEL"

    @pytest.mark.asyncio
    async def test_detect_parcel_invalid_json(self):
        client = GroqClient()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "not valid json"

        with patch.object(client._client.chat.completions, "create", new_callable=AsyncMock, return_value=mock_response):
            result = await client.detect_parcel("base64data")

        assert result["status"] == "EXTRACTION_FAILED"

    @pytest.mark.asyncio
    async def test_extract_label_success(self):
        client = GroqClient()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps({
            "parcels": [{"awb": "123456789", "weight": "3kg", "dimensions": "30x20x10", "confidence": 0.9}]
        })

        with patch.object(client._client.chat.completions, "create", new_callable=AsyncMock, return_value=mock_response):
            result = await client.extract_label("base64data")

        assert len(result["parcels"]) == 1
        assert result["parcels"][0]["awb"] == "123456789"

    @pytest.mark.asyncio
    async def test_extract_label_invalid_json(self):
        client = GroqClient()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "bad json"

        with patch.object(client._client.chat.completions, "create", new_callable=AsyncMock, return_value=mock_response):
            result = await client.extract_label("base64data")

        assert result["parcels"] == []

    @pytest.mark.asyncio
    async def test_retry_on_rate_limit(self):
        from groq import RateLimitError
        import httpx

        client = GroqClient()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps({"status": "SUCCESS", "parcel_count": 1, "confidence": 0.9})

        mock_request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        mock_http_response = httpx.Response(429, json={"error": {"message": "rate limited"}}, request=mock_request)
        error = RateLimitError(
            message="rate limited",
            response=mock_http_response,
            body={"error": {"message": "rate limited"}},
        )

        original_create = AsyncMock(side_effect=[error, mock_response])

        with patch.object(client._client.chat.completions, "create", original_create):
            with patch("app.services.groq_client.asyncio.sleep", new_callable=AsyncMock):
                result = await client.detect_parcel("base64data")

        assert result["status"] == "SUCCESS"
        assert original_create.call_count == 2
