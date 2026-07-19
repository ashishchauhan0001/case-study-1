import io
from unittest.mock import AsyncMock, patch

import pytest

from app.services.image_processor import ProcessedParcel


TINY_JPEG = (
    b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    b"\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t"
    b"\x08\n\x0c\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a"
    b"\x1f\x1e\x1d\x1a\x1c\x1c $.\' \",#\x1c\x1c(7),01444\x1f\'9=82<.342"
    b"\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00"
    b"\xff\xc4\x00\x1f\x00\x00\x01\x05\x01\x01\x01\x01\x01\x01\x00\x00"
    b"\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\x0b"
    b"\xff\xc4\x00\xb5\x10\x00\x02\x01\x03\x03\x02\x04\x03\x05\x05\x04"
    b"\x04\x00\x00\x01}\x01\x02\x03\x00\x04\x11\x05\x12!1A\x06\x13Qa\x07"
    b"\x22q\x142\x81\x91\xa1\x08#B\xb1\xc1\x15R\xd1\xf0$3br\x82\t\n\x16"
    b"\x17\x18\x19\x1a%&\'()*456789:CDEFGHIJSTUVWXYZcdefghijstuvwxyz"
    b"\x83\x84\x85\x86\x87\x88\x89\x8a\x92\x93\x94\x95\x96\x97\x98\x99"
    b"\x9a\xa2\xa3\xa4\xa5\xa6\xa7\xa8\xa9\xaa\xb2\xb3\xb4\xb5\xb6\xb7"
    b"\xb8\xb9\xba\xc2\xc3\xc4\xc5\xc6\xc7\xc8\xc9\xca\xd2\xd3\xd4\xd5"
    b"\xd6\xd7\xd8\xd9\xda\xe1\xe2\xe3\xe4\xe5\xe6\xe7\xe8\xe9\xea\xf1"
    b"\xf2\xf3\xf4\xf5\xf6\xf7\xf8\xf9\xfa"
    b"\xff\xda\x00\x08\x01\x01\x00\x00?\x00\xfb\xd2\x8a+\xff\xd9"
)


class TestRouterUpload:
    @pytest.mark.asyncio
    async def test_upload_no_files(self, client):
        resp = await client.post("/api/v1/batches")
        assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_upload_invalid_type(self, client):
        resp = await client.post(
            "/api/v1/batches",
            files=[("files", ("test.txt", b"hello", "text/plain"))],
        )
        assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_upload_success(self, client):
        with patch("app.routers.batches.process_batch", new_callable=AsyncMock):
            resp = await client.post(
                "/api/v1/batches",
                files=[("files", ("img1.jpg", TINY_JPEG, "image/jpeg"))],
            )

        assert resp.status_code == 201
        data = resp.json()
        assert "batch_id" in data
        assert data["status"] == "PENDING"
        assert data["total_images"] == 1


class TestRouterGetBatch:
    @pytest.mark.asyncio
    async def test_get_nonexistent_batch(self, client):
        resp = await client.get("/api/v1/batches/nonexistent-id")
        assert resp.status_code == 404


class TestRouterListBatches:
    @pytest.mark.asyncio
    async def test_list_empty(self, client):
        resp = await client.get("/api/v1/batches")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0
        assert data["batches"] == []

    @pytest.mark.asyncio
    async def test_list_with_batches(self, client):
        with patch("app.routers.batches.process_batch", new_callable=AsyncMock):
            await client.post(
                "/api/v1/batches",
                files=[("files", ("img1.jpg", TINY_JPEG, "image/jpeg"))],
            )
            await client.post(
                "/api/v1/batches",
                files=[("files", ("img2.jpg", TINY_JPEG, "image/jpeg"))],
            )

        resp = await client.get("/api/v1/batches")
        data = resp.json()
        assert data["total"] == 2


class TestRouterCsv:
    @pytest.mark.asyncio
    async def test_csv_not_completed(self, client):
        with patch("app.routers.batches.process_batch", new_callable=AsyncMock):
            create_resp = await client.post(
                "/api/v1/batches",
                files=[("files", ("img1.jpg", TINY_JPEG, "image/jpeg"))],
            )
        batch_id = create_resp.json()["batch_id"]

        resp = await client.get(f"/api/v1/batches/{batch_id}/csv")
        assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_csv_not_found(self, client):
        resp = await client.get("/api/v1/batches/nonexistent/csv")
        assert resp.status_code == 404


class TestRouterDelete:
    @pytest.mark.asyncio
    async def test_delete_batch(self, client):
        with patch("app.routers.batches.process_batch", new_callable=AsyncMock):
            create_resp = await client.post(
                "/api/v1/batches",
                files=[("files", ("img1.jpg", TINY_JPEG, "image/jpeg"))],
            )
        batch_id = create_resp.json()["batch_id"]

        resp = await client.delete(f"/api/v1/batches/{batch_id}")
        assert resp.status_code == 204

        resp = await client.get(f"/api/v1/batches/{batch_id}")
        assert resp.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_not_found(self, client):
        resp = await client.delete("/api/v1/batches/nonexistent")
        assert resp.status_code == 404


class TestHealth:
    @pytest.mark.asyncio
    async def test_health(self, client):
        resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}
