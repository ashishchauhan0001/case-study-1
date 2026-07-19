from datetime import datetime, timezone
from unittest.mock import MagicMock

from app.models import ImageResult
from app.utils.csv_export import generate_csv


class TestCsvExport:
    def test_generate_csv_with_results(self):
        results = [
            MagicMock(
                spec=ImageResult,
                filename="img1.jpg",
                awb="123456789",
                weight="3kg",
                dimensions="30x20x10",
                status="SUCCESS",
                confidence=0.95,
                parcel_index=None,
                processed_at=datetime(2026, 7, 16, 12, 0, 0, tzinfo=timezone.utc),
            ),
            MagicMock(
                spec=ImageResult,
                filename="img2.jpg",
                awb=None,
                weight=None,
                dimensions=None,
                status="NO_PARCEL",
                confidence=0.99,
                parcel_index=None,
                processed_at=datetime(2026, 7, 16, 12, 0, 1, tzinfo=timezone.utc),
            ),
        ]

        csv_content = generate_csv(results)
        lines = csv_content.strip().split("\n")

        assert len(lines) == 3  # header + 2 rows
        assert "Image,AWB,Weight,Dimensions,Status,Confidence,Parcel_Index,Processed_At" in lines[0]
        assert "img1.jpg" in lines[1]
        assert "123456789" in lines[1]
        assert "img2.jpg" in lines[2]
        assert "NO_PARCEL" in lines[2]

    def test_generate_csv_empty(self):
        csv_content = generate_csv([])
        lines = csv_content.strip().split("\n")
        assert len(lines) == 1  # header only

    def test_generate_csv_multiple_parcels(self):
        results = [
            MagicMock(
                spec=ImageResult,
                filename="multi.jpg",
                awb="AWB1",
                weight="1kg",
                dimensions="10x10x10",
                status="MULTIPLE_PARCELS",
                confidence=0.8,
                parcel_index=0,
                processed_at=datetime(2026, 7, 16, 12, 0, 0, tzinfo=timezone.utc),
            ),
            MagicMock(
                spec=ImageResult,
                filename="multi.jpg",
                awb="AWB2",
                weight="2kg",
                dimensions="20x20x20",
                status="MULTIPLE_PARCELS",
                confidence=0.75,
                parcel_index=1,
                processed_at=datetime(2026, 7, 16, 12, 0, 0, tzinfo=timezone.utc),
            ),
        ]

        csv_content = generate_csv(results)
        lines = csv_content.strip().split("\n")
        assert len(lines) == 3
        assert "0" in lines[1]
        assert "1" in lines[2]
