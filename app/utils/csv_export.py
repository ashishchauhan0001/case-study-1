import csv
import io
from typing import Sequence

from app.models import ImageResult


def generate_csv(results: Sequence[ImageResult]) -> str:
    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([
        "Image",
        "AWB",
        "Weight",
        "Dimensions",
        "Status",
        "Confidence",
        "Parcel_Index",
        "Processed_At",
    ])

    for r in results:
        writer.writerow([
            r.filename,
            r.awb or "-",
            r.weight or "-",
            r.dimensions or "-",
            r.status,
            f"{r.confidence:.2f}" if r.confidence is not None else "-",
            r.parcel_index if r.parcel_index is not None else "-",
            r.processed_at.isoformat() if r.processed_at else "-",
        ])

    return output.getvalue()
