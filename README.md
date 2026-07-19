# Parcel Image Processing API

A FastAPI-based backend that accepts warehouse parcel images, automatically reads the shipping labels using Groq AI vision models, and returns structured data (AWB number, weight, dimensions). Results can be exported as CSV.

---

## Table of Contents

- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [Environment Variables](#environment-variables)
- [API Reference](#api-reference)
- [Image Processing Pipeline](#image-processing-pipeline)
- [Status Codes](#status-codes)
- [Running Tests](#running-tests)

---

## How It Works

1. You upload one or more parcel images via the API.
2. The API immediately returns a `batch_id` — processing happens in the background.
3. A two-step AI pipeline processes each image:
   - **Step 1 – Detection**: Classifies whether the image contains a readable parcel label.
   - **Step 2 – Extraction**: Reads the label and pulls out AWB, weight, and dimensions.
4. You poll the status endpoint using your `batch_id` until it shows `COMPLETED`.
5. Download the results as a CSV file.

```
Upload Images → Get batch_id → (background AI processing) → Poll status → Download CSV
```

---

## Project Structure

```
CASE_STUDY_1/
├── app/
│   ├── main.py               # FastAPI app entry point
│   ├── config.py             # Settings loaded from .env
│   ├── database.py           # Async PostgreSQL connection
│   ├── models.py             # Database table definitions (Batch, ImageResult)
│   ├── schemas.py            # API request/response shapes (Pydantic)
│   ├── routers/
│   │   └── batches.py        # All HTTP endpoints
│   ├── services/
│   │   ├── batch_processor.py  # Background AI processing logic
│   │   ├── groq_client.py      # Groq API integration
│   │   └── image_processor.py  # Per-image processing logic
│   └── utils/
│       └── csv_export.py     # CSV generation from results
├── tests/                    # Unit tests (pytest)
├── alembic/                  # Database migrations
├── requirements.txt
└── .env                      # Your local config (not committed)
```

---

## Prerequisites

- Python 3.11+
- PostgreSQL (running locally or via Docker)
- A [Groq API key](https://console.groq.com/)

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set up environment variables
cp .env.example .env
# Open .env and fill in GROQ_API_KEY and DATABASE_URL

# 3. Run database migrations
alembic upgrade head

# 4. Start the server
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`.
Interactive API docs (Swagger UI) are at `http://localhost:8000/docs`.

---

## Environment Variables

Create a `.env` file in the project root with the following variables:

| Variable | Description | Default |
|---|---|---|
| `GROQ_API_KEY` | **Required.** Your Groq API key. | — |
| `DATABASE_URL` | PostgreSQL async connection string. | `postgresql+asyncpg://user:password@localhost:5432/parcel_db` |
| `MAX_CONCURRENT_GROQ_CALLS` | Max parallel AI requests (tune for rate limits). | `10` |
| `MAX_IMAGE_SIZE_MB` | Max allowed image size. Larger images are auto-compressed. | `4` |
| `DETECTION_MODEL` | Groq model used for label detection. | `qwen/qwen3.6-27b` |
| `EXTRACTION_MODEL` | Groq model used for data extraction. | `qwen/qwen3.6-27b` |

---

## API Reference

### Endpoints Overview

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v1/batches` | Upload images and start a batch job |
| `GET` | `/api/v1/batches` | List all batches (paginated) |
| `GET` | `/api/v1/batches/{batch_id}` | Get status and results for a specific batch |
| `GET` | `/api/v1/batches/{batch_id}/csv` | Download results as a CSV file |
| `DELETE` | `/api/v1/batches/{batch_id}` | Delete a batch and all its results |
| `GET` | `/health` | Health check |

---

### Upload Images

Accepts `multipart/form-data`. Supported formats: **JPG, JPEG, PNG**.

```bash
curl -X POST http://localhost:8000/api/v1/batches \
  -F "files=@img1.jpg" \
  -F "files=@img2.jpg" \
  -F "files=@img3.png"
```

**Response (`201 Created`):**
```json
{
  "batch_id": "a1b2c3d4-...",
  "status": "PENDING",
  "total_images": 3,
  "created_at": "2026-07-19T10:00:00Z"
}
```

---

### Poll Batch Status

Use the `batch_id` from the upload response to check progress.

```bash
curl http://localhost:8000/api/v1/batches/{batch_id}
```

**Response (`200 OK`):**
```json
{
  "batch_id": "a1b2c3d4-...",
  "status": "COMPLETED",
  "total_images": 3,
  "processed_images": 3,
  "created_at": "2026-07-19T10:00:00Z",
  "completed_at": "2026-07-19T10:00:05Z",
  "results": [
    {
      "filename": "img1.jpg",
      "status": "SUCCESS",
      "awb": "1Z999AA10123456784",
      "weight": "2.5kg",
      "dimensions": "30x20x15cm",
      "confidence": 0.97
    }
  ]
}
```

---

### Download Results as CSV

Only available once the batch `status` is `COMPLETED`.

```bash
curl -o results.csv http://localhost:8000/api/v1/batches/{batch_id}/csv
```

**CSV columns:** `Image, AWB, Weight, Dimensions, Status, Confidence, Parcel_Index, Processed_At`

---

### List All Batches

Supports pagination via `skip` and `limit` query parameters.

```bash
curl "http://localhost:8000/api/v1/batches?skip=0&limit=20"
```

---

### Delete a Batch

Permanently deletes the batch and all associated image results.

```bash
curl -X DELETE http://localhost:8000/api/v1/batches/{batch_id}
```

---

## Image Processing Pipeline

Each image goes through a two-stage AI pipeline:

```
Image
  │
  ▼
[Stage 1: Detection]
  Classifies the image — is there a readable label?
  │
  ├─ Not readable → mark with appropriate status (NO_PARCEL, BLURRY_IMAGE, etc.) and stop
  │
  ▼
[Stage 2: Extraction]
  Reads the label and extracts: AWB number, weight, dimensions
  │
  ▼
Result saved to database
```

Images larger than `MAX_IMAGE_SIZE_MB` are automatically compressed before sending to the AI.

---

## Status Codes

Each processed image gets one of the following statuses:

| Status | Meaning |
|---|---|
| `SUCCESS` | Label detected and data extracted successfully |
| `NO_PARCEL` | No parcel found in the image |
| `LABEL_BLOCKED` | Shipping label is covered or obscured |
| `BLURRY_IMAGE` | Image is too blurry to read |
| `MULTIPLE_PARCELS` | Multiple parcels detected (all are extracted) |
| `PARTIAL_PARCEL` | Parcel is only partially visible in the frame |
| `EXTRACTION_FAILED` | AI encountered an error during processing |

---

## Running Tests

```bash
# Run all tests with coverage report
pytest tests/ -v --cov=app --cov-report=term-missing
```

Tests are located in the `tests/` folder and cover routers, services, and utilities.
Coverage target: **≥ 80%** on all new and changed code.
