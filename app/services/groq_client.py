import asyncio
import base64
import json
import logging
import re

from groq import AsyncGroq, APIError, RateLimitError

from app.config import settings

logger = logging.getLogger(__name__)


def _strip_thinking(text: str) -> str:
    """Strip <think>...</think> tags from Qwen model output."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

DETECTION_PROMPT = """Analyze this image of a potential shipping parcel. Classify it into exactly one of these categories:

- "SUCCESS": A single parcel is clearly visible with a readable shipping label.
- "NO_PARCEL": No parcel is present in the image.
- "LABEL_BLOCKED": A parcel is present but the shipping label is covered, obscured, or not visible.
- "BLURRY_IMAGE": The image is too blurry or low quality to read any information.
- "MULTIPLE_PARCELS": More than one parcel is visible in the image.
- "PARTIAL_PARCEL": Only part of a parcel is visible (cropped or cut off).

Respond ONLY with a JSON object in this exact format:
{"status": "<one of the status values above>", "parcel_count": <integer number of parcels visible>, "confidence": <float 0.0-1.0>}

Be conservative: if the label is partially obscured or hard to read, classify as LABEL_BLOCKED. If the image is unclear, classify as BLURRY_IMAGE. Only use SUCCESS when the label is clearly readable."""

EXTRACTION_PROMPT = """You are analyzing an image of shipping parcel(s). Extract the shipping label information for each visible parcel.

For each parcel, extract:
- AWB (Air Waybill / tracking number): the main tracking or shipment number on the label
- Weight: the weight shown on the label (include units like kg, lbs)
- Dimensions: the dimensions shown on the label (format: LxWxH with units)

If a field is not visible or readable on the label, use null for that field.

Respond ONLY with a JSON object in this exact format:
{"parcels": [{"awb": "<tracking number or null>", "weight": "<weight or null>", "dimensions": "<dimensions or null>", "confidence": <float 0.0-1.0>}]}

Be accurate. If you cannot clearly read a value, return null rather than guessing. Do NOT fabricate any numbers."""

MAX_RETRIES = 3
BASE_DELAY = 1.0


class GroqClient:
    def __init__(self):
        self._client = AsyncGroq(api_key=settings.groq_api_key)

    async def _call_with_retry(self, model: str, messages: list, response_format: dict | None = None) -> str:
        for attempt in range(MAX_RETRIES):
            try:
                kwargs = {
                    "model": model,
                    "messages": messages,
                    "temperature": 0.1,
                    "max_completion_tokens": 4096,
                }
                if response_format:
                    kwargs["response_format"] = response_format

                completion = await self._client.chat.completions.create(**kwargs)
                raw_content = completion.choices[0].message.content
                return _strip_thinking(raw_content)
            except RateLimitError:
                if attempt < MAX_RETRIES - 1:
                    delay = BASE_DELAY * (2 ** attempt)
                    logger.warning(f"Rate limited, retrying in {delay}s (attempt {attempt + 1}/{MAX_RETRIES})")
                    await asyncio.sleep(delay)
                else:
                    raise
            except APIError as e:
                if attempt < MAX_RETRIES - 1 and e.status_code and e.status_code >= 500:
                    delay = BASE_DELAY * (2 ** attempt)
                    logger.warning(f"API error {e.status_code}, retrying in {delay}s")
                    await asyncio.sleep(delay)
                else:
                    raise

    async def detect_parcel(self, image_base64: str, mime_type: str = "image/jpeg") -> dict:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": DETECTION_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{image_base64}"},
                    },
                ],
            }
        ]

        raw = await self._call_with_retry(
            model=settings.detection_model,
            messages=messages,
            response_format={"type": "json_object"},
        )
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            logger.error(f"Detection returned non-JSON: {raw[:200]}")
            return {"status": "EXTRACTION_FAILED", "parcel_count": 0, "confidence": 0.0}

    async def extract_label(self, image_base64: str, mime_type: str = "image/jpeg") -> dict:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": EXTRACTION_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{image_base64}"},
                    },
                ],
            }
        ]

        raw = await self._call_with_retry(
            model=settings.extraction_model,
            messages=messages,
            response_format={"type": "json_object"},
        )
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            logger.error(f"Extraction returned non-JSON: {raw[:200]}")
            return {"parcels": []}


def encode_image(image_bytes: bytes) -> str:
    return base64.b64encode(image_bytes).decode("utf-8")


def get_mime_type(filename: str) -> str:
    lower = filename.lower()
    if lower.endswith(".png"):
        return "image/png"
    return "image/jpeg"
