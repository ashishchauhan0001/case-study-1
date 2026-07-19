from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    groq_api_key: str
    database_url: str = "postgresql+asyncpg://user:password@localhost:5432/parcel_db"
    max_concurrent_groq_calls: int = 10
    max_image_size_mb: int = 4

    # Groq model IDs
    detection_model: str = "qwen/qwen3.6-27b"
    extraction_model: str = "qwen/qwen3.6-27b"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
