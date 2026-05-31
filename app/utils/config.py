"""Application configuration via environment variables."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_backend_root() -> Path:
    return Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    backend_root: Path = Field(default_factory=_default_backend_root)
    upload_dir: Path | None = Field(
        default=None,
        description="Directory for uploaded images (default: <backend>/uploads)",
    )
    output_dir: Path | None = Field(
        default=None,
        description="Reserved for future outputs (default: <backend>/outputs)",
    )
    max_upload_mb: float = Field(default=10.0, ge=0.1, le=256.0)
    ocr_lang: str = Field(default="en", description="PaddleOCR lang code (e.g. en, ch)")

    @property
    def uploads_path(self) -> Path:
        base = self.upload_dir or (self.backend_root / "uploads")
        return Path(base).resolve()

    @property
    def outputs_path(self) -> Path:
        base = self.output_dir or (self.backend_root / "outputs")
        return Path(base).resolve()


settings = Settings()
