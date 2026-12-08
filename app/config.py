import os
from pathlib import Path
from pydantic import BaseModel


class Settings(BaseModel):
    app_name: str = "OBMEP OMR API"
    app_version: str = "1.0.0"
    model_path: str = os.getenv("OMR_MODEL_PATH", str(Path("weights") / "best_custom.pt"))
    default_conf: float = float(os.getenv("OMR_CONF_THRESHOLD", "0.25"))
    max_upload_mb: int = int(os.getenv("OMR_MAX_UPLOAD_MB", "15"))
    max_batch_files: int = int(os.getenv("OMR_MAX_BATCH_FILES", "60"))
    cors_origins: list[str] = [
        o.strip()
        for o in os.getenv("OMR_CORS_ORIGINS", "http://localhost:3000,http://localhost:5173").split(",")
        if o.strip()
    ]


settings = Settings()