import os
from pathlib import Path
from typing import List, Tuple

from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv_file(env_path: Path) -> None:
    """Load .env variables without overwriting existing environment entries."""
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
        return
    except ImportError:
        pass

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


def _parse_csv_env(raw: str, default: List[str]) -> List[str]:
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return items if items else list(default)


def _parse_unique_keys(*raw_values: str) -> List[str]:
    """Combine comma-separated API keys into an ordered, deduplicated list of non-empty keys."""
    seen: List[str] = []
    for raw in raw_values:
        if not raw:
            continue
        for part in raw.split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in seen:
                seen.append(cleaned)
    return seen


def _parse_int_env(name: str, default: int, minimum: int = 1) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def _parse_float_env(name: str, default: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return min(maximum, max(minimum, float(raw)))
    except ValueError:
        return default


class Settings(BaseModel):
    app_title: str = "AI Nutrition Track API"
    gemini_api_key: str = ""
    gemini_backup_api_keys: List[str] = Field(default_factory=list)
    gemini_api_keys: List[str] = Field(default_factory=list)
    gemini_model: str = "gemini-3.8-flash"
    gemini_fallback_models: List[str] = Field(
        default_factory=lambda: ["gemini-3.8-flash", "gemini-flash-latest"]
    )
    gemini_timeout_seconds: int = 45
    gemini_per_attempt_timeout_seconds: int = 15
    gemini_max_discovery_attempts: int = 4
    hybrid_merge_iou: float = 0.5
    supabase_url: str = ""
    supabase_key: str = ""
    yolo_model_path: str = ""
    yolo_default_conf: float = 0.25
    yolo_iou_threshold: float = 0.45
    max_upload_size_mb: int = 10
    allowed_image_mime_types: Tuple[str, ...] = (
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/webp",
    )
    cors_allow_origins: List[str] = Field(default_factory=lambda: ["*"])
    log_level: str = "INFO"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def cors_allow_credentials(self) -> bool:
        # Browsers reject wildcard origins paired with allow_credentials=True.
        return "*" not in self.cors_allow_origins

    def resolve_yolo_model_path(self) -> str:
        """Resolve configured weights, falling back to local best.pt or official YOLO26 weights."""
        if self.yolo_model_path:
            candidate = BASE_DIR / self.yolo_model_path
            if candidate.exists():
                return str(candidate)
            return self.yolo_model_path

        local_best = BASE_DIR / "best.pt"
        if local_best.exists():
            return str(local_best)
        return "yolo26s.pt"


def load_settings(env_path: Path | None = None) -> Settings:
    """Load application settings from .env and process environment."""
    _load_dotenv_file(env_path or (BASE_DIR / ".env"))

    primary_gemini = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash"
    fallback_gemini = _parse_csv_env(
        os.environ.get("GEMINI_FALLBACK_MODELS", ""),
        ["gemini-3.8-flash", "gemini-flash-latest"],
    )
    primary_gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    backup_gemini_keys = [
        k for k in _parse_unique_keys(os.environ.get("GEMINI_BACKUP_API_KEYS", ""))
        if k != primary_gemini_key
    ]
    all_gemini_keys = _parse_unique_keys(primary_gemini_key, *backup_gemini_keys)
    cors_origins = _parse_csv_env(os.environ.get("CORS_ALLOW_ORIGINS", "*"), ["*"])

    return Settings(
        app_title=os.environ.get("APP_TITLE", "AI Nutrition Track API").strip() or "AI Nutrition Track API",
        gemini_api_key=primary_gemini_key or (all_gemini_keys[0] if all_gemini_keys else ""),
        gemini_backup_api_keys=backup_gemini_keys,
        gemini_api_keys=all_gemini_keys,
        gemini_model=primary_gemini,
        gemini_fallback_models=fallback_gemini,
        gemini_timeout_seconds=_parse_int_env("GEMINI_TIMEOUT_SECONDS", 45, minimum=5),
        gemini_per_attempt_timeout_seconds=_parse_int_env("GEMINI_PER_ATTEMPT_TIMEOUT_SECONDS", 15, minimum=3),
        gemini_max_discovery_attempts=_parse_int_env("GEMINI_MAX_DISCOVERY_ATTEMPTS", 4, minimum=1),
        hybrid_merge_iou=_parse_float_env("HYBRID_MERGE_IOU", 0.5, 0.1, 0.95),
        supabase_url=os.environ.get("SUPABASE_URL", "").strip(),
        supabase_key=os.environ.get("SUPABASE_KEY", "").strip(),
        yolo_model_path=os.environ.get("YOLO_MODEL_PATH", "").strip(),
        yolo_default_conf=_parse_float_env("YOLO_DEFAULT_CONF", 0.25, 0.05, 0.95),
        yolo_iou_threshold=_parse_float_env("YOLO_IOU_THRESHOLD", 0.45, 0.1, 0.95),
        max_upload_size_mb=_parse_int_env("MAX_UPLOAD_SIZE_MB", 10, minimum=1),
        cors_allow_origins=cors_origins,
        log_level=(os.environ.get("LOG_LEVEL", "INFO").strip() or "INFO").upper(),
    )
