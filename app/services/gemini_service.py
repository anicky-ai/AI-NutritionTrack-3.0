import io
import json
import logging
import math
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image

from app.config import Settings
from app.models.schemas import GeminiFoodAnalysis
from app.services.supabase_service import safe_float, safe_int
from app.services.vision_service import VisionService

try:
    from google import genai
    from google.genai import types

    HAS_GENAI = True
except ImportError:
    genai = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]
    HAS_GENAI = False

logger = logging.getLogger(__name__)

GEMINI_MAX_IMAGE_SIDE = 768
GEMINI_JPEG_QUALITY = 75
GEMINI_MAX_ATTEMPT_TIMEOUT_SECONDS = 15.0
GEMINI_DEFAULT_MAX_OUTPUT_TOKENS = 8192
MAX_DETECTED_ITEMS = 12

GEMINI_FOOD_PROMPT = (
    "Identifikasi komponen makanan dan minuman yang terlihat pada foto secara terpisah. "
    f"Maksimal {MAX_DETECTED_ITEMS} komponen utama (prioritaskan karbohidrat, protein, sayur, buah, minuman, saus utama; "
    "abaikan alat makan/meja/garnis kecil). Jangan batasi pada daftar tertentu; deteksi semua makanan/minuman yang terlihat. "
    "Pecah menu gabungan menjadi komponen penyusunnya dengan nama singkat Bahasa Indonesia (maks. 3-4 kata). "
    "Output WAJIB berupa JSON kompak satu baris tanpa indentasi, tanpa markdown, tanpa deskripsi panjang. "
    'Field tiap item di "items": item_name, box_2d ([ymin,xmin,ymax,xmax] 0-1000), confidence (0-1), '
    "suggested_weight_g (>0 gram), kcal_100g, protein_100g, carbs_100g, fat_100g, fiber_100g, sugar_100g, sodium_100g."
)

GEMINI_RETRY_FOOD_PROMPT = (
    f"Keluarkan HANYA JSON kompak satu baris tanpa spasi/indentasi/markdown untuk maksimal {MAX_DETECTED_ITEMS} "
    "komponen makanan/minuman yang terlihat (nama singkat Bahasa Indonesia). "
    'Struktur: {"items":[{"item_name":"","box_2d":[0,0,1000,1000],"confidence":0.9,"suggested_weight_g":100,'
    '"kcal_100g":150,"protein_100g":8,"carbs_100g":18,"fat_100g":5,"fiber_100g":1,"sugar_100g":1,"sodium_100g":200}]}.'
)

GEMINI_MINIMAL_JSON_INSTRUCTION = (
    "\nFORMAT OUTPUT WAJIB: Kembalikan HANYA JSON kompak valid tanpa markdown atau penjelasan tambahan dengan struktur "
    '{"items":[{"item_name":"...","box_2d":[ymin,xmin,ymax,xmax],"confidence":0.9,'
    '"suggested_weight_g":100,"kcal_100g":150,"protein_100g":8,"carbs_100g":18,'
    '"fat_100g":5,"fiber_100g":1,"sugar_100g":1,"sodium_100g":200}]}.'
)

# Names Gemini exposes that cannot serve multimodal generateContent for this task.
_EXCLUDED_MODEL_MARKERS = (
    "embedding", "tts", "image", "imagen", "live", "audio", "robotics", "computer-use", "aqa",
)
_MODEL_UNAVAILABLE_MARKERS = ("404", "not_found", "not found", "is not supported for generatecontent")
_BAD_REQUEST_MARKERS = ("400", "invalid_argument", "invalid argument")
_QUOTA_MARKERS = ("429", "resource_exhausted")
_UNAVAILABLE_MARKERS = ("503", "unavailable")
_TIMEOUT_MARKERS = ("504", "deadline_exceeded", "deadline", "timed out", "timeout")
_INTERNAL_MARKERS = ("500", "internal")
_ROTATABLE_KEY_MARKERS = (*_QUOTA_MARKERS, *_UNAVAILABLE_MARKERS, *_TIMEOUT_MARKERS, *_INTERNAL_MARKERS)


class _BudgetExhaustedError(TimeoutError):
    """Internal signal that the overall GEMINI_TIMEOUT_SECONDS budget is spent."""


def _finite_float(val: Any, default: float = 0.0) -> float:
    parsed = safe_float(val, default)
    if not math.isfinite(parsed):
        return default
    return parsed


def _make_gemini_input_jpeg(image: Image.Image) -> bytes:
    """Resize longest edge to max 768px and encode as JPEG (quality=75); 0-1000 boxes stay valid."""
    prepared = image.convert("RGB") if image.mode != "RGB" else image.copy()
    if max(prepared.size) > GEMINI_MAX_IMAGE_SIDE:
        resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.LANCZOS)
        prepared.thumbnail((GEMINI_MAX_IMAGE_SIDE, GEMINI_MAX_IMAGE_SIDE), resample)
    buf = io.BytesIO()
    prepared.save(buf, format="JPEG", quality=GEMINI_JPEG_QUALITY, optimize=True)
    return buf.getvalue()


def _extract_finish_reason(response: Any) -> str:
    """Safely extract finish_reason from candidates[0] as a normalized string."""
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return "NONE"
    reason = getattr(candidates[0], "finish_reason", None)
    if reason is None:
        return "UNKNOWN"
    name = getattr(reason, "name", None)
    if name:
        return str(name)
    text = str(reason).strip()
    if "." in text:
        return text.rsplit(".", 1)[-1]
    return text or "UNKNOWN"


def _extract_raw_text(response: Any) -> str:
    """Safely extract text from response.text with fallback to candidates[0].content.parts."""
    try:
        text = getattr(response, "text", None)
        if isinstance(text, str) and text:
            return text
    except Exception:
        pass

    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return ""
    content = getattr(candidates[0], "content", None)
    parts = getattr(content, "parts", None) or []
    chunks: List[str] = []
    for part in parts:
        if getattr(part, "thought", False):
            continue
        part_text = getattr(part, "text", None)
        if isinstance(part_text, str) and part_text:
            chunks.append(part_text)
    return "".join(chunks)


def _strip_markdown_fence(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned, count=1)
        cleaned = re.sub(r"\s*```\s*$", "", cleaned, count=1)
    return cleaned.strip()


def parse_json_lenient(raw_text: Optional[str]) -> Any:
    """Parse Gemini JSON output tolerantly: strip fences, extract {...}, and remove trailing commas."""
    if raw_text is None or not raw_text.strip():
        raise json.JSONDecodeError("Empty response text", raw_text or "", 0)

    cleaned = _strip_markdown_fence(raw_text)
    if not cleaned:
        raise json.JSONDecodeError("Empty response text", raw_text, 0)

    # Attempt 1: direct parse
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as first_err:
        last_err = first_err

    # Attempt 2: extract substring from first '{' to last '}'
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidate = cleaned[start : end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as second_err:
            last_err = second_err
    else:
        candidate = cleaned

    # Attempt 3: strip trailing commas before '}' or ']'
    repaired = re.sub(r",\s*([}\]])", r"\1", candidate)
    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        raise last_err


def _clamp_box_2d(raw_box: Any) -> Optional[List[int]]:
    """Clamp [ymin, xmin, ymax, xmax] to 0..1000, enforce ymin < ymax & xmin < xmax, drop invalid boxes."""
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        return None
    coords: List[int] = []
    for val in raw_box:
        num = _finite_float(val, float("nan"))
        if not math.isfinite(num):
            return None
        coords.append(min(1000, max(0, int(round(num)))))

    ymin, xmin, ymax, xmax = coords
    if ymin > ymax:
        ymin, ymax = ymax, ymin
    if xmin > xmax:
        xmin, xmax = xmax, xmin
    if ymin >= ymax or xmin >= xmax or (ymax - ymin) < 2 or (xmax - xmin) < 2:
        return None
    return [ymin, xmin, ymax, xmax]


def _extract_http_status(exc: Exception) -> Optional[int]:
    """Best-effort extraction of HTTP status code from google-genai / HTTP exceptions."""
    for attr in ("code", "status_code"):
        raw = getattr(exc, attr, None)
        if isinstance(raw, int) and 100 <= raw <= 599:
            return raw
        if isinstance(raw, str) and raw.isdigit():
            val = int(raw)
            if 100 <= val <= 599:
                return val

    match = re.search(r"\b(400|401|403|404|408|429|500|502|503|504)\b", str(exc))
    if match:
        return int(match.group(1))
    return None


def _model_priority(name: str, prefer_fast: bool = False) -> Tuple[int, float, int, str]:
    """Sort key: prefer flash-lite first when prioritizing speed/failover, else newest stable flash."""
    lowered = name.lower()
    if prefer_fast:
        if "flash-lite" in lowered or ("flash" in lowered and "lite" in lowered):
            tier = 0
        elif "flash" in lowered:
            tier = 1
        elif "pro" in lowered:
            tier = 2
        else:
            tier = 3
    else:
        if "flash" in lowered and "lite" not in lowered:
            tier = 0
        elif "flash" in lowered:
            tier = 1
        elif "pro" in lowered:
            tier = 2
        else:
            tier = 3

    if "latest" in lowered:
        version = 99.0
    else:
        match = re.search(r"gemini-(\d+(?:\.\d+)?)", lowered)
        version = float(match.group(1)) if match else 0.0

    unstable = 1 if ("preview" in lowered or "exp" in lowered) else 0
    return (tier, -version, unstable, lowered)


def build_yolo_context(yolo_items: List[Dict[str, Any]]) -> str:
    if not yolo_items:
        return (
            "\nKONTEKS YOLO26: tidak ada deteksi dari 11 kelas lokal. "
            "Identifikasi semua makanan/minuman yang terlihat secara mandiri.\n"
        )
    lines = ["\nKONTEKS YOLO26 (verifikasi item berikut dan tambahkan semua makanan/minuman lain yang terlihat):"]
    for idx, item in enumerate(yolo_items, start=1):
        lines.append(
            f"- #{idx} {item.get('item_name')} (conf {round(safe_float(item.get('confidence')) * 100)}%, "
            f"box_2d {item.get('box_2d')})"
        )
    return "\n".join(lines) + "\n"


def describe_gemini_error(exc: Exception) -> str:
    """Short, user-facing reason for falling back to YOLO26 only. Never includes credentials."""
    if isinstance(exc, json.JSONDecodeError):
        return "Gemini gagal: respons JSON tidak valid atau terpotong setelah percobaan ulang. Hasil hanya dari YOLO26 lokal."
    status = _extract_http_status(exc)
    msg = str(exc)
    lowered = msg.lower()
    if status == 400 or any(m in lowered for m in _BAD_REQUEST_MARKERS):
        return "Gemini gagal: permintaan tidak valid (400 INVALID_ARGUMENT). Hasil hanya dari YOLO26 lokal."
    if status == 404 or any(m in lowered for m in _MODEL_UNAVAILABLE_MARKERS):
        return "Gemini gagal: model tidak ditemukan (404) dan tidak ada model alternatif yang tersedia. Hasil hanya dari YOLO26 lokal."
    if status == 429 or any(m in lowered for m in _QUOTA_MARKERS):
        return "Gemini gagal: kuota atau batas permintaan API habis pada seluruh key (429). Hasil hanya dari YOLO26 lokal."
    if status in (401, 403) or "api key" in lowered or "permission" in lowered:
        code_txt = f" ({status})" if status else ""
        return f"Gemini gagal: API key tidak valid atau tidak memiliki izin{code_txt}. Hasil hanya dari YOLO26 lokal."
    if status == 504 or isinstance(exc, TimeoutError) or any(m in lowered for m in _TIMEOUT_MARKERS):
        return "Gemini gagal: permintaan melebihi batas waktu (504/timeout). Hasil hanya dari YOLO26 lokal."
    if status in (500, 502, 503) or any(m in lowered for m in (*_UNAVAILABLE_MARKERS, *_INTERNAL_MARKERS)):
        code_txt = str(status) if status else "503"
        return f"Gemini gagal: layanan sementara tidak tersedia ({code_txt}) pada seluruh key/model yang dicoba. Hasil hanya dari YOLO26 lokal."
    short = re.sub(r"\s+", " ", msg)[:140]
    code_prefix = f"HTTP {status} " if status else ""
    return f"Gemini gagal ({code_prefix}{type(exc).__name__}: {short}). Hasil hanya dari YOLO26 lokal."


class GeminiService:
    """Reusable multi-key Gemini Vision client with Gemini 3.x thinking fallback, JSON retry, key rotation, and model fallback."""

    def __init__(self, settings: Settings) -> None:
        self._candidates: List[str] = []
        for candidate in [settings.gemini_model, *settings.gemini_fallback_models]:
            cleaned = candidate.strip()
            if cleaned and cleaned not in self._candidates:
                self._candidates.append(cleaned)
        if not self._candidates:
            self._candidates = ["gemini-3.8-flash"]

        self._timeout_seconds = max(5, int(settings.gemini_timeout_seconds))
        self._per_attempt_timeout_seconds = min(
            float(self._timeout_seconds),
            GEMINI_MAX_ATTEMPT_TIMEOUT_SECONDS,
            max(3.0, float(settings.gemini_per_attempt_timeout_seconds)),
        )
        self._max_discovery_attempts = max(1, settings.gemini_max_discovery_attempts)
        self._discovered: Optional[List[str]] = None
        self._active_model: Optional[str] = None
        self._active_key_idx: int = 0
        self._api_keys: List[str] = []
        self._clients: List[Any] = []

        # Combine primary + backup keys cleanly even if a caller constructs Settings manually.
        configured_keys: List[str] = []
        for raw_key in [
            *(getattr(settings, "gemini_api_keys", None) or []),
            getattr(settings, "gemini_api_key", ""),
            *(getattr(settings, "gemini_backup_api_keys", None) or []),
        ]:
            cleaned_key = str(raw_key or "").strip()
            if cleaned_key and cleaned_key not in configured_keys:
                configured_keys.append(cleaned_key)

        if HAS_GENAI and configured_keys:
            for idx, api_key in enumerate(configured_keys):
                try:
                    try:
                        http_options = types.HttpOptions(timeout=int(self._per_attempt_timeout_seconds * 1000))
                        client = genai.Client(api_key=api_key, http_options=http_options)
                    except (TypeError, AttributeError):
                        client = genai.Client(api_key=api_key)
                    self._clients.append(client)
                    self._api_keys.append(api_key)
                except Exception as exc:
                    safe_err = self._sanitize_error(exc, [api_key])
                    logger.warning("Failed to initialize Gemini client for key[%d]: %s", idx, safe_err)

            if self._clients:
                logger.info(
                    "Gemini initialized | keys=%d | candidates=%s | total=%ds | per_attempt=%.0fs",
                    len(self._clients),
                    ", ".join(self._candidates),
                    self._timeout_seconds,
                    self._per_attempt_timeout_seconds,
                )
        else:
            logger.info("Gemini API key not configured; running vision-only mode")

    @property
    def client(self) -> Any:
        if not self._clients:
            return None
        return self._clients[self._active_key_idx % len(self._clients)]

    @client.setter
    def client(self, value: Any) -> None:
        if value is None:
            self._clients = []
            self._active_key_idx = 0
        else:
            self._clients = [value]
            self._active_key_idx = 0

    @property
    def key_count(self) -> int:
        return len(self._clients)

    @property
    def is_active(self) -> bool:
        return bool(self._clients)

    @property
    def active_model(self) -> str:
        return self._active_model or self._candidates[0]

    def close(self) -> None:
        for client in self._clients:
            if client is not None and hasattr(client, "close"):
                try:
                    client.close()
                except Exception:
                    pass

    def _sanitize_error(self, exc: Exception, extra_keys: Optional[List[str]] = None) -> str:
        msg = str(exc)
        for key in [*self._api_keys, *(extra_keys or [])]:
            if key:
                msg = msg.replace(key, "***")
        return re.sub(r"\s+", " ", msg)[:240]

    @staticmethod
    def _is_model_unavailable(exc: Exception) -> bool:
        status = _extract_http_status(exc)
        lowered = str(exc).lower()
        return status == 404 or any(marker in lowered for marker in _MODEL_UNAVAILABLE_MARKERS)

    @staticmethod
    def _is_bad_request(exc: Exception) -> bool:
        status = _extract_http_status(exc)
        lowered = str(exc).lower()
        return status == 400 or any(marker in lowered for marker in _BAD_REQUEST_MARKERS)

    @classmethod
    def _is_thinking_config_error(cls, exc: Exception) -> bool:
        if isinstance(exc, TypeError):
            return True
        if "thinking" in str(exc).lower():
            return True
        return cls._is_bad_request(exc)

    @staticmethod
    def _is_timeout_error(exc: Exception) -> bool:
        if isinstance(exc, TimeoutError):
            return True
        status = _extract_http_status(exc)
        lowered = str(exc).lower()
        return status == 504 or any(marker in lowered for marker in _TIMEOUT_MARKERS)

    @staticmethod
    def _is_rotatable_key_error(exc: Exception) -> bool:
        if isinstance(exc, TimeoutError):
            return True
        status = _extract_http_status(exc)
        if status in (429, 500, 502, 503, 504):
            return True
        lowered = str(exc).lower()
        return any(marker in lowered for marker in _ROTATABLE_KEY_MARKERS)

    @staticmethod
    def _build_generate_config(
        attempt_timeout_seconds: float,
        *,
        max_output_tokens: Optional[int] = GEMINI_DEFAULT_MAX_OUTPUT_TOKENS,
        use_thinking_level: bool = False,
        minimal: bool = False,
    ) -> Any:
        timeout_ms = min(
            int(GEMINI_MAX_ATTEMPT_TIMEOUT_SECONDS * 1000),
            max(1000, int(attempt_timeout_seconds * 1000)),
        )
        kwargs: Dict[str, Any] = {}
        if not minimal:
            kwargs["response_mime_type"] = "application/json"
            kwargs["response_schema"] = GeminiFoodAnalysis
            kwargs["temperature"] = 0.1
            if max_output_tokens is not None:
                kwargs["max_output_tokens"] = max_output_tokens
            if use_thinking_level and types is not None and hasattr(types, "ThinkingConfig"):
                try:
                    kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="minimal")
                except (TypeError, ValueError, AttributeError) as exc:
                    logger.debug("Skipping ThinkingConfig(thinking_level='minimal'): %s", exc)
        if types is not None and hasattr(types, "HttpOptions"):
            kwargs["http_options"] = types.HttpOptions(timeout=timeout_ms)
        return types.GenerateContentConfig(**kwargs)

    def discover_models(
        self,
        client: Any = None,
        force: bool = False,
        prefer_fast: bool = False,
    ) -> List[str]:
        """List models supporting generateContent; prioritize flash-lite/flash when failing over."""
        if self._discovered is not None and not force:
            return sorted(self._discovered, key=lambda n: _model_priority(n, prefer_fast=prefer_fast))

        target_client = client if client is not None else self.client
        if target_client is None:
            return []

        found: List[str] = []
        try:
            for model in target_client.models.list():
                name = str(getattr(model, "name", "") or "")
                if name.startswith("models/"):
                    name = name[len("models/"):]
                lowered = name.lower()
                if not lowered.startswith("gemini"):
                    continue
                if any(marker in lowered for marker in _EXCLUDED_MODEL_MARKERS):
                    continue
                actions = getattr(model, "supported_actions", None)
                if actions is not None and "generateContent" not in actions:
                    continue
                if name not in found:
                    found.append(name)
        except Exception as exc:
            logger.warning("Gemini model discovery failed: %s", self._sanitize_error(exc))
            return []
        self._discovered = found
        ordered = sorted(found, key=lambda n: _model_priority(n, prefer_fast=prefer_fast))
        logger.info("Discovered Gemini models: %s", ", ".join(ordered[:8]) or "(none)")
        return ordered

    def _invoke_generate_content(
        self,
        client: Any,
        key_idx: int,
        model_name: str,
        image_part: Any,
        prompt: str,
        deadline: float,
        *,
        max_output_tokens: Optional[int],
        use_thinking_level: bool,
    ) -> Any:
        remaining = deadline - time.monotonic()
        if remaining <= 0.5:
            raise _BudgetExhaustedError(f"Total batas waktu Gemini ({self._timeout_seconds}s) terlampaui.")

        attempt_timeout = min(remaining, self._per_attempt_timeout_seconds)
        config = self._build_generate_config(
            attempt_timeout_seconds=attempt_timeout,
            max_output_tokens=max_output_tokens,
            use_thinking_level=use_thinking_level,
            minimal=False,
        )
        try:
            return client.models.generate_content(
                model=model_name,
                contents=[image_part, prompt],
                config=config,
            )
        except Exception as exc:
            # Fallback 1: if 400/TypeError mentions "thinking" (or thinking_config was sent and rejected),
            # retry the same model without thinking_config while keeping response_schema.
            is_thinking_err = "thinking" in str(exc).lower() or (
                use_thinking_level and self._is_thinking_config_error(exc)
            )
            if is_thinking_err:
                logger.warning(
                    "Gemini thinking_config rejected (%s) on key[%d] model='%s' — retrying without thinking_config: %s",
                    type(exc).__name__,
                    key_idx,
                    model_name,
                    self._sanitize_error(exc),
                )
                remaining_no_think = deadline - time.monotonic()
                if remaining_no_think <= 0.5:
                    raise _BudgetExhaustedError(
                        f"Total batas waktu Gemini ({self._timeout_seconds}s) terlampaui."
                    ) from exc
                no_think_config = self._build_generate_config(
                    attempt_timeout_seconds=min(remaining_no_think, self._per_attempt_timeout_seconds),
                    max_output_tokens=max_output_tokens,
                    use_thinking_level=False,
                    minimal=False,
                )
                try:
                    return client.models.generate_content(
                        model=model_name,
                        contents=[image_part, prompt],
                        config=no_think_config,
                    )
                except Exception as no_think_exc:
                    exc = no_think_exc

            # Fallback 2: if a non-thinking 400 INVALID_ARGUMENT persists (e.g. schema/optional parameter rejected),
            # retry once with minimal config (no response_schema, JSON instruction in prompt).
            if not self._is_bad_request(exc):
                raise

            status = _extract_http_status(exc)
            logger.warning(
                "Gemini HTTP %s (%s) on key[%d] model='%s' — retrying once with minimal config: %s",
                status or 400,
                type(exc).__name__,
                key_idx,
                model_name,
                self._sanitize_error(exc),
            )
            remaining_retry = deadline - time.monotonic()
            if remaining_retry <= 0.5:
                raise _BudgetExhaustedError(
                    f"Total batas waktu Gemini ({self._timeout_seconds}s) terlampaui."
                ) from exc

            minimal_config = self._build_generate_config(
                attempt_timeout_seconds=min(remaining_retry, self._per_attempt_timeout_seconds),
                max_output_tokens=max_output_tokens,
                use_thinking_level=False,
                minimal=True,
            )
            minimal_prompt = prompt + GEMINI_MINIMAL_JSON_INSTRUCTION
            return client.models.generate_content(
                model=model_name,
                contents=[image_part, minimal_prompt],
                config=minimal_config,
            )

    def call_gemini_food_json(
        self,
        client: Any,
        key_idx: int,
        model_name: str,
        jpeg_bytes: bytes,
        prompt: str,
        retry_prompt: str,
        deadline: float,
    ) -> Any:
        """Call Gemini for food JSON with up to 2 attempts on JSONDecodeError/MAX_TOKENS.

        Network, quota, and timeout errors propagate immediately for key rotation / model fallback.
        """
        image_part = (
            types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg")
            if types is not None and hasattr(types, "Part")
            else jpeg_bytes
        )
        attempt_specs = (
            (1, prompt, GEMINI_DEFAULT_MAX_OUTPUT_TOKENS, False),
            (2, retry_prompt, None, False),
        )
        last_json_err: Optional[json.JSONDecodeError] = None

        for attempt_num, current_prompt, max_tokens, use_thinking in attempt_specs:
            response = self._invoke_generate_content(
                client=client,
                key_idx=key_idx,
                model_name=model_name,
                image_part=image_part,
                prompt=current_prompt,
                deadline=deadline,
                max_output_tokens=max_tokens,
                use_thinking_level=use_thinking,
            )

            finish_reason = _extract_finish_reason(response)
            raw_text = _extract_raw_text(response)

            if finish_reason.upper() == "MAX_TOKENS":
                last_json_err = json.JSONDecodeError(
                    "Response truncated (finish_reason=MAX_TOKENS)",
                    raw_text,
                    len(raw_text),
                )
                logger.warning(
                    "Gemini JSON truncated | model='%s' | attempt=%d | finish_reason=%s | len=%d | err=%s | tail=%r",
                    model_name,
                    attempt_num,
                    finish_reason,
                    len(raw_text),
                    last_json_err,
                    raw_text[-300:],
                )
                continue

            try:
                if raw_text.strip():
                    return parse_json_lenient(raw_text)
                parsed_obj = getattr(response, "parsed", None)
                if parsed_obj is not None and hasattr(parsed_obj, "items"):
                    return parsed_obj.model_dump()
                return parse_json_lenient(raw_text)
            except json.JSONDecodeError as exc:
                last_json_err = exc
                logger.warning(
                    "Gemini JSON parse failed | model='%s' | attempt=%d | finish_reason=%s | len=%d | err=%s | tail=%r",
                    model_name,
                    attempt_num,
                    finish_reason,
                    len(raw_text),
                    exc,
                    raw_text[-300:],
                )
                continue

        raise last_json_err or json.JSONDecodeError("Failed to parse Gemini JSON response", "", 0)

    def _ordered_key_indices(self) -> List[int]:
        count = len(self._clients)
        if count == 0:
            return []
        start = self._active_key_idx % count
        return [(start + offset) % count for offset in range(count)]

    def _generate_with_fallback(
        self,
        jpeg_bytes: bytes,
        prompt: str,
        retry_prompt: Optional[str] = None,
    ) -> Any:
        deadline = time.monotonic() + self._timeout_seconds
        effective_retry_prompt = retry_prompt or GEMINI_RETRY_FOOD_PROMPT
        ordered_models: List[str] = []
        if self._active_model:
            ordered_models.append(self._active_model)
        ordered_models.extend(name for name in self._candidates if name not in ordered_models)

        tried_pairs: Set[Tuple[int, str]] = set()
        unavailable_models: Set[str] = set()
        last_exc: Optional[Exception] = None
        saw_not_found = False
        saw_timeout = False

        def try_models(model_names: List[str]) -> Tuple[bool, Any]:
            nonlocal last_exc, saw_not_found, saw_timeout
            key_order = self._ordered_key_indices()
            for model_name in model_names:
                if model_name in unavailable_models:
                    continue
                for key_idx in key_order:
                    pair = (key_idx, model_name)
                    if pair in tried_pairs:
                        continue
                    if deadline - time.monotonic() <= 0.5:
                        last_exc = _BudgetExhaustedError(
                            f"Total batas waktu Gemini ({self._timeout_seconds}s) terlampaui."
                        )
                        return False, None
                    tried_pairs.add(pair)
                    client = self._clients[key_idx]
                    try:
                        parsed_payload = self.call_gemini_food_json(
                            client=client,
                            key_idx=key_idx,
                            model_name=model_name,
                            jpeg_bytes=jpeg_bytes,
                            prompt=prompt,
                            retry_prompt=effective_retry_prompt,
                            deadline=deadline,
                        )
                        if self._active_model != model_name or self._active_key_idx != key_idx:
                            logger.info("Gemini active route: key[%d] model='%s'", key_idx, model_name)
                        self._active_model = model_name
                        self._active_key_idx = key_idx
                        return True, parsed_payload
                    except _BudgetExhaustedError as exc:
                        last_exc = exc
                        return False, None
                    except Exception as exc:
                        status = _extract_http_status(exc)
                        safe_msg = self._sanitize_error(exc)
                        last_exc = exc
                        if self._is_model_unavailable(exc):
                            saw_not_found = True
                            unavailable_models.add(model_name)
                            logger.warning(
                                "Gemini HTTP %s (%s) on key[%d] model='%s' — model unavailable, trying next model: %s",
                                status or 404,
                                type(exc).__name__,
                                key_idx,
                                model_name,
                                safe_msg,
                            )
                            break  # Skip remaining keys for a missing model; move to next model.
                        if self._is_bad_request(exc):
                            logger.warning(
                                "Gemini HTTP %s (%s) on key[%d] model='%s' after minimal retry — trying next fallback model: %s",
                                status or 400,
                                type(exc).__name__,
                                key_idx,
                                model_name,
                                safe_msg,
                            )
                            break  # Move to next fallback model rather than aborting all models.
                        if self._is_timeout_error(exc):
                            saw_timeout = True
                            logger.warning(
                                "Gemini HTTP %s (%s) on key[%d] model='%s' — rotating key/model: %s",
                                status or 504,
                                type(exc).__name__,
                                key_idx,
                                model_name,
                                safe_msg,
                            )
                            if deadline - time.monotonic() <= 1.0:
                                last_exc = _BudgetExhaustedError(
                                    f"Total batas waktu Gemini ({self._timeout_seconds}s) terlampaui."
                                )
                                return False, None
                            continue
                        if self._is_rotatable_key_error(exc):
                            logger.warning(
                                "Gemini HTTP %s (%s) on key[%d] model='%s' — rotating to next API key/model: %s",
                                status or "?",
                                type(exc).__name__,
                                key_idx,
                                model_name,
                                safe_msg,
                            )
                            if deadline - time.monotonic() <= 1.0:
                                last_exc = _BudgetExhaustedError(
                                    f"Total batas waktu Gemini ({self._timeout_seconds}s) terlampaui."
                                )
                                return False, None
                            continue
                        logger.error(
                            "Gemini HTTP %s (%s) on key[%d] model='%s' — non-retryable error: %s",
                            status or "?",
                            type(exc).__name__,
                            key_idx,
                            model_name,
                            safe_msg,
                        )
                        raise
            return False, None

        ok, parsed_payload = try_models(ordered_models)
        if not ok and (saw_not_found or saw_timeout) and (deadline - time.monotonic()) > 1.5:
            if self._active_model in unavailable_models:
                self._active_model = None
            active_client = self.client
            discovered = [
                n
                for n in self.discover_models(client=active_client, force=True, prefer_fast=True)
                if n not in unavailable_models and n not in ordered_models
            ]
            ok, parsed_payload = try_models(discovered[: self._max_discovery_attempts])

        if not ok:
            raise last_exc or RuntimeError("Tidak ada model atau API key Gemini yang dapat dipakai.")
        return parsed_payload

    @staticmethod
    def _resolve_suggested_weight(
        item_name: str,
        raw_weight: Any,
        box_2d: Optional[List[int]],
        catalog: Dict[str, Dict[str, Any]],
    ) -> int:
        """Ensure suggested_weight_g is a realistic positive integer via model, catalog, or bbox fallback."""
        parsed_weight = _finite_float(raw_weight, 0.0)
        if 5.0 <= parsed_weight <= 1500.0:
            return int(round(parsed_weight))

        norm_name = VisionService.normalize_class_key(item_name)
        if norm_name in catalog:
            return max(15, safe_int(catalog[norm_name].get("default_g"), 100))

        lowered = item_name.strip().lower()
        for key, meta in catalog.items():
            cat_name = str(meta.get("name", "")).strip().lower()
            if cat_name and (cat_name in lowered or lowered in cat_name or key.replace("_", " ") in lowered):
                return max(15, safe_int(meta.get("default_g"), 100))

        return VisionService.estimate_weight_from_box(box_2d, fallback_g=100)

    @classmethod
    def _normalize_detected_items(
        cls,
        parsed_payload: Any,
        catalog: Dict[str, Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Validate, clamp coordinates/weights/nutrition, and format Gemini items."""
        raw_items: List[Dict[str, Any]] = []
        if isinstance(parsed_payload, dict):
            candidate = parsed_payload.get("items")
            if not isinstance(candidate, list):
                for value in parsed_payload.values():
                    if isinstance(value, list):
                        candidate = value
                        break
            if isinstance(candidate, list):
                raw_items = [item for item in candidate if isinstance(item, dict)]
        elif isinstance(parsed_payload, list):
            raw_items = [item for item in parsed_payload if isinstance(item, dict)]

        formatted_items: List[Dict[str, Any]] = []
        for item in raw_items[:MAX_DETECTED_ITEMS]:
            name = str(item.get("item_name") or item.get("name") or "").strip()
            if not name:
                continue

            box_2d = _clamp_box_2d(item.get("box_2d"))
            raw_weight = item.get("suggested_weight_g", item.get("weight_g"))
            suggested_g = cls._resolve_suggested_weight(name, raw_weight, box_2d, catalog)

            kcal = round(max(0.0, _finite_float(item.get("kcal_100g", item.get("calories_kcal")), 150.0)), 1)
            protein = round(max(0.0, _finite_float(item.get("protein_100g", item.get("protein_g")), 5.0)), 1)
            carbs = round(max(0.0, _finite_float(item.get("carbs_100g", item.get("carbs_g")), 20.0)), 1)
            fat = round(max(0.0, _finite_float(item.get("fat_100g", item.get("fat_g")), 5.0)), 1)
            fiber = round(max(0.0, _finite_float(item.get("fiber_100g", item.get("fiber_g")), 1.0)), 1)
            sugar = round(max(0.0, _finite_float(item.get("sugar_100g", item.get("sugar_g")), 1.0)), 1)
            sodium = max(0, int(round(max(0.0, _finite_float(item.get("sodium_100g", item.get("sodium_mg")), 200.0)))))
            conf = min(1.0, max(0.0, _finite_float(item.get("confidence"), 0.9)))

            formatted_items.append(
                {
                    "key": f"gemini_{len(formatted_items)}",
                    "item_name": name,
                    "confidence": round(conf, 3),
                    "box_2d": box_2d,
                    "suggested_weight_g": suggested_g,
                    "kcal_100g": kcal,
                    "protein_100g": protein,
                    "carbs_100g": carbs,
                    "fat_100g": fat,
                    "fiber_100g": fiber,
                    "sugar_100g": sugar,
                    "sodium_100g": sodium,
                    "per_100g_reference": {
                        "calories_kcal": kcal,
                        "protein_g": protein,
                        "carbs_g": carbs,
                        "fat_g": fat,
                        "fiber_g": fiber,
                        "sugar_g": sugar,
                        "sodium_mg": sodium,
                    },
                    "source": "GEMINI",
                }
            )
        return formatted_items

    def analyze_image(
        self,
        image: Image.Image,
        catalog: Dict[str, Dict[str, Any]],
        yolo_items: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Return every visible food/drink item with box, portion, and per-100g nutrition. Raises on failure."""
        if not self.is_active:
            raise RuntimeError("Gemini client tidak aktif.")

        yolo_ctx = build_yolo_context(yolo_items or [])
        prompt = GEMINI_FOOD_PROMPT + yolo_ctx
        retry_prompt = GEMINI_RETRY_FOOD_PROMPT + yolo_ctx
        jpeg_bytes = _make_gemini_input_jpeg(image)
        parsed_payload = self._generate_with_fallback(
            jpeg_bytes=jpeg_bytes,
            prompt=prompt,
            retry_prompt=retry_prompt,
        )
        return self._normalize_detected_items(parsed_payload, catalog)
