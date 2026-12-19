import logging
from typing import Any, Dict, Tuple

from fastapi import HTTPException

from app.config import Settings
from app.models.schemas import MealLogCreate

try:
    from supabase import Client, create_client

    HAS_SUPABASE = True
except ImportError:
    Client = Any  # type: ignore[misc,assignment]
    create_client = None  # type: ignore[assignment]
    HAS_SUPABASE = False

logger = logging.getLogger(__name__)

FALLBACK_FOOD_MAPPING: Dict[str, Dict[str, Any]] = {
    "nasi_putih": {"name": "Nasi Putih", "default_g": 150, "kcal": 130, "p": 2.7, "c": 28.0, "f": 0.3, "fiber": 0.4, "sugar": 0.1, "sodium": 1},
    "nasi_goreng": {"name": "Nasi Goreng", "default_g": 200, "kcal": 185, "p": 5.8, "c": 26.5, "f": 6.2, "fiber": 1.2, "sugar": 2.5, "sodium": 460},
    "ayam_goreng": {"name": "Ayam Goreng", "default_g": 110, "kcal": 260, "p": 22.0, "c": 3.0, "f": 17.5, "fiber": 0.2, "sugar": 0.5, "sodium": 390},
    "paha_ayam_goreng": {"name": "Paha Ayam Goreng", "default_g": 110, "kcal": 255, "p": 21.5, "c": 3.0, "f": 17.0, "fiber": 0.2, "sugar": 0.5, "sodium": 380},
    "sunny_side_egg": {"name": "Telur Mata Sapi", "default_g": 60, "kcal": 196, "p": 13.6, "c": 0.8, "f": 15.0, "fiber": 0.0, "sugar": 0.4, "sodium": 210},
    "telur_dadar": {"name": "Telur Dadar", "default_g": 65, "kcal": 185, "p": 11.5, "c": 1.5, "f": 14.5, "fiber": 0.0, "sugar": 0.5, "sodium": 260},
    "telur_rebus": {"name": "Telur Rebus", "default_g": 55, "kcal": 155, "p": 12.6, "c": 1.1, "f": 10.6, "fiber": 0.0, "sugar": 0.6, "sodium": 124},
    "tempe_goreng": {"name": "Tempe Goreng / Orek", "default_g": 60, "kcal": 225, "p": 18.0, "c": 9.5, "f": 13.5, "fiber": 3.5, "sugar": 1.8, "sodium": 240},
    "tahu_goreng": {"name": "Tahu Goreng", "default_g": 60, "kcal": 145, "p": 10.2, "c": 3.5, "f": 10.5, "fiber": 1.2, "sugar": 0.6, "sodium": 190},
    "sambal": {"name": "Sambal", "default_g": 25, "kcal": 110, "p": 1.8, "c": 9.5, "f": 7.5, "fiber": 2.2, "sugar": 4.0, "sodium": 650},
    "indomie_goreng": {"name": "Indomie Goreng", "default_g": 150, "kcal": 255, "p": 5.5, "c": 36.0, "f": 10.5, "fiber": 1.5, "sugar": 4.2, "sodium": 640},
    "tumis_kangkung": {"name": "Tumis Kangkung", "default_g": 100, "kcal": 72, "p": 2.8, "c": 5.5, "f": 4.5, "fiber": 2.5, "sugar": 1.2, "sodium": 340},
    "pisang": {"name": "Pisang", "default_g": 100, "kcal": 89, "p": 1.1, "c": 22.8, "f": 0.3, "fiber": 2.6, "sugar": 12.2, "sodium": 1},
    "ikan_goreng": {"name": "Ikan Goreng", "default_g": 100, "kcal": 210, "p": 20.0, "c": 2.0, "f": 13.5, "fiber": 0.0, "sugar": 0.5, "sodium": 360},
    "mie_goreng": {"name": "Mie Goreng", "default_g": 180, "kcal": 195, "p": 5.5, "c": 29.0, "f": 6.5, "fiber": 1.5, "sugar": 3.0, "sodium": 520},
    "rendang_sapi": {"name": "Rendang Sapi", "default_g": 85, "kcal": 195, "p": 22.0, "c": 4.5, "f": 10.5, "fiber": 1.0, "sugar": 1.5, "sodium": 420},
    "telurgoreng": {"name": "Telur Goreng", "default_g": 60, "kcal": 196, "p": 13.6, "c": 0.8, "f": 15.0, "fiber": 0.0, "sugar": 0.4, "sodium": 210},
    "terong_balado": {"name": "Terong Balado", "default_g": 90, "kcal": 125, "p": 1.8, "c": 10.5, "f": 8.5, "fiber": 3.0, "sugar": 4.5, "sodium": 380},
}


def safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def safe_int(val: Any, default: int = 0) -> int:
    return int(round(safe_float(val, float(default))))


def is_missing_table_error(exc: Exception) -> bool:
    """Detect PostgREST missing-table schema cache errors (PGRST205)."""
    msg = str(exc)
    return "PGRST205" in msg or "Could not find the table" in msg


def format_meal_log_row(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "date": str(row["log_date"]),
        "mealType": row["meal_type"],
        "title": row["title"],
        "kcal": safe_int(row.get("kcal"), 0),
        "p": safe_float(row.get("p"), 0.0),
        "c": safe_float(row.get("c"), 0.0),
        "f": safe_float(row.get("f"), 0.0),
        "fiber": safe_float(row.get("fiber"), 0.0),
        "sugar": safe_float(row.get("sugar"), 0.0),
        "sodium": safe_int(row.get("sodium"), 0),
    }


def _raise_supabase_http_error(exc: Exception) -> None:
    if is_missing_table_error(exc):
        raise HTTPException(
            status_code=503,
            detail="Tabel 'public.meal_logs' belum dibuat di Supabase. Jalankan supabase_schema.sql di Supabase SQL Editor.",
        ) from exc
    raise HTTPException(status_code=500, detail=f"Supabase error: {exc}") from exc


class SupabaseService:
    """Manages catalog lookup and meal_logs CRUD against Supabase with local fallback."""

    def __init__(self, settings: Settings) -> None:
        self.client: Optional[Client] = None
        url = settings.supabase_url
        key = settings.supabase_key

        if HAS_SUPABASE and url.startswith(("http://", "https://")) and len(key) > 15:
            try:
                self.client = create_client(url, key)
                logger.info("Supabase client initialized")
            except Exception as exc:
                logger.warning("Failed to initialize Supabase client: %s", exc)
        else:
            logger.info("Supabase credentials not configured; running in local fallback mode")

    @property
    def is_connected(self) -> bool:
        return self.client is not None

    def get_catalog_with_source(self) -> Tuple[Dict[str, Dict[str, Any]], str]:
        if self.client is not None:
            try:
                res = self.client.table("food_catalog").select("*").order("name").execute()
                if res.data:
                    catalog = {
                        row["class_key"]: {
                            "name": row["name"],
                            "default_g": max(15, safe_int(row.get("default_g"), 100)),
                            "kcal": safe_float(row.get("kcal"), 0.0),
                            "p": safe_float(row.get("p"), 0.0),
                            "c": safe_float(row.get("c"), 0.0),
                            "f": safe_float(row.get("f"), 0.0),
                            "fiber": safe_float(row.get("fiber"), 0.0),
                            "sugar": safe_float(row.get("sugar"), 0.0),
                            "sodium": safe_int(row.get("sodium"), 0),
                        }
                        for row in res.data
                    }
                    return catalog, "SUPABASE"
            except Exception as exc:
                logger.warning("Falling back to local food catalog due to Supabase error: %s", exc)
        return FALLBACK_FOOD_MAPPING, "LOCAL_FALLBACK"

    def get_meal_logs(self) -> Dict[str, Any]:
        if self.client is None:
            return {"logs": [], "source": "NO_SUPABASE"}
        try:
            res = self.client.table("meal_logs").select("*").order("id", desc=False).execute()
            formatted = [format_meal_log_row(row) for row in (res.data or [])]
            return {"logs": formatted, "source": "SUPABASE"}
        except Exception as exc:
            if is_missing_table_error(exc):
                logger.warning("Supabase table meal_logs missing: %s", exc)
                return {
                    "logs": [],
                    "source": "SUPABASE_TABLE_MISSING",
                    "detail": "Tabel 'public.meal_logs' belum dibuat di Supabase. Jalankan supabase_schema.sql di Supabase SQL Editor.",
                }
            raise HTTPException(status_code=500, detail=f"Supabase error: {exc}") from exc

    def create_meal_log(self, payload: MealLogCreate) -> Dict[str, Any]:
        if self.client is None:
            raise HTTPException(status_code=503, detail="Supabase belum terhubung")
        try:
            res = self.client.table("meal_logs").insert({
                "log_date": payload.date,
                "meal_type": payload.mealType,
                "title": payload.title,
                "kcal": int(round(payload.kcal)),
                "p": float(payload.p),
                "c": float(payload.c),
                "f": float(payload.f),
                "fiber": float(payload.fiber),
                "sugar": float(payload.sugar),
                "sodium": int(round(payload.sodium)),
            }).execute()
            if not res.data:
                raise HTTPException(status_code=500, detail="Supabase error: Data gagal disimpan")
            return {"log": format_meal_log_row(res.data[0])}
        except HTTPException:
            raise
        except Exception as exc:
            _raise_supabase_http_error(exc)

    def clear_logs_by_date(self, log_date: str) -> Dict[str, str]:
        if self.client is None:
            raise HTTPException(status_code=503, detail="Supabase belum terhubung")
        try:
            self.client.table("meal_logs").delete().eq("log_date", log_date).execute()
            return {"cleared_date": log_date}
        except Exception as exc:
            _raise_supabase_http_error(exc)

    def delete_meal_log(self, log_id: int) -> Dict[str, int]:
        if self.client is None:
            raise HTTPException(status_code=503, detail="Supabase belum terhubung")
        try:
            self.client.table("meal_logs").delete().eq("id", log_id).execute()
            return {"deleted_id": log_id}
        except Exception as exc:
            _raise_supabase_http_error(exc)
