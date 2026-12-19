import asyncio
import base64
import logging
import re
from contextlib import asynccontextmanager
from typing import Any, List, Optional, Tuple

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.config import BASE_DIR, Settings, load_settings
from app.models.schemas import (
    HealthResponse,
    ImageSize,
    MealLogCreate,
    PredictResponse,
)
from app.services.gemini_service import GeminiService, describe_gemini_error
from app.services.supabase_service import SupabaseService
from app.services.vision_service import VisionService, merge_hybrid_detections

DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    logging.getLogger().setLevel(getattr(logging, settings.log_level, logging.INFO))

    model_path = settings.resolve_yolo_model_path()
    vision_service = await asyncio.to_thread(
        VisionService,
        model_path,
        settings.yolo_iou_threshold,
    )
    gemini_service = GeminiService(settings)
    supabase_service = SupabaseService(settings)

    app.state.settings = settings
    app.state.vision_service = vision_service
    app.state.gemini_service = gemini_service
    app.state.supabase_service = supabase_service

    logger.info(
        "Startup ready | engine=%s | classes=%d | gemini=%s (%s, keys=%d) | supabase=%s",
        vision_service.engine_label,
        len(vision_service.class_names),
        gemini_service.is_active,
        gemini_service.active_model,
        gemini_service.key_count,
        supabase_service.is_connected,
    )
    try:
        yield
    finally:
        gemini_service.close()
        logger.info("Shutdown complete")


def create_app() -> FastAPI:
    initial_settings = load_settings()
    application = FastAPI(
        title=initial_settings.app_title,
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=initial_settings.cors_allow_origins,
        allow_credentials=initial_settings.cors_allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return application


app = create_app()


def _get_services(request: Request) -> Tuple[Settings, VisionService, GeminiService, SupabaseService]:
    state = request.app.state
    return state.settings, state.vision_service, state.gemini_service, state.supabase_service


@app.get("/")
async def serve_web_app():
    index_path = BASE_DIR / "index.html"
    if index_path.is_file():
        return FileResponse(str(index_path))
    return {"status": "online"}


@app.get("/api/health", response_model=HealthResponse)
async def health_check(request: Request):
    _, vision_service, gemini_service, supabase_service = _get_services(request)
    return HealthResponse(
        status="online",
        vision_engine=vision_service.engine_label,
        vision_model_path=vision_service.model_path,
        model_classes=vision_service.class_names,
        hybrid_gemini_active=gemini_service.is_active,
        gemini_model=gemini_service.active_model,
        gemini_key_count=gemini_service.key_count,
        supabase_connected=supabase_service.is_connected,
    )


@app.get("/api/foods")
async def get_food_catalog(request: Request):
    _, _, _, supabase_service = _get_services(request)
    catalog, source = await asyncio.to_thread(supabase_service.get_catalog_with_source)
    return {"foods": catalog, "source": source}


@app.get("/api/logs")
async def get_meal_logs(request: Request):
    _, _, _, supabase_service = _get_services(request)
    return await asyncio.to_thread(supabase_service.get_meal_logs)


@app.post("/api/logs")
async def create_meal_log(payload: MealLogCreate, request: Request):
    _, _, _, supabase_service = _get_services(request)
    return await asyncio.to_thread(supabase_service.create_meal_log, payload)


@app.delete("/api/logs/date/{log_date}")
async def clear_logs_by_date(log_date: str, request: Request):
    if not DATE_PATTERN.match(log_date):
        raise HTTPException(status_code=400, detail="Format tanggal harus YYYY-MM-DD.")
    _, _, _, supabase_service = _get_services(request)
    return await asyncio.to_thread(supabase_service.clear_logs_by_date, log_date)


@app.delete("/api/logs/{log_id}")
async def delete_meal_log(log_id: int, request: Request):
    _, _, _, supabase_service = _get_services(request)
    return await asyncio.to_thread(supabase_service.delete_meal_log, log_id)


@app.post("/predict", response_model=PredictResponse)
async def predict_food(
    request: Request,
    file: UploadFile = File(...),
    confidence: float = Query(default=0.25, ge=0.05, le=0.95),
):
    settings, vision_service, gemini_service, supabase_service = _get_services(request)

    image_bytes = await file.read()
    VisionService.validate_upload_metadata(file.content_type, len(image_bytes), settings)

    image, clean_jpeg_bytes = await asyncio.to_thread(VisionService.prepare_clean_jpeg, image_bytes)
    clean_b64 = base64.b64encode(clean_jpeg_bytes).decode("utf-8")
    clean_data_url = f"data:image/jpeg;base64,{clean_b64}"

    catalog, _ = await asyncio.to_thread(supabase_service.get_catalog_with_source)

    warnings: List[str] = []

    # YOLO26 runs first so its precise boxes can be passed to Gemini as grounding context.
    yolo_items: List[dict] = []
    yolo_annotated_b64: Optional[str] = None
    yolo_failed = False
    try:
        yolo_items, yolo_annotated_b64 = await asyncio.to_thread(
            vision_service.predict_and_format, image, confidence, catalog
        )
    except Exception as exc:
        yolo_failed = True
        logger.error("YOLO26 inference failed: %s", exc)
        warnings.append("YOLO26 lokal gagal dijalankan; hasil hanya berasal dari Gemini.")

    gemini_items: Optional[List[dict]] = None
    if gemini_service.is_active:
        try:
            gemini_items = await asyncio.to_thread(gemini_service.analyze_image, image, catalog, yolo_items)
        except Exception as exc:
            logger.warning("Gemini analysis failed, falling back to YOLO26: %s", exc)
            warnings.append(describe_gemini_error(exc))
    else:
        warnings.append(
            f"Gemini Vision tidak aktif (GEMINI_API_KEY belum diisi). Hasil hanya dari YOLO26 lokal untuk {len(vision_service.class_names)} kelas makanan."
        )

    if yolo_failed and gemini_items is None:
        raise HTTPException(status_code=500, detail="Gagal menjalankan inferensi YOLO26 maupun Gemini Vision.")

    duplicates = 0
    if gemini_items is not None:
        final_items, duplicates = merge_hybrid_detections(yolo_items, gemini_items, settings.hybrid_merge_iou)
        source = "HYBRID_YOLO26_GEMINI"
        gemini_model_used: Optional[str] = gemini_service.active_model
    else:
        final_items = yolo_items
        source = "CUSTOM_YOLO26_MODEL"
        gemini_model_used = None

    if final_items:
        annotated_b64 = await asyncio.to_thread(vision_service.draw_hybrid_boxes, image, final_items)
    else:
        annotated_b64 = yolo_annotated_b64 or clean_b64

    logger.info(
        "Predict | source=%s | yolo=%d | gemini=%d | duplicates=%d | final=%d",
        source, len(yolo_items), len(gemini_items or []), duplicates, len(final_items),
    )

    return PredictResponse(
        source=source,
        vision_model=vision_service.engine_label,
        gemini_model_used=gemini_model_used,
        total_detected=len(final_items),
        total_with_box=sum(1 for item in final_items if item.get("box_2d")),
        image_size=ImageSize(width=image.width, height=image.height),
        annotated_image=f"data:image/jpeg;base64,{annotated_b64}",
        clean_image=clean_data_url,
        detected_items=final_items,
        warning=" ".join(warnings) or None,
        yolo_detected=len(yolo_items),
        gemini_detected=len(gemini_items or []),
        merged_duplicates=duplicates,
    )
