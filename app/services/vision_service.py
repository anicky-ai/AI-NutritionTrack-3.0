import base64
import io
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import cv2
from fastapi import HTTPException
from PIL import Image, ImageDraw, ImageFont, ImageOps
from ultralytics import YOLO

from app.config import Settings
from app.services.supabase_service import safe_float, safe_int

logger = logging.getLogger(__name__)

# High-contrast editorial palette for bounding boxes rendered on food photos.
BOX_COLORS: List[Tuple[int, int, int]] = [
    (42, 87, 62),
    (196, 102, 31),
    (184, 59, 55),
    (36, 98, 138),
    (128, 72, 132),
    (22, 118, 109),
    (168, 116, 20),
    (102, 74, 58),
    (168, 46, 92),
    (66, 84, 148),
]

ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "WEBP", "MPO"}


def _load_label_font(size: int) -> ImageFont.ImageFont:
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


class VisionService:
    """Wraps Ultralytics YOLO26 inference, upload validation, and bounding box rendering."""

    def __init__(self, model_path: str, iou_threshold: float = 0.45) -> None:
        self.model_path = model_path
        self.iou_threshold = iou_threshold
        logger.info("Loading YOLO26 model from %s", model_path)
        self.model = YOLO(model_path)

    @property
    def engine_label(self) -> str:
        return "YOLO26"

    @property
    def class_names(self) -> List[str]:
        names = getattr(self.model, "names", {}) or {}
        if isinstance(names, dict):
            return [str(v) for v in names.values()]
        return [str(v) for v in names]

    @staticmethod
    def validate_upload_metadata(
        content_type: Optional[str],
        size_bytes: int,
        settings: Settings,
    ) -> None:
        if size_bytes <= 0:
            raise HTTPException(status_code=400, detail="File gambar kosong.")
        if size_bytes > settings.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Ukuran file melebihi batas maksimal {settings.max_upload_size_mb} MB.",
            )
        if content_type:
            normalized_ct = content_type.split(";")[0].strip().lower()
            allowed = set(settings.allowed_image_mime_types) | {"application/octet-stream"}
            if normalized_ct not in allowed:
                raise HTTPException(
                    status_code=415,
                    detail="Format file tidak didukung. Gunakan gambar JPG, PNG, atau WEBP.",
                )

    @staticmethod
    def prepare_clean_jpeg(image_bytes: bytes) -> Tuple[Image.Image, bytes]:
        """Decode image, apply EXIF orientation, flatten alpha, and resize longest edge to 800px."""
        try:
            with Image.open(io.BytesIO(image_bytes)) as raw_image:
                if raw_image.format and raw_image.format.upper() not in ALLOWED_PIL_FORMATS:
                    raise HTTPException(
                        status_code=415,
                        detail="Format gambar tidak didukung. Gunakan JPG, PNG, atau WEBP.",
                    )
                transposed = ImageOps.exif_transpose(raw_image)
                has_alpha = (
                    transposed.mode in ("RGBA", "LA")
                    or (transposed.mode == "P" and "transparency" in transposed.info)
                )
                if has_alpha:
                    rgba = transposed.convert("RGBA")
                    background = Image.new("RGB", rgba.size, (255, 255, 255))
                    background.paste(rgba, mask=rgba.split()[3])
                    rgb_image = background
                else:
                    rgb_image = transposed.convert("RGB")
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail="File gambar tidak valid atau rusak.") from exc

        if max(rgb_image.size) > 800:
            rgb_image.thumbnail((800, 800))

        jpeg_buffer = io.BytesIO()
        rgb_image.save(jpeg_buffer, format="JPEG", quality=85)
        return rgb_image, jpeg_buffer.getvalue()

    @staticmethod
    def normalize_box_2d(raw_box: Any) -> Optional[List[int]]:
        """Clamp [ymin, xmin, ymax, xmax] to 0-1000 scale and reject degenerate boxes."""
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
            return None
        vals = [min(1000, max(0, safe_int(v, -1))) for v in raw_box]
        ymin, xmin, ymax, xmax = vals
        if ymin > ymax:
            ymin, ymax = ymax, ymin
        if xmin > xmax:
            xmin, xmax = xmax, xmin
        if ymax - ymin < 2 or xmax - xmin < 2:
            return None
        return [ymin, xmin, ymax, xmax]

    @staticmethod
    def estimate_weight_from_box(box_2d: Optional[List[int]], fallback_g: int = 100) -> int:
        """Estimate a realistic serving weight in grams from normalized bbox coverage."""
        baseline = max(15, int(fallback_g))
        if not box_2d or len(box_2d) != 4:
            return baseline
        ymin, xmin, ymax, xmax = box_2d
        area_ratio = max(0.0, ((ymax - ymin) * (xmax - xmin)) / 1_000_000.0)
        # Scale gently around baseline so small garnishes stay light and large bowls stay realistic.
        scale = 0.65 + min(1.35, area_ratio * 3.0)
        estimated = int(round(baseline * scale))
        return max(25, min(350, estimated))

    @staticmethod
    def draw_hybrid_boxes(image: Image.Image, items: List[Dict[str, Any]]) -> str:
        """Render clean numbered bounding boxes on a copy of the image and return base64 JPEG."""
        canvas = image.copy().convert("RGB")
        draw = ImageDraw.Draw(canvas)
        width, height = canvas.size
        line_w = max(2, round(min(width, height) / 210))
        font = _load_label_font(max(12, round(min(width, height) / 36)))

        for idx, item in enumerate(items):
            box = item.get("box_2d")
            if not box:
                continue
            ymin, xmin, ymax, xmax = box
            x0, y0 = xmin / 1000 * width, ymin / 1000 * height
            x1, y1 = xmax / 1000 * width, ymax / 1000 * height
            color = BOX_COLORS[idx % len(BOX_COLORS)]
            draw.rectangle([x0, y0, x1, y1], outline=color, width=line_w)

            label = f"{idx + 1}. {item.get('item_name', 'Makanan')} {round(safe_float(item.get('confidence'), 0) * 100)}%"
            tb = draw.textbbox((0, 0), label, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            pad = 4
            lx = min(max(0, x0), max(0, width - tw - 2 * pad))
            ly = y0 - th - 2 * pad
            if ly < 0:
                ly = y0 + line_w
            draw.rectangle([lx, ly, lx + tw + 2 * pad, ly + th + 2 * pad], fill=color)
            draw.text((lx + pad - tb[0], ly + pad - tb[1]), label, fill=(255, 255, 255), font=font)

        buf = io.BytesIO()
        canvas.save(buf, format="JPEG", quality=88)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    @staticmethod
    def normalize_class_key(label: Any) -> str:
        """Normalize a YOLO class label to match food_catalog.class_key (e.g. 'TelurGoreng' -> 'telurgoreng')."""
        return re.sub(r"\s+", "_", str(label or "").strip().lower())

    def predict_and_format(
        self,
        image: Image.Image,
        confidence: float,
        catalog: Dict[str, Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Run YOLO26 inference synchronously (called off the event loop) and format detected items."""
        results = self.model.predict(image, conf=confidence, iou=self.iou_threshold, verbose=False)
        annotated_bgr = results[0].plot()
        ok, encoded_img = cv2.imencode(".jpg", annotated_bgr)
        if ok:
            yolo_plot_b64 = base64.b64encode(encoded_img.tobytes()).decode("utf-8")
        else:
            yolo_plot_b64 = self.draw_hybrid_boxes(image, [])

        detected_items: List[Dict[str, Any]] = []
        for res in results:
            img_h, img_w = res.orig_shape[:2]
            if res.boxes is None:
                continue
            for box in res.boxes:
                cls_id = int(box.cls[0])
                key = self.normalize_class_key(self.model.names[cls_id])
                x0, y0, x1, y1 = [float(v) for v in box.xyxy[0].tolist()]
                box_2d = self.normalize_box_2d([
                    y0 / img_h * 1000,
                    x0 / img_w * 1000,
                    y1 / img_h * 1000,
                    x1 / img_w * 1000,
                ])
                # One item per instance so each precise box can be matched against Gemini.
                detected_items.append(
                    self._build_catalog_item(key, float(box.conf[0]), box_2d, catalog)
                )

        detected_items.sort(key=lambda item: item["confidence"], reverse=True)
        annotated_b64 = self.draw_hybrid_boxes(image, detected_items) if detected_items else yolo_plot_b64
        return detected_items, annotated_b64

    def _build_catalog_item(
        self,
        key: str,
        confidence: float,
        box_2d: Optional[List[int]],
        catalog: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        in_catalog = key in catalog
        meta = catalog.get(
            key,
            {
                "name": key.replace("_", " ").title(),
                "default_g": 100,
                "kcal": 150,
                "p": 8.0,
                "c": 18.0,
                "f": 5.0,
                "fiber": 1.0,
                "sugar": 2.0,
                "sodium": 300,
            },
        )
        if in_catalog:
            suggested_g = max(15, min(600, safe_int(meta.get("default_g"), 100)))
        else:
            suggested_g = self.estimate_weight_from_box(box_2d, 100)

        kcal = round(safe_float(meta.get("kcal"), 150.0), 1)
        protein = round(safe_float(meta.get("p"), 8.0), 1)
        carbs = round(safe_float(meta.get("c"), 18.0), 1)
        fat = round(safe_float(meta.get("f"), 5.0), 1)
        fiber = round(safe_float(meta.get("fiber"), 1.0), 1)
        sugar = round(safe_float(meta.get("sugar"), 2.0), 1)
        sodium = safe_int(meta.get("sodium"), 300)

        return {
            "key": key,
            "item_name": str(meta["name"]),
            "confidence": round(confidence, 3),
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
            "source": "YOLO26",
        }


def box_iou(box_a: Optional[List[int]], box_b: Optional[List[int]]) -> float:
    """IoU of two [ymin, xmin, ymax, xmax] boxes on the 0-1000 scale."""
    if not box_a or not box_b:
        return 0.0
    ay0, ax0, ay1, ax1 = box_a
    by0, bx0, by1, bx1 = box_b
    inter_h = max(0, min(ay1, by1) - max(ay0, by0))
    inter_w = max(0, min(ax1, bx1) - max(ax0, bx0))
    inter = inter_h * inter_w
    if inter <= 0:
        return 0.0
    union = (ay1 - ay0) * (ax1 - ax0) + (by1 - by0) * (bx1 - bx0) - inter
    return inter / union if union > 0 else 0.0


def _normalize_name(name: Any) -> str:
    cleaned = re.sub(r"[^a-z0-9 ]+", " ", str(name or "").lower().replace("_", " "))
    return re.sub(r"\s+", " ", cleaned).strip()


def names_match(name_a: Any, name_b: Any) -> bool:
    a, b = _normalize_name(name_a), _normalize_name(name_b)
    if not a or not b:
        return False
    return a == b or a in b or b in a


def merge_hybrid_detections(
    yolo_items: List[Dict[str, Any]],
    gemini_items: List[Dict[str, Any]],
    iou_threshold: float = 0.5,
) -> Tuple[List[Dict[str, Any]], int]:
    """Keep YOLO26 boxes and catalog nutrition for matched objects, add Gemini-only items, drop duplicates.

    A Gemini item duplicates a YOLO26 item when IoU > iou_threshold, or when names match with
    a smaller overlap (Gemini boxes are looser than YOLO26 boxes). Returns (items, duplicates_dropped).
    """
    merged: List[Dict[str, Any]] = [dict(item) for item in yolo_items]
    yolo_count = len(merged)
    weight_taken = [False] * yolo_count
    duplicates = 0

    for g_item in gemini_items:
        g_box = g_item.get("box_2d")
        best_idx, best_iou = -1, 0.0
        for idx in range(yolo_count):
            iou = box_iou(merged[idx].get("box_2d"), g_box)
            if iou > best_iou:
                best_idx, best_iou = idx, iou

        same_name_idx = next(
            (idx for idx in range(yolo_count) if names_match(merged[idx]["item_name"], g_item["item_name"])
             and (g_box is None or box_iou(merged[idx].get("box_2d"), g_box) > 0.2)),
            -1,
        )

        match_idx = best_idx if best_iou > iou_threshold else same_name_idx
        if match_idx >= 0:
            duplicates += 1
            target = merged[match_idx]
            target["source"] = "YOLO26+GEMINI"
            target["confidence"] = round(max(target["confidence"], g_item.get("confidence", 0.0)), 3)
            # Gemini sees the actual portion; catalog default_g is only a generic serving.
            if not weight_taken[match_idx] and g_item.get("suggested_weight_g", 0) > 0:
                target["suggested_weight_g"] = int(g_item["suggested_weight_g"])
                weight_taken[match_idx] = True
            continue

        is_gemini_dup = any(
            names_match(existing["item_name"], g_item["item_name"])
            and box_iou(existing.get("box_2d"), g_box) > iou_threshold
            for existing in merged[yolo_count:]
        )
        if is_gemini_dup:
            duplicates += 1
            continue

        added = dict(g_item)
        added["source"] = "GEMINI"
        merged.append(added)

    gemini_idx = 0
    for item in merged[yolo_count:]:
        item["key"] = f"gemini_{gemini_idx}"
        gemini_idx += 1
    return merged, duplicates
