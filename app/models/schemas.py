from typing import List, Optional

from pydantic import BaseModel, Field, field_validator

VALID_MEAL_TYPES = {"BREAKFAST", "LUNCH", "DINNER", "SNACK"}


class MealLogCreate(BaseModel):
    date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    mealType: str
    title: str = Field(..., min_length=1, max_length=500)
    kcal: int = Field(..., ge=0, le=50000)
    p: float = Field(..., ge=0)
    c: float = Field(..., ge=0)
    f: float = Field(..., ge=0)
    fiber: float = Field(default=0.0, ge=0)
    sugar: float = Field(default=0.0, ge=0)
    sodium: int = Field(default=0, ge=0)

    @field_validator("mealType")
    @classmethod
    def validate_meal_type(cls, value: str) -> str:
        normalized = value.strip().upper()
        if normalized not in VALID_MEAL_TYPES:
            raise ValueError(f"mealType harus salah satu dari: {', '.join(sorted(VALID_MEAL_TYPES))}")
        return normalized

    @field_validator("title")
    @classmethod
    def strip_title(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("title tidak boleh kosong")
        return cleaned


class MealLogOut(MealLogCreate):
    id: int


class NutritionPer100g(BaseModel):
    calories_kcal: float
    protein_g: float
    carbs_g: float
    fat_g: float
    fiber_g: float
    sugar_g: float
    sodium_mg: int


class DetectedFoodItem(BaseModel):
    key: str
    item_name: str
    confidence: float
    box_2d: Optional[List[int]] = None
    suggested_weight_g: int = Field(..., gt=0)
    kcal_100g: float
    protein_100g: float
    carbs_100g: float
    fat_100g: float
    fiber_100g: float
    sugar_100g: float
    sodium_100g: int
    per_100g_reference: NutritionPer100g
    source: Optional[str] = None


class ImageSize(BaseModel):
    width: int
    height: int


class PredictResponse(BaseModel):
    source: str
    vision_model: str
    gemini_model_used: Optional[str] = None
    total_detected: int
    total_with_box: int
    image_size: ImageSize
    annotated_image: str
    clean_image: str
    detected_items: List[DetectedFoodItem]
    warning: Optional[str] = None
    yolo_detected: int = 0
    gemini_detected: int = 0
    merged_duplicates: int = 0


class HealthResponse(BaseModel):
    status: str
    vision_engine: str
    vision_model_path: str
    model_classes: List[str]
    hybrid_gemini_active: bool
    gemini_model: str
    gemini_key_count: int = 0
    supabase_connected: bool


class GeminiDetectedItem(BaseModel):
    item_name: str
    box_2d: List[int] = Field(..., min_length=4, max_length=4)
    confidence: float
    suggested_weight_g: float
    kcal_100g: float
    protein_100g: float
    carbs_100g: float
    fat_100g: float
    fiber_100g: float
    sugar_100g: float
    sodium_100g: float


class GeminiFoodAnalysis(BaseModel):
    items: List[GeminiDetectedItem]
