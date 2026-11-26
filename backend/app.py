"""
FastAPI Backend — HGT H2 Quán ăn Đà Nẵng
"""
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import List, Optional
from pathlib import Path
import uvicorn

from backend.model_loader import HGTRecommendationEngine

app = FastAPI(title="HGT Đà Nẵng Food Recommender", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Singleton engine
engine = HGTRecommendationEngine()

BASE_DIR     = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"


# ─── Request schema ────────────────────────────────────────────────────────────
class RecommendRequest(BaseModel):
    keyword: Optional[str] = ""
    weights: Optional[List[float]] = None
    top_k:   Optional[int] = Field(default=10, ge=1, le=50)


# ─── API routes ────────────────────────────────────────────────────────────────
@app.get("/api/config")
def api_config():
    return {
        "model":          "HGTBusinessPredictor (H2 Đà Nẵng)",
        "criteria":       engine.rating_cols,
        "total_businesses": len(engine.businesses),
        "hidden":         engine.hidden,
        "city":           "Đà Nẵng",
        "map_center":     [16.047, 108.206],
        "map_bounds": {
            "sw": [15.96, 108.08],
            "ne": [16.13, 108.32],
        },
    }


@app.get("/api/businesses")
def api_businesses(limit: int = Query(default=1500, le=1500)):
    """Tất cả quán ăn (nhẹ) để vẽ marker nền trên bản đồ."""
    return engine.get_all_businesses_light(limit=limit)


@app.get("/api/districts")
def api_districts():
    return engine.get_districts()


@app.get("/api/categories")
def api_categories():
    return engine.get_categories()


@app.post("/api/recommend")
def api_recommend(req: RecommendRequest):
    """Gợi ý quán ăn theo từ khóa + trọng số TOPSIS."""
    try:
        return engine.recommend(
            keyword=req.keyword or "",
            custom_weights=req.weights,
            top_k=req.top_k or 10,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── Serve frontend ────────────────────────────────────────────────────────────
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def serve_index():
        return FileResponse(FRONTEND_DIR / "index.html")


if __name__ == "__main__":
    uvicorn.run("backend.app:app", host="127.0.0.1", port=8000, reload=False)
