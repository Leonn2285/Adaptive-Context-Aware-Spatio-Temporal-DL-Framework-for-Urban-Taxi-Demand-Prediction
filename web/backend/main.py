"""
CAST-Net Web Backend — FastAPI application.
Serves prediction endpoints for the interactive visualization dashboard.

Endpoints:
  GET /api/v1/heatmap?datetime=YYYY-MM-DDTHH:MM:SS
      → GeoJSON FeatureCollection with predicted demand per zone
  GET /api/v1/predictions/{zone_id}?datetime=YYYY-MM-DDTHH:MM:SS
      → 3-step ahead demand predictions for a single zone
  GET /api/v1/explain/{zone_id}?datetime=YYYY-MM-DDTHH:MM:SS
      → GCR routing weights + top context feature importances
  GET /health
      → Service health check
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from web.backend.api.routes import predictions, heatmap, explanations, health

app = FastAPI(
    title="CAST-Net Urban Taxi Demand Prediction API",
    description="Context-Adaptive Spatio-Temporal Network for NYC taxi demand forecasting",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

app.include_router(health.router,       tags=["Health"])
app.include_router(predictions.router,  prefix="/api/v1", tags=["Predictions"])
app.include_router(heatmap.router,      prefix="/api/v1", tags=["Heatmap"])
app.include_router(explanations.router, prefix="/api/v1", tags=["Explainability"])


@app.on_event("startup")
async def startup_event():
    from web.backend.services.prediction_service import PredictionService
    from web.backend.services.data_service import DataService
    app.state.predictor  = PredictionService()
    app.state.data_svc   = DataService()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
