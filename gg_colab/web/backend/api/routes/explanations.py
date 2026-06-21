from fastapi import APIRouter, Query, Path, Request, HTTPException
from datetime import datetime

router = APIRouter()

FEATURE_NAMES = [
    "Temperature", "Precipitation", "Wind Speed", "Humidity", "Visibility",
    "sin(Hour)", "cos(Hour)", "sin(DayOfWeek)", "cos(DayOfWeek)",
    "sin(Month)", "cos(Month)", "Special Event",
]


@router.get("/explain/{zone_id}")
async def get_explanation(
    request: Request,
    zone_id: int = Path(..., ge=1, le=263),
    datetime_str: str = Query(..., alias="datetime"),
):
    """
    Returns GCR routing weights (α₁,α₂,α₃) and current context feature values
    for a given zone and datetime — used in the ExplainabilityPanel.
    """
    try:
        dt = datetime.fromisoformat(datetime_str)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid datetime: {datetime_str}")

    result = request.app.state.predictor.predict_zone(zone_id, dt)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])

    # Get raw context values at this timestep for display
    predictor  = request.app.state.predictor
    snap       = predictor._snap_to_slot(dt)
    t_idx      = predictor.ts_index.get(snap)
    ctx_values = predictor.context[t_idx].tolist() if t_idx is not None else [0.0] * 12

    return {
        "zone_id": zone_id,
        "datetime": result["datetime"],
        "routing_weights": result["routing_weights"],
        "context_features": [
            {"name": name, "value": round(float(val), 4)}
            for name, val in zip(FEATURE_NAMES, ctx_values)
        ],
        "interpretation": {
            "alpha1_label": "Spatial (Graph) Branch",
            "alpha2_label": "Temporal Branch",
            "alpha3_label": "Spatial×Temporal Interaction",
        },
    }
