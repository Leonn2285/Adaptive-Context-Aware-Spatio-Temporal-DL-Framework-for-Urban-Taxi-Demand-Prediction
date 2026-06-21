from fastapi import APIRouter, Query, Request, HTTPException
from datetime import datetime

router = APIRouter()


@router.get("/heatmap")
async def get_heatmap(
    request: Request,
    datetime_str: str = Query(..., alias="datetime", description="ISO format: 2019-06-15T08:00:00"),
):
    """
    Returns a GeoJSON FeatureCollection with predicted demand per zone
    for 3 future time steps (15, 30, 45 min ahead).
    """
    try:
        dt = datetime.fromisoformat(datetime_str)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid datetime format: {datetime_str}")

    result = request.app.state.predictor.predict_all_zones(dt)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])

    geojson = request.app.state.data_svc.get_zones_geojson(result["predictions"])
    return {
        "datetime": result["datetime"],
        "horizons_min": result["horizons_min"],
        "routing_weights": result["routing_weights"],
        "zones": geojson,
    }
