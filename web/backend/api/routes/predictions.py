from fastapi import APIRouter, Query, Path, Request, HTTPException
from datetime import datetime

router = APIRouter()


@router.get("/predictions/{zone_id}")
async def get_prediction(
    request: Request,
    zone_id: int = Path(..., ge=1, le=263, description="NYC Taxi Zone ID (1–263)"),
    datetime_str: str = Query(..., alias="datetime"),
):
    """3-step ahead demand predictions for a single zone."""
    try:
        dt = datetime.fromisoformat(datetime_str)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid datetime: {datetime_str}")

    result = request.app.state.predictor.predict_zone(zone_id, dt)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result
