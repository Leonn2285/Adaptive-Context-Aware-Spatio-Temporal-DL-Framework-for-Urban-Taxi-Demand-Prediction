"""
Data service: loads zone GeoJSON for map rendering.
"""
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.utils.config import DATA_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataService:
    def __init__(self) -> None:
        processed = DATA_DIR / "processed"
        self.zone_meta: pd.DataFrame | None = None
        self.geojson: dict | None = None

        meta_path = processed / "zone_metadata.csv"
        if meta_path.exists():
            self.zone_meta = pd.read_csv(meta_path)

        # Try to build GeoJSON from shapefile
        shp_path = DATA_DIR / "raw" / "taxi_zones" / "taxi_zones.shp"
        geojson_cache = processed / "taxi_zones.geojson"

        if geojson_cache.exists():
            self.geojson = json.loads(geojson_cache.read_text())
        elif shp_path.exists():
            try:
                import geopandas as gpd
                gdf = gpd.read_file(shp_path).to_crs("EPSG:4326")
                self.geojson = json.loads(gdf.to_json())
                geojson_cache.write_text(json.dumps(self.geojson))
                logger.info("Built zone GeoJSON from shapefile.")
            except Exception as e:
                logger.warning(f"Could not build GeoJSON: {e}")
        else:
            logger.warning("No zone shapefile found; map will use approximate centroids.")

    def get_zones_geojson(self, predictions: list | None = None) -> dict:
        """Return zone GeoJSON with optional demand predictions merged as properties."""
        if self.geojson is None:
            return self._centroid_geojson(predictions)

        fc = self.geojson.copy()
        if predictions is not None:
            for feat in fc.get("features", []):
                zone_id = int(feat["properties"].get("LocationID", 0))
                zone_idx = zone_id - 1
                if 0 <= zone_idx < len(predictions):
                    preds = predictions[zone_idx]
                    feat["properties"]["demand_t1"] = round(float(preds[0]), 2)
                    feat["properties"]["demand_t2"] = round(float(preds[1]), 2)
                    feat["properties"]["demand_t3"] = round(float(preds[2]), 2)
        return fc

    def _centroid_geojson(self, predictions: list | None = None) -> dict:
        """Fallback: point GeoJSON using centroids when shapefile unavailable."""
        if self.zone_meta is None:
            return {"type": "FeatureCollection", "features": []}

        features = []
        for _, row in self.zone_meta.iterrows():
            zone_id = int(row["zone_id"])
            props   = {"LocationID": zone_id, "zone": row.get("zone", ""), "borough": row.get("borough", "")}
            if predictions is not None:
                idx = zone_id - 1
                if 0 <= idx < len(predictions):
                    props["demand_t1"] = round(float(predictions[idx][0]), 2)
            features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [float(row["lon"]), float(row["lat"])]},
                "properties": props,
            })
        return {"type": "FeatureCollection", "features": features}
