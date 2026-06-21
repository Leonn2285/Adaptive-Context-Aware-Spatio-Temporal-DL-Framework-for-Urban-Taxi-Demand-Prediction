"""
Download NYC TLC Yellow Taxi data and NYC taxi zone shapefile.
Data source: AWS public S3 bucket (no credentials required).
"""
import os
import sys
import requests
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import DATA_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)

TLC_BASE = "https://d37ci6vzurychx.cloudfront.net/trip-data"
ZONE_SHAPEFILE_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"
MONTHS = [f"2019-{m:02d}" for m in range(1, 7)]   # Jan–Jun 2019


def download_file(url: str, dest: Path) -> None:
    if dest.exists():
        logger.info(f"Already exists: {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Downloading {url}")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
                bar.update(len(chunk))


def download_tlc_data(raw_dir: Path = DATA_DIR / "raw" / "nyc_tlc") -> None:
    for month in MONTHS:
        url = f"{TLC_BASE}/yellow_tripdata_{month}.parquet"
        download_file(url, raw_dir / f"yellow_tripdata_{month}.parquet")


def download_taxi_zones(raw_dir: Path = DATA_DIR / "raw" / "taxi_zones") -> None:
    import zipfile
    zip_path = raw_dir / "taxi_zones.zip"
    download_file(ZONE_SHAPEFILE_URL, zip_path)
    if not (raw_dir / "taxi_zones.shp").exists():
        logger.info("Extracting shapefile...")
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(raw_dir)


if __name__ == "__main__":
    download_tlc_data()
    download_taxi_zones()
    logger.info("All raw data downloaded.")
