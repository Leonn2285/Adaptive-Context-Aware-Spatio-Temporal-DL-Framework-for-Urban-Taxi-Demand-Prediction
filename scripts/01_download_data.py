#!/usr/bin/env python3
"""
Phase 1, Step 1: Download NYC TLC Yellow Taxi data and zone shapefile.
Run: python scripts/01_download_data.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.downloader import download_tlc_data, download_taxi_zones

if __name__ == "__main__":
    print("=" * 60)
    print("Downloading NYC TLC Yellow Taxi data (Jan–Jun 2019)...")
    print("=" * 60)
    download_tlc_data()
    download_taxi_zones()
    print("Done! Raw data saved to data/raw/")
