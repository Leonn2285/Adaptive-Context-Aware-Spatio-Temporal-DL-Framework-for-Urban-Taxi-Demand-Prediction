#!/usr/bin/env python3
"""
Phase 1, Step 2: Preprocess trips → demand matrix [T, N].
Run: python scripts/02_preprocess.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.preprocessor import run as preprocess
from src.data.context_builder import run as build_context

if __name__ == "__main__":
    print("=" * 60)
    print("Step 2a: Aggregating trips → demand matrix...")
    preprocess()
    print("Step 2b: Building context features...")
    build_context()
    print("Done! Processed data saved to data/processed/")
