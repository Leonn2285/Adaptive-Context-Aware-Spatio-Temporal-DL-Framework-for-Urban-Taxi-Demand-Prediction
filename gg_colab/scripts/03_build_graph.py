#!/usr/bin/env python3
"""
Phase 1, Step 3: Build dual adjacency matrices (A_dist + A_flow).
Run: python scripts/03_build_graph.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.graph_builder import run as build_graph

if __name__ == "__main__":
    print("=" * 60)
    print("Building graph adjacency matrices...")
    build_graph()
    print("Done! Adjacency matrices saved to data/processed/")
