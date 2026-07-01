"""Entry point for training.

Usage:
    python scripts/train.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.train import main

if __name__ == "__main__":
    # On Kaggle, checkpoints land in /kaggle/working; change out_dir locally.
    main(out_dir=os.environ.get("OUT_DIR", "/kaggle/working"))
