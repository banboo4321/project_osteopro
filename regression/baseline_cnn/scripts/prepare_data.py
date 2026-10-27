"""Freeze the eligible cohort and patient-level split metadata."""
import sys
from bmd_regression.cli import main

if __name__ == "__main__":
    main(["prepare", *sys.argv[1:]])
