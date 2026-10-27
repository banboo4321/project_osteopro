"""Evaluate a saved checkpoint on its original fold."""
import sys
from bmd_regression.cli import main

if __name__ == "__main__":
    main(["evaluate", *sys.argv[1:]])
