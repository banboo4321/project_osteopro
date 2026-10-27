"""Read-only dataset inventory entry point."""
import sys
from bmd_regression.cli import main

if __name__ == "__main__":
    main(["audit", *sys.argv[1:]])
