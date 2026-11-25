"""Reproduce every computation using the three checked-in variant data files."""

from subprocess import run
from sys import executable

if __name__ == "__main__":
    for lab in ("lab01", "lab02", "lab03"):
        run([executable, "-m", f"{lab}.run"], check=True)
