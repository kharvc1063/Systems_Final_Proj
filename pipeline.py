"""Runs every stage in order. Each stage reads what the one before it wrote, so any one of

them can also be rerun alone."""

import time

import build
import load_dated
import load_vendor
import load_nasa

for stage in (load_vendor, load_dated, load_nasa, build):
    start = time.perf_counter()
    print(f"\n== {stage.__name__}.py")
    stage.main()
    print(f"   ({time.perf_counter() - start:.1f} s)")