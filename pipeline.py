"""Runs every stage in order. Each stage reads what the one before it wrote, so any one of

them can also be rerun alone."""

import time

import build
import load_dated
import load_vendor
import load_nasa
import validate
import split
import load_ncp01
import load_field
import export

STAGES = [
    ("load_vendor.py", load_vendor.main),
    ("load_dated.py", load_dated.main),
    ("load_nasa.py", load_nasa.main),
    ("load_ncp01.py", load_ncp01.main),
    ("load_field.py", load_field.main),
    ("validate.py: point rules", validate.main),
    ("build.py", build.main),
    ("validate.py: contract tables", validate.tables),
    ("split.py", split.main),
    ("export.py", export.main),
]

for name, run in STAGES:
    start = time.perf_counter()
    print(f"\n== {name}")
    run()
    print(f"   ({time.perf_counter() - start:.1f} s)")