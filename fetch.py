"""Download every raw input into data/, from pinned versions.

    uv run python fetch.py

A file that is already there is skipped, so this is safe to rerun. Check the
downloads afterwards with `shasum -a 256 -c SHA256SUMS` (see README.md).
"""
import urllib.request

from common import DATA

# Pinned versions. Changing one of these is a data change.
CCP = "https://raw.githubusercontent.com/petrobras/ccp/49411e12934776b0a66e3e859498443103ef0552"
PYCYCLE = "https://raw.githubusercontent.com/OpenMDAO/pyCycle/ee7e16126a7a54b5fe35292c53b7eb4e9572620b"
ZENODO = "https://zenodo.org/records/8200792/files"      # DATED v1.0.0
NTRS = "https://ntrs.nasa.gov/api/citations"

CCP_CURVES = [
    "normal-head.csv", "normal-eff.csv",
    "lp-sec1-caso-a-head.csv", "lp-sec1-caso-a-eff.csv",
    "eval-lp-sec1-caso-a-head.csv", "eval-lp-sec1-caso-a-eff.csv",
    "p78-main-N2-head.csv", "p78-main-N2-power_shaft.csv",
    "UTGCA_1231_A_1s.csv",
]

# (where it lands under data/, where it comes from)
FILES = [(f"ccp/{name}", f"{CCP}/ccp/tests/data/{name}") for name in CCP_CURVES] + [
    ("ccp/UTGCA_1231_12h_2019-01-01_2020-12-11.csv",
     f"{CCP}/ccp/tests/data/UTGCA_1231_A_2019-01-01T00_00_00_2020-12-11T00_00_00_12h"),
    ("licenses/ccp-LICENSE", f"{CCP}/LICENSE"),
    ("pycycle/ncp01.py.txt", f"{PYCYCLE}/pycycle/maps/ncp01.py"),
    ("licenses/pyCycle-LICENSE.txt", f"{PYCYCLE}/LICENSE.txt"),
    ("dated/dated_real_map.parquet", f"{ZENODO}/dated_real_map.parquet?download=1"),
    ("dated/dated_real.parquet", f"{ZENODO}/dated_real.parquet?download=1"),
    ("nasa/NASA-TP-1337.pdf", f"{NTRS}/19780025165/downloads/19780025165.pdf"),
    ("nasa/NASA-TM-107310.pdf", f"{NTRS}/19970001675/downloads/19970001675.pdf"),
    ("nasa/NASA-TM-106711.pdf", f"{NTRS}/19950025317/downloads/19950025317.pdf"),
]


def fetch():
    for name, url in FILES:
        path = DATA / name
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            print(f"fetching {url}")
            # some servers refuse Python's default user agent
            request = urllib.request.Request(
                url, headers={"User-Agent": "compressor-maps-fetch/1.0 (CMU 06-763 course project)"}
            )
            with urllib.request.urlopen(request, timeout=300) as r:
                path.write_bytes(r.read())
        except Exception as e:
            print(f"  WARNING: could not fetch {name} ({e})")


if __name__ == "__main__":
    fetch()