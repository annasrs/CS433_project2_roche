import zipfile
from pathlib import Path

import pooch

RAW = Path("data/raw")

SOURCES = {
    "scperturb": (
        "https://zenodo.org/records/7041849/files/NormanWeissman2019_filtered.h5ad",
        "NormanWeissman2019_filtered.h5ad",
        "sha256:efde6f5301fe256725dce1d980f37bd96a13481a9a16135515897368e631affc",
    ),
    "gears": (
        "https://dataverse.harvard.edu/api/access/datafile/6154020",
        "norman.zip",
        "sha256:c1938353f6f41829c9137f073ecb843ce4d4114528b001b48312b019f739d877",
    ),
}


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (url, fname, sha) in SOURCES.items():
        path = Path(pooch.retrieve(url, known_hash=sha, fname=fname, path=RAW, progressbar=False))
        print(name, path, f"{path.stat().st_size / 1e6:.0f} MB")
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as z:
                z.extractall(RAW / "gears")


if __name__ == "__main__":
    main()
