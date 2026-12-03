# Downloads DIV2K (NTIRE Track one, bicubic) into the data folder, unzips it, and builds the larger-scale inputs.
# Zips already in the data folder are not downloaded again, and finished steps are skipped.

import sys
import urllib.request
import zipfile
from pathlib import Path

from data import make_x16

ROOT = Path(__file__).resolve().parents[1] / "data"
URL = "http://data.vision.ee.ethz.ch/cvl/DIV2K/{}.zip"
SETS = ["DIV2K_train_HR", "DIV2K_valid_HR", "DIV2K_train_LR_x8", "DIV2K_valid_LR_x8"]


def _progress(block, block_size, total):
    done = block * block_size
    if total > 0 and block % 2000 == 0:
        print(f"\r  {100 * done / total:5.1f}% of {total / 2**30:.2f} GB", end="", flush=True)


def main(root=ROOT):
    root.mkdir(parents=True, exist_ok=True)

    for name in SETS:
        folder = root / name
        if folder.is_dir() and any(folder.glob("*.png")):
            print(f"{name}: already extracted")
            continue

        zp = root / f"{name}.zip"
        if not zp.exists():
            print(f"{name}: downloading")
            part = root / f"{name}.zip.part"
            urllib.request.urlretrieve(URL.format(name), part, reporthook=_progress)
            part.replace(zp)
            print()

        print(f"{name}: extracting")
        with zipfile.ZipFile(zp) as z:
            z.extractall(root)

    for split in ("train", "valid"):
        dst = root / f"DIV2K_{split}_LR_x16"
        if not (dst.is_dir() and any(dst.glob("*.png"))):
            print(f"building {dst.name}")
            make_x16(str(root / f"DIV2K_{split}_LR_x8"), str(dst))

    for d in sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("DIV2K")):
        print(f"{d.name}: {len(list(d.glob('*.png')))} images")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
