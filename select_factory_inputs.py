import csv
import random
import shutil
import sys
from pathlib import Path

from train import DATA_DIR

OUT_DIR = Path("factory_inputs")
LABELS_FILE = Path("factory_labels.csv")
SEED = 42
CLASSES = {"def_front": "DEF", "ok_front": "OK"}


def main():
    per_class = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    rng = random.Random(SEED)

    picked = []
    for folder, label in CLASSES.items():
        files = sorted(Path(f"{DATA_DIR}/test/{folder}").glob("*.jpeg"))
        picked += [(f, label) for f in rng.sample(files, per_class)]
    rng.shuffle(picked)

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir()

    with open(LABELS_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["parca_no", "dosya", "orijinal_dosya", "gercek_etiket"])
        for i, (src, label) in enumerate(picked, 1):
            name = f"part_{i:03d}.jpeg"
            shutil.copy(src, OUT_DIR / name)
            writer.writerow([i, name, src.name, label])

    print(f"Copied {len(picked)} images ({per_class} DEF, {per_class} OK) to {OUT_DIR}/")
    print(f"Ground truth written to {LABELS_FILE}")


if __name__ == "__main__":
    main()
