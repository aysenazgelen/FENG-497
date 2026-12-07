import argparse
import csv
import time
from pathlib import Path

from inference import LOG_COLUMNS, load_model, log_row, predict

INPUT_DIR = Path("factory_inputs")
LABELS_FILE = Path("factory_labels.csv")


def load_labels():
    if not LABELS_FILE.exists():
        return {}
    with open(LABELS_FILE, encoding="utf-8") as f:
        return {row["dosya"]: row["gercek_etiket"] for row in csv.DictReader(f)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ppm", type=float, default=30, help="parts per minute on the belt")
    parser.add_argument("--threshold", type=float, default=0.5, help="defect probability at or above which a part is DEF")
    parser.add_argument("--out", default="quality_log.csv", help="per-part CSV log")
    args = parser.parse_args()

    cycle_s = 60 / args.ppm
    parts = sorted(INPUT_DIR.glob("*.jpeg"))
    labels = load_labels()

    print("Loading model...")
    model = load_model()
    print(f"Line speed: {args.ppm:g} parts/min, one part every {cycle_s:.2f} s, {len(parts)} parts queued\n")

    correct, removed, late = 0, 0, 0
    log_file = open(args.out, "w", newline="", encoding="utf-8")
    log = csv.writer(log_file)
    log.writerow(LOG_COLUMNS)
    line_start = time.perf_counter()
    for i, part in enumerate(parts):
        arrival = line_start + i * cycle_s
        wait = arrival - time.perf_counter()
        if wait > 0:
            time.sleep(wait)

        label, prob, ms = predict(model, part, threshold=args.threshold)
        if ms / 1000 > cycle_s:
            late += 1
        action = "REMOVE" if label == "DEF" else "pass"
        removed += label == "DEF"

        truth = labels.get(part.name)
        check = ""
        if truth:
            correct += truth == label
            check = "ok" if truth == label else f"WRONG (true {truth})"
        log.writerow(log_row(i + 1, truth, label, prob, ms))
        log_file.flush()

        clock = time.perf_counter() - line_start
        print(f"[{clock:7.2f} s] {part.name}  {label:3}  p(def)={prob:.3f}  {ms:6.1f} ms  -> {action:6}  {check}")

    log_file.close()
    print(f"\nParts: {len(parts)}  removed: {removed}  passed: {len(parts) - removed}")
    if labels:
        print(f"Correct: {correct}/{len(parts)}")
    print(f"Inference slower than cycle time: {late}")
    print(f"Per-part log written to {args.out}")


if __name__ == "__main__":
    main()
