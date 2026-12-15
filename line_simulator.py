import argparse
import csv
import random
import time
from datetime import datetime, timedelta
from pathlib import Path

from inference import LOG_COLUMNS, load_model, log_row, predict
from train import DATA_DIR

INPUT_DIR = Path("factory_inputs")
LABELS_FILE = Path("factory_labels.csv")
TEST_DIR = Path(DATA_DIR) / "test"
ROBOT_CYCLE_S = 1.85


def load_labels():
    if not LABELS_FILE.exists():
        return {}
    with open(LABELS_FILE, encoding="utf-8") as f:
        return {row["dosya"]: row["gercek_etiket"] for row in csv.DictReader(f)}


def demo_parts():
    labels = load_labels()
    return [(p, labels.get(p.name)) for p in sorted(INPUT_DIR.glob("*.jpeg"))]


def test_images():
    return sorted((TEST_DIR / "def_front").glob("*.jpeg")), sorted((TEST_DIR / "ok_front").glob("*.jpeg"))


def draw_part(rng, defs, oks, def_rate):
    if rng.random() < def_rate:
        return rng.choice(defs), "DEF"
    return rng.choice(oks), "OK"


def stream_parts(count, def_rate, seed):
    rng = random.Random(seed)
    defs, oks = test_images()
    return [draw_part(rng, defs, oks, def_rate) for _ in range(count)]


def robot_step(arrival, free_at):
    if arrival >= free_at:
        return "Y", f"{ROBOT_CYCLE_S:.2f}", arrival + ROBOT_CYCLE_S
    return "N", "", free_at


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--takt", type=float, default=2.08, help="seconds between parts on the belt")
    parser.add_argument("--threshold", type=float, default=0.5, help="defect probability at or above which a part is DEF")
    parser.add_argument("--stream", type=int, default=0, help="draw this many random test images instead of factory_inputs")
    parser.add_argument("--hours", type=float, default=0, help="draw one shift of this many hours (sets --stream)")
    parser.add_argument("--def-rate", type=float, default=0.05, help="share of DEF parts in the stream")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true", help="do not wait between parts, timestamps are simulated")
    parser.add_argument("--start", default=None, help="simulated start time, e.g. '2026-12-15 07:00'")
    parser.add_argument("--out", default="quality_log.csv", help="per-part CSV log")
    args = parser.parse_args()

    count = round(args.hours * 3600 / args.takt) if args.hours else args.stream
    parts = stream_parts(count, args.def_rate, args.seed) if count else demo_parts()
    start_time = datetime.fromisoformat(args.start) if args.start else datetime.now()

    print("Loading model...")
    model = load_model()
    print(f"Takt: one part every {args.takt:.2f} s ({60 / args.takt:.1f} parts/min), {len(parts)} parts queued\n")

    correct, removed, late, missed_rejects = 0, 0, 0, 0
    robot_free_at = 0.0
    log_file = open(args.out, "w", newline="", encoding="utf-8")
    log = csv.writer(log_file)
    log.writerow(LOG_COLUMNS)
    line_start = time.perf_counter()
    for i, (part, truth) in enumerate(parts):
        if not args.fast:
            wait = line_start + i * args.takt - time.perf_counter()
            if wait > 0:
                time.sleep(wait)

        label, prob, ms = predict(model, part, threshold=args.threshold)
        if ms / 1000 > args.takt:
            late += 1
        if truth:
            correct += truth == label

        reject, cycle = "", ""
        if label == "DEF":
            reject, cycle, robot_free_at = robot_step(i * args.takt, robot_free_at)
            removed += reject == "Y"
            missed_rejects += reject == "N"

        when = start_time + timedelta(seconds=i * args.takt) if args.fast else datetime.now()
        log.writerow(log_row(i + 1, truth, label, prob, ms, when, reject, cycle))

        if not args.fast:
            log_file.flush()
            check = "" if not truth else "ok" if truth == label else f"WRONG (true {truth})"
            action = "REMOVE" if label == "DEF" else "pass"
            clock = time.perf_counter() - line_start
            print(f"[{clock:7.2f} s] {part.name}  {label:3}  p(def)={prob:.3f}  {ms:6.1f} ms  -> {action:6}  {check}")

    log_file.close()
    print(f"\nParts: {len(parts)}  removed: {removed}  passed: {len(parts) - removed}")
    if any(truth for _, truth in parts):
        print(f"Correct: {correct}/{len(parts)}")
    print(f"Inference slower than takt: {late}")
    print(f"Missed rejects (robot busy): {missed_rejects}")
    print(f"Per-part log written to {args.out}")


if __name__ == "__main__":
    main()
