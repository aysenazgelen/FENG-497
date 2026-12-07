import csv
import os
import sys
import time
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torchvision import datasets

from inference import LOG_COLUMNS, log_row
from train import DATA_DIR, WEIGHTS, build_model, eval_tf, get_device

WARMUP = 10
LABELS = {"def_front": "DEF", "ok_front": "OK"}


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def main():
    device = torch.device(sys.argv[1]) if len(sys.argv) > 1 else get_device()
    print(f"Device: {device}")

    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    model.to(device).eval()

    test_set = datasets.ImageFolder(f"{DATA_DIR}/test")
    classes = test_set.classes
    def_idx = test_set.class_to_idx["def_front"]

    with torch.no_grad():
        dummy = torch.zeros(1, 3, 224, 224, device=device)
        for _ in range(WARMUP):
            model(dummy)
        sync(device)

    rows, log_rows, y_true, y_pred, times = [], [], [], [], []
    with torch.no_grad():
        for path, label in test_set.samples:
            image = Image.open(path)
            start = time.perf_counter()
            x = eval_tf(image).unsqueeze(0).to(device)
            probs = torch.softmax(model(x), dim=1)[0]
            sync(device)
            ms = (time.perf_counter() - start) * 1000
            pred = probs.argmax().item()
            y_true.append(label)
            y_pred.append(pred)
            times.append(ms)
            rows.append([
                os.path.basename(path),
                LABELS[classes[label]],
                LABELS[classes[pred]],
                f"{probs[def_idx].item():.4f}",
                f"{ms:.2f}",
            ])
            log_rows.append(log_row(len(log_rows) + 1, LABELS[classes[label]], LABELS[classes[pred]], probs[def_idx].item(), ms))

    names = [LABELS[c] for c in classes]
    print(classification_report(y_true, y_pred, target_names=names, digits=4))
    print("Confusion matrix (rows = true, cols = predicted):")
    print(f"labels: {names}")
    print(confusion_matrix(y_true, y_pred))

    times_sorted = sorted(times)
    mean_ms = sum(times) / len(times)
    median_ms = times_sorted[len(times) // 2]
    p95_ms = times_sorted[int(len(times) * 0.95)]
    print(f"Inference time per image ({device.type}): mean {mean_ms:.2f} ms, median {median_ms:.2f} ms, p95 {p95_ms:.2f} ms")

    out = f"test_results_{device.type}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["goruntu_adi", "gercek_etiket", "tahmin", "hatali_olasiligi", "sure_ms"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out}")

    log_out = f"quality_log_test_{device.type}.csv"
    with open(log_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(LOG_COLUMNS)
        writer.writerows(log_rows)
    print(f"Wrote {len(log_rows)} rows to {log_out}")


if __name__ == "__main__":
    main()
