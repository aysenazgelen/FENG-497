import sys
import time
from datetime import datetime
import torch
from PIL import Image

from train import WEIGHTS, build_model, eval_tf

DEF_IDX = 0
LOG_COLUMNS = ["timestamp", "part_id", "true_label", "decision", "confidence_score", "latency_ms", "reject_executed", "robot_cycle_s"]


def load_model(device="cpu"):
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    model.to(device).eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, 224, 224, device=device))
    return model


def predict(model, image_path, device="cpu", threshold=0.5):
    image = Image.open(image_path)
    start = time.perf_counter()
    with torch.no_grad():
        x = eval_tf(image).unsqueeze(0).to(device)
        prob_def = torch.softmax(model(x), dim=1)[0, DEF_IDX].item()
    ms = (time.perf_counter() - start) * 1000
    label = "DEF" if prob_def >= threshold else "OK"
    return label, prob_def, ms


def log_row(part_id, true_label, decision, prob_def, ms, when=None, reject_executed="", robot_cycle_s=""):
    timestamp = (when or datetime.now()).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    confidence = max(prob_def, 1 - prob_def)
    return [timestamp, part_id, true_label or "", decision, f"{confidence:.4f}", f"{ms:.2f}", reject_executed, robot_cycle_s]


if __name__ == "__main__":
    model = load_model()
    for path in sys.argv[1:]:
        label, prob, ms = predict(model, path)
        print(f"{path}: {label}  defect probability {prob:.4f}  {ms:.1f} ms")
