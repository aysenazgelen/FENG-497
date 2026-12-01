import sys
import time
import torch
from PIL import Image

from train import WEIGHTS, build_model, eval_tf

DEF_IDX = 0


def load_model(device="cpu"):
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    model.to(device).eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, 224, 224, device=device))
    return model


def predict(model, image_path, device="cpu"):
    image = Image.open(image_path)
    start = time.perf_counter()
    with torch.no_grad():
        x = eval_tf(image).unsqueeze(0).to(device)
        prob_def = torch.softmax(model(x), dim=1)[0, DEF_IDX].item()
    ms = (time.perf_counter() - start) * 1000
    label = "DEF" if prob_def >= 0.5 else "OK"
    return label, prob_def, ms


if __name__ == "__main__":
    model = load_model()
    for path in sys.argv[1:]:
        label, prob, ms = predict(model, path)
        print(f"{path}: {label}  defect probability {prob:.4f}  {ms:.1f} ms")
