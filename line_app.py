import argparse
import csv
import json
import random
import threading
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from inference import LOG_COLUMNS, load_model, log_row, predict
from line_simulator import ROBOT_CYCLE_S, TEST_DIR, draw_part, robot_step, test_images

PAGE = Path(__file__).parent / "line_app.html"
SPACING_MM = 250
CLASSES = ("def_front", "ok_front")


class Line:
    def __init__(self, args, model):
        self.args = args
        self.model = model
        self.defs, self.oks = test_images()
        self.log_file = None
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.rng = random.Random(self.args.seed)
        self.index = 0
        self.robot_free_at = 0.0
        if self.args.start:
            self.start = datetime.fromisoformat(self.args.start)
        else:
            self.start = datetime.now().replace(hour=7, minute=0, second=0, microsecond=0)
        if self.log_file:
            self.log_file.close()
        self.log_file = open(self.args.out, "w", newline="", encoding="utf-8")
        self.log = csv.writer(self.log_file)
        self.log.writerow(LOG_COLUMNS)
        return {
            "takt": self.args.takt,
            "robot_cycle": ROBOT_CYCLE_S,
            "spacing_mm": SPACING_MM,
            "def_rate": self.args.def_rate,
            "start": self.start.isoformat(),
        }

    def next_parts(self, n, threshold):
        parts = []
        for _ in range(n):
            path, truth = draw_part(self.rng, self.defs, self.oks, self.args.def_rate)
            label, prob, ms = predict(self.model, path, threshold=threshold)
            arrival = self.index * self.args.takt
            reject, cycle = "", ""
            if label == "DEF":
                reject, cycle, self.robot_free_at = robot_step(arrival, self.robot_free_at)
            self.log.writerow(log_row(self.index + 1, truth, label, prob, ms, self.start + timedelta(seconds=arrival), reject, cycle))
            parts.append({
                "index": self.index,
                "image": f"/img/{path.parent.name}/{path.name}",
                "truth": truth,
                "decision": label,
                "p_def": round(prob, 4),
                "conf": round(max(prob, 1 - prob), 4),
                "ms": round(ms, 2),
                "reject": reject,
            })
            self.index += 1
        self.log_file.flush()
        return parts


def make_handler(line):
    class Handler(BaseHTTPRequestHandler):
        def send(self, body, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, data):
            self.send(json.dumps(data).encode(), "application/json")

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/parts":
                query = parse_qs(url.query)
                n = min(max(int(query.get("n", ["1"])[0]), 1), 100)
                threshold = min(max(float(query.get("threshold", ["0.5"])[0]), 0.01), 0.99)
                with line.lock:
                    parts = line.next_parts(n, threshold)
                self.send_json(parts)
            elif url.path.startswith("/img/"):
                folder, _, name = url.path[5:].partition("/")
                file = TEST_DIR / folder / name
                if folder in CLASSES and name == Path(name).name and file.is_file():
                    self.send(file.read_bytes(), "image/jpeg")
                else:
                    self.send(b"not found", "text/plain", 404)
            else:
                self.send(b"not found", "text/plain", 404)

        def do_POST(self):
            if urlparse(self.path).path == "/api/reset":
                with line.lock:
                    config = line.reset()
                self.send_json(config)
            else:
                self.send(b"not found", "text/plain", 404)

        def log_message(self, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--takt", type=float, default=2.08, help="seconds between parts on the belt")
    parser.add_argument("--def-rate", type=float, default=0.05, help="share of DEF parts in the stream")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start", default=None, help="simulated shift start, default today 07:00")
    parser.add_argument("--out", default="quality_log_live.csv", help="per-part CSV log")
    args = parser.parse_args()

    print("Loading model...")
    line = Line(args, load_model())
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(line))
    print(f"Line simulation running at http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    line.log_file.close()


if __name__ == "__main__":
    main()
