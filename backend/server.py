"""
Alfaz — prediction server (Phase 5).

Serves the web page and one API route:
    POST /api/predict   {"lang": "ASL" | "PSL", "frames": [[84 numbers], ...]}
    ->  {"top3": [[word, prob], ...], "threshold": t, "frames_used": n}

The browser sends raw hand points from MediaPipe (x, y in 0..1 for 21 points
per hand, hand slot 1 then hand slot 2; zeros when a hand is not seen).
This server applies exactly the Phase 2 preprocessing and runs the trained
BiLSTM for the chosen language (PSL: Phase 3 model; ASL: the Phase 6 model,
same code retrained on 13 signers instead of 6).

Run:  python3 backend/server.py      then open http://localhost:8000
(On a host, set HOST=0.0.0.0 and PORT to the port the host expects.)
"""
import json
import os
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from functools import partial

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

HERE = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(HERE, "..", "web")
MODEL_DIR = os.path.join(HERE, "models")
PORT = int(os.environ.get("PORT", 8000))
HOST = os.environ.get("HOST", "127.0.0.1")

T = 64                  # sequence length used in training
FEAT = 84               # 2 hands x 21 points x (x, y)
MIN_USABLE_FRAMES = 8   # same cleaning rule as Phase 2
THRESHOLD = {"ASL": 0.35, "PSL": 0.00}   # chosen on the validation set (ASL: Phase 6 model, PSL: Phase 4)
MAX_FRAMES = 600        # the page sends at most ~8 s of video; anything bigger is refused
MAX_BODY = 4_000_000    # bytes


class SignLSTM(nn.Module):
    """Same architecture as Phase 3."""
    def __init__(self, n_classes, n_features=84, hidden=128, layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, n_classes)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return self.fc(self.dropout(torch.cat([h[-2], h[-1]], dim=1)))


def load_models():
    models = {}
    for lang in ("ASL", "PSL"):
        with open(os.path.join(MODEL_DIR, f"{lang.lower()}_meta.json")) as f:
            meta = json.load(f)
        cfg = meta["config"]
        m = SignLSTM(len(meta["classes"]), hidden=cfg["hidden"], layers=cfg["layers"], dropout=cfg["dropout"])
        m.load_state_dict(torch.load(os.path.join(MODEL_DIR, f"{lang.lower()}_bilstm.pt"), map_location="cpu"))
        m.eval()
        models[lang] = (m, meta["classes"])
    return models


def preprocess(frames):
    """Phase 2 cleaning, unchanged: trim empty ends, drop duplicate frames,
    need >= 8 frames with a hand, normalise by the clip's own mean/std,
    then centre-crop or zero-pad to 64 frames."""
    xy = np.asarray(frames, dtype=np.float32).reshape(-1, FEAT)
    usable = np.abs(xy).sum(axis=1) > 0
    if usable.sum() == 0:
        return None, "No hand was seen."
    i, j = np.argmax(usable), len(usable) - np.argmax(usable[::-1])
    xy, usable = xy[i:j], usable[i:j]
    if len(xy) > 1:
        keep = np.ones(len(xy), bool)
        keep[1:] = np.any(xy[1:] != xy[:-1], axis=1)
        xy, usable = xy[keep], usable[keep]
    if usable.sum() < MIN_USABLE_FRAMES:
        n = int(usable.sum())
        return None, f"Only {n} frame{'' if n == 1 else 's'} had a hand; at least {MIN_USABLE_FRAMES} are needed."
    m = xy != 0                                    # zeros mean "no hand", so they stay zero
    xy[m] = (xy[m] - xy[m].mean()) / (xy[m].std() + 1e-6)
    F = len(xy)
    if F >= T:
        s = (F - T) // 2
        return xy[s:s + T], None
    seq = np.zeros((T, FEAT), np.float32)
    seq[:F] = xy
    return seq, None


def predict(models, lang, frames):
    seq, err = preprocess(frames)
    if err:
        return {"error": err}
    model, classes = models[lang]
    has_hand = np.abs(seq).sum(axis=1) > 0
    length = T - int(has_hand[::-1].argmax())          # same length rule as Phase 3
    with torch.no_grad():
        prob = torch.softmax(model(torch.tensor(seq)[None], torch.tensor([length])), dim=1)[0].numpy()
    top = np.argsort(-prob)[:3]
    return {"top3": [[classes[k], round(float(prob[k]), 4)] for k in top],
            "threshold": THRESHOLD[lang], "frames_used": length}


class Handler(SimpleHTTPRequestHandler):
    models = None

    def do_POST(self):
        if self.path != "/api/predict":
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if size <= 0 or size > MAX_BODY:
                raise ValueError("request is empty or too large")
            try:
                body = json.loads(self.rfile.read(size))
            except ValueError:
                raise ValueError("request is not valid JSON")
            if not isinstance(body, dict):
                raise ValueError("request must be a JSON object with lang and frames")
            lang = body.get("lang")
            if lang not in ("ASL", "PSL"):
                raise ValueError("lang must be ASL or PSL")
            frames = body.get("frames")
            if not isinstance(frames, list) or not frames:
                raise ValueError("frames must be a non-empty list")
            if len(frames) > MAX_FRAMES:
                raise ValueError(f"too many frames (max {MAX_FRAMES})")
            if any(not isinstance(f, list) or len(f) != FEAT for f in frames):
                raise ValueError(f"every frame must have {FEAT} numbers")
            # text, true/false, null or NaN inside a frame would break the model, so check every value
            if any(type(v) not in (int, float) for f in frames for v in f):
                raise ValueError("frames can only contain numbers")
            if not np.isfinite(np.asarray(frames, dtype=np.float64)).all():
                raise ValueError("frames can only contain finite numbers")
            out = predict(self.models, lang, frames)
            code = 200
        except ValueError as e:                     # bad input -> clear message, not a crash
            out, code = {"error": str(e)}, 400
        except Exception as e:                      # our own bug -> say so instead of hanging the page
            out, code = {"error": f"server error: {e}"}, 500
        data = json.dumps(out).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def end_headers(self):
        # tell the browser to check for a newer file every time, so an update never mixes old and new files
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):             # keep the terminal quiet except for predictions
        # args[0] is the request line for normal logs but a number for errors, hence str()
        if "POST" in str(args[0] if args else ""):
            super().log_message(fmt, *args)


if __name__ == "__main__":
    Handler.models = load_models()
    server = ThreadingHTTPServer((HOST, PORT), partial(Handler, directory=os.path.abspath(WEB_DIR)))
    print(f"Alfaz running at http://localhost:{PORT}")
    server.serve_forever()
