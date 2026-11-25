"""
Tests for the Alfaz server (backend/server.py).

Run from the project folder:   python3 -m unittest discover tests -v

It starts the real server on a spare port, sends it real HTTP requests and checks the answers.
"""
import json
import os
import sys
import threading
import unittest
import urllib.error
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))
import server  # noqa: E402

PORT = 8766
URL = f"http://127.0.0.1:{PORT}"
DEMO = json.load(open(os.path.join(ROOT, "web", "data", "demo.json")))


def post(body, raw=None):
    data = raw if raw is not None else json.dumps(body).encode()
    req = urllib.request.Request(URL + "/api/predict", data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def hand_frames(n, start=0.1):
    # n different frames that all have a hand (different, so none get dropped as repeats)
    return [[start + 0.01 * k] * 84 for k in range(n)]


class ServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server.Handler.models = server.load_models()
        server.Handler.log_message = lambda *args: None          # keep the test output clean
        handler = partial(server.Handler, directory=os.path.join(ROOT, "web"))
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", PORT), handler)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    # ---------- the page ----------
    def test_page_files_load(self):
        for path in ["/", "/app.js", "/signinfo.js", "/styles.css", "/data/demo.json", "/data/asl_howto.json", "/data/psl_howto.json"]:
            with urllib.request.urlopen(URL + path) as r:
                self.assertEqual(r.status, 200, path)
                self.assertGreater(len(r.read()), 100, path)

    def test_browser_always_checks_for_new_files(self):
        # without this a browser can keep an old data file after an update
        with urllib.request.urlopen(URL + "/data/asl_howto.json") as r:
            self.assertEqual(r.headers["Cache-Control"], "no-cache")

    def test_missing_file_is_404(self):
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(URL + "/nope.js")
        self.assertEqual(e.exception.code, 404)

    def test_wrong_post_path_is_404(self):
        req = urllib.request.Request(URL + "/api/other", data=b"{}")
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        self.assertEqual(e.exception.code, 404)

    # ---------- real predictions ----------
    def test_demo_clips_match_the_page(self):
        # the "Test clips" mode shows saved answers; the live server must give the same ones.
        # clips that fill all 64 frames are skipped: phase 2 normalised them before cropping, so the
        # server cannot rebuild them exactly (explained in the phase 5 notebook, section 1)
        for lang, L in DEMO["languages"].items():
            for s in L["samples"]:
                if len(s["clip"]) == 64:
                    continue
                status, out = post({"lang": lang, "frames": s["clip"]})
                self.assertEqual(status, 200)
                self.assertEqual(out["top3"][0][0], s["top3"][0][0], f"{lang} {s['true']}")
                self.assertAlmostEqual(out["top3"][0][1], s["top3"][0][1], places=2)

    def test_answer_format(self):
        s = DEMO["languages"]["PSL"]["samples"][0]
        status, out = post({"lang": "PSL", "frames": s["clip"]})
        self.assertEqual(status, 200)
        self.assertEqual(set(out), {"top3", "threshold", "frames_used"})
        self.assertEqual(len(out["top3"]), 3)
        probs = [p for _, p in out["top3"]]
        self.assertEqual(probs, sorted(probs, reverse=True))
        self.assertTrue(all(0 <= p <= 1 for p in probs))
        classes = server.Handler.models["PSL"][1]
        self.assertTrue(all(w in classes for w, _ in out["top3"]))
        self.assertTrue(1 <= out["frames_used"] <= 64)

    def test_thresholds_from_phase4(self):
        s = DEMO["languages"]["ASL"]["samples"][0]
        self.assertEqual(post({"lang": "ASL", "frames": s["clip"]})[1]["threshold"], 0.90)
        s = DEMO["languages"]["PSL"]["samples"][0]
        self.assertEqual(post({"lang": "PSL", "frames": s["clip"]})[1]["threshold"], 0.00)

    def test_long_recording_is_fine(self):
        # 8 seconds at 30 fps = 240 frames: cropped to 64, still answers
        status, out = post({"lang": "ASL", "frames": hand_frames(240)})
        self.assertEqual(status, 200)
        self.assertEqual(out["frames_used"], 64)

    def test_same_answer_twice(self):
        s = DEMO["languages"]["ASL"]["samples"][3]
        self.assertEqual(post({"lang": "ASL", "frames": s["clip"]}), post({"lang": "ASL", "frames": s["clip"]}))

    # ---------- the Phase 2 cleaning ----------
    def test_cleaning_trims_and_pads(self):
        frames = [[0] * 84] * 5 + hand_frames(20) + [[0] * 84] * 7
        seq, err = server.preprocess(frames)
        self.assertIsNone(err)
        self.assertEqual(seq.shape, (64, 84))
        self.assertTrue(np.abs(seq[:20]).sum(axis=1).all())      # the 20 hand frames come first
        self.assertEqual(np.abs(seq[20:]).sum(), 0)               # the rest is zero padding

    def test_cleaning_drops_repeated_frames(self):
        frames = []
        for f in hand_frames(10):
            frames += [f, f, f]                                    # every frame 3 times
        seq, err = server.preprocess(frames)
        self.assertIsNone(err)
        self.assertEqual(int((np.abs(seq).sum(axis=1) > 0).sum()), 10)

    def test_cleaning_normalises(self):
        seq, _ = server.preprocess(hand_frames(30))
        vals = seq[seq != 0]
        self.assertAlmostEqual(float(vals.mean()), 0, places=4)
        self.assertAlmostEqual(float(vals.std()), 1, places=3)

    def test_cleaning_centre_crops(self):
        seq, _ = server.preprocess(hand_frames(100))
        self.assertEqual(seq.shape, (64, 84))

    # ---------- bad input gets a clear message ----------
    def check_error(self, body, code, text, raw=None):
        status, out = post(body, raw)
        self.assertEqual(status, code, out)
        self.assertIn(text, out.get("error", ""))

    def test_no_hand(self):
        self.check_error({"lang": "PSL", "frames": [[0] * 84] * 30}, 200, "No hand was seen")

    def test_too_few_hand_frames(self):
        self.check_error({"lang": "PSL", "frames": [[0] * 84] * 20 + hand_frames(5)}, 200, "Only 5 frames had a hand")
        self.check_error({"lang": "PSL", "frames": hand_frames(1)}, 200, "Only 1 frame had")

    def test_exactly_eight_frames_is_enough(self):
        status, out = post({"lang": "ASL", "frames": hand_frames(8)})
        self.assertEqual(status, 200)
        self.assertIn("top3", out)

    def test_bad_language(self):
        self.check_error({"lang": "BSL", "frames": hand_frames(10)}, 400, "lang must be ASL or PSL")
        self.check_error({"lang": "asl", "frames": hand_frames(10)}, 400, "lang must be ASL or PSL")
        self.check_error({"frames": hand_frames(10)}, 400, "lang must be ASL or PSL")

    def test_bad_frames(self):
        self.check_error({"lang": "ASL"}, 400, "frames must be a non-empty list")
        self.check_error({"lang": "ASL", "frames": []}, 400, "frames must be a non-empty list")
        self.check_error({"lang": "ASL", "frames": "abc"}, 400, "frames must be a non-empty list")
        self.check_error({"lang": "ASL", "frames": [[0.1] * 83] * 10}, 400, "every frame must have 84 numbers")
        self.check_error({"lang": "ASL", "frames": [5] * 10}, 400, "every frame must have 84 numbers")
        self.check_error({"lang": "ASL", "frames": hand_frames(700)}, 400, "too many frames")

    def test_values_must_be_numbers(self):
        self.check_error({"lang": "ASL", "frames": [["a"] * 84] * 10}, 400, "only contain numbers")
        self.check_error({"lang": "ASL", "frames": [[None] * 84] * 10}, 400, "only contain numbers")
        self.check_error({"lang": "ASL", "frames": [[True] * 84] * 10}, 400, "only contain numbers")
        self.check_error(None, 400, "finite numbers", raw=b'{"lang": "ASL", "frames": [[NaN' + b", 0.1" * 83 + b"]]}")

    def test_broken_request(self):
        self.check_error(None, 400, "not valid JSON", raw=b"{this is not json")
        self.check_error([1, 2, 3], 400, "JSON object")
        self.check_error(None, 400, "empty or too large", raw=b"")

    def test_server_survives_bad_requests(self):
        post(None, raw=b"garbage")
        s = DEMO["languages"]["PSL"]["samples"][1]
        status, out = post({"lang": "PSL", "frames": s["clip"]})
        self.assertEqual(status, 200)
        self.assertIn("top3", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
