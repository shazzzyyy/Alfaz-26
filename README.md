---
title: Alfaz
emoji: 🤟
colorFrom: gray
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Word-level ASL and PSL sign recognition from your webcam
---

# Alfaz (الفاظ)

Word-level sign language recognition for **American Sign Language (30 signs)** and
**Pakistan Sign Language (25 words)**, from your webcam or a short video.

AI2002 Artificial Intelligence, FAST-NUCES Lahore, Fall 2026. Group F26-5 (Track A):
Shahzaib Saeed 24L-3081 (lead), Hammad Mushtaq 24L-3034, Waleed Shahbaz 24L-3035.

## How to use

1. Open the app and scroll to **Try it**.
2. Pick the language (**ASL** or **PSL**) and the input:
   * **Test clips**: replays real clips from our test set and shows the model's answer. Press **Next clip**.
   * **Camera**: press **Start camera** and allow access. Press **Record a sign**, wait for 3-2-1, then sign
     one word within 2.5 seconds. Keep your hands and upper body in view.
   * **Upload**: choose a short video (1 to 8 seconds) of one sign.
3. The answer appears on the right with its confidence and two other guesses, and is read aloud
   (turn it off with **Sound on/off**). If the model is not confident enough, it says
   "Not sure, please try again."
4. Not sure how to sign a word? Open **Words** and click any word to watch it slowly (0.25×, mirror view,
   key frames and written steps).

Tips: good light, plain background, one sign per recording. If you sign with your left hand, choose
**Left-handed**.

## How it works

```
browser: camera / video -> MediaPipe hand landmarks (21 points x 2 hands, x and y = 84 numbers per frame)
      -> POST /api/predict {lang, frames}
server: Phase 2 cleaning (trim, drop repeated frames, normalise, crop/pad to 64)
      -> Phase 3 BiLSTM (2 layers, 128 units per direction) -> top 3 words + confidence
browser: shows the word if confidence >= threshold (ASL 0.90, PSL 0.00, chosen in Phase 4)
```

The video never leaves the browser; only the hand points of a recorded sign are sent to the server.
Nothing is stored and there is no login.

## Run it yourself

```bash
pip install -r requirements.txt
python3 backend/server.py          # then open http://localhost:8000
```

or with Docker:

```bash
docker build -t alfaz .
docker run -p 7860:7860 alfaz      # then open http://localhost:7860
```

The camera works on `localhost` or over https.

## Files

* `web/` the page (plain HTML, CSS and JavaScript; MediaPipe Tasks from a CDN)
* `backend/server.py` the server: serves the page and `POST /api/predict`
* `backend/models/` the trained Phase 3 models (ASL and PSL)
* `F26-5.ipynb` Phase 5 notebook: sends every test clip through the server's API and checks the answers
