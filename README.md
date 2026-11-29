# Alfaz

Alfaz is a small web app that recognises single sign language words from your webcam. It knows 30 American Sign Language (ASL) signs and 25 Pakistan Sign Language (PSL) words.

This is our project for AI2002 Artificial Intelligence at FAST-NUCES Lahore, Fall 2026. Group F26-5, Track A.
Shahzaib Saeed 24L-3081, Hammad Mushtaq 24L-3034, Waleed Shahbaz 24L-3035.

Live app: https://alfaz-26.onrender.com (free plan, so the first visit after a while can take about a minute to wake up)


## How it works

When you sign in front of the camera, the browser uses MediaPipe to find 21 points on each hand in every frame. We keep the x and y of each point, so every frame becomes 84 numbers. The video itself never leaves your computer, only these numbers are sent to our server.

The server cleans the numbers the same way we cleaned the dataset in Phase 2. It cuts the empty frames at the start and end, drops repeated frames, normalises the clip and makes it 64 frames long. Then it runs our BiLSTM model for that language and sends back the top 3 words with their confidence. The PSL model is the one from Phase 3. The ASL model is the same model trained again in Phase 6 on 13 signers instead of 6.

The page shows the word and reads it out loud. For ASL the model has to be at least 35% sure, otherwise the page says "Not sure" and shows its best guess instead. For PSL it always answers. Both thresholds were picked on the validation set.

On people and cameras the models never saw, they get 70.6% (ASL, 5 test signers) and 85.2% (PSL) of the test clips right. Before the Phase 6 retraining the ASL model got 62.9% on the same 5 signers, and 49.7% on the 2 test signers we used in Phases 3 and 4.


## How to run it

You can just use the live link above. To run it on your own computer:

You need Python 3 and Google Chrome.

Install the two libraries (numpy and PyTorch):

    pip install -r requirements.txt

Start the server from this folder:

    python3 backend/server.py

Then open http://localhost:8000 in Chrome. To stop the server press Ctrl + C.

The camera only works on localhost or on an https link, so open it exactly like above.


## How to use it

Go to the "Try it" part of the page and pick ASL or PSL.

Test clips: plays real clips from our test set and shows what the model predicted and whether it was right. Press "Next clip" for the next one.

Camera: press "Start camera" and allow access. Press "Record a sign", wait for 3, 2, 1 and then sign one word. You get 2.5 seconds. Keep your hands in the picture and use good light.

Upload: choose a short video of one sign, about 1 to 3 seconds long. Longer videos work too, but the model only looks at about 2 seconds from the middle, so the sign should fill the video.

If you sign with your left hand, choose "Left-handed".

If you don't know how to do a sign, scroll down to "Words it knows" and click any word. It shows the sign slowly, the steps written out (including where the hand goes), and a link to a video of a real person signing it. For PSL the link opens that word's video on the official PSL dictionary (psl.org.pk).


## Tests

The server has 21 tests (real predictions, the cleaning, bad requests and caching). Run them with:

    python3 -m unittest discover tests -v

There is also a check that clicks through the whole page in Chrome. Start the server first, then run:

    node tests/browser_check.mjs


## Folders

web/ has the page (HTML, CSS and JavaScript).
backend/server.py is the server and backend/models/ has our two trained models.
data/ has the cleaned dataset (64 frames x 84 numbers per clip) for both languages.
F26-5.ipynb and F26-5.pdf are the Phase 5 notebook and report. The notebook sends every test clip through the server and checks the answers. Its saved outputs are from before Phase 6, when the app used the Phase 3 ASL model with a 0.90 threshold. Run now, it uses the new model. To get the saved numbers back, copy phases/phase6/old_model/asl_* into backend/models/ and set the ASL threshold in backend/server.py to 0.90.
phases/ has the report, notebook and outputs of Phases 1 to 4, and the notebooks for the Phase 6 ASL model (see phases/README.md).
final_report/ has the final report (Phase 6) as a PDF and its LaTeX source.
tests/ has the tests.
Dockerfile is there if you want to run it with Docker (docker build -t alfaz . and then docker run -p 7860:7860 alfaz).


## Reproducing the results

Phase 2 makes the data, Phase 3 trains the models, Phase 4 evaluates them and the Phase 5 notebook checks the app. In Phase 6 we trained the ASL model again on more signers. How to run each one again is in phases/README.md.
