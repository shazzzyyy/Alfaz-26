// Clicks through the whole Alfaz page in headless Chrome and reports anything that goes wrong.
// Needs the server running (python3 backend/server.py) and Google Chrome installed.
// Run:  node tests/browser_check.mjs  [out_dir]  [url]
// It uses Chrome's fake camera (a test pattern, no real hand), so the camera test checks the
// "no hand" path. Signing with a real hand has to be tested by a person.
import { spawn } from "node:child_process";
import { writeFileSync, mkdirSync, rmSync } from "node:fs";

const OUT = process.argv[2] || "browser_check_out";
const URL = process.argv[3] || "http://localhost:8000/";
const CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
mkdirSync(OUT, { recursive: true });
const profile = OUT + "/.chrome";
rmSync(profile, { recursive: true, force: true });
const chrome = spawn(CHROME, ["--headless=new", "--remote-debugging-port=9334", "--hide-scrollbars",
  "--user-data-dir=" + profile, "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
  "--autoplay-policy=no-user-gesture-required", "--mute-audio", "about:blank"], { stdio: "ignore" });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let ws;
for (let i = 0; i < 60 && !ws; i++) {
  try {
    const page = (await (await fetch("http://127.0.0.1:9334/json")).json()).find((t) => t.type === "page");
    if (page) ws = new WebSocket(page.webSocketDebuggerUrl);
  } catch {}
  await sleep(250);
}
if (ws.readyState !== WebSocket.OPEN) await new Promise((r) => (ws.onopen = r));

let id = 0;
const waiting = {}, problems = [], results = [];
ws.onmessage = (m) => {
  const d = JSON.parse(m.data);
  if (d.id && waiting[d.id]) { waiting[d.id](d); delete waiting[d.id]; return; }
  // anything the page complains about is a problem
  if (d.method === "Runtime.exceptionThrown") problems.push("JS error: " + (d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text));
  // (MediaPipe prints an "INFO: Created TensorFlow Lite" line as an error; that one is harmless)
  if (d.method === "Runtime.consoleAPICalled" && d.params.type === "error" && !String(d.params.args[0]?.value).startsWith("INFO:")) problems.push("console error: " + d.params.args.map((a) => a.value ?? a.description).join(" "));
  if (d.method === "Network.responseReceived" && d.params.response.status >= 400 && !d.params.response.url.includes("/api/predict"))
    problems.push(`HTTP ${d.params.response.status}: ${d.params.response.url}`);
  if (d.method === "Network.loadingFailed" && !d.params.canceled) problems.push("load failed: " + d.params.errorText);
};
const send = (method, params = {}) => new Promise((r) => { const i = ++id; waiting[i] = r; ws.send(JSON.stringify({ id: i, method, params })); });
const js = async (expr) => {
  const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true });
  if (r.result?.exceptionDetails) throw new Error("eval failed: " + expr + "\n" + r.result.exceptionDetails.exception?.description);
  return r.result?.result?.value;
};
const text = (sel) => js(`document.querySelector(${JSON.stringify(sel)})?.textContent.trim()`);
const click = (sel) => js(`document.querySelector(${JSON.stringify(sel)}).click()`);
async function waitFor(expr, ms = 15000) {
  for (let t = 0; t < ms; t += 200) { if (await js(expr)) return true; await sleep(200); }
  return false;
}
function check(name, ok, detail = "") {
  results.push({ name, ok, detail });
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? "  (" + detail + ")" : ""}`);
}
async function shot(name, full = false) {
  const r = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: full });
  writeFileSync(`${OUT}/${name}.png`, Buffer.from(r.result.data, "base64"));
}
async function viewport(w, h, mobile = false) {
  await send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 2, mobile });
}

await send("Runtime.enable"); await send("Network.enable"); await send("Page.enable");
await viewport(1360, 900);
await send("Page.navigate", { url: URL });
await sleep(4000);
const DATA = await js(`fetch("data/demo.json").then((r) => r.json())`);

// ---------- page loads ----------
check("page title", (await js("document.title")).includes("Alfaz"));
check("hero animation draws", await js(`(() => { const c = document.querySelector("#heroCanvas"); const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data; for (let i = 3; i < d.length; i += 4) if (d[i]) return true; return false; })()`));
check("fonts loaded", await js(`document.fonts.ready.then(() => document.fonts.check("16px Geist"))`));
await shot("01_top");
await js(`document.querySelector("#how").scrollIntoView()`); await sleep(1500);
await shot("01b_how");

// ---------- test clips: the shown answer must equal the saved model output ----------
await js(`document.querySelector("#try").scrollIntoView()`);
for (const lang of ["ASL", "PSL"]) {
  await click(`#langSeg [data-lang="${lang}"]`);
  for (let k = 0; k < 4; k++) {
    if (k) await click("#nextBtn");
    const s = DATA.languages[lang].samples[k];
    const done = await waitFor(`document.querySelector("#statusText").textContent === "Done"`);
    const shown = await text("#resWord");
    const sure = s.top3[0][1] >= DATA.languages[lang].threshold;
    const want = sure ? s.top3[0][0] : "Not sure";
    check(`${lang} test clip ${k + 1} shows the model's answer`, done && shown === want, `shown "${shown}", expected "${want}"`);
    if (!sure) check(`${lang} test clip ${k + 1} still shows the best guess`, (await text("#resGuess")) === `Best guess: ${s.top3[0][0]}`, await text("#resGuess"));
    check(`${lang} test clip ${k + 1} counter`, (await text("#clipInfo")) === `test clip ${k + 1} / ${DATA.languages[lang].samples.length}`);
  }
}
await shot("02_try_clips");
// switching language in the middle of a clip must not show the old clip's answer
await click(`#langSeg [data-lang="ASL"]`); await sleep(300); await click(`#langSeg [data-lang="PSL"]`);
await waitFor(`document.querySelector("#statusText").textContent === "Done"`);
check("language switch mid-clip shows the new clip", (await text("#resTruth")).includes(DATA.languages.PSL.samples[0].true));

// ---------- camera (fake test pattern, no hand) ----------
await click(`#modeSeg [data-mode="camera"]`);
check("camera panel visible", await js(`getComputedStyle(document.querySelector("#stageEmpty")).display !== "none"`));
check("record disabled before camera", await js(`document.querySelector("#recBtn").disabled`));
await shot("03_camera_off");
await click("#camBtn");
const camOn = await waitFor(`document.querySelector("#statusText").textContent.startsWith("Camera on")`, 30000);
check("camera starts and hand tracker loads", camOn, await text("#statusText"));
check("no-hand tag shown", (await text("#tag1")).includes("No hand"));
await click("#recBtn");
check("countdown runs", await waitFor(`document.querySelector("#statusText").textContent === "Get ready"`, 3000));
check("recording runs", await waitFor(`document.querySelector("#statusText").textContent.startsWith("Recording")`, 5000));
await shot("04_camera_recording");
check("no hand gives a clear message", await waitFor(`document.querySelector("#statusText").textContent === "Try again"`, 10000), await text("#resNote"));
check("result card says the hand was not seen", (await text("#reTitle")) === "I couldn't see your hand.");
check("too-few-frames label is a warning", await js(`document.querySelector("#tag3").classList.contains("warn")`));
check("record button usable again", await js(`!document.querySelector("#recBtn").disabled`));
await shot("05_camera_no_hand");

// leaving the camera in the middle of a recording must not put a late answer on the next screen
await click("#recBtn"); await sleep(3200);
await click(`#modeSeg [data-mode="samples"]`);
await waitFor(`document.querySelector("#statusText").textContent === "Done"`);
await sleep(2500);
check("late camera answer does not overwrite test clip", (await text("#statusText")) === "Done" && (await text("#resNote")) !== undefined && !(await text("#resNote")).includes("hand in view"), `status "${await text("#statusText")}", note "${await text("#resNote")}"`);
check("camera turned off when leaving", await js(`!document.querySelector("#video").srcObject || document.querySelector("#video").srcObject.getTracks().every((t) => t.readyState === "ended")`));

// ---------- upload: a short video made in the browser (no hand in it) ----------
await click(`#modeSeg [data-mode="upload"]`);
check("upload panel visible", await js(`getComputedStyle(document.querySelector("#uploadDrop")).display !== "none"`));
await shot("06_upload_empty");
await js(`(async () => {
  const c = document.createElement("canvas"); c.width = 320; c.height = 240; const x = c.getContext("2d");
  const rec = new MediaRecorder(c.captureStream(30), { mimeType: "video/webm" }); const parts = [];
  rec.ondataavailable = (e) => parts.push(e.data);
  rec.start(); const t0 = performance.now();
  await new Promise((r) => { (function draw() { x.fillStyle = "hsl(" + (performance.now() / 5 % 360) + ",60%,60%)"; x.fillRect(0, 0, 320, 240);
    if (performance.now() - t0 < 1500) requestAnimationFrame(draw); else r(); })(); });
  rec.stop(); await new Promise((r) => (rec.onstop = r));
  const dt = new DataTransfer(); dt.items.add(new File(parts, "test.webm", { type: "video/webm" }));
  document.querySelector("#uploadDrop").dispatchEvent(new DragEvent("drop", { dataTransfer: dt, bubbles: true, cancelable: true }));
})()`);
const upDone = await waitFor(`["Try again", "Done", "Cannot read video"].includes(document.querySelector("#statusText").textContent)`, 40000);
check("uploaded video is read and answered", upDone && (await text("#statusText")) === "Try again", `status "${await text("#statusText")}", note "${await text("#resNote")}"`);
check("choose another video button shown", await js(`!document.querySelector("#againBtn").hidden`));
await shot("07_upload_done");
// a file that is not a video
await click(`#modeSeg [data-mode="upload"]`);
await js(`(() => { const dt = new DataTransfer(); dt.items.add(new File(["hello"], "notes.txt", { type: "text/plain" }));
  document.querySelector("#uploadDrop").dispatchEvent(new DragEvent("drop", { dataTransfer: dt, bubbles: true, cancelable: true })); })()`);
await sleep(500);
check("non-video file is refused", (await text("#statusText")) === "Please choose a video file");

// ---------- words grid and the viewer for every word ----------
await click(`#modeSeg [data-mode="samples"]`);
for (const lang of ["ASL", "PSL"]) {
  await click(`#wordsSeg [data-lang="${lang}"]`);
  await sleep(400);
  const n = await js(`document.querySelectorAll("#grid .tile").length`);
  check(`${lang} word grid has every word`, n === DATA.languages[lang].words.length, `${n} tiles`);
  await js(`document.querySelector("#words").scrollIntoView()`); await sleep(1200);
  check(`${lang} tiles draw`, await js(`(() => { const c = document.querySelector("#grid .tile canvas"); const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data; return d.length > 0 && d[3] > 0; })()`));
  if (lang === "ASL") await shot("08_words_asl");
  let bad = [], noSteps = [], badLink = [];
  for (let k = 0; k < n; k++) {
    await js(`document.querySelectorAll("#grid .tile")[${k}].click()`);
    await sleep(350);
    const ok = await js(`document.querySelector("#viewer").open && document.querySelector("#vHow").textContent.length > 20 &&
      document.querySelectorAll("#vStory canvas").length >= 2 && document.querySelector("#vFace").textContent.length > 0`);
    if (!ok) bad.push(await text("#vWord"));
    // every word must have written steps; PSL must link to that word's own dictionary page
    if (!(await js(`document.querySelector("#vHow").textContent.includes("How to sign it")`))) noSteps.push(await text("#vWord"));
    if (lang === "PSL" && !(await js(`(document.querySelector("#vHow a")?.href || "").startsWith("https://psl.org.pk/dictionary/") && document.querySelector("#vHow a").href.split("/").length > 5`))) badLink.push(await text("#vWord"));
    if (lang === "ASL" && k === 0) { await sleep(1500); await shot("09_viewer_asl"); }
    if (lang === "PSL" && k === 0) { await sleep(1500); await shot("10_viewer_psl"); }
    await js(`document.querySelector("#viewer").close()`);
  }
  check(`${lang} viewer opens for every word`, bad.length === 0, bad.join(", "));
  check(`${lang} viewer has written steps for every word`, noSteps.length === 0, noSteps.join(", "));
  if (lang === "PSL") check("PSL viewer links to each word's own dictionary video", badLink.length === 0, badLink.join(", "));
}
// viewer controls
await js(`document.querySelectorAll("#grid .tile")[0].click()`); await sleep(500);
await click("#vPlay"); check("viewer pause", (await text("#vPlay")) === "Play");
await click("#vPlay"); check("viewer play", (await text("#vPlay")) === "Pause");
await click(`#vSpeed [data-speed="0.25"]`); check("viewer speed", await js(`document.querySelector('#vSpeed [data-speed="0.25"]').classList.contains("on")`));
await click(`#vView [data-view="mirror"]`); await sleep(300); check("viewer mirror", await js(`document.querySelector('#vView [data-view="mirror"]').classList.contains("on")`));
await js(`(() => { const s = document.querySelector("#vScrub"); s.value = 500; s.dispatchEvent(new Event("input")); })()`);
check("viewer scrub pauses", (await text("#vPlay")) === "Play");
await send("Input.dispatchKeyEvent", { type: "keyDown", key: "Escape", code: "Escape", windowsVirtualKeyCode: 27 });
await sleep(300);
check("Escape closes the viewer", !(await js(`document.querySelector("#viewer").open`)));

// ---------- sound ----------
await click("#soundBtn"); check("sound toggle off", (await text("#soundLabel")) === "Sound off");
await click("#soundBtn"); check("sound toggle on", (await text("#soundLabel")) === "Sound on");

// ---------- sizes: nothing may stick out sideways ----------
for (const [w, h, name] of [[1360, 900, "laptop"], [1024, 768, "small laptop"], [768, 1024, "tablet"], [390, 844, "phone"]]) {
  await viewport(w, h, w < 800);
  await sleep(700);
  const over = await js(`document.documentElement.scrollWidth - innerWidth`);
  const wide = await js(`[...document.querySelectorAll("body *")].filter((e) => { const r = e.getBoundingClientRect(); return r.width && (r.right > innerWidth + 1 || r.left < -1) && getComputedStyle(e).position !== "fixed" && !e.closest("dialog"); }).slice(0, 5).map((e) => e.tagName + "." + e.className + "#" + e.id).join(" ")`);
  check(`no sideways scroll on ${name} (${w}px)`, over <= 0, wide);
}
await viewport(390, 844, true);
await js(`scrollTo(0, 0)`); await sleep(800); await shot("11_phone_top");
await js(`document.querySelector("#try").scrollIntoView()`); await sleep(1500); await shot("12_phone_try");
await js(`document.querySelectorAll("#grid .tile")[0].click()`); await sleep(1500); await shot("13_phone_viewer");
await js(`document.querySelector("#viewer").close()`);

// ---------- report ----------
const failed = results.filter((r) => !r.ok);
console.log(`\n${results.length - failed.length} of ${results.length} checks passed`);
console.log(problems.length ? "Page problems:\n  " + [...new Set(problems)].join("\n  ") : "No JS errors, console errors or failed requests.");
writeFileSync(`${OUT}/report.json`, JSON.stringify({ results, problems }, null, 2));
ws.close(); chrome.kill();
await new Promise((r) => chrome.once("exit", r));
rmSync(profile, { recursive: true, force: true });
process.exit(failed.length || problems.length ? 1 : 0);
