import { BONES, PALM, FINGERS, handsRaw, prepare, describe, keyFrames, handshape, facing, FACE_TEXT } from "./signinfo.js";
// Alfaz — sign language word recognition (frontend).
// Everything shown comes from data/demo.json: real dataset clips and the real
// outputs of the trained Phase 3 models. The live camera shows MediaPipe hand
// tracking in the browser; recorded signs are sent to backend/server.py for prediction.

const $ = (s) => document.querySelector(s);
const DATA = await (await fetch("data/demo.json")).json();
const FPS = 14;                       // playback speed of the dataset clips
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const wordOf = (lang, w) => DATA.languages[lang].words.find((x) => x.word === w);

const FINGER_W = [1.08, 1, 1, 0.94, 0.84];
const HOWTO = await (await fetch("data/asl_howto.json")).json();

// pose at a fractional frame position (linear blend between neighbouring frames)
function poseAt(P, f) {
  const i = Math.min(P.n - 1, Math.floor(f)), j = Math.min(P.n - 1, i + 1), t = f - i;
  return [0, 1].map((h) => {
    const a = P.frames[i][h], b = P.frames[j][h];
    if (!a) return null;
    if (!b || t === 0) return a;
    return a.map((p, k) => [p[0] + (b[k][0] - p[0]) * t, p[1] + (b[k][1] - p[1]) * t]);
  });
}

function makeMapper(box, W, H, pad = 0.14, mirror = false) {
  const bw = box.x1 - box.x0 || 1, bh = box.y1 - box.y0 || 1;
  const s = Math.min(W * (1 - 2 * pad) / bw, H * (1 - 2 * pad) / bh);
  const ox = (W - bw * s) / 2, oy = (H - bh * s) / 2;
  return mirror ? ([x, y]) => [ox + (box.x1 - x) * s, oy + (y - box.y0) * s]
                : ([x, y]) => [ox + (x - box.x0) * s, oy + (y - box.y0) * s];
}

// A solid, readable hand: filled palm + thick rounded fingers, each finger
// outlined in the background colour so overlapping fingers stay separate.
// mix two hex colours (t = share of b)
function mix(a, b, t) {
  const p = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const [x, y] = [p(a), p(b)];
  return `rgb(${x.map((v, i) => Math.round(v + (y[i] - v) * t)).join(",")})`;
}

// A solid, readable hand: rounded palm, fingers that taper towards the tips, each finger outlined in
// the background colour so overlapping fingers stay separate. face = "palm" adds a lighter palm with a
// crease; face = "back" adds knuckles and nails; "side"/null adds no detail.
function drawSolidHand(ctx, pts, map, color, bg, alpha = 1, face = null) {
  const P = pts.map(map);
  const size = Math.hypot(P[0][0] - P[9][0], P[0][1] - P[9][1]);
  const w = clamp(size * 0.18, 3, 54);
  const detail = mix(color, bg, 0.42);
  ctx.save();
  ctx.globalAlpha = alpha; ctx.lineCap = "round"; ctx.lineJoin = "round";
  // palm
  ctx.fillStyle = color; ctx.strokeStyle = color; ctx.lineWidth = w * 1.05;
  ctx.beginPath(); PALM.forEach((j, k) => (k ? ctx.lineTo(...P[j]) : ctx.moveTo(...P[j]))); ctx.closePath();
  ctx.fill(); ctx.stroke();
  // fingers, little finger first so the thumb and index sit on top; each segment a bit thinner than the last
  for (let f = FINGERS.length - 1; f >= 0; f--) {
    const chain = FINGERS[f];
    for (const [col, extra] of [[bg, w * 0.3], [color, 0]]) {
      ctx.strokeStyle = col;
      for (let k = 0; k < chain.length - 1; k++) {
        ctx.lineWidth = w * FINGER_W[f] * (1 - 0.09 * k) + extra;
        ctx.beginPath(); ctx.moveTo(...P[chain[k]]); ctx.lineTo(...P[chain[k + 1]]); ctx.stroke();
      }
    }
  }
  if (face === "palm" && alpha > 0.5) {
    // lighter centre of the palm and the thumb crease
    const c = PALM.reduce((s, j) => [s[0] + P[j][0] / 6, s[1] + P[j][1] / 6], [0, 0]);
    ctx.fillStyle = detail; ctx.globalAlpha = alpha * 0.55;
    ctx.beginPath(); ctx.ellipse(c[0], c[1], size * 0.26, size * 0.2, Math.atan2(P[9][1] - P[0][1], P[9][0] - P[0][0]), 0, 7); ctx.fill();
    ctx.globalAlpha = alpha; ctx.strokeStyle = detail; ctx.lineWidth = Math.max(1, w * 0.14);
    const m1 = [(P[1][0] + P[5][0]) / 2, (P[1][1] + P[5][1]) / 2];
    ctx.beginPath(); ctx.moveTo(...m1); ctx.quadraticCurveTo(c[0], c[1], (P[0][0] * 2 + P[17][0]) / 3, (P[0][1] * 2 + P[17][1]) / 3); ctx.stroke();
  } else if (face === "back" && alpha > 0.5) {
    // knuckles and nails
    ctx.fillStyle = detail;
    for (const j of [5, 9, 13, 17]) { ctx.beginPath(); ctx.arc(...P[j], w * 0.2, 0, 7); ctx.fill(); }
    for (const [d, t] of [[3, 4], [7, 8], [11, 12], [15, 16], [19, 20]]) {
      const ang = Math.atan2(P[t][1] - P[d][1], P[t][0] - P[d][0]);
      ctx.save(); ctx.translate(P[t][0] - Math.cos(ang) * w * 0.12, P[t][1] - Math.sin(ang) * w * 0.12); ctx.rotate(ang);
      ctx.beginPath(); ctx.ellipse(0, 0, w * 0.26, w * 0.2, 0, 0, 7); ctx.fill(); ctx.restore();
    }
  }
  ctx.restore();
}

// thin skeleton with joint dots (used where we want to show the 21 points)
function drawSkeleton(ctx, pts, map, color, width = 2, dots = true, alpha = 1) {
  const P = pts.map(map);
  ctx.save(); ctx.globalAlpha = alpha;
  ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = width; ctx.lineCap = "round";
  ctx.beginPath(); for (const [a, b] of BONES) { ctx.moveTo(...P[a]); ctx.lineTo(...P[b]); } ctx.stroke();
  if (dots) for (const [x, y] of P) { ctx.beginPath(); ctx.arc(x, y, width * 1.2, 0, 7); ctx.fill(); }
  ctx.restore();
}

// movement path of the main hand: dashed line, start circle, arrow at the end
function drawPath(ctx, P, map, color, upto, dpr) {
  const pts = P.path.map((p) => (p ? map(p) : null)).filter(Boolean);
  if (pts.length < 2) return;
  ctx.save(); ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineCap = "round"; ctx.lineJoin = "round";
  const line = (alpha, n) => {
    ctx.globalAlpha = alpha; ctx.lineWidth = 1.6 * dpr; ctx.setLineDash([5 * dpr, 5 * dpr]);
    ctx.beginPath(); pts.slice(0, n).forEach((p, k) => (k ? ctx.lineTo(...p) : ctx.moveTo(...p))); ctx.stroke();
  };
  line(0.28, pts.length);
  line(0.75, Math.max(1, Math.round(upto * pts.length)));
  ctx.setLineDash([]); ctx.globalAlpha = 0.85;
  ctx.lineWidth = 1.6 * dpr; ctx.beginPath(); ctx.arc(...pts[0], 4.5 * dpr, 0, 7); ctx.stroke();      // start
  const a = pts[pts.length - 2], b = pts[pts.length - 1], ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
  const s = 7 * dpr;                                                                                       // end arrow
  ctx.beginPath(); ctx.moveTo(b[0] + Math.cos(ang) * s, b[1] + Math.sin(ang) * s);
  ctx.lineTo(b[0] + Math.cos(ang + 2.5) * s, b[1] + Math.sin(ang + 2.5) * s);
  ctx.lineTo(b[0] + Math.cos(ang - 2.5) * s, b[1] + Math.sin(ang - 2.5) * s); ctx.closePath(); ctx.fill();
  ctx.restore();
}

// draw one moment of a sign: faint start pose, path, then the current pose
function drawSign(ctx, P, f, W, H, dpr, opt) {
  const map = makeMapper(P.box, W, H, opt.pad ?? 0.16, opt.mirror);
  if (opt.bgFill) { ctx.fillStyle = opt.bgFill; ctx.fillRect(0, 0, W, H); } else ctx.clearRect(0, 0, W, H);
  const bg = opt.bgFill || opt.bg;
  if (opt.ghost !== false) {
    const first = P.frames.find((fr) => fr[P.main]);
    if (first) drawSolidHand(ctx, first[P.main], map, opt.color, bg, 0.13);
  }
  if (opt.trail) {
    // movement so far: earlier poses of the main hand, fading in as they get closer to now
    const upto = Math.floor(f), step = Math.max(1, Math.round(P.n / 6));
    for (let i = 0; i < upto; i += step) {
      const pts = P.frames[i][P.main];
      if (pts) drawSolidHand(ctx, pts, map, opt.color, bg, 0.05 + 0.12 * (i / Math.max(1, upto)));
    }
  }
  if (opt.path !== false) drawPath(ctx, P, map, opt.color, f / Math.max(1, P.n - 1), dpr);
  const pose = poseAt(P, f);
  const det = opt.detail !== false;
  pose.forEach((pts, h) => { if (pts && h !== P.main) drawSolidHand(ctx, pts, map, opt.color, bg, 0.42, det ? facing(pts, h) : null); });
  if (pose[P.main]) drawSolidHand(ctx, pose[P.main], map, opt.color, bg, 1, det ? facing(pose[P.main], P.main) : null);
}

function fitCanvas(c) {
  const r = c.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
  const w = Math.round(r.width * dpr), h = Math.round(r.height * dpr);
  if (w && h && (c.width !== w || c.height !== h)) { c.width = w; c.height = h; }
  return [c.width, c.height, dpr];
}

// A small player: advances through a clip in real time, holds at the end, loops.
function player(P, { speed = 1, hold = 0.9 } = {}) {
  return { P, f: 0, speed, hold, held: 0, playing: true, last: null,
    step(t) {
      const dt = this.last == null ? 0 : Math.min(0.1, (t - this.last) / 1000); this.last = t;
      if (!this.playing) return;
      if (this.f < this.P.n - 1) this.f = Math.min(this.P.n - 1, this.f + dt * FPS * this.speed);
      else if ((this.held += dt) > this.hold) { this.held = 0; this.f = 0; this.ended = true; }
    } };
}

// ---------- 1. hero: real ASL and PSL clips ----------
{
  const c = $("#heroCanvas"), ctx = c.getContext("2d"), cap = $("#heroCaption");
  c.style.aspectRatio = "520 / 420";
  const seq = [["ASL", "hello"], ["PSL", "thankyou"], ["ASL", "cow"], ["PSL", "assalam-o-alaikum"]];
  let k = 0, pl;
  const load = () => {
    const [lang, w] = seq[k], item = wordOf(lang, w);
    pl = player(prepare(item.clip));
    cap.style.opacity = 0;
    setTimeout(() => {
      cap.innerHTML = `<b>${w}</b>${item.urdu ? ` <span class="ur-inline">${item.urdu}</span>` : ""} <span>${lang}</span>`;
      cap.style.opacity = 1;
    }, 250);
  };
  load();
  (function tick(t) {
    pl.step(t);
    if (pl.ended) { k = (k + 1) % seq.length; load(); }
    const [W, H, dpr] = fitCanvas(c);
    drawSign(ctx, pl.P, pl.f, W, H, dpr, { color: "#121212", bg: "#f5f4f0", pad: 0.12 });
    requestAnimationFrame(tick);
  })(0);
}


// ---------- speech: read the result aloud (browser text-to-speech, no server) ----------
const SAY = { "thankyou": "thank you", "excuseme": "excuse me", "goodmorning": "good morning",
              "assalam-o-alaikum": "Assalamu alaikum", "mobile_phone": "mobile phone" };
const sayable = (w) => SAY[w] || w.replace(/_/g, " ");
const sound = { on: true };
try { sound.on = localStorage.getItem("alfaz-sound") !== "off"; } catch (e) {}
// The default browser voice sounds robotic, so we pick the nicest English voice this computer has.
// "Premium"/"Enhanced" voices (macOS) and the Google/Microsoft online voices sound the most natural.
const GOOD_VOICES = ["Google US English", "Samantha", "Ava", "Allison", "Zoe", "Microsoft Aria", "Microsoft Jenny",
                     "Google UK English Female", "Karen", "Moira", "Daniel", "Microsoft Zira"];
let voice = null;
function pickVoice() {
  const all = speechSynthesis.getVoices().filter((v) => v.lang.toLowerCase().startsWith("en"));
  const score = (v) => {
    let s = 0;
    const i = GOOD_VOICES.findIndex((n) => v.name.includes(n));
    if (i >= 0) s += 100 - i;
    if (/premium|enhanced|natural|neural/i.test(v.name)) s += 200;
    if (v.lang === "en-US") s += 5;
    return s;
  };
  voice = all.sort((a, b) => score(b) - score(a))[0] || null;
}
if ("speechSynthesis" in window) { pickVoice(); speechSynthesis.addEventListener("voiceschanged", pickVoice); }

// a short soft two-note sound before the word (rising = got it, falling = not sure)
let audio = null;
function chime(up) {
  try {
    audio = audio || new AudioContext();
    const notes = up ? [659, 880] : [523, 392], t0 = audio.currentTime + 0.01;
    notes.forEach((f, k) => {
      const o = audio.createOscillator(), g = audio.createGain(), t = t0 + k * 0.11;
      o.type = "sine"; o.frequency.value = f;
      g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(0.07, t + 0.015); g.gain.exponentialRampToValueAtTime(0.0001, t + 0.28);
      o.connect(g).connect(audio.destination); o.start(t); o.stop(t + 0.3);
    });
  } catch (e) {}
}

function speak(text, urdu = null, withChime = null) {
  if (!sound.on || !("speechSynthesis" in window)) return;
  speechSynthesis.cancel();
  if (withChime !== null) chime(withChime);
  const u = new SpeechSynthesisUtterance(text);
  // say the Urdu word only if this computer has an Urdu voice; otherwise English
  const ur = urdu && speechSynthesis.getVoices().find((v) => v.lang.toLowerCase().startsWith("ur"));
  if (ur) { u.text = urdu; u.voice = ur; u.lang = ur.lang; }
  else { if (voice) u.voice = voice; u.lang = voice?.lang || "en-US"; }
  u.rate = 0.92; u.pitch = 1;
  // wait for the chime to finish; Chrome also sometimes drops speech started right after cancel()
  setTimeout(() => speechSynthesis.speak(u), withChime !== null ? 320 : 60);
}
function setSound(on) {
  sound.on = on;
  try { localStorage.setItem("alfaz-sound", on ? "on" : "off"); } catch (e) {}
  $("#soundBtn").setAttribute("aria-pressed", String(on));
  $("#soundLabel").textContent = on ? "Sound on" : "Sound off";
  if (!on && "speechSynthesis" in window) speechSynthesis.cancel();
}
const lastSaid = { text: "", urdu: null };
function sayResult(word, sure) {
  if (sure) { lastSaid.text = sayable(word); lastSaid.urdu = state.lang === "PSL" ? wordOf("PSL", word)?.urdu : null; }
  else { lastSaid.text = `Not sure. Maybe ${sayable(word)}? Please try again.`; lastSaid.urdu = null; }
  speak(lastSaid.text, lastSaid.urdu, sure);
}

// ---------- 2. the app ----------
const state = { lang: "ASL", mode: "samples", idx: 0, playing: null };
const stage = $("#stage"), sc = $("#stageCanvas"), sctx = sc.getContext("2d");
const tags = [$("#tag1"), $("#tag2"), $("#tag3")];
// warn = true shows an orange "!" instead of the green tick (e.g. "Too few hand frames")
const setTag = (n, text, on = true, warn = false) => {
  tags[n].querySelector(".tag-text").textContent = text; tags[n].classList.toggle("in", on);
  tags[n].classList.toggle("warn", warn); tags[n].querySelector(".tick").textContent = warn ? "!" : "✓";
};
// status pill: idle (grey dot), busy (spinner), rec (red dot), done (tick), error (red)
const status = (text, st = "busy") => { $("#statusText").textContent = text; $("#statusPill").dataset.state = st === true ? "done" : st; };
// right-hand panel shows either the how-to guide or a prediction
const resultView = (kind) => { $("#resEmpty").hidden = kind !== "guide"; $("#resFull").hidden = kind !== "full"; };
// in upload mode the "guide" text talks about videos instead of the camera

function clearResult(msg = "") {
  resultView(state.mode === "samples" ? "full" : "guide");
  $("#reTitle").textContent = "Ready when you are."; $("#resEmpty").classList.remove("problem");
  $(".re-text").textContent = state.mode === "upload"
    ? "Upload a short video of one sign. The answer appears here."
    : "Start the camera, press Record, and sign one word. The answer appears here.";
  $("#resWord").textContent = "—"; $("#resWord").classList.remove("unsure");
  $("#resUrdu").textContent = ""; $("#resBar").style.width = "0"; $("#resConf").textContent = "0.00";
  $("#resOthers").innerHTML = ""; $("#resTruth").innerHTML = ""; $("#resNote").textContent = msg;
  $("#resGuess").hidden = true; $("#resUrdu").classList.remove("unsure");
}

// Fill the result card from the model's top 3. Below the threshold the big word says "Not sure",
// but we still show the model's best guess (greyed), so you can see what it was thinking.
function fillPrediction(top3, threshold) {
  resultView("full");
  const [top, conf] = top3[0];
  const sure = conf >= threshold;
  const w = $("#resWord");
  w.textContent = sure ? top : "Not sure";
  w.classList.toggle("unsure", !sure);
  $("#resGuess").hidden = sure;
  $("#resGuess").innerHTML = sure ? "" : `Best guess: <b>${top}</b>`;
  $("#resUrdu").textContent = wordOf(state.lang, top)?.urdu || "";
  $("#resUrdu").classList.toggle("unsure", !sure);
  $("#resBar").style.width = `${Math.round(conf * 100)}%`;
  $("#resConf").textContent = conf.toFixed(2);
  $("#resOthersLabel").textContent = "Other guesses";
  $("#resOthers").innerHTML = top3.slice(1).map(([g, p]) => `<li><span>${g}</span><span class="p">${p.toFixed(2)}</span></li>`).join("");
  return { top, sure };
}

function showResult(sample) {
  const L = DATA.languages[state.lang];
  const { top, sure } = fillPrediction(sample.top3, L.threshold);
  if (state.userAsked) { state.userAsked = false; sayResult(top, sure); }
  const right = top === sample.true;
  $("#resTruth").innerHTML = `Actual sign: <b>${sample.true}</b> &nbsp;<span class="${right ? "ok" : "bad"}">` +
    `${sure ? (right ? "✓ model is right" : "✗ model is wrong") : (right ? "✓ best guess is right" : "✗ best guess is wrong")}</span>`;
  $("#resNote").textContent = sure
    ? (L.threshold > 0 ? `Confidence is above ${L.threshold.toFixed(2)}, so the app answers.` : "")
    : `Confidence is below ${L.threshold.toFixed(2)} (the safety threshold from Phase 4), so the app asks you to sign again instead of risking a wrong word.`;
}

function playSample() {
  cancelAnimationFrame(state.playing);
  const token = state.token = (state.token || 0) + 1;     // ignore late updates from an older clip or another mode
  const L = DATA.languages[state.lang], s = L.samples[state.idx];
  $("#clipInfo").textContent = `test clip ${state.idx + 1} / ${L.samples.length}`;
  clearResult();
  tags.forEach((t) => t.classList.remove("in"));
  status("Reading the sign", "busy");
  const P = prepare(s.clip), pl = player(P);
  let finished = false;
  function tick(t) {
    pl.step(t);
    const f = finished ? P.n - 1 : pl.f;
    const [W, H, dpr] = fitCanvas(sc);
    drawSign(sctx, P, f, W, H, dpr, { color: "#121212", bg: "#ecebe6", pad: 0.18 });
    const i = Math.floor(f);
    const hands = handsRaw(s.clip[i]).filter(Boolean).length;
    if (hands && !tags[0].classList.contains("in"))
      setTag(0, hands === 2 ? "Two hands · 42 points" : "Hand found · 21 points");
    setTag(1, `Frame ${i + 1} / 64`, i > 1);
    if (!finished && pl.f >= P.n - 1) {
      finished = true; pl.playing = false;
      setTag(2, "Movement captured");
      setTimeout(() => { if (state.token === token && state.mode === "samples") { status("Done", "done"); showResult(s); } }, 450);
    }
    state.playing = requestAnimationFrame(tick);
  }
  state.playing = requestAnimationFrame(tick);
}

// ----- camera mode: real MediaPipe hand tracking in the browser -----
const cam = { landmarker: null, stream: null, running: false, rec: null, leftHanded: false };

// Handedness from MediaPipe Tasks (checked with a live test: the right hand is reported as "Right").
const realSide = (label) => (label === "Right" ? "right" : "left");

// One frame in the training layout: slot 1 = left hand, slot 2 = right hand, (x, y) for 21 points.
// For left-handed signers we mirror the frame so it looks like right-handed signing,
// because the training data is mostly right-handed.
function frameVector(res) {
  const v = new Array(84).fill(0);
  (res.landmarks || []).forEach((pts, k) => {
    let side = realSide(res.handedness?.[k]?.[0]?.categoryName);
    if (cam.leftHanded) side = side === "left" ? "right" : "left";
    const base = side === "left" ? 0 : 42;
    pts.forEach((p, i) => { v[base + 2 * i] = cam.leftHanded ? 1 - p.x : p.x; v[base + 2 * i + 1] = p.y; });
  });
  return v;
}
async function ensureLandmarker() {
  if (cam.landmarker) return cam.landmarker;
  const { HandLandmarker, FilesetResolver } = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs");
  const files = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
  cam.landmarker = await HandLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" },
    runningMode: "VIDEO", numHands: 2,
  });
  return cam.landmarker;
}
// MediaPipe in VIDEO mode needs ever-increasing timestamps, shared by camera and upload
let lastTs = 0;
const nextTs = () => (lastTs = Math.max(lastTs + 1, performance.now()));

async function startCamera() {
  const btn = $("#camBtn");
  btn.disabled = true; btn.textContent = "Loading hand tracker…";
  try {
    await ensureLandmarker();
    cam.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    const v = $("#video"); v.srcObject = cam.stream; await v.play();
    stage.classList.remove("off"); $("#recBtn").disabled = false;
    cam.running = true; status("Camera on · show your hand", "idle");
    camLoop();
  } catch (e) {
    btn.disabled = false; btn.textContent = "Start camera";
    stage.querySelector("#stageEmpty .se-text").textContent = "Could not start the camera: " + e.message;
  }
}

function stopCamera() {
  cam.running = false;
  if (cam.stream) cam.stream.getTracks().forEach((t) => t.stop());
  cam.stream = null;
}

function camLoop() {
  if (!cam.running) return;
  const v = $("#video");
  const [W, H, dpr] = fitCanvas(sc);
  sctx.clearRect(0, 0, W, H);
  if (v.readyState >= 2) {
    const res = cam.landmarker.detectForVideo(v, nextTs());
    const hands = res.landmarks || [];
    const vr = v.videoWidth / v.videoHeight, cr = W / H;
    const sw = vr > cr ? H * vr : W, sh = vr > cr ? H : W / vr;
    const ox = (W - sw) / 2, oy = (H - sh) / 2;
    for (const h of hands) drawSkeleton(sctx, h.map((p) => [p.x, p.y]), ([x, y]) => [ox + x * sw, oy + y * sh], "#ffffff", 2.2 * dpr);
    const sides = (res.handedness || []).map((h) => realSide(h[0]?.categoryName));
    setTag(0, hands.length === 2 ? "Both hands · 42 points" : hands.length === 1 ? `${sides[0] === "right" ? "Right" : "Left"} hand · 21 points` : "No hand yet", hands.length > 0);
    if (cam.rec && cam.rec.on) {
      cam.rec.frames.push(frameVector(res));
      if (hands.length) cam.rec.withHand++;
      setTag(1, `Frame ${Math.min(cam.rec.withHand, 64)} / 64`, true);
    }
  }
  requestAnimationFrame(camLoop);
}

const RECORD_MS = 2500;
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

async function record() {
  const token = state.token;     // if the user leaves camera mode mid-recording, we drop this recording
  const stillHere = () => state.token === token && state.mode === "camera";
  clearResult();
  tags[2].classList.remove("in"); tags[1].classList.remove("in");
  $("#recBtn").disabled = true;
  const cd = $("#countdown"), bar = $("#recBar"), fill = bar.querySelector("i");
  for (const n of [3, 2, 1]) {
    status("Get ready", "busy");
    cd.textContent = n; cd.classList.remove("show"); void cd.offsetWidth; cd.classList.add("show");
    await wait(700);
    if (!stillHere()) { cd.classList.remove("show"); return; }
  }
  cd.classList.remove("show");
  cam.rec = { on: true, frames: [], withHand: 0 };
  status("Recording · sign now", "rec");
  bar.classList.add("on"); fill.style.transition = "none"; fill.style.width = "0";
  void fill.offsetWidth; fill.style.transition = `width ${RECORD_MS}ms linear`; fill.style.width = "100%";
  await wait(RECORD_MS);
  bar.classList.remove("on");
  const rec = cam.rec; cam.rec = null;
  if (!stillHere()) return;
  setTag(2, rec.withHand >= 8 ? "Movement captured" : "Too few hand frames", true, rec.withHand < 8);
  await predictFrames(rec.frames, rec.withHand, stillHere);
  $("#recBtn").disabled = !cam.running;
}

async function predictFrames(frames, withHand, stillHere = () => true) {
  status("Reading the sign", "busy");
  const lang = state.lang;
  try {
    const r = await fetch("api/predict", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ lang, frames }) });
    const out = await r.json();
    if (!stillHere() || state.lang !== lang) return;      // the user moved on while we waited
    if (out.error) {
      // no answer: say so clearly in the result card, with what to do next
      status("Try again", "error");
      resultView("guide"); $("#resEmpty").classList.add("problem");
      $("#reTitle").textContent = "I couldn't see your hand.";
      $(".re-text").textContent = "Keep your whole hand inside the picture while you sign, in good light, and sign a little slower.";
      $("#resNote").textContent = out.error;
      speak("I couldn't see your hand clearly. Please try again.", null, false);
    }
    else { status("Done", "done"); showLive(out, withHand); }
  } catch (e) {
    if (!stillHere()) return;
    status("Server not reachable", "error");
    $("#resNote").textContent = "The prediction server is not running. Start it with: python3 backend/server.py, then open http://localhost:8000";
  }
}

// ----- upload mode: read a video file frame by frame in the browser -----
const MAX_SECONDS = 8, STEP = 1 / 30;
const seekTo = (v, t) => new Promise((r) => { v.addEventListener("seeked", r, { once: true }); v.currentTime = t; });

async function processUpload(file) {
  if (!file || !file.type.startsWith("video/")) { status("Please choose a video file", "error"); return; }
  const token = state.token;
  clearResult(); tags.forEach((t) => t.classList.remove("in"));
  $("#againBtn").hidden = true;
  status("Loading hand tracker", "busy");
  try { await ensureLandmarker(); } catch (e) { status("Could not load the hand tracker", "error"); return; }
  const v = $("#video");
  v.srcObject = null; v.src = URL.createObjectURL(file); v.muted = true;
  await new Promise((r, j) => { v.onloadeddata = r; v.onerror = () => j(new Error("This video format cannot be read by the browser.")); }).catch((e) => { status("Cannot read video", "error"); $("#resNote").textContent = e.message; });
  if (state.token !== token || !v.duration) return;
  stage.classList.remove("off"); stage.classList.add("uploaded");
  const end = Math.min(v.duration, MAX_SECONDS);
  if (v.duration > MAX_SECONDS) $("#resNote").textContent = `Only the first ${MAX_SECONDS} seconds are used.`;
  const frames = []; let withHand = 0;
  for (let t = 0; t < end; t += STEP) {
    if (state.token !== token) return;                     // user switched mode or picked another file
    await seekTo(v, t);
    const res = cam.landmarker.detectForVideo(v, nextTs());
    frames.push(frameVector(res));
    const hands = res.landmarks || [];
    if (hands.length) withHand++;
    const [W, H, dpr] = fitCanvas(sc);
    sctx.clearRect(0, 0, W, H);
    const vr = v.videoWidth / v.videoHeight, cr = W / H;
    const sw = vr > cr ? H * vr : W, sh = vr > cr ? H : W / vr, ox = (W - sw) / 2, oy = (H - sh) / 2;
    for (const hd of hands) drawSkeleton(sctx, hd.map((p) => [p.x, p.y]), ([x, y]) => [ox + x * sw, oy + y * sh], "#ffffff", 2.2 * dpr);
    if (hands.length) setTag(0, hands.length === 2 ? "Both hands · 42 points" : "Hand found · 21 points");
    setTag(1, `Frame ${frames.length} · ${Math.round((t / end) * 100)}%`, true);
    status("Reading the video", "busy");
  }
  setTag(2, withHand >= 8 ? "Movement captured" : "Too few hand frames", true, withHand < 8);
  const stillHere = () => state.token === token && state.mode === "upload";
  await predictFrames(frames, withHand, stillHere);
  if (stillHere()) $("#againBtn").hidden = false;
}

function openFilePicker() { $("#fileIn").value = ""; $("#fileIn").click(); }

function showLive(out, nHand) {
  const { top, sure } = fillPrediction(out.top3, out.threshold);
  sayResult(top, sure);
  $("#resTruth").innerHTML = `<span class="muted">Live ${state.lang} model · ${nHand} frames with a hand · ${out.frames_used} used</span>`;
  $("#resNote").textContent = sure ? "" : `Below the ${out.threshold.toFixed(2)} confidence threshold. Try signing again, a little slower.`;
}

function setMode(mode) {
  state.mode = mode;
  state.token = (state.token || 0) + 1;
  cancelAnimationFrame(state.playing);
  const isCam = mode === "camera", isUp = mode === "upload";
  stage.classList.toggle("camera", isCam);
  stage.classList.toggle("upload", isUp);
  stage.classList.remove("uploaded");
  $("#nextBtn").hidden = isCam || isUp; $("#recBtn").hidden = !isCam; $("#handSeg").hidden = !(isCam || isUp);
  $("#againBtn").hidden = true; $("#clipInfo").textContent = "";
  tags.forEach((t) => t.classList.remove("in"));
  { const [W, H] = fitCanvas(sc); sctx.clearRect(0, 0, W, H); }      // no leftover drawing
  clearResult();
  if (isUp) {
    stopCamera();
    const v = $("#video"); v.removeAttribute("src"); v.load();
    status("Waiting for a video", "idle");
    return;
  }
  if (isCam) {
    $("#recBtn").disabled = !cam.running;
    if (!cam.running) { stage.classList.add("off"); status("Camera is off", "idle"); $("#camBtn").disabled = false; $("#camBtn").textContent = "Start camera"; }
    else status("Camera on · show your hand", "idle");
  } else {
    stopCamera(); stage.classList.remove("off");
    playSample();
  }
}

function segment(el, attr, fn) {
  el.addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    el.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    fn(b.dataset[attr]);
  });
}
segment($("#langSeg"), "lang", (l) => {
  state.lang = l; state.idx = 0;
  if (state.mode === "samples") return playSample();
  // camera/upload: an answer from the other language should not stay on screen
  clearResult(); tags[2].classList.remove("in");
  if (state.mode === "camera") status(cam.running ? "Camera on · show your hand" : "Camera is off", "idle");
  else status($("#stage").classList.contains("uploaded") ? `Choose the video again for ${l}` : "Waiting for a video", "idle");
});
segment($("#modeSeg"), "mode", setMode);
$("#nextBtn").onclick = () => { state.userAsked = true; state.idx = (state.idx + 1) % DATA.languages[state.lang].samples.length; playSample(); };
$("#camBtn").onclick = startCamera;
$("#recBtn").onclick = record;
setSound(sound.on);
$("#soundBtn").onclick = () => setSound(!sound.on);
$("#resWord").onclick = () => { if (lastSaid.text) speak(lastSaid.text, lastSaid.urdu); };
if ("speechSynthesis" in window) speechSynthesis.getVoices();      // starts loading the voice list
$("#fileBtn").onclick = openFilePicker;
$("#againBtn").onclick = () => { setMode("upload"); openFilePicker(); };
$("#fileIn").onchange = (e) => processUpload(e.target.files[0]);
{ const drop = $("#uploadDrop");
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); processUpload(e.dataTransfer.files[0]); }); }
segment($("#handSeg"), "hand", (h) => { cam.leftHanded = h === "left"; });

new IntersectionObserver((en, ob) => { if (en[0].isIntersecting) { playSample(); ob.disconnect(); } }, { threshold: 0.3 }).observe($("#try"));

// ---------- 3. how it works (real PSL test clip) ----------
{
  const s = DATA.languages.PSL.samples.find((x) => x.true === "thankyou");
  const P = prepare(s.clip), mid = Math.floor(P.n / 2);
  const drawPoints = () => {                    // step 01 shows the 21 tracked points on purpose
    const c = $("#stepPoints"), ctx = c.getContext("2d"), [W, H, dpr] = fitCanvas(c);
    ctx.clearRect(0, 0, W, H);
    const map = makeMapper(P.box, W, H, 0.16);
    P.frames[mid].forEach((pts) => pts && drawSkeleton(ctx, pts, map, "#ffffff", 1.8 * dpr));
  };
  const drawStrip = () => {
    const c = $("#stepStrip"), ctx = c.getContext("2d"), [W, H, dpr] = fitCanvas(c);
    ctx.clearRect(0, 0, W, H);
    const cols = 4, rows = 2, cw = W / cols, ch = H / rows;
    for (let k = 0; k < 8; k++) {
      const fi = Math.round(k * (P.n - 1) / 7);
      const x = (k % cols) * cw, y = Math.floor(k / cols) * ch, m = makeMapper(P.box, cw, ch, 0.2);
      const map = (p) => { const [u, v] = m(p); return [x + u, y + v]; };
      P.frames[fi].forEach((pts) => pts && drawSolidHand(ctx, pts, map, "#ffffff", "#0f0f0f", 0.95));
      ctx.fillStyle = "#777"; ctx.font = `${11 * dpr}px Geist Mono, monospace`;
      ctx.fillText(`f${fi + 1}`, x + 6 * dpr, y + 15 * dpr);
    }
  };
  drawPoints(); drawStrip();
  addEventListener("resize", () => { drawPoints(); drawStrip(); });
  $("#stepResult").innerHTML =
    `<span class="w">${s.top3[0][0]}</span>` +
    s.top3.map(([w, p], i) => `<div class="row${i === 0 ? " top" : ""}"><span>${w}</span><span>${p.toFixed(2)}</span></div>`).join("") +
    `<div class="row"><span>PSL test clip · actual: ${s.true}</span></div>`;
}

// ---------- 4. words grid: each tile animates a real training clip ----------
const PALETTE = ["#f2a07b", "#e9c46a", "#b5a8f0", "#8fd19e", "#8db5f5", "#7fd6c8", "#f3a6c8", "#d8d27a"];
const tiles = [];
function buildGrid(lang) {
  const grid = $("#grid");
  grid.innerHTML = ""; tiles.length = 0;
  DATA.languages[lang].words.forEach((w, n) => {
    const el = document.createElement("div");
    el.className = "tile";
    const P = prepare(w.clip), pl = player(P, { hold: 0.7 });
    el.innerHTML = `<canvas></canvas><p class="t-name"><b>${w.word}</b>${w.urdu ? `<span class="ur">${w.urdu}</span>` : ""}</p>` +
      `<p class="t-meta">${P.hands === 2 ? "Two hands" : "One hand"} · F1 ${w.test_f1.toFixed(2)}${w.test_f1 < 0.5 ? ` · <em class="weak">often confused</em>` : ""}</p>`;
    grid.appendChild(el);
    pl.f = (n * 3) % P.n;
    const color = PALETTE[n % PALETTE.length];
    const t = { el, c: el.querySelector("canvas"), P, pl, color, visible: false };
    el.onclick = () => openViewer(lang, w, color);
    tiles.push(t);
    tileObserver.observe(el);
  });
}
const tileObserver = new IntersectionObserver((en) => en.forEach((e) => {
  const t = tiles.find((x) => x.el === e.target); if (t) t.visible = e.isIntersecting;
}));
(function tileTick(t) {
  for (const tile of tiles) {
    if (!tile.visible) continue;
    tile.pl.step(t);
    const ctx = tile.c.getContext("2d"), [W, H, dpr] = fitCanvas(tile.c);
    drawSign(ctx, tile.P, tile.pl.f, W, H, dpr, { color: "#141414", bgFill: tile.color, pad: 0.17 });
  }
  requestAnimationFrame(tileTick);
})(0);
buildGrid("ASL");
segment($("#wordsSeg"), "lang", buildGrid);

// ---------- sign viewer: big, slow, scrubbable ----------
const viewer = { dlg: $("#viewer"), pl: null, color: "#fff", mirror: false };
function openViewer(lang, w, color) {
  const speed = parseFloat(document.querySelector("#vSpeed button.on")?.dataset.speed || "1");   // keep the chosen speed
  viewer.pl = player(prepare(w.clip), { speed, hold: 1.2 });
  viewer.color = color;
  $("#vLang").textContent = lang === "ASL" ? "American Sign Language" : "Pakistan Sign Language";
  $("#vWord").textContent = w.word;
  $("#vUrdu").textContent = w.urdu || "";
  // how to sign it: one tidy block (instruction, movement in this clip, footnote + link)
  const P = viewer.pl.P, D = describe(P), how = lang === "ASL" ? HOWTO[w.word] : null;
  const moveStep = D ? D.steps.find((t) => /^(Move|Keep|Make a small)/.test(t)) : "";
  const row = (k, v) => `<div class="how-row"><span class="how-k">${k}</span><div class="how-v">${v}</div></div>`;
  let html = "";
  if (how) {
    html += row("How to sign it", how.how);
    if (moveStep) html += row("In this clip", moveStep);
    html += `<div class="how-foot"><span>Common ASL form · signs can vary · model F1 ${w.test_f1.toFixed(2)}</span>` +
      `<a class="pill ghost small" href="https://www.signingsavvy.com/search/${encodeURIComponent(how.search)}" target="_blank" rel="noopener">Watch a person sign it ↗</a></div>`;
  } else if (D) {
    html += row("How to sign it", `<ol>${D.steps.map((t) => `<li>${t}</li>`).join("")}</ol>`);
    html += `<div class="how-foot"><span>Estimated from this clip's hand points · model F1 ${w.test_f1.toFixed(2)}</span>` +
      `<a class="pill ghost small" href="https://psl.org.pk/dictionary" target="_blank" rel="noopener">PSL dictionary ↗</a></div>`;
  }
  $("#vHow").innerHTML = html;
  // storyboard: key moments of the sign
  viewer.keys = keyFrames(P, 4);
  $("#vStory").innerHTML = viewer.keys.map((fi, k) =>
    `<figure><canvas data-k="${k}"></canvas><figcaption>${k + 1}. ${k === 0 ? "start" : k === viewer.keys.length - 1 ? "end" : "then"}` +
    `${P.frames[fi][P.main] ? ` · ${{ palm: "palm", back: "back", side: "sideways" }[facing(P.frames[fi][P.main], P.main)]}` : ""}</figcaption></figure>`).join("") +
    `<figure class="move"><canvas data-k="move"></canvas><figcaption>${viewer.keys.length + 1}. whole movement</figcaption></figure>`;
  requestAnimationFrame(drawStory);
  $("#vHands").innerHTML = viewer.pl.P.hands === 2
    ? `<b>Two-handed sign.</b> Dark hand = your main hand, light hand = your other hand.`
    : `<b>One-handed sign.</b> Use your main hand (right hand if you are right-handed, left if left-handed).`;
  $("#vPlay").textContent = "Pause";
  viewer.dlg.showModal();
}
$("#vClose").onclick = () => viewer.dlg.close();
addEventListener("resize", () => { if (viewer.dlg.open) drawStory(); });     // key frames would look stretched otherwise
viewer.dlg.addEventListener("click", (e) => { if (e.target === viewer.dlg) viewer.dlg.close(); });
$("#vPlay").onclick = () => {
  const pl = viewer.pl; pl.playing = !pl.playing;
  if (pl.playing && pl.f >= pl.P.n - 1) pl.f = 0;
  $("#vPlay").textContent = pl.playing ? "Pause" : "Play";
};
segment($("#vSpeed"), "speed", (s) => { viewer.pl.speed = parseFloat(s); });
segment($("#vView"), "view", (v) => { viewer.mirror = v === "mirror"; drawStory(); });
const scrub = $("#vScrub");
scrub.addEventListener("input", () => {
  const pl = viewer.pl; pl.playing = false; $("#vPlay").textContent = "Play";
  pl.f = (scrub.value / 1000) * (pl.P.n - 1);
});
// box around the hands of one frame
function handBox(frame) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const pts of frame) if (pts) for (const [x, y] of pts) {
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  return { x0, y0, x1, y1 };
}

function drawStory() {
  const P = viewer.pl.P;
  // the key moments are zoomed in on the hand so the hand shape is easy to see (the whole clip box makes
  // the hand tiny when it moves a lot). Same zoom for all of them, so the hand does not change size.
  const boxes = viewer.keys.map((fi) => handBox(P.frames[fi]));
  const side = Math.max(...boxes.map((b) => Math.max(b.x1 - b.x0, b.y1 - b.y0)), 1e-6);
  document.querySelectorAll("#vStory canvas").forEach((c) => {
    const ctx = c.getContext("2d"), [W, H, dpr] = fitCanvas(c);
    let map = makeMapper(P.box, W, H, 0.12, viewer.mirror);
    ctx.fillStyle = viewer.color; ctx.fillRect(0, 0, W, H);
    if (c.dataset.k === "move") {
      // whole movement: the main hand's poses through the clip, faint (early) to solid (end), plus the path
      const idx = P.frames.map((f, i) => (f[P.main] ? i : -1)).filter((i) => i >= 0);
      if (!idx.length) return;
      const step = Math.max(1, Math.round(idx.length / 7));
      const pick = idx.filter((_, j) => j % step === 0 && j < idx.length - 1);
      pick.forEach((fi, j) => drawSolidHand(ctx, P.frames[fi][P.main], map, "#141414", viewer.color, 0.1 + 0.3 * (j / Math.max(1, pick.length))));
      drawSolidHand(ctx, P.frames[idx[idx.length - 1]][P.main], map, "#141414", viewer.color, 1);
      drawPath(ctx, P, map, "#141414", 1, dpr);
      return;
    }
    const fi = viewer.keys[+c.dataset.k], b = boxes[+c.dataset.k];
    const cx = (b.x0 + b.x1) / 2, cy = (b.y0 + b.y1) / 2;
    map = makeMapper({ x0: cx - side / 2, x1: cx + side / 2, y0: cy - side / 2, y1: cy + side / 2 }, W, H, 0.1, viewer.mirror);
    P.frames[fi].forEach((pts, h) => pts && h !== P.main && drawSolidHand(ctx, pts, map, "#141414", viewer.color, 0.42, facing(pts, h)));
    if (P.frames[fi][P.main]) drawSolidHand(ctx, P.frames[fi][P.main], map, "#141414", viewer.color, 1, facing(P.frames[fi][P.main], P.main));
  });
}
(function viewerTick(t) {
  if (viewer.dlg.open && viewer.pl) {
    const pl = viewer.pl; pl.step(t);
    const c = $("#vCanvas"), ctx = c.getContext("2d"), [W, H, dpr] = fitCanvas(c);
    drawSign(ctx, pl.P, pl.f, W, H, dpr, { color: "#141414", bgFill: viewer.color, pad: 0.14, mirror: viewer.mirror });   // no trail: it made busy signs hard to read
    const cur = poseAt(pl.P, pl.f)[pl.P.main];
    if (cur) { const fc = facing(cur, pl.P.main); const el = $("#vFace"); el.textContent = FACE_TEXT[fc]; el.dataset.face = fc; }
    if (pl.playing) scrub.value = Math.round((pl.f / Math.max(1, pl.P.n - 1)) * 1000);
  }
  requestAnimationFrame(viewerTick);
})(0);

// ---------- 5. results (Phase 4 numbers) ----------
$("#stats").innerHTML = ["ASL", "PSL"].map((lang) => {
  const L = DATA.languages[lang];
  const pct = (v) => `${(v * 100).toFixed(1)}%`;
  return `<div class="stat-col reveal"><h3>${lang === "ASL" ? "ASL · 30 SIGNS · NEW SIGNERS" : "PSL · 25 WORDS · NEW CAMERA"}</h3>
    <div class="stat-row">
      <div class="stat"><b>${pct(L.test_accuracy)}</b><span>accuracy</span></div>
      <div class="stat"><b>${pct(L.test_top3)}</b><span>right word in top 3</span></div>
      <div class="stat"><b>${pct(L.test_f1)}</b><span>macro F1</span></div>
    </div></div>`;
}).join("");

// ---------- scroll reveal ----------
const revealer = new IntersectionObserver((en) => en.forEach((e) => {
  if (e.isIntersecting) { e.target.classList.add("in"); revealer.unobserve(e.target); }
}), { threshold: 0.15 });
document.querySelectorAll(".reveal").forEach((el) => revealer.observe(el));
