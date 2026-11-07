// Sign Reader — frontend demo.
// Everything shown comes from data/demo.json: real dataset clips and the real
// outputs of the trained Phase 3 models. The live camera shows MediaPipe hand
// tracking only; the live model connection is the next step.

const $ = (s) => document.querySelector(s);
const DATA = await (await fetch("data/demo.json")).json();
const FPS = 18;

// MediaPipe hand: 21 points, these pairs are the bones
const BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
               [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];

// ---------- drawing a clip (84 numbers per frame: hand 1 x,y ×21 then hand 2) ----------
function handsOf(frame) {
  const hands = [];
  for (let h = 0; h < 2; h++) {
    const pts = [];
    let any = false;
    for (let i = 0; i < 21; i++) {
      const x = frame[h * 42 + 2 * i], y = frame[h * 42 + 2 * i + 1];
      if (x !== 0 || y !== 0) any = true;
      pts.push([x, y]);
    }
    if (any) hands.push(pts);
  }
  return hands;
}

function clipBox(clip) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const f of clip) for (const hand of handsOf(f)) for (const [x, y] of hand) {
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  return { x0, y0, x1, y1 };
}

function makeMapper(box, W, H, pad = 0.14) {
  const bw = box.x1 - box.x0 || 1, bh = box.y1 - box.y0 || 1;
  const s = Math.min(W * (1 - 2 * pad) / bw, H * (1 - 2 * pad) / bh);
  const ox = (W - bw * s) / 2, oy = (H - bh * s) / 2;
  return ([x, y]) => [ox + (x - box.x0) * s, oy + (y - box.y0) * s];
}

function drawHands(ctx, hands, map, color, alpha = 1, width = 2, dots = true) {
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = color; ctx.fillStyle = color;
  ctx.lineWidth = width; ctx.lineCap = "round"; ctx.lineJoin = "round";
  for (const pts of hands) {
    const p = pts.map(map);
    ctx.beginPath();
    for (const [a, b] of BONES) { ctx.moveTo(...p[a]); ctx.lineTo(...p[b]); }
    ctx.stroke();
    if (dots) for (const [x, y] of p) { ctx.beginPath(); ctx.arc(x, y, width * 1.15, 0, 7); ctx.fill(); }
  }
  ctx.globalAlpha = 1;
}

// one frame with a short fading trail behind it
function drawFrame(ctx, clip, i, map, color, trail = 5, width = 2) {
  for (let k = trail; k >= 1; k--) {
    if (i - k < 0) continue;
    drawHands(ctx, handsOf(clip[i - k]), map, color, 0.10 + 0.05 * (trail - k), width * 0.8, false);
  }
  drawHands(ctx, handsOf(clip[i]), map, color, 1, width, true);
}

function fitCanvas(c) {
  const r = c.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
  const w = Math.round(r.width * dpr), h = Math.round(r.height * dpr);
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  return [w, h, dpr];
}

const wordOf = (lang, w) => DATA.languages[lang].words.find((x) => x.word === w);

// ---------- 1. hero: pinned while you scroll through it ----------
const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const progressOf = (el) => { const r = el.getBoundingClientRect(); return clamp(-r.top / (r.height - innerHeight)); };
{
  const c = $("#heroCanvas"), ctx = c.getContext("2d"), cap = $("#heroCaption"), sec = $("#heroScroll");
  const text = $("#heroText"), pill = $("#heroPill"), pillText = $("#heroPillText"), cta = $("#heroCta"), hint = $("#scrollHint");
  const htags = ["#h1", "#h2", "#h3", "#h4"].map((q) => $(q));
  const stage = $("#heroStage");
  // intro: loops a few real dataset clips; while scrolling: one real PSL test clip and the model's real answer
  const intro = [["ASL", "hello"], ["PSL", "assalam-o-alaikum"], ["ASL", "thankyou"], ["PSL", "thankyou"]];
  const focus = DATA.languages.PSL.samples.find((x) => x.true === "thankyou");
  const [fWord, fConf] = focus.top3[0];
  const fUrdu = wordOf("PSL", fWord).urdu;
  let mode = "", k = 0, clip, box, i = 0, last = 0, hold = 0;
  function useIntro() {
    const [lang, w] = intro[k], item = wordOf(lang, w);
    clip = item.clip; box = clipBox(clip); i = 0;
    cap.style.opacity = 0;
    setTimeout(() => {
      cap.innerHTML = `<b>${w}</b>${item.urdu ? ` <span class="ur-inline">${item.urdu}</span>` : ""} <span>${lang}</span>`;
      if (mode === "intro") cap.style.opacity = 1;
    }, 300);
  }
  function tick(t) {
    const p = progressOf(sec);
    // headline fades to grey and away, like the reference
    const fade = clamp((p - 0.03) / 0.13);
    text.style.opacity = 1 - fade;
    text.style.transform = `translateY(${-40 * fade}px)`;
    text.querySelector("h1").style.color = fade > 0 ? `rgb(${18 + 150 * fade},${18 + 148 * fade},${18 + 142 * fade})` : "";
    stage.style.transform = `translateY(${-text.offsetHeight * 0.45 * fade}px)`;
    hint.style.opacity = p < 0.02 ? 1 : 0;
    const want = p > 0.1 ? "focus" : "intro";
    if (want !== mode) {
      mode = want;
      if (mode === "intro") { useIntro(); } else { clip = focus.clip; box = clipBox(clip); i = 0; cap.style.opacity = 0; }
    }
    pill.classList.toggle("show", p > 0.14);
    const steps = [0.22, 0.34, 0.46, 0.58];
    htags.forEach((el, n) => el.classList.toggle("in", p > steps[n]));
    const done = p > 0.7;
    pill.classList.toggle("done", done);
    if (String(done) !== pill.dataset.done) {
      pill.dataset.done = String(done);
      pillText.innerHTML = done
        ? `<b>${fWord}</b> <span class="ur-inline">${fUrdu}</span> <span class="mono muted">${fConf.toFixed(2)}</span>`
        : "Reading the sign";
    }
    cta.classList.toggle("show", done);

    const [W, H, dpr] = fitCanvas(c);
    if (t - last > 1000 / FPS) {
      last = t;
      ctx.clearRect(0, 0, W, H);
      drawFrame(ctx, clip, i, makeMapper(box, W, H, 0.1), "#121212", 6, 2.2 * dpr);
      if (mode === "focus") htags[2].querySelector(".tag-text").textContent = `Frame ${i + 1} / 64`;
      if (i < clip.length - 1) i++;
      else if (++hold > FPS * 1.2) {
        hold = 0; i = 0;
        if (mode === "intro") { k = (k + 1) % intro.length; useIntro(); }
      }
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

// ---------- 2. the app ----------
const state = { lang: "ASL", mode: "samples", idx: 0, playing: null };
const stage = $("#stage"), sc = $("#stageCanvas"), sctx = sc.getContext("2d");
const tags = [$("#tag1"), $("#tag2"), $("#tag3")];
const setTag = (n, text, on = true) => { tags[n].querySelector(".tag-text").textContent = text; tags[n].classList.toggle("in", on); };
const status = (text, done = false) => { $("#statusText").textContent = text; $("#statusPill").classList.toggle("done", done); };

function clearResult(msg = "") {
  $("#resWord").textContent = "—"; $("#resWord").classList.remove("unsure");
  $("#resUrdu").textContent = ""; $("#resBar").style.width = "0"; $("#resConf").textContent = "0.00";
  $("#resOthers").innerHTML = ""; $("#resTruth").innerHTML = ""; $("#resNote").textContent = msg;
}

function showResult(sample) {
  const L = DATA.languages[state.lang];
  const [top, conf] = sample.top3[0];
  const sure = conf >= L.threshold;
  const w = $("#resWord");
  w.textContent = sure ? top : "Not sure";
  w.classList.toggle("unsure", !sure);
  $("#resUrdu").textContent = sure ? (wordOf(state.lang, top).urdu || "") : "";
  $("#resBar").style.width = `${Math.round(conf * 100)}%`;
  $("#resConf").textContent = conf.toFixed(2);
  const others = sure ? sample.top3.slice(1) : sample.top3;
  $("#resOthers").innerHTML = others.map(([g, p]) => `<li><span>${g}</span><span class="p">${p.toFixed(2)}</span></li>`).join("");
  const right = top === sample.true;
  $("#resTruth").innerHTML = `Actual sign: <b>${sample.true}</b> &nbsp;<span class="${right ? "ok" : "bad"}">${right ? "✓ model is right" : "✗ model is wrong"}</span>`;
  $("#resNote").textContent = sure
    ? (L.threshold > 0 ? `Above the ${L.threshold.toFixed(2)} confidence threshold, so the app answers.` : "")
    : `Below the ${L.threshold.toFixed(2)} confidence threshold, so the app would ask you to sign again.`;
}

function playSample() {
  cancelAnimationFrame(state.playing);
  const L = DATA.languages[state.lang], s = L.samples[state.idx];
  $("#clipInfo").textContent = `test clip ${state.idx + 1} / ${L.samples.length}`;
  clearResult();
  tags.forEach((t) => t.classList.remove("in"));
  status("Reading the sign");
  const box = clipBox(s.clip);
  let i = 0, last = 0;
  function tick(t) {
    const [W, H, dpr] = fitCanvas(sc);
    if (t - last > 1000 / FPS) {
      last = t;
      sctx.clearRect(0, 0, W, H);
      drawFrame(sctx, s.clip, i, makeMapper(box, W, H, 0.16), "#121212", 5, 2.4 * dpr);
      const hands = handsOf(s.clip[i]).length;
      if (hands && !tags[0].classList.contains("in"))
        setTag(0, hands === 2 ? "Two hands · 42 points" : "Hand found · 21 points");
      setTag(1, `Frame ${i + 1} / 64`, i > 2);
      if (i === s.clip.length - 1) {
        setTag(2, "Movement captured");
        setTimeout(() => { status("Done", true); showResult(s); }, 450);
        return;
      }
      i++;
    }
    state.playing = requestAnimationFrame(tick);
  }
  state.playing = requestAnimationFrame(tick);
}

// ----- camera mode: real MediaPipe hand tracking in the browser -----
const cam = { landmarker: null, stream: null, running: false, rec: null };
async function startCamera() {
  const btn = $("#camBtn");
  btn.disabled = true; btn.textContent = "Loading hand tracker…";
  try {
    if (!cam.landmarker) {
      const { HandLandmarker, FilesetResolver } = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs");
      const files = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
      cam.landmarker = await HandLandmarker.createFromOptions(files, {
        baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" },
        runningMode: "VIDEO", numHands: 2,
      });
    }
    cam.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    const v = $("#video"); v.srcObject = cam.stream; await v.play();
    stage.classList.remove("off"); $("#recBtn").disabled = false;
    cam.running = true; status("Show one hand to the camera");
    camLoop();
  } catch (e) {
    btn.disabled = false; btn.textContent = "Start camera";
    stage.querySelector(".stage-empty p").textContent = "Could not start the camera: " + e.message;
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
    const res = cam.landmarker.detectForVideo(v, performance.now());
    const hands = res.landmarks || [];
    // map normalised camera coords onto the canvas (video is object-fit: cover)
    const vr = v.videoWidth / v.videoHeight, cr = W / H;
    const sw = vr > cr ? H * vr : W, sh = vr > cr ? H : W / vr;
    const ox = (W - sw) / 2, oy = (H - sh) / 2;
    for (const h of hands) drawHands(sctx, [h.map((p) => [p.x, p.y])], ([x, y]) => [ox + x * sw, oy + y * sh], "#ffffff", 1, 2.2 * dpr);
    setTag(0, hands.length === 2 ? "Two hands · 42 points" : hands.length === 1 ? "Hand found · 21 points" : "No hand yet", hands.length > 0);
    if (cam.rec) {
      if (hands.length) cam.rec.frames++;
      setTag(1, `Frame ${Math.min(cam.rec.frames, 64)} / 64`, true);
    }
  }
  requestAnimationFrame(camLoop);
}

function record() {
  clearResult();
  tags[2].classList.remove("in");
  cam.rec = { frames: 0 };
  status("Recording… sign now");
  $("#recBtn").disabled = true;
  setTimeout(() => {
    const n = cam.rec.frames; cam.rec = null;
    $("#recBtn").disabled = false;
    if (n >= 8) { setTag(2, "Movement captured"); status(`Recorded ${n} frames with a hand`, true); }
    else { setTag(2, "Too few hand frames", true); status("Try again with your hand in view"); }
    $("#resNote").textContent = "Demo: the camera and hand tracking are live. Sending these frames to the trained model is the next step, so no word is shown here yet.";
  }, 2000);
}

function setMode(mode) {
  state.mode = mode;
  cancelAnimationFrame(state.playing);
  const isCam = mode === "camera";
  stage.classList.toggle("camera", isCam);
  $("#nextBtn").hidden = isCam; $("#recBtn").hidden = !isCam; $("#clipInfo").textContent = "";
  tags.forEach((t) => t.classList.remove("in"));
  clearResult();
  if (isCam) {
    $("#recBtn").disabled = true;
    if (!cam.running) { stage.classList.add("off"); status("Camera is off"); $("#camBtn").disabled = false; $("#camBtn").textContent = "Start camera"; }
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
segment($("#langSeg"), "lang", (l) => { state.lang = l; state.idx = 0; if (state.mode === "samples") playSample(); });
segment($("#modeSeg"), "mode", setMode);
$("#nextBtn").onclick = () => { state.idx = (state.idx + 1) % DATA.languages[state.lang].samples.length; playSample(); };
$("#camBtn").onclick = startCamera;
$("#recBtn").onclick = record;

// start the test-clip player when the section first comes into view
new IntersectionObserver((en, ob) => { if (en[0].isIntersecting) { playSample(); ob.disconnect(); } }, { threshold: 0.3 }).observe($("#try"));

// ---------- 3. how it works: pinned stepper (real PSL test clip) ----------
{
  const s = DATA.languages.PSL.samples.find((x) => x.true === "thankyou");
  const box = clipBox(s.clip), mid = Math.floor(s.clip.length / 2);
  const drawPoints = () => {
    const c = $("#stepPoints"), ctx = c.getContext("2d"), [W, H, dpr] = fitCanvas(c);
    ctx.clearRect(0, 0, W, H);
    drawHands(ctx, handsOf(s.clip[mid]), makeMapper(box, W, H, 0.16), "#ffffff", 1, 1.8 * dpr);
  };
  const drawStrip = () => {
    const c = $("#stepStrip"), ctx = c.getContext("2d"), [W, H, dpr] = fitCanvas(c);
    ctx.clearRect(0, 0, W, H);
    const cols = 4, rows = 2, cw = W / cols, ch = H / rows;
    for (let k = 0; k < 8; k++) {
      const fi = Math.round(k * (s.clip.length - 1) / 7);
      const x = (k % cols) * cw, y = Math.floor(k / cols) * ch, map = makeMapper(box, cw, ch, 0.18);
      drawHands(ctx, handsOf(s.clip[fi]), ([a, b]) => { const [u, v] = map([a, b]); return [x + u, y + v]; }, "#ffffff", 0.9, 1.1 * dpr, false);
      ctx.fillStyle = "#666"; ctx.font = `${10 * dpr}px Geist Mono, monospace`;
      ctx.fillText(`frame ${fi + 1}`, x + 6 * dpr, y + 14 * dpr);
    }
  };
  // the actual 84 numbers of that frame (x in white, y in grey)
  $("#stepNumbers").innerHTML = s.clip[mid].map((v, n) =>
    `<span style="color:${n % 2 ? "#8a8a8a" : "#fff"}">${v >= 0 ? "+" : ""}${v.toFixed(2)}</span>`).join("");
  $("#stepBars").innerHTML = s.top3.map(([w, p]) =>
    `<div class="row">${w} &nbsp; ${p.toFixed(2)}<div><i style="width:${Math.max(1, p * 100)}%"></i></div></div>`).join("");
  const [w0, p0] = s.top3[0];
  $("#stepResult").innerHTML = `<span class="w">${w0}</span><span class="u">${wordOf("PSL", w0).urdu || ""}</span>` +
    `<span class="c">confidence ${p0.toFixed(2)} · actual sign: ${s.true}</span>`;
  $("#howSrc").textContent = "Real PSL test clip (webcam, never seen in training) · output of the trained BiLSTM";
  const redraw = () => { drawPoints(); drawStrip(); };
  redraw(); addEventListener("resize", redraw);

  const sec = $("#how"), steps = [...document.querySelectorAll(".how-step")], fills = [...document.querySelectorAll("#rail b")];
  let shown = -1;
  function tick() {
    const p = progressOf(sec), n = Math.min(2, Math.floor(p * 3));
    fills.forEach((f, j) => { f.style.height = `${clamp(p * 3 - j) * 100}%`; });
    if (n !== shown) {
      shown = n;
      steps.forEach((el, j) => { el.classList.toggle("on", j === n); el.classList.toggle("past", j < n); });
      redraw();
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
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
    el.style.setProperty("--d", n % 5);
    el.innerHTML = `<canvas></canvas><p><b>${w.word}</b><i>F1 ${w.test_f1.toFixed(2)}</i>` +
      `${w.test_f1 < 0.5 ? `<em class="weak">often confused</em>` : ""}${w.urdu ? `<span class="ur">${w.urdu}</span>` : ""}</p>`;
    grid.appendChild(el);
    const t = { el, c: el.querySelector("canvas"), clip: w.clip, box: clipBox(w.clip), color: PALETTE[n % PALETTE.length], i: (n * 7) % w.clip.length, visible: false };
    tiles.push(t);
    tileObserver.observe(el);
  });
}
const tileObserver = new IntersectionObserver((en) => en.forEach((e) => {
  const t = tiles.find((x) => x.el === e.target); if (!t) return;
  t.visible = e.isIntersecting;
  if (e.isIntersecting) e.target.classList.add("in");
}), { threshold: 0.12 });
let tileLast = 0;
function tileTick(t) {
  if (t - tileLast > 1000 / FPS) {
    tileLast = t;
    for (const tile of tiles) {
      if (!tile.visible) continue;
      const ctx = tile.c.getContext("2d"), [W, H, dpr] = fitCanvas(tile.c);
      ctx.fillStyle = tile.color; ctx.fillRect(0, 0, W, H);
      drawFrame(ctx, tile.clip, tile.i, makeMapper(tile.box, W, H, 0.16), "#141414", 4, 1.6 * dpr);
      tile.i = (tile.i + 1) % tile.clip.length;
    }
  }
  requestAnimationFrame(tileTick);
}
buildGrid("ASL");
requestAnimationFrame(tileTick);
segment($("#wordsSeg"), "lang", buildGrid);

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
