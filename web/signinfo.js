// Hand geometry + plain-language description of a sign, worked out from its tracked hand points.
// Used by the page for drawing and for the "How to sign it" steps.
// One frame = 84 numbers: hand slot 1 (21 points × x,y), then hand slot 2. All zeros = hand not seen.

export const BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
                      [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
export const PALM = [0, 1, 5, 9, 13, 17];
export const FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const centre = (pts) => [PALM.reduce((s, j) => s + pts[j][0], 0) / 6, PALM.reduce((s, j) => s + pts[j][1], 0) / 6];

export function handsRaw(frame) {
  const out = [null, null];
  for (let h = 0; h < 2; h++) {
    const pts = [];
    let any = false;
    for (let i = 0; i < 21; i++) {
      const x = frame[h * 42 + 2 * i], y = frame[h * 42 + 2 * i + 1];
      if (x !== 0 || y !== 0) any = true;
      pts.push([x, y]);
    }
    if (any) out[h] = pts;
  }
  return out;
}

// For display only (the model never sees this): fill short detection gaps,
// smooth jitter, find the main hand and its movement path.
export function prepare(clip) {
  const raw = clip.map(handsRaw);
  const n = raw.length;
  for (let h = 0; h < 2; h++) {
    let last = null, gap = 0;
    for (let i = 0; i < n; i++) {
      if (raw[i][h]) { last = raw[i][h]; gap = 0; }
      else if (last && ++gap <= 4) raw[i][h] = last;
    }
  }
  const frames = raw.map((f, i) => f.map((pts, h) => {
    if (!pts) return null;
    const win = [raw[i - 1]?.[h], pts, raw[i + 1]?.[h]].filter(Boolean);
    return pts.map((_, j) => [win.reduce((s, p) => s + p[j][0], 0) / win.length,
                              win.reduce((s, p) => s + p[j][1], 0) / win.length]);
  }));
  const present = [0, 1].map((h) => clip.filter((f) => f.slice(h * 42, h * 42 + 42).some((v) => v !== 0)).length / n);
  const hands = present.filter((p) => p >= 0.3).length || 1;
  const travel = [0, 1].map((h) => { let d = 0, prev = null;
    for (const f of frames) { if (!f[h]) continue; const c = centre(f[h]); if (prev) d += dist(c, prev); prev = c; }
    return d; });
  const main = hands === 2 ? (travel[1] > travel[0] ? 1 : 0) : (present[1] > present[0] ? 1 : 0);
  const path = frames.map((f) => (f[main] ? centre(f[main]) : null));
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const f of frames) for (const pts of f) if (pts) for (const [x, y] of pts) {
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  return { frames, path, main, hands, box: { x0, y0, x1, y1 }, n };
}

// ---------- handshape from 2D points (an estimate: depth is not available) ----------
function fingerState(pts) {
  const palm = dist(pts[0], pts[9]) || 1;
  // a finger is extended when its tip is clearly further from the wrist than its middle joint
  const ext = [[6, 8], [10, 12], [14, 16], [18, 20]].map(([pip, tip]) => dist(pts[0], pts[tip]) > dist(pts[0], pts[pip]) * 1.12);
  const thumb = dist(pts[4], pts[5]) > 0.6 * palm && dist(pts[4], pts[9]) > 0.75 * palm;
  // pinch = thumb and index tips touching while the fingers are not curled into the palm (that would be a fist)
  const pinch = dist(pts[4], pts[8]) < 0.3 * palm && dist(pts[0], pts[8]) > 0.95 * palm;
  const spread = dist(pts[8], pts[20]) > 0.95 * palm;
  return { ext, thumb, pinch, spread };
}

export function handshape(pts) {
  const s = fingerState(pts);
  const [i, m, r, p] = s.ext;
  if (i && m && r && p) return s.thumb ? (s.spread ? "open hand, fingers spread" : "flat open hand") : "flat hand, thumb tucked in";
  if (!i && !m && !r && !p) return s.pinch ? "fingertips pinched together" : s.thumb ? "fist with the thumb out" : "closed fist";
  if (i && !m && !r && !p) return s.thumb ? "L shape (thumb and index finger)" : "index finger pointing";
  if (i && m && !r && !p) return "two fingers out (index and middle)";
  if (i && m && r && !p) return "three fingers out (index, middle, ring)";
  if (!i && !m && !r && p) return s.thumb ? "thumb and little finger out" : "little finger out";
  return "hand partly open";
}

// ---------- movement description from the main hand's path ----------
function countSwings(values, amp) {
  let swings = 0, dir = 0, ref = values[0];
  for (const v of values) {
    const d = v - ref;
    if (dir >= 0 && d < -amp) { if (dir > 0) swings++; dir = -1; ref = v; }
    else if (dir <= 0 && d > amp) { if (dir < 0) swings++; dir = 1; ref = v; }
    else if ((dir > 0 && v > ref) || (dir < 0 && v < ref)) ref = v;
  }
  return swings;
}

export function describe(P) {
  const seq = P.frames.map((f) => f[P.main]).filter(Boolean);
  if (seq.length < 2) return null;
  const palm = seq.reduce((s, pts) => s + dist(pts[0], pts[9]), 0) / seq.length || 1;
  const path = seq.map(centre);
  const start = seq[0], end = seq[seq.length - 1];
  const dy = (path[path.length - 1][1] - path[0][1]) / palm;
  const dx = (path[path.length - 1][0] - path[0][0]) / palm;
  let length = 0; for (let k = 1; k < path.length; k++) length += dist(path[k], path[k - 1]);
  length /= palm;
  const reps = Math.max(countSwings(path.map((p) => p[1]), 0.25 * palm), countSwings(path.map((p) => p[0]), 0.25 * palm));
  const openness = seq.map((pts) => [8, 12, 16, 20].reduce((s, t) => s + dist(pts[0], pts[t]), 0) / 4 / palm);
  const flex = countSwings(openness, 0.25);
  const dOpen = openness[openness.length - 1] - openness[0];

  const steps = [];
  const shapeA = handshape(start), shapeB = handshape(end);
  steps.push(`Start with: ${shapeA}.`);
  let move;
  if (length < 0.6) move = "Keep the hand mostly in one place";
  else {
    const parts = [];
    if (dy < -0.5) parts.push("up"); else if (dy > 0.5) parts.push("down");
    if (Math.abs(dx) > 0.5) parts.push("sideways");
    move = parts.length ? `Move the hand ${parts.join(" and ")}` : "Make a small movement and come back to the start";
  }
  if (reps >= 2) move += `, repeating the movement about ${Math.min(reps, 4)} times`;
  steps.push(move + ".");
  if (flex >= 2) steps.push("Open and close the fingers a few times.");
  else if (dOpen < -0.35) steps.push("Close the fingers as you move.");
  else if (dOpen > 0.35) steps.push("Open the fingers as you move.");
  if (shapeB !== shapeA) steps.push(`End with: ${shapeB}.`);
  return { steps };
}

// key moments for the storyboard: k frames spread evenly over how much the hand moved
// (so a part with a lot of movement gets more pictures than a part where the hand stays still)
export function keyFrames(P, k = 4) {
  const idx = P.frames.map((f, i) => (f[P.main] ? i : -1)).filter((i) => i >= 0);
  if (idx.length <= k) return idx;
  const cum = [0];
  for (let j = 1; j < idx.length; j++) {
    const a = P.frames[idx[j - 1]][P.main], b = P.frames[idx[j]][P.main];
    cum.push(cum[j - 1] + a.reduce((s, p, q) => s + dist(p, b[q]), 0));
  }
  const total = cum[cum.length - 1] || 1;
  const out = [];
  for (let s = 0; s < k; s++) {
    const target = (total * s) / (k - 1);
    let j = cum.findIndex((c) => c >= target - 1e-9); if (j < 0) j = idx.length - 1;
    out.push(idx[j]);
  }
  return [...new Set(out)];
}

// Which side of the hand faces the camera, from the order of the wrist, index knuckle and
// little-finger knuckle (2D, no depth needed). Checked on signs with a known answer:
// bye/hello -> palm; please/happy/sad/thank you -> back. Slot 0 = hand slot 1, slot 1 = hand slot 2.
export function facing(pts, slot) {
  const a = [pts[5][0] - pts[0][0], pts[5][1] - pts[0][1]], b = [pts[17][0] - pts[0][0], pts[17][1] - pts[0][1]];
  const c = a[0] * b[1] - a[1] * b[0];
  const palm2 = (pts[9][0] - pts[0][0]) ** 2 + (pts[9][1] - pts[0][1]) ** 2;
  if (Math.abs(c) < 0.15 * palm2) return "side";
  return (slot === 0 ? c > 0 : c < 0) ? "palm" : "back";
}
export const FACE_TEXT = { palm: "palm facing the camera", back: "back of the hand facing the camera", side: "palm facing sideways" };
