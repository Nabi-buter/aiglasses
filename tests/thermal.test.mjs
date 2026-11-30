// node --test tests/thermal.test.mjs            (pure tests)
// THERMAL_DIR=<make_thermal.py --out> node --test tests/thermal.test.mjs   (+ generated pictures)
// FLIR_SAMPLE=<IR_2412.jpg> FLIR_REF=<ref.json>   (+ a real FLIR camera file, checked locally only)
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { lut, paletteToMap, guessPalette, analyze, readThermal, renderMap, PALETTES } from "../web/thermal.js";

/* ---------- helpers ---------- */
function sceneMap({ hot = 0, broad = false, w = 320, h = 240 } = {}) {
  const d = new Float32Array(w * h);
  let seed = 1;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.24;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let t = 21 + y / h;
    if (((x - 160) / 70) ** 2 + ((y - 130) / 95) ** 2 <= 1) t = 33.5;
    if (y >= 98 && y < 124 && ((x >= 105 && x < 150) || (x >= 170 && x < 215))) t = 27;
    t += rnd();
    if (hot) t += hot * Math.exp(-(((x - 217) ** 2 + (y - 104) ** 2) / (2 * 4.5 ** 2)));
    if (broad && x >= 85 && x < 235 && y >= 92 && y < 130) t += 3.5;
    d[y * w + x] = t;
  }
  return { w, h, data: d, absolute: true };
}
const ROI = { x0: 85, y0: 92, x1: 235, y1: 130 };
function toRgba(map, palette, lo, hi) { return renderMap(map, palette, lo, hi); }
function readNpy(file) {
  const b = fs.readFileSync(file), hl = b.readUInt16LE(8), hdr = b.toString("latin1", 10, 10 + hl);
  const shape = hdr.match(/\(([^)]*)\)/)[1].split(",").filter(Boolean).map(Number);
  const off = 10 + hl, f32 = new Float32Array(b.buffer.slice(b.byteOffset + off, b.byteOffset + off + shape[0] * shape[1] * 4));
  return { h: shape[0], w: shape[1], data: f32 };
}

/* ---------- palettes ---------- */
test("palette colour -> value round trip", () => {
  for (const name of PALETTES) {
    const L = lut(name), rgba = new Uint8ClampedArray(256 * 4);
    for (let i = 0; i < 256; i++) { rgba[i * 4] = L[i * 3]; rgba[i * 4 + 1] = L[i * 3 + 1]; rgba[i * 4 + 2] = L[i * 3 + 2]; rgba[i * 4 + 3] = 255; }
    const m = paletteToMap(rgba, 256, 1, { palette: name });
    let worst = 0;
    for (let i = 8; i < 248; i++) worst = Math.max(worst, Math.abs(m.data[i] - i / 255));
    assert.ok(worst < 0.04, `${name}: worst ${worst}`);
  }
});

test("palette is guessed from the picture", () => {
  const map = sceneMap({ hot: 8 });
  assert.equal(guessPalette(toRgba(map, "iron", 20, 40), map.w, map.h).name, "iron");
  assert.equal(guessPalette(toRgba(map, "whitehot", 20, 40), map.w, map.h).name, "whitehot");
  assert.equal(guessPalette(toRgba(map, "rainbow", 20, 40), map.w, map.h).name, "rainbow");
});

test("scale min/max turns a palette picture into °C", () => {
  const map = sceneMap({ hot: 8 }), rgba = toRgba(map, "iron", 20, 40);
  const m = paletteToMap(rgba, map.w, map.h, { palette: "iron", scaleMin: 20, scaleMax: 40 });
  assert.equal(m.absolute, true);
  const r = analyze(m, ROI);
  assert.equal(r.verdict, "HOT");
  assert.ok(Math.abs(r.skinRef - 33.5) < 0.6, r.skinRef);
});

/* ---------- analysis ---------- */
test("hot spot at the hinge -> HOT, located on the image-right side", () => {
  const r = analyze(sceneMap({ hot: 8 }), ROI);
  assert.equal(r.verdict, "HOT");
  assert.ok(r.dT > 2 && r.dT < 9, r.dT);
  assert.ok(Math.abs(r.skinRef - 33.5) < 0.3, r.skinRef);
  assert.ok(r.spot.x > 205 && r.spot.x < 230 && Math.abs(r.spot.y - 104) < 6, JSON.stringify(r.spot));
  assert.match(r.where, /오른쪽/);
});

test("ordinary glasses (cold lenses, no spot) -> NONE", () => {
  const r = analyze(sceneMap(), ROI);
  assert.equal(r.verdict, "NONE");
  assert.ok(r.dT < 0.8, r.dT);
});

test("mild warmth -> WARM", () => {
  assert.equal(analyze(sceneMap({ hot: 1.6 }), ROI).verdict, "WARM");   // ≈ +1.4 °C
});

test("heat spread over the whole region (sunlight) is not called HOT", () => {
  const r = analyze(sceneMap({ broad: true }), ROI);
  assert.notEqual(r.verdict, "HOT");
});

test("relative mode (palette picture without scale)", () => {
  const hot = sceneMap({ hot: 8 }), cold = sceneMap();
  const a = analyze(paletteToMap(toRgba(hot, "iron", 20, 40), hot.w, hot.h), ROI);
  const b = analyze(paletteToMap(toRgba(cold, "iron", 20, 40), cold.w, cold.h), ROI);
  assert.equal(a.unit, "rel"); assert.equal(a.verdict, "HOT"); assert.equal(b.verdict, "NONE");
});

test("unusable regions -> UNKNOWN with a reason", () => {
  const m = sceneMap();
  assert.equal(analyze(m, { x0: 100, y0: 100, x1: 105, y1: 110 }).verdict, "UNKNOWN");      // too small
  assert.equal(analyze(m, { x0: 0, y0: 0, x1: 320, y1: 240 }).verdict, "UNKNOWN");          // no skin around it
});

test("with face zones, heat in the middle (nose pads / inner eye corners) is not called HOT", () => {
  const zones = { hinge_l: { x0: 90, y0: 92, x1: 115, y1: 117 }, hinge_r: { x0: 205, y0: 92, x1: 230, y1: 117 }, band: ROI };
  const m = sceneMap();
  for (let y = 98; y < 112; y++) for (let x = 154; x < 166; x++) m.data[y * m.w + x] += 4 * Math.exp(-(((x - 160) ** 2 + (y - 105) ** 2) / 18));
  const r = analyze(m, ROI, { zones });
  assert.equal(r.verdict, "WARM"); assert.match(r.where, /코받침/);
  assert.equal(analyze(m, ROI).verdict, "HOT");   // without landmarks the location is unknown: still flagged
});

test("face-landmark zones name the hinge", () => {
  const zones = { hinge_l: { x0: 90, y0: 92, x1: 115, y1: 117 }, hinge_r: { x0: 205, y0: 92, x1: 230, y1: 117 }, band: ROI };
  assert.equal(analyze(sceneMap({ hot: 8 }), ROI, { zones }).where, "화면 오른쪽 경첩·다리");
});

/* ---------- generated pictures (FLIR files) ---------- */
const dir = process.env.THERMAL_DIR;
test("synthetic FLIR radiometric JPEGs (raw and PNG payloads) decode to the scene temperatures", { skip: !dir }, async () => {
  const T = readNpy(path.join(dir, "synth_ai_T.npy"));
  for (const f of ["synth_ai_flir.jpg", "synth_ai_flirpng.jpg"]) {
    const m = await readThermal(new Uint8Array(fs.readFileSync(path.join(dir, f))));
    assert.ok(m && m.absolute && m.w === T.w && m.h === T.h, f);
    let worst = 0;
    for (let i = 0; i < T.data.length; i++) worst = Math.max(worst, Math.abs(m.data[i] - T.data[i]));
    assert.ok(worst < 0.02, `${f}: worst ${worst}`);
    const exp = JSON.parse(fs.readFileSync(path.join(dir, "expected.json")));
    assert.equal(analyze(m, exp.ai.roi).verdict, "HOT");
  }
  const reg = await readThermal(new Uint8Array(fs.readFileSync(path.join(dir, "synth_regular_flir.jpg"))));
  assert.equal(analyze(reg, ROI).verdict, "NONE");
  assert.equal(await readThermal(new Uint8Array(fs.readFileSync(path.join(dir, "synth_ai_iron.png")))), null);
});

const sample = process.env.FLIR_SAMPLE, ref = process.env.FLIR_REF;
test("real FLIR camera file matches the independent reference", { skip: !(sample && ref) }, async () => {
  const m = await readThermal(new Uint8Array(fs.readFileSync(sample)));
  const r = JSON.parse(fs.readFileSync(ref, "utf8"));
  for (const [k, v] of Object.entries(r.points)) {
    const [x, y] = k.split(",").map(Number);
    assert.ok(Math.abs(m.data[y * m.w + x] - v) < 0.05, `${k}: ${m.data[y * m.w + x]} vs ${v}`);
  }
});
