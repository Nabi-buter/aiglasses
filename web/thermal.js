// Thermal photo analysis: find a hot spot on the glasses that is hotter than the face.
// Pure computation (browser + Node, no DOM): see docs/THERMAL_PLAN.md.
//
//   readThermal(bytes)      -> FLIR radiometric JPEG: per-pixel °C   (or null if not FLIR)
//   paletteToMap(rgba, ...) -> any thermal picture: colour -> relative heat 0..1
//   analyze(map, roi, ...)  -> skin reference, hottest spot, ΔT, verdict

/* ---------------------------------------------------------------- FLIR radiometric JPEG */

const FLIR_SIG = [0x46, 0x4c, 0x49, 0x52, 0x00]; // "FLIR\0"

/** Concatenate the FLIR APP1 segments of a JPEG into one FFF blob, or null. */
export function extractFlir(bytes) {
  if (bytes[0] !== 0xff || bytes[1] !== 0xd8) return null;
  const parts = [];
  let p = 2;
  while (p + 4 <= bytes.length) {
    if (bytes[p] !== 0xff) { p++; continue; }
    const marker = bytes[p + 1];
    if (marker === 0xd8 || (marker >= 0xd0 && marker <= 0xd7) || marker === 0x01) { p += 2; continue; }
    if (marker === 0xda || marker === 0xd9) break;               // start of scan / end of image
    const len = (bytes[p + 2] << 8) | bytes[p + 3];
    const seg = bytes.subarray(p + 4, p + 2 + len);
    if (marker === 0xe1 && seg.length > 8 && FLIR_SIG.every((v, i) => seg[i] === v)) parts.push({ idx: seg[6], data: seg.subarray(8) });
    p += 2 + len;
  }
  if (!parts.length) return null;
  parts.sort((a, b) => a.idx - b.idx);
  const out = new Uint8Array(parts.reduce((s, x) => s + x.data.length, 0));
  let o = 0;
  for (const x of parts) { out.set(x.data, o); o += x.data.length; }
  return out;
}

function recordView(fff, off, len) {
  const dv = new DataView(fff.buffer, fff.byteOffset + off, len);
  const le = dv.getUint16(0, true) === 2;                        // records start with 2 in their own byte order
  return { dv, le, bytes: fff.subarray(off, off + len) };
}

/** Parse an FFF blob -> { raw: {w, h, format, payload, le}, cam: {...constants} } */
export function parseFff(fff) {
  const dv = new DataView(fff.buffer, fff.byteOffset, fff.byteLength);
  if (String.fromCharCode(fff[0], fff[1], fff[2]) !== "FFF") throw new Error("FLIR 데이터(FFF)가 아닙니다.");
  let be = true;
  let ver = dv.getUint32(20, false);
  if (ver < 100 || ver >= 200) { be = false; ver = dv.getUint32(20, true); }
  const idxOff = dv.getUint32(24, !be), n = dv.getUint32(28, !be);
  let raw = null, cam = null;
  for (let i = 0; i < n; i++) {
    const e = idxOff + i * 32;
    if (e + 32 > fff.length) break;
    const type = dv.getUint16(e, !be), off = dv.getUint32(e + 12, !be), len = dv.getUint32(e + 16, !be);
    if (!len || off + len > fff.length) continue;
    if (type === 0x01 && !raw) {
      const r = recordView(fff, off, len);
      const w = r.dv.getUint16(2, r.le), h = r.dv.getUint16(4, r.le);
      const payload = r.bytes.subarray(32);
      const format = payload[0] === 0x89 && payload[1] === 0x50 ? "png"
        : (payload[0] === 0x49 && payload[1] === 0x49) || (payload[0] === 0x4d && payload[1] === 0x4d) ? "tiff" : "raw";
      raw = { w, h, format, payload, le: r.le };
    } else if (type === 0x20 && !cam) {
      const r = recordView(fff, off, len), f = (o) => r.dv.getFloat32(o, r.le);
      cam = {
        E: f(0x20), OD: f(0x24), RTempK: f(0x28), ATempK: f(0x2c), IRWTempK: f(0x30), IRT: f(0x34), RH: f(0x3c),
        R1: f(0x58), B: f(0x5c), F: f(0x60), ATA1: f(0x70), ATA2: f(0x74), ATB1: f(0x78), ATB2: f(0x7c), ATX: f(0x80),
        O: r.dv.getInt32(0x308, r.le), R2: f(0x30c),
      };
      if (cam.RH > 1.5) cam.RH /= 100;                            // stored as fraction on most cameras
    }
  }
  if (!raw || !cam) throw new Error("FLIR 사진에 원시 열 데이터나 카메라 상수가 없습니다.");
  return { raw, cam };
}

function decodeTiff16(b) {
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  const le = b[0] === 0x49;
  const ifd = dv.getUint32(4, le), n = dv.getUint16(ifd, le);
  const tag = {};
  for (let i = 0; i < n; i++) {
    const e = ifd + 2 + i * 12, id = dv.getUint16(e, le), type = dv.getUint16(e + 2, le), cnt = dv.getUint32(e + 4, le);
    const size = type === 3 ? 2 : 4;
    const at = cnt * size <= 4 ? e + 8 : dv.getUint32(e + 8, le);
    const vals = [];
    for (let k = 0; k < cnt; k++) vals.push(size === 2 ? dv.getUint16(at + k * 2, le) : dv.getUint32(at + k * 4, le));
    tag[id] = vals;
  }
  const w = tag[256][0], h = tag[257][0];
  if ((tag[258]?.[0] ?? 16) !== 16 || (tag[259]?.[0] ?? 1) !== 1) throw new Error("지원하지 않는 TIFF (16비트 비압축만)");
  const out = new Uint16Array(w * h), offs = tag[273], counts = tag[279];
  let k = 0;
  for (let s = 0; s < offs.length && k < out.length; s++)
    for (let o = offs[s]; o < offs[s] + counts[s] && k < out.length; o += 2) out[k++] = dv.getUint16(o, le);
  return { w, h, data: out };
}

async function inflate(bytes) {
  const ds = new DecompressionStream("deflate");
  return new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(ds)).arrayBuffer());
}

/** 16-bit greyscale PNG (FLIR stores the samples byte-swapped, i.e. little-endian). */
async function decodePng16(b, swap = true) {
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  let p = 8, w = 0, h = 0, depth = 0, ctype = 0;
  const idat = [];
  while (p < b.length) {
    const len = dv.getUint32(p), type = String.fromCharCode(b[p + 4], b[p + 5], b[p + 6], b[p + 7]);
    const d = b.subarray(p + 8, p + 8 + len);
    if (type === "IHDR") { w = dv.getUint32(p + 8); h = dv.getUint32(p + 12); depth = d[8]; ctype = d[9]; }
    else if (type === "IDAT") idat.push(d);
    else if (type === "IEND") break;
    p += 12 + len;
  }
  if (depth !== 16 || ctype !== 0) throw new Error("지원하지 않는 PNG (16비트 흑백만)");
  const z = new Uint8Array(idat.reduce((s, x) => s + x.length, 0));
  let o = 0; for (const x of idat) { z.set(x, o); o += x.length; }
  const data = await inflate(z), bpp = 2, stride = w * bpp, out = new Uint16Array(w * h);
  let prev = new Uint8Array(stride), cur = new Uint8Array(stride);
  for (let y = 0; y < h; y++) {
    const f = data[y * (stride + 1)], line = data.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1));
    for (let i = 0; i < stride; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0, up = prev[i], c = i >= bpp ? prev[i - bpp] : 0;
      let v = line[i];
      if (f === 1) v += a; else if (f === 2) v += up; else if (f === 3) v += (a + up) >> 1;
      else if (f === 4) { const pp = a + up - c, pa = Math.abs(pp - a), pb = Math.abs(pp - up), pc = Math.abs(pp - c); v += pa <= pb && pa <= pc ? a : pb <= pc ? up : c; }
      cur[i] = v & 0xff;
    }
    for (let x = 0; x < w; x++) {
      const hi = cur[x * 2], lo = cur[x * 2 + 1];
      out[y * w + x] = swap ? (lo << 8) | hi : (hi << 8) | lo;
    }
    [prev, cur] = [cur, prev];
  }
  return { w, h, data: out };
}

/** Planck / atmosphere model (same as Thermimage raw2temp / exiftool documentation). */
export function makeRawToTemp(c) {
  const RTemp = c.RTempK - 273.15, ATemp = c.ATempK - 273.15, IRWTemp = c.IRWTempK - 273.15;
  const IRT = c.IRT > 0 ? c.IRT : 1, E = c.E > 0 ? c.E : 1, OD = Math.max(0, c.OD || 0);
  const h2o = c.RH * Math.exp(1.5587 + 0.06939 * ATemp - 0.00027816 * ATemp ** 2 + 0.00000068455 * ATemp ** 3);
  const tau = c.ATX * Math.exp(-Math.sqrt(OD / 2) * (c.ATA1 + c.ATB1 * Math.sqrt(h2o)))
    + (1 - c.ATX) * Math.exp(-Math.sqrt(OD / 2) * (c.ATA2 + c.ATB2 * Math.sqrt(h2o)));
  const rr = (T) => c.R1 / (c.R2 * (Math.exp(c.B / (T + 273.15)) - c.F)) - c.O;
  const sub = (1 - E) / E * rr(RTemp) + (1 - tau) / E / tau * rr(ATemp) + (1 - IRT) / E / tau / IRT * rr(IRWTemp)
    + (1 - tau) / E / tau / IRT / tau * rr(ATemp);
  const k = 1 / E / tau / IRT / tau;
  return (S) => c.B / Math.log(c.R1 / (c.R2 * (S * k - sub + c.O)) + c.F) - 273.15;
}

/** FLIR radiometric JPEG bytes -> { w, h, data: Float32Array °C, absolute: true, info } or null if not FLIR. */
export async function readThermal(bytes) {
  const fff = extractFlir(bytes);
  if (!fff) return null;
  const { raw, cam } = parseFff(fff);
  let img;
  if (raw.format === "png") img = await decodePng16(raw.payload, true);
  else if (raw.format === "tiff") img = decodeTiff16(raw.payload);
  else {
    const dv = new DataView(raw.payload.buffer, raw.payload.byteOffset, raw.payload.byteLength), n = raw.w * raw.h;
    const d = new Uint16Array(n);
    for (let i = 0; i < n; i++) d[i] = dv.getUint16(i * 2, raw.le);
    img = { w: raw.w, h: raw.h, data: d };
  }
  const toT = makeRawToTemp(cam), data = new Float32Array(img.data.length);
  for (let i = 0; i < data.length; i++) data[i] = toT(img.data[i]);
  return { w: img.w, h: img.h, data, absolute: true, info: { source: "flir", rawFormat: raw.format, emissivity: cam.E, distance: cam.OD } };
}

/* ---------------------------------------------------------------- colour palettes */

const STOPS = {
  iron: [[0, 0, 0, 0], [0.1, 32, 0, 90], [0.25, 120, 0, 150], [0.4, 190, 20, 120], [0.55, 230, 70, 40], [0.7, 250, 140, 0], [0.85, 255, 210, 40], [1, 255, 255, 255]],
  rainbow: [[0, 0, 0, 140], [0.15, 0, 0, 255], [0.35, 0, 255, 255], [0.5, 0, 255, 0], [0.65, 255, 255, 0], [0.85, 255, 0, 0], [1, 255, 255, 255]],
  whitehot: [[0, 0, 0, 0], [1, 255, 255, 255]],
  blackhot: [[0, 255, 255, 255], [1, 0, 0, 0]],
};
export const PALETTES = Object.keys(STOPS);
export const PALETTE_NAMES = { iron: "아이언", rainbow: "레인보우", whitehot: "흰색 = 뜨거움", blackhot: "검은색 = 뜨거움" };

const LUT = {};
export function lut(name) {
  if (LUT[name]) return LUT[name];
  const s = STOPS[name], out = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let k = 0; while (k < s.length - 2 && t > s[k + 1][0]) k++;
    const [t0, ...a] = s[k], [t1, ...b] = s[k + 1], u = (t - t0) / (t1 - t0 || 1);
    for (let c = 0; c < 3; c++) out[i * 3 + c] = Math.round(a[c] + (b[c] - a[c]) * Math.min(1, Math.max(0, u)));
  }
  return (LUT[name] = out);
}

// 32×32×32 colour cube -> nearest palette index, built lazily per palette
const CUBE = {};
function cube(name) {
  if (CUBE[name]) return CUBE[name];
  const L = lut(name), idx = new Uint8Array(32768), dist = new Float32Array(32768);
  for (let r = 0; r < 32; r++) for (let g = 0; g < 32; g++) for (let b = 0; b < 32; b++) {
    const R = r * 8 + 4, G = g * 8 + 4, B = b * 8 + 4;
    let best = 0, bd = Infinity;
    for (let i = 0; i < 256; i++) {
      const d = (L[i * 3] - R) ** 2 + (L[i * 3 + 1] - G) ** 2 + (L[i * 3 + 2] - B) ** 2;
      if (d < bd) { bd = d; best = i; }
    }
    const k = (r << 10) | (g << 5) | b;
    idx[k] = best; dist[k] = Math.sqrt(bd);
  }
  return (CUBE[name] = { idx, dist });
}

/** Which palette explains the picture best (mean distance of sampled pixels to the palette curve). */
export function guessPalette(rgba, w, h) {
  const n = w * h, step = Math.max(1, Math.floor(n / 6000));
  let best = null;
  for (const name of PALETTES) {
    if (name === "blackhot") continue;                            // same colours as white-hot; chosen by the user
    const { dist } = cube(name);
    let s = 0, m = 0;
    for (let i = 0; i < n; i += step) {
      const o = i * 4;
      s += dist[((rgba[o] >> 3) << 10) | ((rgba[o + 1] >> 3) << 5) | (rgba[o + 2] >> 3)]; m++;
    }
    const score = s / m;
    if (!best || score < best.score) best = { name, score };
  }
  return best;
}

/** RGBA thermal picture -> relative heat map 0..1 (or °C when the scale min/max is given). */
export function paletteToMap(rgba, w, h, { palette = "auto", scaleMin = null, scaleMax = null } = {}) {
  const pick = palette === "auto" ? guessPalette(rgba, w, h) : { name: palette, score: null };
  const { idx } = cube(pick.name), data = new Float32Array(w * h);
  const abs = Number.isFinite(scaleMin) && Number.isFinite(scaleMax) && scaleMax > scaleMin;
  for (let i = 0; i < w * h; i++) {
    const o = i * 4, v = idx[((rgba[o] >> 3) << 10) | ((rgba[o + 1] >> 3) << 5) | (rgba[o + 2] >> 3)] / 255;
    data[i] = abs ? scaleMin + v * (scaleMax - scaleMin) : v;
  }
  return { w, h, data, absolute: abs, info: { source: "palette", palette: pick.name, fit: pick.score } };
}

/** Heat map -> RGBA picture with a palette (min..max stretched), for display. */
export function renderMap(map, palette = "iron", lo = null, hi = null) {
  const L = lut(palette), d = map.data, out = new Uint8ClampedArray(map.w * map.h * 4);
  if (lo == null || hi == null) { const r = range(d); lo = r.lo; hi = r.hi; }
  const span = hi - lo || 1;
  for (let i = 0; i < d.length; i++) {
    const k = Math.max(0, Math.min(255, Math.round(((d[i] - lo) / span) * 255))) * 3;
    out[i * 4] = L[k]; out[i * 4 + 1] = L[k + 1]; out[i * 4 + 2] = L[k + 2]; out[i * 4 + 3] = 255;
  }
  return out;
}

function quantile(arr, q) {
  if (!arr.length) return NaN;
  const a = Float32Array.from(arr).sort();
  return a[Math.min(a.length - 1, Math.max(0, Math.floor(q * (a.length - 1))))];
}
export function range(d) {
  const step = Math.max(1, Math.floor(d.length / 20000)), s = [];
  for (let i = 0; i < d.length; i += step) s.push(d[i]);
  return { lo: quantile(s, 0.01), hi: quantile(s, 0.995) };
}

/* ---------------------------------------------------------------- hot-spot analysis */

export const DEFAULTS = {
  hotC: 2.0, warmC: 0.8,          // ΔT (°C) above skin for red / amber
  hotRel: 0.12, warmRel: 0.05,    // same on a 0..1 relative scale
  maxSpotFrac: 0.15,              // a component is a SMALL spot; wider heat = sunlight / reflection
  minRoiPx: 12,
};

/**
 * map: {w, h, data, absolute}; roi: {x0, y0, x1, y1} in map pixels;
 * zones (optional, from face landmarks): {hinge_l, hinge_r, band} boxes for naming the location.
 */
export function analyze(map, roi, { zones = null, ...o } = {}) {
  const opt = { ...DEFAULTS, ...o }, { w, h, data } = map;
  const R = { x0: Math.max(0, Math.floor(roi.x0)), y0: Math.max(0, Math.floor(roi.y0)), x1: Math.min(w, Math.ceil(roi.x1)), y1: Math.min(h, Math.ceil(roi.y1)) };
  const rw = R.x1 - R.x0, rh = R.y1 - R.y0, unit = map.absolute ? "°C" : "rel";
  const base = { roi: R, unit, absolute: map.absolute };
  if (rw < opt.minRoiPx || rh < 3) return { ...base, verdict: "UNKNOWN", reason: "안경 영역이 너무 작습니다. 더 가까이서 찍거나 영역을 크게 지정하세요." };

  // skin reference: bands just above (forehead) and below (cheeks) the glasses, central 60 %
  const skin = [], skinBands = [];
  const cx0 = Math.floor(R.x0 + rw * 0.2), cx1 = Math.ceil(R.x1 - rw * 0.2);
  const band = (ya, yb) => {
    const b = { x0: Math.max(0, cx0), y0: Math.max(0, Math.floor(ya)), x1: Math.min(w, cx1), y1: Math.min(h, Math.ceil(yb)) };
    if (b.y1 <= b.y0 || b.x1 <= b.x0) return;
    skinBands.push(b);
    for (let y = b.y0; y < b.y1; y++) for (let x = b.x0; x < b.x1; x++) skin.push(data[y * w + x]);
  };
  band(R.y0 - rh * 0.9, R.y0 - rh * 0.15);
  band(R.y1 + rh * 0.15, R.y1 + rh * 0.9);
  base.skinBands = skinBands;
  if (skin.length < 12) return { ...base, verdict: "UNKNOWN", reason: "안경 위·아래 피부가 사진에 충분히 나오지 않아 기준 온도를 잡을 수 없습니다." };
  const skinRef = quantile(skin, 0.7);       // robust to hair / background (cold) and to stray hot pixels

  // hottest spot inside the glasses region
  const vals = [];
  let hotIdx = -1, hotMax = -Infinity;
  for (let y = R.y0; y < R.y1; y++) for (let x = R.x0; x < R.x1; x++) {
    const v = data[y * w + x]; vals.push(v);
    if (v > hotMax) { hotMax = v; hotIdx = y * w + x; }
  }
  const sorted = Float32Array.from(vals).sort();
  // mean of the hottest 0.5 % (at least 3 px): robust to single noisy pixels, but not diluted when the
  // region is drawn larger than the glasses (a spot from a chip is only a few dozen pixels)
  const nTop = Math.max(3, Math.round(sorted.length * 0.005));
  let hotMean = 0; for (let i = sorted.length - nTop; i < sorted.length; i++) hotMean += sorted[i] / nTop;
  const dT = hotMean - skinRef;

  // connected warm component around the hottest pixel (half way between skin and peak)
  let spot = null;
  if (dT > 0) {
    const thr = skinRef + dT * 0.5, seen = new Uint8Array(rw * rh), stack = [hotIdx];
    let n = 0, sx = 0, sy = 0, minx = w, maxx = 0, miny = h, maxy = 0;
    seen[(Math.floor(hotIdx / w) - R.y0) * rw + (hotIdx % w - R.x0)] = 1;
    while (stack.length) {
      const i = stack.pop(), x = i % w, y = Math.floor(i / w);
      n++; sx += x; sy += y; minx = Math.min(minx, x); maxx = Math.max(maxx, x); miny = Math.min(miny, y); maxy = Math.max(maxy, y);
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const X = x + dx, Y = y + dy;
        if (X < R.x0 || X >= R.x1 || Y < R.y0 || Y >= R.y1) continue;
        const k = (Y - R.y0) * rw + (X - R.x0);
        if (seen[k] || data[Y * w + X] < thr) continue;
        seen[k] = 1; stack.push(Y * w + X);
      }
    }
    spot = { x: sx / n, y: sy / n, r: Math.max(2, Math.max(maxx - minx, maxy - miny) / 2 + 1), area: n, frac: n / (rw * rh) };
  }

  // where on the glasses
  let where = "", side = "", central = false;
  if (spot) {
    const inBox = (b, pad = 0) => b && !b.empty && spot.x >= b.x0 - pad && spot.x <= b.x1 + pad && spot.y >= b.y0 - pad && spot.y <= b.y1 + pad;
    const rel = (spot.x - R.x0) / rw;
    side = rel < 1 / 3 ? "화면 왼쪽" : rel > 2 / 3 ? "화면 오른쪽" : "가운데";
    if (zones && inBox(zones.hinge_l, rw * 0.08)) where = "화면 왼쪽 경첩·다리";
    else if (zones && inBox(zones.hinge_r, rw * 0.08)) where = "화면 오른쪽 경첩·다리";
    else if (zones) { central = rel > 0.3 && rel < 0.7; where = rel > 0.4 && rel < 0.6 ? "코받침(가운데)" : `${side} 렌즈·테`; }
    else where = side === "가운데" ? "영역 가운데" : `영역의 ${side}`;
  }

  const hot = map.absolute ? opt.hotC : opt.hotRel, warm = map.absolute ? opt.warmC : opt.warmRel;
  let verdict = "NONE", reason = "";
  if (dT >= hot && spot && spot.frac <= opt.maxSpotFrac && central) {
    // chips sit in the temples/hinges; the middle (nose pads, inner eye corners) is naturally the warmest part of a face
    verdict = "WARM"; reason = "안경 가운데(코받침·눈 안쪽)가 뜨겁습니다. 이곳은 원래 얼굴에서 가장 따뜻한 부분이라 전자부품 열과 구분하기 어렵습니다. 다리·경첩 쪽이 보이게 측면에서 다시 찍어 보세요.";
  } else if (dT >= hot && spot && spot.frac <= opt.maxSpotFrac) { verdict = "HOT"; reason = "안경에 피부보다 뚜렷이 뜨거운 작은 점이 있습니다."; }
  else if (dT >= hot) { verdict = "WARM"; reason = "뜨거운 부분이 넓게 퍼져 있습니다. 햇빛·조명 반사나 손 같은 다른 열원일 수 있어 확인이 필요합니다."; }
  else if (dT >= warm) { verdict = "WARM"; reason = "피부보다 약간 뜨거운 점이 있습니다. 가까이서 측면을 다시 찍어 확인하세요."; }
  else reason = "안경에서 피부보다 뜨거운 곳을 찾지 못했습니다.";
  return { ...base, verdict, reason, skinRef, hotMax, hotMean, dT, spot, where, thresholds: { hot, warm } };
}
