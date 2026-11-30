// Thermal photo page: upload -> heat map -> glasses region (face landmarks or drag) -> hot-spot verdict.
import { readThermal, paletteToMap, analyze, renderMap, range, PALETTES, PALETTE_NAMES, DEFAULTS } from "./thermal.js";

const $ = (id) => document.getElementById(id);
const LOG_KEY = "aiGlassesLog.v2";            // == app.js (shared supervision log)
const SAMPLE_KEY = "aiGlassesThermalSamples.v1";
const OPT_KEY = "aiGlassesThermalOpts.v1";
const MAX_SIDE = 1600;
const COLOR = { HOT: "#e5262f", WARM: "#e08a00", NONE: "#1a9f4b", UNKNOWN: "#8a96a3" };
const LABEL = { HOT: "AI 안경 발열 의심", WARM: "약한 발열 · 확인 필요", NONE: "발열 없음", UNKNOWN: "판단 불가" };
const CLS = { HOT: "ai", WARM: "sus", NONE: "ok", UNKNOWN: "na" };
const STEPS = {
  HOT: ["응시자에게 안경을 벗어 제출하도록 요청하세요.", "발열 위치(다리·경첩) 주변에서 카메라 렌즈, 버튼, 충전 단자, 스피커 구멍을 확인하세요.", "고사본부 지침에 따라 보고하세요."],
  WARM: ["0.5~1m 거리에서 안경 다리가 보이게 측면으로 다시 찍어 보세요.", "손·휴대폰·조명 반사 등 다른 열원이 안경 근처에 없는지 확인하세요.", "카메라 화면 판독과 육안 확인을 함께 하세요."],
  NONE: ["꺼져 있거나 대기 중인 AI 안경은 열이 거의 나지 않습니다. 이 결과만으로 일반 안경이라고 단정하지 마세요.", "카메라 화면 판독(모양)과 육안 확인 포인트를 함께 보세요."],
  UNKNOWN: [],
};

const state = { map: null, display: null, roi: null, zones: null, auto: false, result: null, detector: null, file: null, logged: false, drag: null, info: null };
window.__thermal = state;

/* ---------------- utils ---------------- */
function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
const read = (k, d) => { try { return JSON.parse(localStorage.getItem(k) || "null") ?? d; } catch { return d; } };
const write = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch {} };
const num = (id) => { const v = parseFloat($(id).value); return Number.isFinite(v) ? v : null; };
function fmt(v, unit, signed = false) {
  if (v == null || !Number.isFinite(v)) return "—";
  const s = signed && v > 0 ? "+" : "";
  return unit === "°C" ? `${s}${v.toFixed(1)}°C` : `${s}${v.toFixed(2)}`;
}
function download(blob, name) {
  const a = el("a"); a.href = URL.createObjectURL(blob); a.download = name;
  document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

/* ---------------- options ---------------- */
const opts = { palette: "auto", hotC: DEFAULTS.hotC, warmC: DEFAULTS.warmC, ...read(OPT_KEY, {}) };
for (const p of PALETTES) { const o = el("option", null, PALETTE_NAMES[p]); o.value = p; $("palette").append(o); }
$("palette").value = opts.palette; $("hotC").value = opts.hotC; $("warmC").value = opts.warmC;
function saveOpts() {
  opts.palette = $("palette").value;
  opts.hotC = num("hotC") ?? DEFAULTS.hotC; opts.warmC = Math.min(num("warmC") ?? DEFAULTS.warmC, opts.hotC);
  write(OPT_KEY, opts);
}

/* ---------------- loading ---------------- */
async function openFile(file) {
  // reset everything from the previous picture (a FLIR file followed by a palette picture, etc.)
  Object.assign(state, { file, logged: false, roi: null, zones: null, auto: false, map: null, info: null, display: null, result: null });
  $("result").replaceChildren(el("p", "hint", "분석하는 중…"));
  const bytes = new Uint8Array(await file.arrayBuffer());
  let flir = null;
  try { flir = await readThermal(bytes); } catch (e) { console.warn("FLIR:", e); $("result").replaceChildren(el("div", "warnbox", `FLIR 데이터를 읽지 못해 색으로 계산합니다 (${e.message}).`)); }
  if (flir) {
    state.map = flir; state.info = flir.info;
    const c = el("canvas"); c.width = flir.w; c.height = flir.h;
    c.getContext("2d").putImageData(new ImageData(renderMap(flir, "iron"), flir.w, flir.h), 0, 0);
    state.display = c;
  } else {
    let bmp;
    try { bmp = await createImageBitmap(new Blob([bytes]), { imageOrientation: "from-image" }); }
    catch { $("result").replaceChildren(el("div", "err", "이 파일을 열 수 없습니다. JPG나 PNG 열화상 사진을 쓰세요.")); return; }
    const k = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height));
    const c = el("canvas"); c.width = Math.round(bmp.width * k); c.height = Math.round(bmp.height * k);
    c.getContext("2d", { willReadFrequently: true }).drawImage(bmp, 0, 0, c.width, c.height);
    state.display = c;
    rebuildPaletteMap();
  }
  $("tstage").hidden = false; $("roiHint").hidden = false; $("seatRow").hidden = false;
  await autoRoi();
  run();
}

function rebuildPaletteMap() {
  if (!state.display || state.info?.source === "flir") return;
  const c = state.display, img = c.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, c.width, c.height);
  state.map = paletteToMap(img.data, c.width, c.height, { palette: opts.palette, scaleMin: num("scaleMin"), scaleMax: num("scaleMax") });
  state.info = state.map.info;
}

/** Face landmarks on a white-hot rendering of the heat map (thermal faces often are not found). */
async function autoRoi() {
  const m = state.map;
  try {
    if (!state.detector) {
      $("result").replaceChildren(el("p", "hint", "얼굴·안경 위치 찾는 중… (처음 한 번 판독 엔진을 불러옵니다)"));
      const { Detector } = await import("./pipeline.js");
      state.detector = await Detector.create(".", { video: false });
    }
    const k = Math.max(1, Math.min(4, 640 / m.w));
    const g = el("canvas"); g.width = m.w; g.height = m.h;
    const r = range(m.data);
    g.getContext("2d").putImageData(new ImageData(renderMap(m, "whitehot", r.lo, r.hi), m.w, m.h), 0, 0);
    let c = g;
    if (k > 1) { c = el("canvas"); c.width = Math.round(m.w * k); c.height = Math.round(m.h * k); c.getContext("2d").drawImage(g, 0, 0, c.width, c.height); }
    const faces = state.detector.facesInImage(c);
    if (faces.length) {
      const f = faces[0], sc = (b) => ({ x0: b.x0 / k, y0: b.y0 / k, x1: b.x1 / k, y1: b.y1 / k, empty: b.empty });
      state.zones = { band: sc(f.boxes.band), hinge_l: sc(f.boxes.hinge_l), hinge_r: sc(f.boxes.hinge_r) };
      state.roi = state.zones.band; state.auto = true;
    }
  } catch (e) { console.warn("face:", e); }
}

function run() {
  const m = state.map;
  if (!m) return;
  $("srcInfo").textContent = m.absolute
    ? (state.info.source === "flir" ? `FLIR 온도 데이터 · ${m.w}×${m.h}` : `색 → °C (눈금 ${num("scaleMin")}~${num("scaleMax")})`)
    : `색 → 상대 온도 · ${PALETTE_NAMES[state.info.palette]}`;
  if (!state.roi) { state.result = null; draw(); renderResult(); return; }
  state.result = analyze(m, state.roi, { zones: state.auto ? state.zones : null, hotC: opts.hotC, warmC: opts.warmC });
  draw(); renderResult();
  if (state.result.verdict === "HOT" && !state.logged) addLog(true);
}

/* ---------------- drawing ---------------- */
function draw() {
  const src = state.display, c = $("tview"), stage = $("tstage");
  if (!src) return;
  const maxH = Math.max(260, window.innerHeight * 0.7);
  let W = stage.clientWidth, H = W * src.height / src.width;
  if (H > maxH) { H = maxH; W = H * src.width / src.height; }
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); c.style.width = W + "px"; c.style.height = H + "px";
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.imageSmoothingEnabled = src.width < W;   // keep thermal pixels crisp when enlarged? (smooth looks nicer)
  ctx.drawImage(src, 0, 0, W, H);
  const s = W / state.map.w;
  const R = (b) => [b.x0 * s, b.y0 * s, (b.x1 - b.x0) * s, (b.y1 - b.y0) * s];
  const r = state.result;
  ctx.lineWidth = 2;
  if (state.auto && state.zones) {
    ctx.setLineDash([4, 4]); ctx.strokeStyle = "rgba(255,255,255,.55)";
    for (const k of ["hinge_l", "hinge_r"]) if (!state.zones[k].empty) ctx.strokeRect(...R(state.zones[k]));
  }
  if (r?.skinBands) { ctx.setLineDash([3, 4]); ctx.strokeStyle = "rgba(255,255,255,.8)"; for (const b of r.skinBands) ctx.strokeRect(...R(b)); }
  ctx.setLineDash([]);
  if (state.roi) {
    const col = COLOR[r?.verdict || "UNKNOWN"];
    ctx.strokeStyle = col; ctx.lineWidth = 3; ctx.strokeRect(...R(state.roi));
    const text = r ? `${LABEL[r.verdict]}${r.dT != null && r.verdict !== "UNKNOWN" ? " · 피부보다 " + fmt(r.dT, r.unit, true) : ""}` : "";
    if (text) {
      ctx.font = '700 14px "Pretendard","Apple SD Gothic Neo","Malgun Gothic","Noto Sans KR",system-ui,sans-serif';
      const tw = ctx.measureText(text).width + 14, th = 22;
      let tx = state.roi.x0 * s, ty = state.roi.y0 * s - th; if (ty < 0) ty = state.roi.y1 * s; if (tx + tw > W) tx = W - tw;
      ctx.fillStyle = col; ctx.fillRect(Math.max(0, tx), ty, tw, th);
      ctx.fillStyle = "#fff"; ctx.textBaseline = "middle"; ctx.fillText(text, Math.max(0, tx) + 7, ty + th / 2 + 1);
    }
  }
  if (r?.spot && r.verdict !== "NONE" && r.verdict !== "UNKNOWN") {
    const x = r.spot.x * s, y = r.spot.y * s, rad = Math.max(10, r.spot.r * s + 6);
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 4; ctx.beginPath(); ctx.arc(x, y, rad, 0, Math.PI * 2); ctx.stroke();
    ctx.strokeStyle = COLOR[r.verdict]; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(x, y, rad, 0, Math.PI * 2); ctx.stroke();
    const t = `최고 ${fmt(r.hotMax, r.unit)}`;
    ctx.font = '700 12px system-ui,sans-serif';
    const tw = ctx.measureText(t).width + 10;
    const lx = Math.min(W - tw, x + rad + 4), ly = Math.max(0, y - rad - 18);
    ctx.fillStyle = "rgba(0,0,0,.7)"; ctx.fillRect(lx, ly, tw, 18); ctx.fillStyle = "#fff"; ctx.fillText(t, lx + 5, ly + 10);
  }
  if (state.drag) {
    const d = state.drag; ctx.setLineDash([6, 4]); ctx.strokeStyle = "#fff"; ctx.lineWidth = 2;
    ctx.strokeRect(Math.min(d.x0, d.x1), Math.min(d.y0, d.y1), Math.abs(d.x1 - d.x0), Math.abs(d.y1 - d.y0)); ctx.setLineDash([]);
  }
  state.scale = s;
}

/* ---------------- result card ---------------- */
function renderResult() {
  const box = $("result"); box.replaceChildren();
  const r = state.result;
  $("actRow").hidden = $("truthRow").hidden = !r;
  if (!state.roi) {
    box.append(el("div", "warnbox", state.map ? "사진에서 얼굴을 찾지 못했습니다. 왼쪽 사진에서 안경 부분을 드래그해 지정하세요." : "사진을 올려 주세요."));
    return;
  }
  const v = el("div", "verdict " + CLS[r.verdict]);
  const vh = el("div", "vhead"); vh.append(el("span", "vlabel", LABEL[r.verdict]));
  vh.append(el("span", "badge", state.auto ? "얼굴 인식으로 영역 지정" : "직접 지정한 영역"));
  v.append(vh, el("p", "vsum", r.reason));
  box.append(v);
  if (r.verdict !== "UNKNOWN") {
    const dl = el("dl", "tdl");
    const add = (k, val) => dl.append(el("dt", null, k), el("dd", "mono", val));
    add("피부 기준", fmt(r.skinRef, r.unit));
    add("안경 최고 (상위 0.5% 평균)", `${fmt(r.hotMean, r.unit)} (최고 ${fmt(r.hotMax, r.unit)})`);
    add("차이", fmt(r.dT, r.unit, true) + `  ← 빨강 ${fmt(r.thresholds.hot, r.unit, true)} · 주황 ${fmt(r.thresholds.warm, r.unit, true)} 이상`);
    if (r.spot && r.verdict !== "NONE") add("발열 위치", `${r.where} · ${r.spot.area}픽셀 (영역의 ${(r.spot.frac * 100).toFixed(1)}%)`);
    add("온도 정보", state.info.source === "flir" ? `FLIR 실제 온도 · 방사율 ${state.info.emissivity?.toFixed(2)} · 거리 ${state.info.distance?.toFixed(1)}m`
      : r.absolute ? "색 → 온도 눈금으로 환산" : `색 → 상대 온도 (${PALETTE_NAMES[state.info.palette]}) · 사진 안 온도 범위를 0~1로 본 값`);
    box.append(dl);
  }
  const steps = STEPS[r.verdict];
  if (steps.length) { const ol = el("ol", "steps"); steps.forEach((s) => ol.append(el("li", null, s))); box.append(ol); }
  $("logBtn").textContent = state.logged ? "기록했습니다" : "감독 기록에 남기기";
  $("logBtn").disabled = state.logged;
}

/* ---------------- log + samples ---------------- */
function thumbOfRoi() {
  const src = state.display, s = src.width / state.map.w, b = state.roi;
  const w = Math.max(1, (b.x1 - b.x0) * s), h = Math.max(1, (b.y1 - b.y0) * s);
  const c = el("canvas"); c.width = 160; c.height = Math.max(1, Math.round(160 * h / w));
  c.getContext("2d").drawImage(src, b.x0 * s, b.y0 * s, w, h, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.7);
}
function addLog(auto = false) {
  const r = state.result; if (!r) return;
  const log = read(LOG_KEY, []);
  log.unshift({ ts: Date.now(), room: $("room").value.trim().slice(0, 40), seat: $("seat").value.trim().slice(0, 40),
    verdict: "THERMAL_" + r.verdict, pAi: null, dT: Number.isFinite(r.dT) ? r.dT : null, unit: r.unit, thumb: thumbOfRoi(), src: "thermal", n: 1, auto });
  write(LOG_KEY, log.slice(0, 120));
  state.logged = true; renderResult();
}
function samples() { return read(SAMPLE_KEY, []); }
function renderSamples() {
  const n = samples().length;
  $("sampleCount").textContent = `모은 정답 ${n}건`; $("sampleCsv").disabled = $("sampleClear").disabled = !n;
}
function addSample(truth, btn) {
  const r = state.result; if (!r) return;
  const list = samples();
  list.push({ ts: new Date().toISOString(), truth, verdict: r.verdict, dT: r.dT ?? null, skinRef: r.skinRef ?? null, hotMax: r.hotMax ?? null,
    unit: r.unit, spotFrac: r.spot?.frac ?? null, spotArea: r.spot?.area ?? null, where: r.where || "", source: state.info?.source, palette: state.info?.palette || "",
    roiAuto: state.auto, roiWidthPx: Math.round(r.roi.x1 - r.roi.x0), imageW: state.map.w, imageH: state.map.h });
  write(SAMPLE_KEY, list); renderSamples();
  btn.textContent = btn.textContent.replace(/ ✓$/, "") + " ✓";
}
function exportSamples() {
  const list = samples(); if (!list.length) return;
  const keys = Object.keys(list[0]), q = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
  const csv = [keys.join(","), ...list.map((s) => keys.map((k) => q(s[k])).join(","))].join("\n");
  download(new Blob(["﻿" + csv], { type: "text/csv;charset=utf-8" }), "aiglasses_thermal_samples.csv");
}

/* ---------------- drag to set the glasses region ---------------- */
(() => {
  const c = $("tview");
  const pos = (e) => { const r = c.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; };
  c.addEventListener("pointerdown", (e) => { if (!state.map) return; c.setPointerCapture(e.pointerId); const p = pos(e); state.drag = { x0: p.x, y0: p.y, x1: p.x, y1: p.y }; });
  c.addEventListener("pointermove", (e) => { if (!state.drag) return; const p = pos(e); state.drag.x1 = p.x; state.drag.y1 = p.y; draw(); });
  const end = () => {
    const d = state.drag; state.drag = null;
    if (!d) return;
    const s = state.scale, w = Math.abs(d.x1 - d.x0), h = Math.abs(d.y1 - d.y0);
    if (w > 12 && h > 6) {
      state.roi = { x0: Math.min(d.x0, d.x1) / s, y0: Math.min(d.y0, d.y1) / s, x1: Math.max(d.x0, d.x1) / s, y1: Math.max(d.y0, d.y1) / s };
      state.auto = false; state.logged = false;
      run();
    } else draw();
  };
  c.addEventListener("pointerup", end); c.addEventListener("pointercancel", end);
})();

/* ---------------- wire up ---------------- */
$("fileIn").onchange = (e) => { if (e.target.files[0]) openFile(e.target.files[0]); e.target.value = ""; };
const drop = $("drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); const f = [...(e.dataTransfer?.files || [])][0]; if (f) openFile(f); });
document.addEventListener("paste", (e) => { const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/")); if (f) openFile(f); });
for (const id of ["palette", "scaleMin", "scaleMax"]) $(id).addEventListener("change", () => { saveOpts(); rebuildPaletteMap(); run(); });
for (const id of ["hotC", "warmC"]) $(id).addEventListener("change", () => { saveOpts(); run(); });
$("logBtn").onclick = () => addLog(false);
for (const b of document.querySelectorAll("[data-truth]")) b.onclick = () => addSample(b.dataset.truth, b);
$("sampleCsv").onclick = exportSamples;
$("sampleClear").onclick = () => { write(SAMPLE_KEY, []); renderSamples(); };
window.addEventListener("resize", () => state.display && draw());
renderSamples();
