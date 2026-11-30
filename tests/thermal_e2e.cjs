// Thermal page end to end. node tests/thermal_e2e.cjs <baseUrl> <make_thermal.py out dir> [screenshot.png]
const fs = require("fs");
const path = require("path");
const { chromium } = require("playwright");

(async () => {
  const [base, dir, shot] = process.argv.slice(2);
  const exp = JSON.parse(fs.readFileSync(path.join(dir, "expected.json"), "utf8"));
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: shot ? 2 : 1 });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(`${base}/web/thermal.html`);
  const out = {};

  async function open(file) {
    await page.evaluate(() => { window.__thermal.result = null; window.__thermal.roi = null; window.__thermal.map = null; });
    await page.setInputFiles("#fileIn", path.join(dir, file));
    try {
      await page.waitForFunction(() => {
        const t = window.__thermal, txt = document.getElementById("result").textContent;
        return !!(t.map && (t.result || /드래그해 지정/.test(txt)));
      }, null, { timeout: 120000, polling: 300 });
    } catch (e) {
      const st = await page.evaluate(() => ({ map: !!window.__thermal.map, result: !!window.__thermal.result, text: document.getElementById("result").textContent.slice(0, 160) }));
      throw new Error(`${file}: page did not finish: ${JSON.stringify(st)} errors=${errors.join(" | ")}`);
    }
  }
  async function dragRoi(roi) {
    const box = await page.locator("#tview").boundingBox(), s = await page.evaluate(() => window.__thermal.scale);
    await page.mouse.move(box.x + roi.x0 * s, box.y + roi.y0 * s); await page.mouse.down();
    await page.mouse.move(box.x + roi.x1 * s, box.y + roi.y1 * s, { steps: 6 }); await page.mouse.up();
    await page.waitForFunction(() => window.__thermal.result, null, { timeout: 10000 });
  }
  const res = () => page.evaluate(() => {
    const t = window.__thermal, r = t.result;
    return r && { verdict: r.verdict, dT: r.dT, unit: r.unit, skinRef: r.skinRef, where: r.where, auto: t.auto, src: document.getElementById("srcInfo").textContent };
  });

  // 1-2. FLIR radiometric (absolute °C), synthetic face -> landmarks fail -> drag the glasses
  for (const [file, want] of [["synth_ai_flir.jpg", "HOT"], ["synth_regular_flir.jpg", "NONE"]]) {
    await open(file);
    const auto = await page.evaluate(() => window.__thermal.auto);
    if (!auto) await dragRoi(exp.ai.roi);
    const r = await res();
    if (r.verdict !== want || r.unit !== "°C" || !/FLIR/.test(r.src)) throw new Error(`${file}: ${JSON.stringify(r)}`);
    out[file] = r;
    if (file === "synth_ai_flir.jpg" && shot) await page.screenshot({ path: shot, fullPage: true });
  }

  // 3. palette picture: relative, then with the scale entered -> °C
  await open("synth_ai_iron.png");
  if (!(await page.evaluate(() => window.__thermal.auto))) await dragRoi(exp.ai.roi);
  let r = await res();
  if (r.verdict !== "HOT" || r.unit !== "rel") throw new Error("iron relative: " + JSON.stringify(r));
  out["synth_ai_iron.png"] = r;
  await page.evaluate(() => document.getElementById("settings").open = true);
  await page.fill("#scaleMin", "20"); await page.fill("#scaleMax", "40"); await page.dispatchEvent("#scaleMax", "change");
  await page.waitForFunction(() => window.__thermal.result?.unit === "°C");
  r = await res();
  if (r.verdict !== "HOT" || Math.abs(r.skinRef - 33.5) > 0.8) throw new Error("iron with scale: " + JSON.stringify(r));
  out["synth_ai_iron.png +scale"] = r;
  await page.fill("#scaleMin", ""); await page.fill("#scaleMax", ""); await page.dispatchEvent("#scaleMax", "change");

  // 4. white-hot picture of a real face: glasses found automatically, hot hinge named
  await open("astro_hot_whitehot.png");
  r = await res();
  if (!r || !r.auto || r.verdict !== "HOT" || !/오른쪽 경첩/.test(r.where)) throw new Error("astro hot (auto): " + JSON.stringify(r));
  out["astro_hot_whitehot.png"] = r;
  if (shot) await page.screenshot({ path: shot.replace(/\.png$/, "_auto.png"), fullPage: true });
  await open("astro_cold_whitehot.png");
  r = await res();
  if (!r || !r.auto || r.verdict === "HOT") throw new Error("astro cold (auto): " + JSON.stringify(r));
  out["astro_cold_whitehot.png"] = r;

  // 5. log + ground truth samples
  await page.click("#logBtn");
  await page.click('[data-truth="regular"]');
  const store = await page.evaluate(() => ({
    log: JSON.parse(localStorage.getItem("aiGlassesLog.v2") || "[]").map((l) => ({ verdict: l.verdict, src: l.src, dT: l.dT })),
    samples: JSON.parse(localStorage.getItem("aiGlassesThermalSamples.v1") || "[]").length,
  }));
  if (!store.log.some((l) => l.src === "thermal" && l.verdict === "THERMAL_HOT")) throw new Error("HOT result was not logged: " + JSON.stringify(store));
  if (store.samples !== 1) throw new Error("sample not stored");
  out.store = store;

  // 6. the live page shows thermal entries in the supervision log
  await page.goto(`${base}/web/index.html`);
  await page.waitForSelector("#logBody tr");
  out.liveLog = await page.evaluate(() => [...document.querySelectorAll("#logBody tr")].slice(0, 3).map((tr) => tr.textContent));
  if (!out.liveLog.some((t) => /열화상/.test(t))) throw new Error("live log does not show thermal entries");
  out.errors = errors;
  process.stdout.write(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
