/* Beach Bacteria Risk — front end for the FastAPI service. No build step. */
"use strict";

const $ = (s) => document.querySelector(s);
const state = {
  date: null,          // "YYYY-MM-DD"
  stationId: null,
  filter: "All",
  mapData: null,
  bands: { low_below: 0.115, high_from: 0.166 },
  health: null,
};
const RISK = {
  Low: { cls: "low", ico: "✓", word: "Low risk" },
  Moderate: { cls: "moderate", ico: "!", word: "Moderate risk" },
  High: { cls: "high", ico: "▲", word: "High risk" },
};
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

/* ---------------------------------------------------------------- utils */
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (p, d = 0) => `${(p * 100).toFixed(d)}%`;
const iso = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
const parseISO = (s) => { const [y, m, d] = s.split("-").map(Number); return new Date(y, m - 1, d); };
const addDays = (s, n) => { const d = parseISO(s); d.setDate(d.getDate() + n); return iso(d); };
const fmtDate = (s, opts = { weekday: "short", month: "short", day: "numeric", year: "numeric" }) =>
  parseISO(s).toLocaleDateString(undefined, opts);
const todayISO = () => iso(new Date());
const maxDate = () => addDays(todayISO(), 2);

async function api(path) {
  const r = await fetch(path);
  if (!r.ok) {
    let msg = `${r.status}`;
    try { msg = (await r.json()).detail || msg; } catch { /* ignore */ }
    throw new Error(msg);
  }
  return r.json();
}

function toast(msg) {
  const t = $("#toast");
  t.textContent = msg; t.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), 4000);
}

function pill(level, large = false) {
  const r = RISK[level];
  return `<span class="pill ${r.cls}${large ? " lg" : ""}"><span class="ico">${r.ico}</span>${large ? r.word : level}</span>`;
}

/* floating tooltip shared by the charts */
const tip = $("#tooltip");
function showTip(html, ev) {
  tip.innerHTML = html; tip.hidden = false;
  const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
  let x = ev.clientX + pad, y = ev.clientY - h - pad;
  if (x + w > innerWidth - 8) x = ev.clientX - w - pad;
  if (y < 8) y = ev.clientY + pad;
  tip.style.left = `${x}px`; tip.style.top = `${y}px`;
}
const hideTip = () => (tip.hidden = true);

/* ---------------------------------------------------------------- URL state */
function readURL() {
  const u = new URLSearchParams(location.search);
  const d = u.get("date");
  state.date = d && /^\d{4}-\d{2}-\d{2}$/.test(d) ? d : todayISO();
  state.stationId = u.get("station") ? Number(u.get("station")) : null;
}
function writeURL() {
  const u = new URLSearchParams();
  if (state.date !== todayISO()) u.set("date", state.date);
  if (state.stationId) u.set("station", state.stationId);
  history.replaceState(null, "", u.toString() ? `?${u}` : location.pathname);
}

/* ---------------------------------------------------------------- map */
let map, markerLayer, highlight;
const markers = new Map();

function initMap() {
  map = L.map("map", { zoomControl: true, preferCanvas: true }).setView([35.3, -119.6], 6);
  const dark = matchMedia("(prefers-color-scheme: dark)").matches;
  const base = dark ? "World_Dark_Gray" : "World_Light_Gray";
  const esri = (layer) => `https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/${layer}/MapServer/tile/{z}/{y}/{x}`;
  const attribution = 'Tiles &copy; <a href="https://www.esri.com/">Esri</a> — Esri, HERE, Garmin, &copy; OpenStreetMap contributors';
  // place-name labels sit above the basemap but BELOW the station dots
  map.createPane("labels");
  map.getPane("labels").style.zIndex = 350;
  map.getPane("labels").style.pointerEvents = "none";
  L.tileLayer(esri(`${base}_Base`), { maxZoom: 16, attribution }).addTo(map);
  L.tileLayer(esri(`${base}_Reference`), { maxZoom: 16, pane: "labels", opacity: 0.85 }).addTo(map);
  markerLayer = L.layerGroup().addTo(map);
}

function riskColor(level) { return css(`--${RISK[level].cls}`); }

function renderMarkers() {
  markerLayer.clearLayers(); markers.clear();
  if (!state.mapData) return;
  const order = { Low: 0, Moderate: 1, High: 2 };  // draw High on top
  const rows = state.mapData.stations
    .filter((s) => s.lat != null && (state.filter === "All" || s.risk_level === state.filter))
    .sort((a, b) => order[a.risk_level] - order[b.risk_level] || a.probability - b.probability);
  const ring = css("--surface");
  for (const s of rows) {
    const m = L.circleMarker([s.lat, s.lon], {
      radius: s.risk_level === "High" ? 7 : 6, weight: 1.5, color: ring,
      fillColor: riskColor(s.risk_level), fillOpacity: 0.95,
    });
    m.bindTooltip(
      `<div class="t-name">${esc(s.beach_name)}</div>
       <div class="t-sub">${esc(s.station_name)} · ${esc(s.county)}</div>
       <div class="t-row">${pill(s.risk_level)}<b>${pct(s.probability)}</b>
       <span class="t-sub">· rain 3 d: ${s.rain_prev_3_days_mm ?? "–"} mm</span></div>`,
      { className: "station-tip", direction: "top", offset: [0, -6] });
    m.on("click", () => selectStation(s.station_id));
    m.addTo(markerLayer);
    markers.set(s.station_id, m);
  }
  drawHighlight();
}

function drawHighlight() {
  if (highlight) { highlight.remove(); highlight = null; }
  const s = state.mapData?.stations.find((x) => x.station_id === state.stationId);
  if (!s || s.lat == null) return;
  highlight = L.circleMarker([s.lat, s.lon], {
    radius: 13, weight: 2.5, color: css("--ink"), fill: false, interactive: false,
  }).addTo(map);
}

function renderLegend() {
  const b = state.bands;
  $("#legend").innerHTML = `
    <div class="title">Predicted risk</div>
    <div class="row"><i class="dot high"></i><b>High</b>≥ ${pct(b.high_from)}</div>
    <div class="row"><i class="dot moderate"></i><b>Moderate</b>${pct(b.low_below)}–${pct(b.high_from)}</div>
    <div class="row"><i class="dot low"></i><b>Low</b>&lt; ${pct(b.low_below)}</div>`;
}

async function loadMap() {
  $("#mapStatus").hidden = false;
  try {
    state.mapData = await api(`/map?date=${state.date}`);
    const c = state.mapData.counts;
    $("#countHigh").textContent = c.High;
    $("#countModerate").textContent = c.Moderate;
    $("#countLow").textContent = c.Low;
    $("#countAll").textContent = c.High + c.Moderate + c.Low;
    const note = $("#dataNote");
    note.textContent = state.mapData.warning ? `⚠ ${state.mapData.warning}` : note.dataset.base || note.textContent;
    note.classList.toggle("warn", !!state.mapData.warning);
    renderMarkers();
    if (!state.stationId) renderOverview();
  } catch (e) {
    toast(`Could not load the map: ${e.message}`);
  } finally {
    $("#mapStatus").hidden = true;
  }
}

/* ---------------------------------------------------------------- dates */
function setDate(d) {
  if (d < "2000-01-01") d = "2000-01-01";
  if (d > maxDate()) d = maxDate();
  state.date = d;
  const input = $("#dateInput");
  input.value = d; input.max = maxDate();
  $("#nextDay").disabled = d >= maxDate();
  const rel = d === todayISO() ? "Today" : d === addDays(todayISO(), 1) ? "Tomorrow"
    : d === addDays(todayISO(), -1) ? "Yesterday" : null;
  $("#summaryDate").textContent = `${rel ? rel + " · " : ""}${fmtDate(d)}`;
  writeURL();
  loadMap();
  if (state.stationId) loadDetail(state.stationId);
}

/* ---------------------------------------------------------------- search */
let searchTimer, searchIdx = -1, searchRows = [];
function initSearch() {
  const input = $("#searchInput"), list = $("#searchResults");
  const close = () => { list.hidden = true; input.setAttribute("aria-expanded", "false"); searchIdx = -1; };

  input.addEventListener("input", () => {
    clearTimeout(searchTimer);
    const q = input.value.trim();
    if (q.length < 2) return close();
    searchTimer = setTimeout(async () => {
      try {
        searchRows = await api(`/beaches?q=${encodeURIComponent(q)}&limit=12`);
      } catch { searchRows = []; }
      const byId = new Map((state.mapData?.stations || []).map((s) => [s.station_id, s]));
      list.innerHTML = searchRows.length ? searchRows.map((s, i) => {
        const m = byId.get(s.station_id);
        return `<li role="option" data-i="${i}" aria-selected="false">
          <div class="grow"><div class="name ellipsis">${esc(s.beach_name)}</div>
          <div class="sub ellipsis">${esc(s.station_name)} · ${esc(s.county)}</div></div>
          ${m ? `${pill(m.risk_level)}<b>${pct(m.probability)}</b>` : ""}</li>`;
      }).join("") : `<li class="empty">No active stations match “${esc(q)}”</li>`;
      list.hidden = false; input.setAttribute("aria-expanded", "true"); searchIdx = -1;
    }, 180);
  });

  input.addEventListener("keydown", (e) => {
    const items = [...list.querySelectorAll("li[data-i]")];
    if (list.hidden || !items.length) return;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      searchIdx = (searchIdx + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
      items.forEach((li, i) => li.setAttribute("aria-selected", i === searchIdx));
      items[searchIdx].scrollIntoView({ block: "nearest" });
    } else if (e.key === "Enter") {
      e.preventDefault();
      const i = searchIdx >= 0 ? searchIdx : 0;
      pick(searchRows[i]);
    } else if (e.key === "Escape") close();
  });

  list.addEventListener("mousedown", (e) => {
    const li = e.target.closest("li[data-i]");
    if (li) { e.preventDefault(); pick(searchRows[Number(li.dataset.i)]); }
  });
  input.addEventListener("blur", () => setTimeout(close, 120));

  function pick(s) { if (!s) return; close(); input.value = ""; selectStation(s.station_id); }
}

/* ---------------------------------------------------------------- overview panel */
function renderOverview() {
  const body = $("#panelBody");
  if (!state.mapData) { body.innerHTML = skeleton(); return; }
  const top = [...state.mapData.stations]
    .filter((s) => state.filter === "All" || s.risk_level === state.filter)
    .sort((a, b) => b.probability - a.probability).slice(0, 12);
  const label = state.filter === "All" ? "Highest predicted risk" : `${state.filter} risk stations`;
  body.innerHTML = `
    <div class="section-title">${label}<small>${fmtDate(state.date, { month: "short", day: "numeric" })}</small></div>
    <ul class="rank-list">${top.map((s, i) => `
      <li data-id="${s.station_id}" tabindex="0">
        <span class="num">${i + 1}</span>
        <div class="grow"><div class="name ellipsis">${esc(s.beach_name)}</div>
          <div class="sub ellipsis">${esc(s.station_name)} · ${esc(s.county)}</div></div>
        ${pill(s.risk_level)}<span class="pct">${pct(s.probability)}</span>
      </li>`).join("") || `<li class="sub">No stations in this group.</li>`}
    </ul>
    <div class="section-title">How it works</div>
    <div class="card howto">
      Lab tests for beach bacteria take 24–48 hours, so warnings describe yesterday's water.
      This model estimates today's chance that a sample would break California's AB 411 limits using:
      <ol>
        <li><b>Station history</b>: recent lab results already back from the lab</li>
        <li><b>Rain</b>: runoff after storms is the biggest outside driver</li>
        <li><b>Season & location</b>: winter and certain creek mouths run higher</li>
      </ol>
      Click any dot on the map or search for a beach.
    </div>
    ${footnote()}`;
  body.querySelectorAll("li[data-id]").forEach((li) => {
    const go = () => selectStation(Number(li.dataset.id));
    li.addEventListener("click", go);
    li.addEventListener("keydown", (e) => e.key === "Enter" && go());
  });
}

function footnote() {
  const m = state.health?.model_test_metrics;
  return `<p class="footnote">Model: LightGBM trained on ${esc(state.health?.model_trained_on || "")}.
    ${m ? `On 2024–26 test data it caught ${pct(m.recall)} of exceedances (PR-AUC ${m.pr_auc.toFixed(2)}).` : ""}
    Not an official advisory. Always follow posted beach warnings.</p>`;
}

const skeleton = () => `
  <div class="skel" style="height:26px;width:70%;margin:14px 0 8px"></div>
  <div class="skel" style="height:16px;width:45%;margin-bottom:18px"></div>
  <div class="skel" style="height:150px;margin-bottom:14px"></div>
  <div class="skel" style="height:190px;margin-bottom:14px"></div>
  <div class="skel" style="height:120px"></div>`;

/* ---------------------------------------------------------------- detail panel */
async function selectStation(id) {
  state.stationId = id;
  writeURL();
  drawHighlight();
  const s = state.mapData?.stations.find((x) => x.station_id === id);
  if (s?.lat != null) map.flyTo([s.lat, s.lon], Math.max(map.getZoom(), 11), { duration: 0.8 });
  await loadDetail(id);
}

let detailReq = 0;
async function loadDetail(id) {
  const req = ++detailReq;
  $("#panelBody").innerHTML = skeleton();
  try {
    const [pred, rain, samples] = await Promise.all([
      api(`/predict/${id}?date=${state.date}`),
      api(`/stations/${id}/rain?date=${state.date}`),
      api(`/stations/${id}/samples?date=${state.date}&n=12`),
    ]);
    if (req !== detailReq) return;  // a newer request superseded this one
    renderDetail(pred, rain, samples);
    if (pred.station.lat != null && !state.mapData?.stations.some((x) => x.station_id === id)) {
      map.flyTo([pred.station.lat, pred.station.lon], 11, { duration: 0.8 });  // inactive station
    }
  } catch (e) {
    if (req !== detailReq) return;
    $("#panelBody").innerHTML = `<button class="back" id="backBtn">‹ All stations</button>
      <div class="card">Could not load this station: ${esc(e.message)}</div>`;
    $("#backBtn").onclick = clearSelection;
  }
}

function clearSelection() {
  state.stationId = null; writeURL(); drawHighlight(); renderOverview();
}

function needlePosition(p) {
  // three equal-width zones mapped piecewise so Low/Moderate are readable
  const { low_below: a, high_from: b } = state.bands;
  if (p < a) return (p / a) / 3;
  if (p < b) return 1 / 3 + ((p - a) / (b - a)) / 3;
  return 2 / 3 + ((p - b) / (1 - b)) / 3;
}

function renderDetail(pred, rain, samples) {
  const st = pred.station, c = pred.context, b = state.bands;
  const sentence = `Estimated <b>${pct(pred.probability)} chance</b> that a water sample here would exceed
    state bacteria limits on <b>${fmtDate(pred.date, { weekday: "long", month: "long", day: "numeric", year: "numeric" })}</b>.`;
  const lastRes = c.last_known_result_date
    ? `${c.last_known_result_exceeded ? "Exceeded" : "Passed"}`
    : "None";

  $("#panelBody").innerHTML = `
    <button class="back" id="backBtn">‹ All stations</button>
    <div class="detail-head">
      <h2>${esc(st.beach_name)}</h2>
      <div class="sub">${esc(st.station_name)} · ${esc(st.county)} County
        <span class="badge">${st.active ? "Active" : "Discontinued"}</span></div>
    </div>

    <div class="card risk-card">
      <div class="risk-top">
        <div class="big-pct">${(pred.probability * 100).toFixed(0)}<small>%</small></div>
        <div>${pill(pred.risk_level, true)}</div>
      </div>
      <p class="risk-sentence">${sentence}</p>
      <div class="meter" aria-hidden="true">
        <div class="meter-needle" id="needle" style="left:0%"></div>
        <div class="meter-track"><span></span><span></span><span></span></div>
        <div class="meter-labels">
          <div><b>Low</b>&lt; ${pct(b.low_below)}</div>
          <div><b>Moderate</b>${pct(b.low_below)}–${pct(b.high_from)}</div>
          <div><b>High</b>≥ ${pct(b.high_from)}</div>
        </div>
      </div>
      ${pred.warnings.map((w) => `<div class="warning"><span class="ico">!</span><div>${esc(w)}</div></div>`).join("")}
    </div>

    <div class="section-title">What's driving this <small>model contributions</small></div>
    <div class="card" id="factors"></div>

    <div class="section-title">Daily rain, mm <small>${c.rain_source.includes("unavailable") ? "recent days unavailable"
      : c.rain_source.includes("archive_recent") ? "observed only, no forecast"
      : c.rain_source.includes("forecast") ? "archive + forecast" : "ERA5 archive"}</small></div>
    <div class="card chart" id="rainChart"></div>

    <div class="section-title">Recent lab samples <small>Enterococcus etc.</small></div>
    <div class="card" id="samples"></div>

    <div class="section-title">At a glance</div>
    <div class="tiles">
      <div class="tile"><div class="k">Last known result</div><div class="v">${lastRes}</div>
        <div class="s">${c.last_known_result_date ? fmtDate(c.last_known_result_date, { month: "short", day: "numeric", year: "numeric" }) : "no earlier samples"}</div></div>
      <div class="tile"><div class="k">Station long-run rate</div>
        <div class="v">${c.station_long_run_exceed_rate != null ? pct(c.station_long_run_exceed_rate) : "–"}</div>
        <div class="s">of samples exceeded</div></div>
      <div class="tile"><div class="k">Rain, previous 3 days</div><div class="v">${c.rain_prev_3_days_mm ?? "–"} mm</div>
        <div class="s">yesterday ${c.rain_yesterday_mm ?? "–"} mm</div></div>
      <div class="tile"><div class="k">Days since rain</div><div class="v">${c.days_since_rain ?? "–"}</div>
        <div class="s">day with ≥ 2.5 mm</div></div>
    </div>
    ${footnote()}`;

  $("#backBtn").onclick = clearSelection;
  requestAnimationFrame(() => ($("#needle").style.left = `${needlePosition(pred.probability) * 100}%`));
  renderFactors(pred.top_factors);
  renderRain(rain, pred.date);
  renderSamples(samples);
}

/* ---- factors: diverging bars around zero */
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
function fmtValue(f) {
  const v = f.value, n = f.feature;
  if (v == null) return "unknown";
  if (typeof v === "string") return v;
  if (n.endsWith("_log") || n === "ent_mean3" || n === "ent_max3") return `≈ ${Math.round(10 ** v).toLocaleString()} per 100 mL`;
  if (n.endsWith("_exceed_rate")) return pct(v);
  if (n === "n_wet_samples" || n === "hist_n_samples") return Math.round(v).toLocaleString();
  if (n === "last_exceed") return v ? "yes" : "no";
  if (n.startsWith("rain_")) return `${v} mm`;
  if (n.startsWith("days_")) { const d = Math.round(v); return `${d.toLocaleString()} day${d === 1 ? "" : "s"}`; }
  if (n === "month") return MONTHS[v - 1];
  if (n === "doy_sin" || n === "doy_cos") return fmtDate(state.date, { month: "long" });
  if (n === "dow") return ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][v];
  if (n === "lat" || n === "lon") return v.toFixed(2);
  return String(v);
}
function renderFactors(factors) {
  const max = Math.max(...factors.map((f) => Math.abs(f.contribution)), 0.01);
  $("#factors").innerHTML = factors.map((f) => {
    const w = (Math.abs(f.contribution) / max) * 50;
    return `<div class="factor">
      <div><div class="label">${esc(f.description)}</div><div class="value">${esc(fmtValue(f))}</div></div>
      <div class="fbar" data-tip="${esc(f.effect)} (${f.contribution > 0 ? "+" : ""}${f.contribution.toFixed(2)} log-odds)">
        <span class="${f.contribution > 0 ? "up" : "down"}" style="width:0%" data-w="${w}%"></span></div>
    </div>`;
  }).join("") + `<div class="factor-legend"><span><i style="background:var(--lowers)"></i>lowers risk</span>
    <span><i style="background:var(--raises)"></i>raises risk</span></div>`;
  requestAnimationFrame(() => $("#factors").querySelectorAll("span[data-w]").forEach((s) => (s.style.width = s.dataset.w)));
  $("#factors").querySelectorAll(".fbar").forEach((el) => {
    el.addEventListener("mousemove", (e) => showTip(`<div class="tt-row">${esc(el.dataset.tip)}</div>`, e));
    el.addEventListener("mouseleave", hideTip);
  });
}

/* ---- rain: daily bars, forecast hatched, prediction day banded */
function renderRain(rain, predDate) {
  const days = rain.days;
  const el = $("#rainChart");
  if (!days.length) { el.innerHTML = `<p class="sub">No rain data.</p>`; return; }
  const W = 380, H = 150, m = { t: 10, r: 6, b: 24, l: 30 };
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const maxV = Math.max(5, ...days.map((d) => d.precip_mm || 0));
  const nice = maxV <= 10 ? 10 : maxV <= 25 ? 25 : maxV <= 50 ? 50 : Math.ceil(maxV / 50) * 50;
  const bw = iw / days.length, gap = Math.min(3, bw * 0.25);
  const y = (v) => m.t + ih - (v / nice) * ih;
  const ticks = [0, nice / 2, nice];

  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Daily rainfall chart">
    <defs><pattern id="hatch" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="4" height="4" fill="${css("--rain-fc")}" opacity=".35"/><line x1="0" y1="0" x2="0" y2="4" stroke="${css("--rain-fc")}" stroke-width="2.2"/></pattern></defs>
    <g class="axis">${ticks.map((t) => `<line class="gridline" x1="${m.l}" x2="${W - m.r}" y1="${y(t)}" y2="${y(t)}"/>
      <text x="${m.l - 6}" y="${y(t) + 3.5}" text-anchor="end">${t}</text>`).join("")}</g>`;
  const predIdx = days.findIndex((d) => d.date === predDate);
  const labelEvery = Math.ceil(days.length / 6);

  days.forEach((d, i) => {
    const x = m.l + i * bw;
    if (d.date === predDate) {
      svg += `<rect x="${x}" y="${m.t}" width="${bw}" height="${ih}" fill="${css("--accent-soft")}" stroke="${css("--ink-3")}" stroke-dasharray="3 3" rx="3"/>`;
    }
    const v = d.precip_mm ?? 0, top = y(v), h = Math.max(v > 0 ? 1.5 : 0, m.t + ih - top);
    if (h > 0) {
      svg += `<rect x="${x + gap / 2}" y="${m.t + ih - h}" width="${bw - gap}" height="${h}" rx="${Math.min(3, (bw - gap) / 2)}"
        fill="${d.forecast ? "url(#hatch)" : css("--rain")}" ${d.forecast ? `stroke="${css("--rain-fc")}" stroke-width="1"` : ""}/>`;
    }
    const nearPred = predIdx >= 0 && i !== predIdx && Math.abs(i - predIdx) < labelEvery;
    if ((i % labelEvery === 0 && !nearPred) || i === predIdx) {
      svg += `<text class="axis" x="${x + bw / 2}" y="${H - 8}" text-anchor="middle" style="fill:${css("--ink-2")};font-size:10.5px;${d.date === predDate ? "font-weight:700;fill:" + css("--ink") : ""}">
        ${fmtDate(d.date, { month: "short", day: "numeric" })}</text>`;
    }
    svg += `<rect class="hit" data-i="${i}" x="${x}" y="${m.t}" width="${bw}" height="${ih}" fill="transparent"/>`;
  });
  svg += `<line x1="${m.l}" x2="${W - m.r}" y1="${m.t + ih}" y2="${m.t + ih}" stroke="${css("--ink-3")}"/></svg>
    <div class="chart-legend"><span><i class="swatch-obs"></i>Observed</span>
      <span><i class="swatch-fc"></i>Forecast</span><span><i class="swatch-day"></i>Prediction day</span></div>`;
  el.innerHTML = svg;
  el.querySelectorAll("rect.hit").forEach((r) => {
    const d = days[Number(r.dataset.i)];
    r.addEventListener("mousemove", (e) => showTip(
      `<div class="tt-title">${fmtDate(d.date, { weekday: "short", month: "short", day: "numeric" })}</div>
       <div class="tt-row"><b>${d.precip_mm ?? "–"} mm</b> ${d.forecast ? "forecast" : "observed"}</div>
       ${d.date === predDate ? `<div class="tt-row">prediction day (its own rain isn't used)</div>` : ""}`, e));
    r.addEventListener("mouseleave", hideTip);
  });
}

/* ---- recent samples: dot strip */
function renderSamples(data) {
  const el = $("#samples"), s = data.samples;
  if (!s.length) { el.innerHTML = `<p class="sub">No earlier samples at this station.</p>`; return; }
  el.innerHTML = `<div class="samples">${s.map((x, i) => `<span class="sample ${!x.known ? "pending" : x.exceeded ? "bad" : "ok"}"
      data-i="${i}">${!x.known ? "?" : x.exceeded ? "✕" : "✓"}</span>`).join("")}</div>
    <div class="samples-axis"><span>${fmtDate(s[0].date, { month: "short", day: "numeric", year: "numeric" })}</span>
      <span>most recent ›</span></div>
    <div class="chart-legend"><span><i style="background:var(--low);border-radius:50%"></i>Passed</span>
      <span><i style="background:var(--high);border-radius:50%"></i>Exceeded</span>
      <span><i style="border:2px dashed var(--ink-3);border-radius:50%"></i>Result not back yet</span></div>`;
  const fmt = (v) => (v == null ? "–" : Math.round(v).toLocaleString());
  el.querySelectorAll(".sample").forEach((dot) => {
    const x = s[Number(dot.dataset.i)];
    dot.addEventListener("mousemove", (e) => showTip(
      `<div class="tt-title">${fmtDate(x.date)}</div>
       <div class="tt-row">${!x.known ? "Lab result not back by the prediction date" : x.exceeded ? "<b>Exceeded</b> a standard" : "Passed all standards"}</div>
       <div class="tt-row">Enterococcus <b>${fmt(x.enterococcus)}</b> (limit 104)</div>
       <div class="tt-row">Total coliform <b>${fmt(x.total_coliform)}</b> (limit 10,000)</div>
       ${x.fecal_coliform != null ? `<div class="tt-row">Fecal coliform <b>${fmt(x.fecal_coliform)}</b> (limit 400)</div>` : ""}
       ${x.e_coli != null ? `<div class="tt-row">E. coli <b>${fmt(x.e_coli)}</b> (limit 400)</div>` : ""}`, e));
    dot.addEventListener("mouseleave", hideTip);
  });
}

/* ---------------------------------------------------------------- boot */
async function boot() {
  readURL();
  initMap();
  initSearch();
  $("#panelBody").innerHTML = skeleton();

  $("#prevDay").onclick = () => setDate(addDays(state.date, -1));
  $("#nextDay").onclick = () => setDate(addDays(state.date, 1));
  $("#todayBtn").onclick = () => setDate(todayISO());
  $("#dateInput").addEventListener("change", (e) => e.target.value && setDate(e.target.value));
  $("#dateInput").min = "2000-01-01";
  document.querySelectorAll(".chip").forEach((chip) => chip.addEventListener("click", () => {
    document.querySelectorAll(".chip").forEach((c) => c.classList.toggle("active", c === chip));
    state.filter = chip.dataset.level;
    renderMarkers();
    if (!state.stationId) renderOverview();
  }));

  try {
    state.health = await api("/health");
    state.bands = state.health.risk_bands;
    $("#dataNote").textContent = $("#dataNote").dataset.base = `Lab data through ${fmtDate(state.health.data_through, { month: "short", day: "numeric", year: "numeric" })} · ${state.health.active_stations} active stations`;
  } catch { /* the map call will surface errors */ }
  renderLegend();
  setDate(state.date);
}
boot();
