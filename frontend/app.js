/* ── HGT Food Map — Đà Nẵng — app.js ════════════════════════════════════ */
"use strict";

const API = "";  // same origin

// ── Leaflet map (chỉ Đà Nẵng) ─────────────────────────────────────────────
const DANANG_CENTER = [16.047, 108.206];
const DANANG_BOUNDS = L.latLngBounds(
  L.latLng(15.95, 108.07),  // SW
  L.latLng(16.14, 108.33)   // NE
);

const map = L.map("map", {
  center: DANANG_CENTER,
  zoom: 13,
  minZoom: 11,
  maxZoom: 18,
  maxBounds: DANANG_BOUNDS,
  maxBoundsViscosity: 0.95,
  zoomControl: false,
});

// OpenStreetMap tile (miễn phí, không cần API key)
L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
  attribution: '&copy; <a href="https://openstreetmap.org">OpenStreetMap</a>',
  maxZoom: 19,
}).addTo(map);

// Zoom control góc phải
L.control.zoom({ position: "bottomright" }).addTo(map);

// ── State ──────────────────────────────────────────────────────────────────
let bgMarkerGroup    = L.layerGroup().addTo(map);
let recMarkerGroup   = L.layerGroup().addTo(map);
let bgMarkersVisible = true;
let currentRecs      = [];
let allBusinesses    = [];

// ── Custom icons ───────────────────────────────────────────────────────────
function bgIcon() {
  return L.divIcon({
    className: "",
    html: '<div class="lf-marker-bg"></div>',
    iconSize: [10, 10],
    iconAnchor: [5, 5],
  });
}

function recIcon(rank) {
  return L.divIcon({
    className: "",
    html: `<div class="lf-marker-rec">${rank}</div>`,
    iconSize: [22, 22],
    iconAnchor: [11, 11],
    popupAnchor: [0, -14],
  });
}

// ── Sidebar toggle ─────────────────────────────────────────────────────────
document.getElementById("sidebar-toggle").addEventListener("click", () => {
  document.getElementById("sidebar").classList.toggle("collapsed");
  setTimeout(() => map.invalidateSize(), 300);
});

// ── Entropy toggle ─────────────────────────────────────────────────────────
const entropyToggle = document.getElementById("entropy-toggle");
entropyToggle.addEventListener("change", () => {
  const manualSliders = document.getElementById("manual-sliders");
  const entropyBox    = document.getElementById("entropy-weights-box");
  const label         = document.getElementById("entropy-label");
  if (entropyToggle.checked) {
    manualSliders.classList.add("collapsed");
    entropyBox.style.display = "";
    label.textContent = "Entropy tự động";
  } else {
    manualSliders.classList.remove("collapsed");
    entropyBox.style.display = "none";
    label.textContent = "Trọng số thủ công";
  }
});

// ── Slider labels ──────────────────────────────────────────────────────────
["food","service","price","ambience"].forEach(c => {
  const slider = document.getElementById(`slider-${c}`);
  const valEl  = document.getElementById(`val-${c}`);
  slider.addEventListener("input", () => { valEl.textContent = slider.value + "%"; });
});

// ── Clear search & results ─────────────────────────────────────────────────
function clearSearchAndResults(focusInput = true) {
  const inp = document.getElementById("keyword-input");
  inp.value = "";
  document.querySelectorAll(".quick-tag").forEach(b => b.classList.remove("active"));

  currentRecs = [];
  recMarkerGroup.clearLayers();

  document.getElementById("results-count-badge").textContent = "0 quán";
  document.getElementById("btn-reset-search").classList.add("hidden");
  document.getElementById("recommendations-list").innerHTML = `
    <div class="empty-state">
      <i class="fa-solid fa-compass"></i>
      <p>Chọn món ăn hoặc nhấn <strong>Gợi ý</strong> để xem kết quả</p>
    </div>`;

  document.getElementById("active-weights-chips").innerHTML = `
    <span class="chip chip-food">Food: --</span>
    <span class="chip chip-service">Service: --</span>
    <span class="chip chip-price">Price: --</span>
    <span class="chip chip-ambience">Ambience: --</span>
  `;

  map.setView(DANANG_CENTER, 13, { animate: true });

  if (focusInput) {
    const content = document.querySelector(".sidebar-content");
    if (content) content.scrollTo({ top: 0, behavior: "smooth" });
    inp.focus();
  }
}

// ── Quick tags ─────────────────────────────────────────────────────────────
document.querySelectorAll(".quick-tag").forEach(btn => {
  btn.addEventListener("click", () => {
    const isAlreadyActive = btn.classList.contains("active");
    if (isAlreadyActive) {
      clearSearchAndResults(true);
      return;
    }
    const kw = btn.dataset.kw;
    const inp = document.getElementById("keyword-input");
    inp.value = kw;
    document.querySelectorAll(".quick-tag").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    doRecommend();
  });
});

document.getElementById("btn-clear-keyword").addEventListener("click", () => clearSearchAndResults(true));
document.getElementById("btn-reset-search").addEventListener("click", () => clearSearchAndResults(true));

// ── Load districts ─────────────────────────────────────────────────────────
async function loadDistricts() {
  try {
    const res  = await fetch(`${API}/api/districts`);
    const data = await res.json();
    const sel  = document.getElementById("district-select");
    data.forEach(d => {
      const opt = document.createElement("option");
      opt.value = d; opt.textContent = d;
      sel.appendChild(opt);
    });
  } catch(e) { console.warn("loadDistricts:", e); }
}

// ── Load all businesses (background markers) ───────────────────────────────
async function loadAllBusinesses() {
  try {
    const res  = await fetch(`${API}/api/businesses`);
    allBusinesses = await res.json();
    renderBgMarkers(allBusinesses);
  } catch(e) { console.warn("loadAllBusinesses:", e); }
}

function renderBgMarkers(businesses) {
  bgMarkerGroup.clearLayers();
  const district = document.getElementById("district-select").value;
  businesses.forEach(b => {
    if (district && b.district !== district) return;
    if (!b.latitude || !b.longitude) return;
    const m = L.marker([b.latitude, b.longitude], { icon: bgIcon(), zIndexOffset: 0 });
    m.bindPopup(`
      <strong>${b.name}</strong><br>
      <span style="color:#8892a4;font-size:12px">${b.district} · ${b.categories || ""}</span><br>
      <span style="font-size:12px">⭐ ${b.stars?.toFixed(1) ?? "??"}</span>
    `, { maxWidth: 220 });
    bgMarkerGroup.addLayer(m);
  });
}

// ── Toggle background markers ──────────────────────────────────────────────
document.getElementById("btn-toggle-bg-markers").addEventListener("click", () => {
  bgMarkersVisible = !bgMarkersVisible;
  if (bgMarkersVisible) {
    bgMarkerGroup.addTo(map);
    document.querySelector("#btn-toggle-bg-markers i").className = "fa-solid fa-eye";
  } else {
    map.removeLayer(bgMarkerGroup);
    document.querySelector("#btn-toggle-bg-markers i").className = "fa-solid fa-eye-slash";
  }
});

// ── District filter ────────────────────────────────────────────────────────
document.getElementById("district-select").addEventListener("change", () => {
  renderBgMarkers(allBusinesses);
});

// ── Recommend ─────────────────────────────────────────────────────────────
document.getElementById("btn-submit-recommend").addEventListener("click", doRecommend);
document.getElementById("keyword-input").addEventListener("keydown", e => {
  if (e.key === "Enter") doRecommend();
});

async function doRecommend() {
  const keyword  = document.getElementById("keyword-input").value.trim();
  const spinner  = document.getElementById("loading-spinner");
  const list     = document.getElementById("recommendations-list");
  const badge    = document.getElementById("results-count-badge");

  spinner.classList.remove("hidden");
  list.innerHTML = "";
  recMarkerGroup.clearLayers();

  // Build weights
  let weights = null;
  if (!entropyToggle.checked) {
    const f = +document.getElementById("slider-food").value;
    const s = +document.getElementById("slider-service").value;
    const p = +document.getElementById("slider-price").value;
    const a = +document.getElementById("slider-ambience").value;
    weights  = [f, s, p, a];
  }

  try {
    const res  = await fetch(`${API}/api/recommend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ keyword, weights, top_k: 10 }),
    });
    const data = await res.json();
    currentRecs = data.recommendations || [];

    // Update entropy weight chips
    const ew = data.weights_used || {};
    const chips = document.getElementById("active-weights-chips");
    chips.innerHTML = `
      <span class="chip chip-food">Food: ${pct(ew.food)}</span>
      <span class="chip chip-service">Service: ${pct(ew.service)}</span>
      <span class="chip chip-price">Price: ${pct(ew.price)}</span>
      <span class="chip chip-ambience">Ambience: ${pct(ew.ambience)}</span>
    `;

    badge.textContent = `${currentRecs.length} quán`;
    document.getElementById("btn-reset-search").classList.remove("hidden");
    renderRecList(currentRecs);
    renderRecMarkers(currentRecs);

  } catch(e) {
    list.innerHTML = `<div class="empty-state" style="color:#f87171"><i class="fa-solid fa-triangle-exclamation"></i><p>${e.message}</p></div>`;
  } finally {
    spinner.classList.add("hidden");
  }
}

function pct(v) { return v != null ? Math.round(v * 100) + "%" : "--"; }

// ── Render result list ─────────────────────────────────────────────────────
function renderRecList(recs) {
  const list = document.getElementById("recommendations-list");
  if (!recs.length) {
    list.innerHTML = `<div class="empty-state"><i class="fa-solid fa-face-sad-tear"></i><p>Không tìm thấy quán phù hợp.</p></div>`;
    return;
  }
  list.innerHTML = recs.map(r => `
    <div class="rec-card" data-bid="${r.business_id}" onclick="focusRec('${r.business_id}')">
      <div class="rec-top">
        <div class="rec-rank">${r.rank}</div>
        <div class="rec-info">
          <div class="rec-name">${r.name}</div>
          <div class="rec-meta">
            <i class="fa-solid fa-location-dot"></i> ${r.district || ""} · ${(r.categories || "").split(",")[0]}
          </div>
        </div>
        <span class="topsis-pill">${Math.round(r.topsis_score * 100)}%</span>
      </div>
      <div class="score-bars">
        ${scoreBar("Food", "food",         r.scores.food)}
        ${scoreBar("Service", "service",   r.scores.service)}
        ${scoreBar("Price", "price",       r.scores.price)}
        ${scoreBar("Ambience", "ambience", r.scores.ambience)}
      </div>
    </div>
  `).join("");
}

function scoreBar(label, cls, val) {
  const pct = val != null ? Math.round(((val - 1) / 4) * 100) : 0;
  const display = val != null ? val.toFixed(1) : "N/A";
  return `
    <div class="score-row">
      <span class="score-label">${label}</span>
      <div class="score-bar-wrap"><div class="score-bar ${cls}" style="width:${pct}%"></div></div>
      <span class="score-val">${display}</span>
    </div>`;
}

// ── Render rec markers ─────────────────────────────────────────────────────
function renderRecMarkers(recs) {
  recMarkerGroup.clearLayers();
  const latLngs = [];
  recs.forEach(r => {
    if (!r.latitude || !r.longitude) return;
    const ll = [r.latitude, r.longitude];
    latLngs.push(ll);
    const m = L.marker(ll, { icon: recIcon(r.rank), zIndexOffset: 1000 });
    m.bindPopup(`
      <strong>${r.name}</strong><br>
      <span style="color:#8892a4;font-size:12px">${r.address || ""}</span><br>
      <div style="margin-top:6px;font-size:12px">
        🍔 ${r.scores.food ?? "N/A"} &nbsp;
        🛎 ${r.scores.service ?? "N/A"} &nbsp;
        💰 ${r.scores.price ?? "N/A"} &nbsp;
        ✨ ${r.scores.ambience ?? "N/A"}
      </div>
      <div style="margin-top:4px;font-size:12px;color:#34d399">TOPSIS: ${Math.round(r.topsis_score*100)}%</div>
    `, { maxWidth: 240 });
    m.on("click", () => focusRec(r.business_id));
    recMarkerGroup.addLayer(m);
  });

  // Fit map to recommendations
  if (latLngs.length) {
    map.fitBounds(L.latLngBounds(latLngs).pad(0.25), { maxZoom: 15 });
  }
}

// ── Focus rec (highlight card + open popup) ────────────────────────────────
function focusRec(bid) {
  // Highlight card
  document.querySelectorAll(".rec-card").forEach(c => c.classList.remove("focused"));
  const card = document.querySelector(`.rec-card[data-bid="${bid}"]`);
  if (card) {
    card.classList.add("focused");
    card.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  // Open popup on map
  const rec = currentRecs.find(r => r.business_id === bid);
  if (!rec?.latitude) return;
  map.setView([rec.latitude, rec.longitude], 15, { animate: true });
  recMarkerGroup.eachLayer(m => {
    const ll = m.getLatLng();
    if (Math.abs(ll.lat - rec.latitude) < 0.0001 && Math.abs(ll.lng - rec.longitude) < 0.0001) {
      m.openPopup();
    }
  });
}

// Make focusRec globally accessible (called from onclick in HTML)
window.focusRec = focusRec;

// ── Modal close ────────────────────────────────────────────────────────────
document.getElementById("btn-close-modal").addEventListener("click", () => {
  document.getElementById("detail-modal").classList.add("hidden");
});

// ── Init ───────────────────────────────────────────────────────────────────
(async () => {
  await Promise.all([loadDistricts(), loadAllBusinesses()]);
})();
