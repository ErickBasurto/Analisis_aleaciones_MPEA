/* ==========================================================================
   MPEA Lab — Motor Interactivo de Visualización Científica y Diseño Virtual
   Funciona en modo híbrido:
     1) Conectado en vivo al servidor Python (`python app.py` -> `/api/predict`)
     2) 100% autónomo en navegador (offline / GitHub Pages / file://) usando
        `window.MPEA_BUNDLE` con física exacta Hume-Rothery y bosque ligero JSON.
   ========================================================================== */

(function () {
  "use strict";

  const BUNDLE = window.MPEA_BUNDLE;
  if (!BUNDLE) {
    document.body.innerHTML =
      "<div style='padding:32px;font-family:sans-serif;color:#f87171'>Error: No se encontró <code>web/data/mpea_bundle.js</code>. Ejecuta <code>python scripts/build_artifacts.py</code>.</div>";
    return;
  }

  const R_GAS = 8.314462618;
  const PHASE_FCC = "FCC (Cúbica Centrada en las Caras)";
  const PHASE_BCC = "BCC (Cúbica Centrada en el Cuerpo)";
  const PHASE_MULTI = "Multifásica / Otra";

  const state = {
    theme: "dark",
    activeTab: "tab-ashby",
    pythonLive: false,
    filters: {
      phase: "ALL",
      family: "ALL",
      regime: "ALL",
      test: "ALL",
      search: "",
    },
    showRefAlloys: true,
    showIsoLines: true,
    thermalAxis: "homologous", // "homologous" | "celsius"
    paretoMode: "rt",          // "rt" | "ht"
    onlyParetoCatalog: false,
    catalogSort: { key: "ys", dir: "desc" },
    impTarget: "ys",           // "ys" | "phase"
    selectedRecord: null,
    radarSelection: [],
    // Estado del diseñador virtual
    designerComp: { Al: 0.5, Co: 1.0, Cr: 1.0, Fe: 1.0, Ni: 1.0 },
    virtualPrediction: null,
    hitPoints: new Map(), // canvasId -> [{x, y, r, html, record}]
  };

  // --- Utilidades Estadísticas y de Color ---
  function getThemeColors() {
    const style = getComputedStyle(document.documentElement);
    return {
      fcc: style.getPropertyValue("--accent-fcc").trim() || "#38bdf8",
      bcc: style.getPropertyValue("--accent-bcc").trim() || "#fb7185",
      multi: style.getPropertyValue("--accent-multi").trim() || "#34d399",
      gold: style.getPropertyValue("--accent-gold").trim() || "#fbbf24",
      grid: style.getPropertyValue("--chart-grid").trim() || "rgba(148,163,184,0.14)",
      axis: style.getPropertyValue("--chart-axis").trim() || "#94a3b8",
      text: style.getPropertyValue("--text-primary").trim() || "#f1f5f9",
      bg: style.getPropertyValue("--chart-bg").trim() || "#0b111e",
    };
  }

  function phaseColor(phase, colors) {
    if (phase === PHASE_FCC) return colors.fcc;
    if (phase === PHASE_BCC) return colors.bcc;
    return colors.multi;
  }

  function phaseShort(phase) {
    if (phase === PHASE_FCC) return "FCC";
    if (phase === PHASE_BCC) return "BCC";
    return "Multifásica";
  }

  function phaseTagClass(phase) {
    if (phase === PHASE_FCC) return "fcc";
    if (phase === PHASE_BCC) return "bcc";
    return "multi";
  }

  function quantile(arr, q) {
    if (!arr.length) return null;
    const sorted = [...arr].sort((a, b) => a - b);
    const pos = (sorted.length - 1) * q;
    const base = Math.floor(pos);
    const rest = pos - base;
    return sorted[base + 1] !== undefined
      ? sorted[base] + rest * (sorted[base + 1] - sorted[base])
      : sorted[base];
  }

  function median(arr) {
    return quantile(arr, 0.5);
  }

  function fmtNum(val, digits = 1) {
    if (val === null || val === undefined || Number.isNaN(val)) return "—";
    return Number(val).toFixed(digits);
  }

  // --- Filtrado Reactivo Global ---
  function getFilteredRecords() {
    const { phase, family, regime, test, search } = state.filters;
    const q = search.trim().toLowerCase();

    return BUNDLE.records.filter((r) => {
      if (phase !== "ALL" && r.phase !== phase) return false;
      if (family !== "ALL" && r.family !== family) return false;
      if (regime === "RT_STRICT") {
        if (r.temp_c === null || r.temp_c < 20 || r.temp_c > 30) return false;
      } else if (regime !== "ALL" && r.regime !== regime) {
        return false;
      }
      if (test !== "ALL" && r.test !== test) return false;
      if (q) {
        const hay = `${r.formula} ${r.micro || ""} ${r.family} ${r.doi} ${r.title || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }

  // --- Configuración de Lienzo Retina High-DPI ---
  function prepareCanvas(canvasId) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return null;
    const rect = canvas.parentElement.getBoundingClientRect();
    const w = Math.max(260, rect.width);
    const h = Math.max(200, rect.height);
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { canvas, ctx, w, h };
  }

  function drawAxes(ctx, w, h, pad, xMin, xMax, yMin, yMax, xLabel, yLabel, colors, xTicks = 6, yTicks = 5) {
    const plotW = w - pad.left - pad.right;
    const plotH = h - pad.top - pad.bottom;

    ctx.strokeStyle = colors.grid;
    ctx.lineWidth = 1;
    ctx.fillStyle = colors.axis;
    ctx.font = "11px 'JetBrains Mono', monospace";

    for (let i = 0; i <= xTicks; i++) {
      const t = i / xTicks;
      const x = pad.left + t * plotW;
      const val = xMin + t * (xMax - xMin);
      ctx.beginPath();
      ctx.moveTo(x, pad.top);
      ctx.lineTo(x, pad.top + plotH);
      ctx.stroke();

      const lbl = Math.abs(xMax - xMin) <= 2 ? val.toFixed(2) : Math.abs(xMax - xMin) <= 20 ? val.toFixed(1) : Math.round(val).toString();
      ctx.textAlign = "center";
      ctx.fillText(lbl, x, pad.top + plotH + 17);
    }

    for (let j = 0; j <= yTicks; j++) {
      const t = j / yTicks;
      const y = pad.top + plotH - t * plotH;
      const val = yMin + t * (yMax - yMin);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();

      const lbl = Math.abs(yMax - yMin) <= 2 ? val.toFixed(2) : Math.round(val).toString();
      ctx.textAlign = "right";
      ctx.fillText(lbl, pad.left - 8, y + 4);
    }

    // Marco
    ctx.strokeStyle = colors.axis;
    ctx.globalAlpha = 0.4;
    ctx.strokeRect(pad.left, pad.top, plotW, plotH);
    ctx.globalAlpha = 1;

    // Títulos de ejes
    ctx.fillStyle = colors.text;
    ctx.font = "600 11.5px 'Inter', sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(xLabel, pad.left + plotW / 2, h - 7);

    ctx.save();
    ctx.translate(14, pad.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();

    const sx = (v) => pad.left + ((v - xMin) / (xMax - xMin)) * plotW;
    const sy = (v) => pad.top + plotH - ((v - yMin) / (yMax - yMin)) * plotH;
    return { sx, sy, plotW, plotH };
  }

  function drawStar(ctx, cx, cy, spikes, outerR, innerR, fill, stroke) {
    let rot = (Math.PI / 2) * 3;
    let x = cx;
    let y = cy;
    const step = Math.PI / spikes;
    ctx.beginPath();
    ctx.moveTo(cx, cy - outerR);
    for (let i = 0; i < spikes; i++) {
      x = cx + Math.cos(rot) * outerR;
      y = cy + Math.sin(rot) * outerR;
      ctx.lineTo(x, y);
      rot += step;
      x = cx + Math.cos(rot) * innerR;
      y = cy + Math.sin(rot) * innerR;
      ctx.lineTo(x, y);
      rot += step;
    }
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1.2;
    ctx.stroke();
  }

  // --- Interacción Hover y Click en Todos los Lienzos ---
  function attachCanvasInteractivity(canvasId) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const tooltip = document.getElementById("chartTooltip");

    canvas.addEventListener("mousemove", (ev) => {
      const pts = state.hitPoints.get(canvasId) || [];
      const rect = canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;

      let best = null;
      let bestDist = 110; // radio cuadrático máximo ~10.5px
      for (let i = pts.length - 1; i >= 0; i--) {
        const p = pts[i];
        const d2 = (p.x - mx) * (p.x - mx) + (p.y - my) * (p.y - my);
        if (d2 < bestDist) {
          bestDist = d2;
          best = p;
        }
      }

      if (best) {
        canvas.style.cursor = best.record ? "pointer" : "crosshair";
        tooltip.innerHTML = best.html;
        tooltip.hidden = false;
        const left = Math.min(window.innerWidth - 305, ev.clientX + 14);
        const top = Math.max(12, ev.clientY - 24);
        tooltip.style.left = `${left}px`;
        tooltip.style.top = `${top}px`;
      } else {
        canvas.style.cursor = "crosshair";
        tooltip.hidden = true;
      }
    });

    canvas.addEventListener("mouseleave", () => {
      tooltip.hidden = true;
    });

    canvas.addEventListener("click", (ev) => {
      const pts = state.hitPoints.get(canvasId) || [];
      const rect = canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;
      let best = null;
      let bestDist = 120;
      for (let i = pts.length - 1; i >= 0; i--) {
        const p = pts[i];
        const d2 = (p.x - mx) * (p.x - mx) + (p.y - my) * (p.y - my);
        if (d2 < bestDist && p.record) {
          bestDist = d2;
          best = p;
        }
      }
      if (best && best.record) {
        selectAlloyForInspector(best.record);
      }
    });
  }

  function buildRecordTooltip(r) {
    return `
      <div style="font-family:'JetBrains Mono',monospace;font-weight:700;color:#38bdf8;margin-bottom:3px">${r.formula}</div>
      <div><strong>Fase:</strong> ${phaseShort(r.phase)} ${r.micro ? `(${r.micro})` : ""}</div>
      <div><strong>Familia:</strong> ${r.family}</div>
      <div><strong>σ<sub>y</sub> (YS):</strong> ${fmtNum(r.ys, 0)} MPa · <strong>σ<sub>y</sub>/ρ:</strong> ${fmtNum(r.spec_ys, 1)}</div>
      <div><strong>Densidad:</strong> ${fmtNum(r.rho, 2)} g/cm³ · <strong>Temp:</strong> ${fmtNum(r.temp_c, 0)} °C</div>
      <div><strong>VEC:</strong> ${fmtNum(r.vec, 2)} · <strong>δ<sub>r</sub>:</strong> ${fmtNum(r.delta_r, 2)}% · <strong>Elong:</strong> ${fmtNum(r.elong, 1)}%</div>
      <div style="margin-top:4px;font-size:0.71rem;color:#94a3b8">Clic para inspeccionar / comparar</div>
    `;
  }

  // --- Inspector Inferior de Aleación ---
  function selectAlloyForInspector(r) {
    state.selectedRecord = r;
    const badge = document.getElementById("inspPhaseBadge");
    badge.textContent = `${phaseShort(r.phase)} · ${r.family}`;
    document.getElementById("inspFormula").textContent = `${r.formula}  (${r.comp_pretty})`;
    document.getElementById("inspMeta").textContent =
      `Procesamiento: ${r.proc} · Ensayo: ${r.test} a ${fmtNum(r.temp_c, 0)} °C (T/Tm = ${fmtNum(r.t_hom, 2)}) · Publicación (${r.year}): ${r.title || r.doi}`;

    const metricsEl = document.getElementById("inspMetrics");
    const items = [
      ["Límite Elástico", `${fmtNum(r.ys, 0)} MPa`],
      ["Res. Específica", `${fmtNum(r.spec_ys, 1)} MPa·cm³/g`],
      ["Elongación", `${fmtNum(r.elong, 1)} %`],
      ["Dureza HV", `${fmtNum(r.hv, 0)}`],
      ["VEC / δ_r", `${fmtNum(r.vec, 2)} / ${fmtNum(r.delta_r, 2)}%`],
      ["ΔH_mix / ΔS_mix", `${fmtNum(r.delta_h, 1)} kJ / ${fmtNum(r.ds_r, 2)}R`],
    ];
    metricsEl.innerHTML = items
      .map(([k, v]) => `<div class="insp-stat"><small>${k}</small><strong>${v}</strong></div>`)
      .join("");

    const actions = document.getElementById("inspActions");
    actions.hidden = false;
    const doiLink = document.getElementById("inspDoiLink");
    doiLink.href = `https://doi.org/${r.doi}`;
  }

  // =========================================================================
  // PESTAÑA 01: KPIs + MAPA DE ASHBY + DEGRADACIÓN TÉRMICA / HOMÓLOGA
  // =========================================================================
  function renderTabAshby(records) {
    const ysVals = records.map((r) => r.ys).filter((v) => v !== null);
    const specVals = records.map((r) => r.spec_ys).filter((v) => v !== null);
    const elongVals = records.map((r) => r.elong).filter((v) => v !== null);
    const tmVals = records.map((r) => r.tm_c).filter((v) => v !== null);
    const uniqueFormulas = new Set(records.map((r) => r.formula)).size;

    document.getElementById("kpiCount").textContent = records.length.toLocaleString("es-MX");
    document.getElementById("kpiFormulas").textContent = `${uniqueFormulas.toLocaleString("es-MX")} fórmulas químicas únicas`;

    const medYs = median(ysVals);
    const q25Ys = quantile(ysVals, 0.25);
    const q75Ys = quantile(ysVals, 0.75);
    document.getElementById("kpiMedianYS").textContent = medYs !== null ? `${Math.round(medYs)} MPa` : "—";
    document.getElementById("kpiIqrYS").textContent =
      q25Ys !== null ? `IQR (Q1–Q3): ${Math.round(q25Ys)} – ${Math.round(q75Ys)} MPa` : "Sin datos YS";

    const medSpec = median(specVals);
    let topRec = null;
    for (const r of records) {
      if (r.spec_ys !== null && (!topRec || r.spec_ys > topRec.spec_ys)) topRec = r;
    }
    document.getElementById("kpiMedianSpec").textContent =
      medSpec !== null ? `${medSpec.toFixed(1)} MPa·cm³/g` : "—";
    document.getElementById("kpiTopSpec").textContent = topRec
      ? `Máx: ${topRec.spec_ys.toFixed(0)} (${topRec.formula})`
      : "—";

    const medEl = median(elongVals);
    const meanTm = tmVals.length ? tmVals.reduce((a, b) => a + b, 0) / tmVals.length : null;
    document.getElementById("kpiMedianElong").textContent =
      medEl !== null ? `${medEl.toFixed(1)} %` : "—";
    document.getElementById("kpiMeanTm").textContent =
      meanTm !== null ? `T_m teórica media: ${Math.round(meanTm)} °C` : "—";

    renderAshbyCanvas(records);
    renderThermalCanvas(records);
  }

  function renderAshbyCanvas(records) {
    const setup = prepareCanvas("canvasAshby");
    if (!setup) return;
    const { ctx, w, h } = setup;
    const colors = getThemeColors();
    const pad = { top: 20, right: 22, bottom: 42, left: 56 };
    const xMin = 1.2, xMax = 14.5, yMin = 0, yMax = 3600;

    const { sx, sy, plotW, plotH } = drawAxes(
      ctx, w, h, pad, xMin, xMax, yMin, yMax,
      "Densidad Calculada ρ (g/cm³)", "Límite Elástico σ_y (MPa)", colors
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, pad.top, plotW, plotH);
    ctx.clip();

    // Líneas guía de iso-resistencia específica σ_y / ρ
    if (state.showIsoLines) {
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = colors.axis;
      ctx.globalAlpha = 0.45;
      ctx.fillStyle = colors.axis;
      ctx.font = "10px 'JetBrains Mono', monospace";
      [50, 100, 200, 300].forEach((slope) => {
        ctx.beginPath();
        ctx.moveTo(sx(xMin), sy(slope * xMin));
        ctx.lineTo(sx(xMax), sy(slope * xMax));
        ctx.stroke();
        const lx = slope >= 300 ? 8.8 : 11.4;
        ctx.fillText(`${slope} MPa·cm³/g`, sx(lx), sy(slope * lx) - 5);
      });
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    }

    const hits = [];
    const valid = records.filter((r) => r.rho !== null && r.ys !== null);
    for (const r of valid) {
      const px = sx(r.rho);
      const py = sy(r.ys);
      ctx.beginPath();
      ctx.arc(px, py, 4.1, 0, Math.PI * 2);
      ctx.fillStyle = phaseColor(r.phase, colors);
      ctx.globalAlpha = 0.78;
      ctx.fill();
      hits.push({ x: px, y: py, record: r, html: buildRecordTooltip(r) });
    }
    ctx.globalAlpha = 1;

    // Aleaciones comerciales de referencia
    if (state.showRefAlloys) {
      for (const ref of BUNDLE.reference_alloys) {
        const px = sx(ref.density);
        const py = sy(ref.ys_mpa);
        ctx.save();
        ctx.translate(px, py);
        ctx.rotate(Math.PI / 4);
        ctx.fillStyle = colors.gold;
        ctx.strokeStyle = "#0f172a";
        ctx.lineWidth = 1.4;
        ctx.fillRect(-5.5, -5.5, 11, 11);
        ctx.strokeRect(-5.5, -5.5, 11, 11);
        ctx.restore();

        ctx.fillStyle = colors.text;
        ctx.font = "600 10.5px 'Inter', sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(ref.name, px + 9, py + 3);

        hits.push({
          x: px,
          y: py,
          record: null,
          html: `
            <div style="font-weight:700;color:#fbbf24">${ref.name} (Referencia Comercial)</div>
            <div><strong>Categoría:</strong> ${ref.category}</div>
            <div><strong>Densidad:</strong> ${ref.density} g/cm³ · <strong>σ<sub>y</sub>:</strong> ${ref.ys_mpa} MPa</div>
            <div><strong>σ<sub>y</sub>/ρ:</strong> ${(ref.ys_mpa / ref.density).toFixed(1)} MPa·cm³/g · <strong>Elong:</strong> ${ref.elong_pct}%</div>
          `,
        });
      }
    }

    ctx.restore();
    state.hitPoints.set("canvasAshby", hits);
  }

  function renderThermalCanvas(records) {
    const setup = prepareCanvas("canvasThermal");
    if (!setup) return;
    const { ctx, w, h } = setup;
    const colors = getThemeColors();
    const pad = { top: 20, right: 22, bottom: 42, left: 56 };
    const isHom = state.thermalAxis === "homologous";

    const xMin = isHom ? 0.0 : -280;
    const xMax = isHom ? 0.85 : 1650;
    const yMin = 0;
    const yMax = 3600;
    const xLabel = isHom ? "Temperatura Homóloga T / Tm [K / K]" : "Temperatura de Ensayo (°C)";

    const { sx, sy, plotW, plotH } = drawAxes(
      ctx, w, h, pad, xMin, xMax, yMin, yMax, xLabel, "Límite Elástico σ_y (MPa)", colors
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, pad.top, plotW, plotH);
    ctx.clip();

    if (isHom) {
      const xCreep = sx(0.45);
      ctx.fillStyle = "rgba(244, 63, 94, 0.09)";
      ctx.fillRect(xCreep, pad.top, pad.left + plotW - xCreep, plotH);
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = colors.bcc;
      ctx.beginPath();
      ctx.moveTo(xCreep, pad.top);
      ctx.lineTo(xCreep, pad.top + plotH);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = colors.bcc;
      ctx.font = "600 10px 'Inter', sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("Umbral Difusivo (T/Tm = 0.45)", xCreep + 6, pad.top + 16);
    }

    const hits = [];
    const valid = records.filter((r) => r.ys !== null && (isHom ? r.t_hom !== null : r.temp_c !== null));
    for (const r of valid) {
      const xv = isHom ? r.t_hom : r.temp_c;
      const px = sx(xv);
      const py = sy(r.ys);
      ctx.beginPath();
      ctx.arc(px, py, 3.8, 0, Math.PI * 2);
      ctx.fillStyle = phaseColor(r.phase, colors);
      ctx.globalAlpha = 0.62;
      ctx.fill();
      hits.push({ x: px, y: py, record: r, html: buildRecordTooltip(r) });
    }
    ctx.globalAlpha = 1;

    // Curvas de mediana por tramo térmico para cada fase
    const bins = isHom
      ? [0.0, 0.12, 0.22, 0.35, 0.48, 0.62, 0.86]
      : [-300, 0, 100, 400, 700, 1000, 1660];

    [PHASE_FCC, PHASE_BCC, PHASE_MULTI].forEach((ph) => {
      const ptsCurve = [];
      for (let b = 0; b < bins.length - 1; b++) {
        const lo = bins[b], hi = bins[b + 1];
        const subVals = valid
          .filter((r) => {
            const xv = isHom ? r.t_hom : r.temp_c;
            return r.phase === ph && xv >= lo && xv < hi;
          })
          .map((r) => r.ys);
        if (subVals.length >= 4) {
          ptsCurve.push({ x: 0.5 * (lo + hi), y: median(subVals) });
        }
      }
      if (ptsCurve.length >= 2) {
        ctx.strokeStyle = phaseColor(ph, colors);
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ptsCurve.forEach((pt, idx) => {
          if (idx === 0) ctx.moveTo(sx(pt.x), sy(pt.y));
          else ctx.lineTo(sx(pt.x), sy(pt.y));
        });
        ctx.stroke();
        ptsCurve.forEach((pt) => {
          ctx.beginPath();
          ctx.arc(sx(pt.x), sy(pt.y), 4.5, 0, Math.PI * 2);
          ctx.fillStyle = phaseColor(ph, colors);
          ctx.fill();
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.2;
          ctx.stroke();
        });
      }
    });

    ctx.restore();
    state.hitPoints.set("canvasThermal", hits);
  }

  // =========================================================================
  // PESTAÑA 02: FÍSICA DE HUME-ROTHERY & TABLAS ESTADÍSTICAS
  // =========================================================================
  function renderTabHume(records) {
    renderVECCanvas(records);
    renderZhangCanvas(records);
    renderStatsAndFamilyTables(records);
  }

  function renderVECCanvas(records) {
    const setup = prepareCanvas("canvasVEC");
    if (!setup) return;
    const { ctx, w, h } = setup;
    const colors = getThemeColors();
    const pad = { top: 22, right: 20, bottom: 42, left: 52 };

    const xMin = 3.8, xMax = 10.6;
    const nBins = 24;
    const step = (xMax - xMin) / nBins;

    const counts = {
      [PHASE_BCC]: new Array(nBins).fill(0),
      [PHASE_MULTI]: new Array(nBins).fill(0),
      [PHASE_FCC]: new Array(nBins).fill(0),
    };

    for (const r of records) {
      if (r.vec === null) continue;
      const idx = Math.min(nBins - 1, Math.max(0, Math.floor((r.vec - xMin) / step)));
      if (counts[r.phase]) counts[r.phase][idx]++;
    }

    let maxStack = 10;
    for (let i = 0; i < nBins; i++) {
      const s = counts[PHASE_BCC][i] + counts[PHASE_MULTI][i] + counts[PHASE_FCC][i];
      if (s > maxStack) maxStack = s;
    }
    const yMax = Math.ceil(maxStack * 1.12);

    const { sx, sy, plotW, plotH } = drawAxes(
      ctx, w, h, pad, xMin, xMax, 0, yMax,
      "Concentración de Electrones de Valencia (VEC)", "Número de Aleaciones", colors, 7, 5
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, pad.top, plotW, plotH);
    ctx.clip();

    const barW = Math.max(3, (plotW / nBins) - 2);
    for (let i = 0; i < nBins; i++) {
      const xLeft = sx(xMin + i * step) + 1;
      let yCursor = 0;
      [PHASE_BCC, PHASE_MULTI, PHASE_FCC].forEach((ph) => {
        const c = counts[ph][i];
        if (c > 0) {
          const yTop = sy(yCursor + c);
          const yBot = sy(yCursor);
          ctx.fillStyle = phaseColor(ph, colors);
          ctx.globalAlpha = 0.82;
          ctx.fillRect(xLeft, yTop, barW, Math.max(1, yBot - yTop));
          yCursor += c;
        }
      });
    }
    ctx.globalAlpha = 1;

    // Umbrales críticos de Guo (6.87 y 8.00)
    [
      { v: 6.87, col: colors.bcc, txt: "VEC = 6.87 (Límite BCC)" },
      { v: 8.0, col: colors.fcc, txt: "VEC = 8.00 (Límite FCC)" },
    ].forEach((th) => {
      const xLine = sx(th.v);
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = th.col;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(xLine, pad.top);
      ctx.lineTo(xLine, pad.top + plotH);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = th.col;
      ctx.font = "600 10.5px 'Inter', sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(th.txt, xLine + 5, pad.top + 16);
    });

    ctx.restore();
  }

  function renderZhangCanvas(records) {
    const setup = prepareCanvas("canvasZhang");
    if (!setup) return;
    const { ctx, w, h } = setup;
    const colors = getThemeColors();
    const pad = { top: 20, right: 20, bottom: 42, left: 56 };
    const xMin = 0, xMax = 16.5, yMin = -48, yMax = 12;

    const { sx, sy, plotW, plotH } = drawAxes(
      ctx, w, h, pad, xMin, xMax, yMin, yMax,
      "Distorsión de Radio Atómico δ_r (%)", "Entalpía de Mezcla ΔH_mix (kJ/mol)", colors
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, pad.top, plotW, plotH);
    ctx.clip();

    // Ventana de Solución Sólida de Zhang-Yang: δ_r <= 6.6%, -15 <= ΔH <= 5
    const rx = sx(0);
    const ry = sy(5);
    const rw = sx(6.6) - sx(0);
    const rh = sy(-15) - sy(5);
    ctx.fillStyle = "rgba(251, 191, 36, 0.11)";
    ctx.fillRect(rx, ry, rw, rh);
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = colors.gold;
    ctx.lineWidth = 1.6;
    ctx.strokeRect(rx, ry, rw, rh);
    ctx.setLineDash([]);
    ctx.fillStyle = colors.gold;
    ctx.font = "600 10px 'Inter', sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("Zona Solución Sólida (δ_r ≤ 6.6%)", rx + 6, ry + 14);

    const hits = [];
    for (const r of records) {
      if (r.delta_r === null || r.delta_h === null) continue;
      const px = sx(r.delta_r);
      const py = sy(r.delta_h);
      ctx.beginPath();
      ctx.arc(px, py, 3.9, 0, Math.PI * 2);
      ctx.fillStyle = phaseColor(r.phase, colors);
      ctx.globalAlpha = 0.75;
      ctx.fill();
      hits.push({ x: px, y: py, record: r, html: buildRecordTooltip(r) });
    }
    ctx.restore();
    state.hitPoints.set("canvasZhang", hits);
  }

  function renderStatsAndFamilyTables(records) {
    const kwYs = BUNDLE.statistical_tests.yield_strength_mpa;
    const kwEl = BUNDLE.statistical_tests.elongation_pct;

    document.getElementById("statsSummaryBox").innerHTML = `
      <div class="stats-callout-item">
        <small>Kruskal-Wallis YS (20–30 °C)</small>
        <strong>H = ${kwYs.kruskal_H} (p = ${kwYs.kruskal_p.toExponential(2)})</strong>
      </div>
      <div class="stats-callout-item">
        <small>Tamaño del Efecto Estructural (ε²)</small>
        <strong>ε² = ${kwYs.epsilon_sq} (Fuerte)</strong>
      </div>
      <div class="stats-callout-item">
        <small>Kruskal-Wallis Ductilidad (%)</small>
        <strong>H = ${kwEl.kruskal_H} (p = ${kwEl.kruskal_p.toExponential(2)})</strong>
      </div>
    `;

    const posthocBody = document.querySelector("#posthocTable tbody");
    posthocBody.innerHTML = kwYs.posthoc
      .map(
        (p) => `
        <tr>
          <td><strong>${phaseShort(p["Grupo A"])}</strong> vs. <strong>${phaseShort(p["Grupo B"])}</strong></td>
          <td class="mono">${p["Mediana A"]} MPa</td>
          <td class="mono">${p["Mediana B"]} MPa</td>
          <td class="mono">${p["Estadístico U"]}</td>
          <td class="mono">${p["p_ajustado (Holm)"].toExponential(2)}</td>
          <td class="mono">${p["Tamaño Efecto (r_rb)"]}</td>
        </tr>`
      )
      .join("");

    // Resumen dinámico por familia metalúrgica
    const famMap = new Map();
    for (const r of records) {
      if (!famMap.has(r.family)) famMap.set(r.family, []);
      famMap.get(r.family).push(r);
    }
    const famRows = [...famMap.entries()].sort((a, b) => b[1].length - a[1].length);
    const meanOf = (arr, fn) => {
      const vals = arr.map(fn).filter((v) => v !== null);
      return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
    };

    document.querySelector("#familySummaryTable tbody").innerHTML = famRows
      .map(([fam, arr]) => {
        const ysArr = arr.map((x) => x.ys).filter((v) => v !== null);
        return `
          <tr>
            <td><strong>${fam}</strong></td>
            <td class="mono">${arr.length}</td>
            <td class="mono">${fmtNum(meanOf(arr, (x) => x.rho), 2)}</td>
            <td class="mono">${fmtNum(meanOf(arr, (x) => x.vec), 2)}</td>
            <td class="mono">${fmtNum(meanOf(arr, (x) => x.delta_r), 2)}%</td>
            <td class="mono">${fmtNum(meanOf(arr, (x) => x.tm_c), 0)} °C</td>
            <td class="mono">${fmtNum(median(ysArr), 0)} MPa</td>
          </tr>
        `;
      })
      .join("");
  }

  // =========================================================================
  // PESTAÑA 03: FRONTERA DE PARETO, RADAR MULTICRITERIO & CATÁLOGO
  // =========================================================================
  function initDefaultRadarArchetypes() {
    const cantor = BUNDLE.records.find((r) => r.formula === "Co1 Cr1 Fe1 Mn1 Ni1" && r.ys !== null && r.elong !== null);
    const duplex = BUNDLE.records.find((r) => r.phase === PHASE_MULTI && r.pareto_rt);
    const rhea = BUNDLE.records.find((r) => r.family === "Refractaria (RHEA)" && r.ys !== null && r.ys > 1400);
    state.radarSelection = [cantor, duplex, rhea].filter(Boolean);
    if (state.selectedRecord === null && duplex) {
      selectAlloyForInspector(duplex);
    }
  }

  function renderTabPareto(records) {
    renderParetoCanvas(records);
    renderRadarComparator();
    renderCatalogTable(records);
  }

  function renderParetoCanvas(records) {
    const setup = prepareCanvas("canvasPareto");
    if (!setup) return;
    const { ctx, w, h } = setup;
    const colors = getThemeColors();
    const pad = { top: 22, right: 24, bottom: 42, left: 58 };
    const isRT = state.paretoMode === "rt";

    let pool;
    if (isRT) {
      pool = records.filter((r) => r.temp_c !== null && r.temp_c >= 20 && r.temp_c <= 30 && r.elong !== null && r.spec_ys !== null);
    } else {
      pool = records.filter((r) => r.temp_c !== null && r.temp_c >= 800 && r.rho !== null && r.ys !== null);
    }

    const xMin = isRT ? 0 : 4.0;
    const xMax = isRT ? 105 : 14.2;
    const yMin = 0;
    const yMax = isRT ? 480 : 2200;
    const xLabel = isRT ? "Elongación Total a Fractura (%) [Maximizar →]" : "Densidad ρ (g/cm³) [← Minimizar]";
    const yLabel = isRT ? "Resistencia Específica σ_y / ρ (MPa·cm³/g)" : "Límite Elástico a ≥800 °C (MPa)";

    const { sx, sy, plotW, plotH } = drawAxes(ctx, w, h, pad, xMin, xMax, yMin, yMax, xLabel, yLabel, colors);

    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, pad.top, plotW, plotH);
    ctx.clip();

    // Calcular frontera de Pareto activa sobre el pool filtrado
    const paretoSet = new Set();
    const sortedForPareto = [...pool].sort((a, b) => {
      const ax = isRT ? a.elong : -a.rho;
      const bx = isRT ? b.elong : -b.rho;
      if (bx !== ax) return bx - ax;
      const ay = isRT ? a.spec_ys : a.ys;
      const by = isRT ? b.spec_ys : b.ys;
      return by - ay;
    });
    let bestY = -Infinity;
    const paretoNodes = [];
    for (const r of sortedForPareto) {
      const yv = isRT ? r.spec_ys : r.ys;
      if (yv > bestY) {
        bestY = yv;
        paretoSet.add(r.id);
        paretoNodes.push(r);
      }
    }

    const hits = [];
    for (const r of pool) {
      if (paretoSet.has(r.id)) continue;
      const px = sx(isRT ? r.elong : r.rho);
      const py = sy(isRT ? r.spec_ys : r.ys);
      ctx.beginPath();
      ctx.arc(px, py, 4.1, 0, Math.PI * 2);
      ctx.fillStyle = phaseColor(r.phase, colors);
      ctx.globalAlpha = 0.7;
      ctx.fill();
      hits.push({ x: px, y: py, record: r, html: buildRecordTooltip(r) });
    }
    ctx.globalAlpha = 1;

    // Línea y estrellas de la frontera de Pareto
    paretoNodes.sort((a, b) => (isRT ? a.elong - b.elong : a.rho - b.rho));
    if (paretoNodes.length >= 2) {
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = colors.gold;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      paretoNodes.forEach((r, idx) => {
        const px = sx(isRT ? r.elong : r.rho);
        const py = sy(isRT ? r.spec_ys : r.ys);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }

    for (const r of paretoNodes) {
      const px = sx(isRT ? r.elong : r.rho);
      const py = sy(isRT ? r.spec_ys : r.ys);
      drawStar(ctx, px, py, 5, 8.2, 3.8, colors.gold, "#78350f");
      ctx.fillStyle = colors.text;
      ctx.font = "600 9.5px 'JetBrains Mono', monospace";
      ctx.textAlign = "left";
      ctx.fillText(r.formula, px + 9, py - 4);
      hits.push({
        x: px,
        y: py,
        record: r,
        html: `<div style="color:#fbbf24;font-weight:700">★ Óptimo de Pareto</div>` + buildRecordTooltip(r),
      });
    }

    ctx.restore();
    state.hitPoints.set("canvasPareto", hits);
  }

  function renderRadarComparator() {
    const setup = prepareCanvas("canvasRadar");
    if (!setup) return;
    const { ctx, w, h } = setup;
    const colors = getThemeColors();
    const cx = w / 2;
    const cy = h / 2 + 4;
    const radius = Math.min(w, h) * 0.36;

    const axesDef = [
      { label: "σ_y (YS)", max: 2600, get: (r) => r.ys || 0 },
      { label: "σ_y / ρ", max: 350, get: (r) => r.spec_ys || 0 },
      { label: "Ductilidad", max: 70, get: (r) => r.elong || 0 },
      { label: "Fusión Tm", max: 3000, get: (r) => r.tm_c || 0 },
      { label: "Entropía ΔS", max: 2.0, get: (r) => r.ds_r || 0 },
      { label: "Distorsión δ_r", max: 12.0, get: (r) => r.delta_r || 0 },
    ];

    const N = axesDef.length;
    ctx.strokeStyle = colors.grid;
    ctx.lineWidth = 1;

    for (let ring = 1; ring <= 4; ring++) {
      const rr = (radius * ring) / 4;
      ctx.beginPath();
      for (let i = 0; i < N; i++) {
        const ang = -Math.PI / 2 + (i * 2 * Math.PI) / N;
        const px = cx + rr * Math.cos(ang);
        const py = cy + rr * Math.sin(ang);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.stroke();
    }

    ctx.fillStyle = colors.text;
    ctx.font = "600 10.5px 'Inter', sans-serif";
    for (let i = 0; i < N; i++) {
      const ang = -Math.PI / 2 + (i * 2 * Math.PI) / N;
      const px = cx + radius * Math.cos(ang);
      const py = cy + radius * Math.sin(ang);
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(px, py);
      ctx.stroke();

      const lx = cx + (radius + 22) * Math.cos(ang);
      const ly = cy + (radius + 16) * Math.sin(ang);
      ctx.textAlign = Math.abs(Math.cos(ang)) < 0.2 ? "center" : Math.cos(ang) > 0 ? "left" : "right";
      ctx.fillText(axesDef[i].label, lx, ly + 3);
    }

    const radarPalette = [colors.fcc, colors.bcc, colors.gold];
    state.radarSelection.forEach((r, idx) => {
      const col = radarPalette[idx % radarPalette.length];
      ctx.beginPath();
      for (let i = 0; i < N; i++) {
        const norm = Math.min(1.0, Math.max(0.06, axesDef[i].get(r) / axesDef[i].max));
        const ang = -Math.PI / 2 + (i * 2 * Math.PI) / N;
        const px = cx + radius * norm * Math.cos(ang);
        const py = cy + radius * norm * Math.sin(ang);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.fillStyle = col;
      ctx.globalAlpha = 0.18;
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.2;
      ctx.stroke();
    });

    // Tarjetas laterales del comparador
    const chipsContainer = document.getElementById("radarChipsList");
    if (!state.radarSelection.length) {
      chipsContainer.innerHTML = `<p style="color:var(--text-muted);font-size:0.8rem">Selecciona aleaciones en las gráficas o catálogo para compararlas aquí.</p>`;
      return;
    }

    chipsContainer.innerHTML = state.radarSelection
      .map((r, idx) => {
        const col = radarPalette[idx % radarPalette.length];
        return `
          <div class="radar-chip-card" style="border-left: 3px solid ${col}">
            <div class="radar-chip-top">
              <strong class="mono" style="font-size:0.82rem">${r.formula}</strong>
              <button type="button" class="remove-el-btn" data-remove-radar="${r.id}" title="Quitar">✕</button>
            </div>
            <span style="font-size:0.75rem;color:var(--text-secondary)">${phaseShort(r.phase)} · ${r.family}</span>
            <span class="mono" style="font-size:0.75rem">YS: ${fmtNum(r.ys, 0)} MPa | σ/ρ: ${fmtNum(r.spec_ys, 0)} | El: ${fmtNum(r.elong, 1)}%</span>
          </div>
        `;
      })
      .join("");

    chipsContainer.querySelectorAll("[data-remove-radar]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idRem = Number(btn.getAttribute("data-remove-radar"));
        state.radarSelection = state.radarSelection.filter((x) => x.id !== idRem);
        renderRadarComparator();
      });
    });
  }

  function renderCatalogTable(records) {
    let rows = state.onlyParetoCatalog
      ? records.filter((r) => r.pareto_rt || r.pareto_ht)
      : [...records];

    const { key, dir } = state.catalogSort;
    rows.sort((a, b) => {
      const va = a[key];
      const vb = b[key];
      if (va === null && vb === null) return 0;
      if (va === null) return 1;
      if (vb === null) return -1;
      if (typeof va === "string") {
        return dir === "asc" ? va.localeCompare(vb) : vb.localeCompare(va);
      }
      return dir === "asc" ? va - vb : vb - va;
    });

    document.getElementById("catalogCountLabel").textContent = rows.length.toLocaleString("es-MX");
    const displaySlice = rows.slice(0, 180);

    const tbody = document.getElementById("catalogTableBody");
    tbody.innerHTML = displaySlice
      .map(
        (r) => `
        <tr>
          <td class="mono"><strong>${r.pareto_rt || r.pareto_ht ? "★ " : ""}${r.formula}</strong></td>
          <td>${r.family}</td>
          <td><span class="phase-tag ${phaseTagClass(r.phase)}">${phaseShort(r.phase)}</span></td>
          <td class="mono">${fmtNum(r.temp_c, 0)}</td>
          <td class="mono">${fmtNum(r.rho, 2)}</td>
          <td class="mono"><strong>${fmtNum(r.ys, 0)}</strong></td>
          <td class="mono">${fmtNum(r.spec_ys, 1)}</td>
          <td class="mono">${fmtNum(r.elong, 1)}</td>
          <td class="mono">${fmtNum(r.vec, 2)}</td>
          <td class="mono">${fmtNum(r.delta_r, 2)}</td>
          <td class="mono">${fmtNum(r.delta_h, 1)}</td>
          <td>
            <button type="button" class="btn-ghost small" data-radar-add="${r.id}">+ Radar</button>
            <a href="https://doi.org/${r.doi}" target="_blank" rel="noopener noreferrer" class="btn-ghost small">DOI ↗</a>
          </td>
        </tr>`
      )
      .join("");

    tbody.querySelectorAll("[data-radar-add]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idAdd = Number(btn.getAttribute("data-radar-add"));
        const rec = BUNDLE.records.find((x) => x.id === idAdd);
        if (rec) addRecordToRadar(rec);
      });
    });
  }

  function addRecordToRadar(rec) {
    if (state.radarSelection.some((x) => x.id === rec.id)) return;
    if (state.radarSelection.length >= 3) {
      state.radarSelection.shift();
    }
    state.radarSelection.push(rec);
    renderRadarComparator();
  }

  function exportFilteredCsv() {
    const records = getFilteredRecords();
    const rows = state.onlyParetoCatalog ? records.filter((r) => r.pareto_rt || r.pareto_ht) : records;
    const headers = [
      "Formula", "Familia", "Estructura", "Microestructura", "Procesamiento", "Modo_Ensayo",
      "Temp_C", "T_Homologa", "Densidad_gcm3", "YS_MPa", "UTS_MPa", "Res_Especifica",
      "Elongacion_pct", "HV", "VEC", "Delta_r_pct", "Delta_H_kJmol", "Delta_S_R", "Tm_C", "Año", "DOI"
    ];
    const lines = [headers.join(",")];
    for (const r of rows) {
      const vals = [
        `"${r.formula}"`, `"${r.family}"`, `"${r.phase}"`, `"${r.micro || ""}"`, `"${r.proc}"`, `"${r.test}"`,
        r.temp_c ?? "", r.t_hom ?? "", r.rho ?? "", r.ys ?? "", r.uts ?? "", r.spec_ys ?? "",
        r.elong ?? "", r.hv ?? "", r.vec ?? "", r.delta_r ?? "", r.delta_h ?? "", r.ds_r ?? "", r.tm_c ?? "",
        r.year, `"${r.doi}"`
      ];
      lines.push(vals.join(","));
    }
    const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `MPEA_Lab_seleccion_${rows.length}_ensayos.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  // =========================================================================
  // PESTAÑA 04: DISEÑADOR VIRTUAL IA + TABLA PERIÓDICA INTERACTIVA
  // =========================================================================
  const PERIODIC_LAYOUT = [
    // Fila 1
    [1, 1, "H"], [1, 18, "He"],
    // Fila 2
    [2, 1, "Li"], [2, 2, "Be"], [2, 13, "B"], [2, 14, "C"], [2, 15, "N"], [2, 16, "O"], [2, 17, "F"], [2, 18, "Ne"],
    // Fila 3
    [3, 1, "Na"], [3, 2, "Mg"], [3, 13, "Al"], [3, 14, "Si"], [3, 15, "P"], [3, 16, "S"], [3, 17, "Cl"], [3, 18, "Ar"],
    // Fila 4
    [4, 1, "K"], [4, 2, "Ca"], [4, 3, "Sc"], [4, 4, "Ti"], [4, 5, "V"], [4, 6, "Cr"], [4, 7, "Mn"], [4, 8, "Fe"],
    [4, 9, "Co"], [4, 10, "Ni"], [4, 11, "Cu"], [4, 12, "Zn"], [4, 13, "Ga"], [4, 14, "Ge"], [4, 15, "As"], [4, 16, "Se"], [4, 17, "Br"], [4, 18, "Kr"],
    // Fila 5
    [5, 1, "Rb"], [5, 2, "Sr"], [5, 3, "Y"], [5, 4, "Zr"], [5, 5, "Nb"], [5, 6, "Mo"], [5, 7, "Tc"], [5, 8, "Ru"],
    [5, 9, "Rh"], [5, 10, "Pd"], [5, 11, "Ag"], [5, 12, "Cd"], [5, 13, "In"], [5, 14, "Sn"], [5, 15, "Sb"], [5, 16, "Te"], [5, 17, "I"], [5, 18, "Xe"],
    // Fila 6 (con Nd en posición lantánida 6,3)
    [6, 1, "Cs"], [6, 2, "Ba"], [6, 3, "Nd"], [6, 4, "Hf"], [6, 5, "Ta"], [6, 6, "W"], [6, 7, "Re"], [6, 8, "Os"],
    [6, 9, "Ir"], [6, 10, "Pt"], [6, 11, "Au"], [6, 12, "Hg"], [6, 13, "Tl"], [6, 14, "Pb"], [6, 15, "Bi"], [6, 16, "Po"], [6, 17, "At"], [6, 18, "Rn"],
  ];

  function elementCategoryClass(el) {
    const info = BUNDLE.elements[el];
    if (!info) return "inactive";
    if (info.group_cat === "3d") return "cat-3d";
    if (info.group_cat === "refractory") return "cat-ref";
    if (info.group_cat === "light") return "cat-light";
    return "cat-other";
  }

  function buildPeriodicTable() {
    const grid = document.getElementById("periodicTableGrid");
    const posMap = new Map();
    for (const [r, c, sym] of PERIODIC_LAYOUT) {
      posMap.set(`${r}-${c}`, sym);
    }

    const cellsHtml = [];
    for (let r = 1; r <= 6; r++) {
      for (let c = 1; c <= 18; c++) {
        const sym = posMap.get(`${r}-${c}`);
        if (!sym) {
          cellsHtml.push(`<div class="pt-cell empty"></div>`);
          continue;
        }
        const info = BUNDLE.elements[sym];
        if (!info) {
          cellsHtml.push(`<div class="pt-cell inactive"><span>${sym}</span></div>`);
        } else {
          const catCls = elementCategoryClass(sym);
          const selCls = state.designerComp[sym] ? "selected" : "";
          const tip = `${info.name_es} (${sym}) · Z=${info.Z} | r=${info.radius} Å | VEC=${info.vec} | ρ=${info.density} g/cm³ | Tm=${Math.round(info.tm - 273.15)} °C`;
          cellsHtml.push(`
            <div class="pt-cell mpea-el ${catCls} ${selCls}" data-el="${sym}" title="${tip}">
              <span class="pt-z">${info.Z}</span>
              <span>${sym}</span>
            </div>
          `);
        }
      }
    }
    grid.innerHTML = cellsHtml.join("");

    grid.querySelectorAll(".mpea-el").forEach((cell) => {
      cell.addEventListener("click", () => {
        const el = cell.getAttribute("data-el");
        if (state.designerComp[el]) {
          if (Object.keys(state.designerComp).length > 1) {
            delete state.designerComp[el];
          }
        } else {
          state.designerComp[el] = 1.0;
        }
        syncFormulaFromSlidersAndPredict();
      });
    });
  }

  function renderElementSliders() {
    const container = document.getElementById("elementSlidersContainer");
    const entries = Object.entries(state.designerComp);
    container.innerHTML = entries
      .map(
        ([el, val]) => `
        <div class="el-slider-row">
          <strong class="mono">${el}</strong>
          <input type="range" min="0.05" max="2.5" step="0.05" value="${val}" data-slider-el="${el}" />
          <span class="mono">${Number(val).toFixed(2)}</span>
          <button type="button" class="remove-el-btn" data-rem-el="${el}" title="Quitar ${el}">✕</button>
        </div>`
      )
      .join("");

    container.querySelectorAll("[data-slider-el]").forEach((rng) => {
      rng.addEventListener("input", () => {
        const el = rng.getAttribute("data-slider-el");
        state.designerComp[el] = parseFloat(rng.value);
        rng.nextElementSibling.textContent = state.designerComp[el].toFixed(2);
        syncFormulaFromSlidersAndPredict();
      });
    });

    container.querySelectorAll("[data-rem-el]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const el = btn.getAttribute("data-rem-el");
        if (Object.keys(state.designerComp).length > 1) {
          delete state.designerComp[el];
          syncFormulaFromSlidersAndPredict();
        }
      });
    });

    // Sincronizar resaltado de tabla periódica
    document.querySelectorAll("#periodicTableGrid .mpea-el").forEach((cell) => {
      const el = cell.getAttribute("data-el");
      cell.classList.toggle("selected", Boolean(state.designerComp[el]));
    });
  }

  function syncFormulaFromSlidersAndPredict() {
    const formulaStr = Object.entries(state.designerComp)
      .map(([el, v]) => `${el}${Number(v.toFixed(3))}`)
      .join(" ");
    document.getElementById("inputFormula").value = formulaStr;
    renderElementSliders();
    evaluateVirtualAlloy();
  }

  // --- Motor Físico y Bosque Autónomo en JavaScript (Fallback Offline Exacto) ---
  function parseFormulaJS(formula) {
    const compact = formula.trim().replace(/[,\-\s]+/g, "");
    if (!compact) throw new Error("Escribe una fórmula química válida.");
    const regex = /([A-Z][a-z]?)([0-9]*\.?[0-9]+)?/g;
    let match;
    let matchedLen = 0;
    const raw = {};
    while ((match = regex.exec(compact)) !== null) {
      if (!match[0]) break;
      matchedLen += match[0].length;
      const el = match[1];
      if (!BUNDLE.elements[el]) {
        throw new Error(`El elemento '${el}' no pertenece a los 30 elementos MPEA soportados.`);
      }
      const amt = match[2] !== undefined ? parseFloat(match[2]) : 1.0;
      if (amt > 0) raw[el] = (raw[el] || 0) + amt;
    }
    if (matchedLen !== compact.length || !Object.keys(raw).length) {
      throw new Error(`Sintaxis estequiométrica no reconocida en '${formula}'.`);
    }
    return raw;
  }

  function binaryEnthalpyJS(a, b) {
    if (a === b) return 0;
    const k1 = `${a}-${b}`, k2 = `${b}-${a}`;
    if (BUNDLE.enthalpy_pairs[k1] !== undefined) return BUNDLE.enthalpy_pairs[k1];
    if (BUNDLE.enthalpy_pairs[k2] !== undefined) return BUNDLE.enthalpy_pairs[k2];
    const ea = BUNDLE.elements[a], eb = BUNDLE.elements[b];
    const dPhi = ea.phi - eb.phi;
    const dNws = ea.nws13 - eb.nws13;
    const nwsInv = 0.5 * (1 / ea.nws13 + 1 / eb.nws13);
    const vMean = 0.5 * (ea.vm23 + eb.vm23);
    const transSet = new Set(["3d", "refractory", "noble", "rare_earth"]);
    const ta = transSet.has(ea.group_cat), tb = transSet.has(eb.group_cat);
    const pConst = ta && tb ? 14.1 : !ta && !tb ? 10.6 : 12.35;
    const rp = ta !== tb ? 0.73 * (!ta ? ea.hyb_rp : eb.hyb_rp) : 0;
    const dh = 0.5 * (vMean / nwsInv) * pConst * (-(dPhi * dPhi) + 9.4 * (dNws * dNws) - rp);
    return Math.max(-95, Math.min(45, dh));
  }

  function computeDescriptorsJS(normComp, tempC) {
    const els = Object.keys(normComp);
    const nElem = els.length;
    let dsR = 0, vec = 0, rBar = 0, chiBar = 0, tmK = 0, massSum = 0, volSum = 0, eRom = 0;

    for (const el of els) {
      const c = normComp[el];
      const info = BUNDLE.elements[el];
      dsR -= c * Math.log(c);
      vec += c * info.vec;
      rBar += c * info.radius;
      chiBar += c * info.chi;
      tmK += c * info.tm;
      massSum += c * info.mass;
      volSum += (c * info.mass) / info.density;
      eRom += c * info.young_gpa;
    }

    let drSq = 0, dChiSq = 0;
    for (const el of els) {
      const c = normComp[el];
      const info = BUNDLE.elements[el];
      drSq += c * Math.pow(1 - info.radius / rBar, 2);
      dChiSq += c * Math.pow(info.chi - chiBar, 2);
    }
    const deltaR = 100 * Math.sqrt(drSq);
    const deltaChi = Math.sqrt(dChiSq);

    let dhMix = 0;
    for (let i = 0; i < nElem; i++) {
      for (let j = i + 1; j < nElem; j++) {
        dhMix += 4 * binaryEnthalpyJS(els[i], els[j]) * normComp[els[i]] * normComp[els[j]];
      }
    }

    const dsJ = dsR * R_GAS;
    const omega = Math.abs(dhMix) < 0.05 ? 99.9 : Math.min(99.9, (tmK * dsJ) / (Math.abs(dhMix) * 1000));
    const rhoRom = massSum / volSum;
    const guoPhase = vec < 6.87 ? PHASE_BCC : vec < 8.0 ? PHASE_MULTI : PHASE_FCC;
    const zhangZone =
      deltaR <= 6.6 && dhMix >= -15 && dhMix <= 5 && omega >= 1.1
        ? "Solución Sólida Simple (SS)"
        : deltaR <= 6.6 && dhMix >= -22 && dhMix < -15
        ? "Transición Solución Sólida / Ordenada"
        : "Tendencia Intermetálica / Multifásica";

    const refCore = ["Zr", "Nb", "Mo", "Hf", "Ta", "W", "Re", "V"];
    const set3d = ["Cr", "Mn", "Fe", "Co", "Ni", "Cu"];
    const setLight = ["Li", "Mg", "Al", "Ca", "Sc", "Si"];
    const cRef = refCore.reduce((s, e) => s + (normComp[e] || 0), 0);
    const cTi = normComp.Ti || 0;
    const c3d = set3d.reduce((s, e) => s + (normComp[e] || 0), 0);
    const cLight = setLight.reduce((s, e) => s + (normComp[e] || 0), 0);

    let family = "Híbrida / Especializada";
    if (rhoRom < 5.5 || cLight >= 0.4) family = "Ligera / Baja Densidad";
    else if (cRef + cTi >= 0.55 && cRef >= 0.25) family = "Refractaria (RHEA)";
    else if (c3d >= 0.5 && (normComp.Al || 0) >= 0.04) family = "Transición 3d + Al";
    else if (c3d >= 0.5) family = "Metales de Transición 3d";

    return {
      "Número de Elementos (N)": nElem,
      "Entropía de Mezcla (ΔS_mix / R)": Number(dsR.toFixed(4)),
      "Entropía de Mezcla (J/mol·K)": Number(dsJ.toFixed(2)),
      "Clase Entrópica": dsR < 1 ? "Baja Entropía (< 1.0 R)" : dsR < 1.5 ? "Media Entropía (1.0 - 1.5 R)" : "Alta Entropía (≥ 1.5 R)",
      VEC: Number(vec.toFixed(3)),
      "Fase Predicha (Regla VEC de Guo)": guoPhase,
      "Radio Atómico Promedio (Å)": Number(rBar.toFixed(4)),
      "Distorsión Reticular δ_r (%)": Number(deltaR.toFixed(3)),
      "Electronegatividad Promedio (χ)": Number(chiBar.toFixed(3)),
      "Diferencia Electronegatividad Δχ": Number(deltaChi.toFixed(4)),
      "Entalpía de Mezcla ΔH_mix (kJ/mol)": Number(dhMix.toFixed(2)),
      "Temp. Fusión Teórica Tm (K)": Number(tmK.toFixed(1)),
      "Temp. Fusión Teórica Tm (°C)": Number((tmK - 273.15).toFixed(1)),
      "Parámetro Termodinámico Ω": Number(omega.toFixed(2)),
      "Zona de Zhang-Yang": zhangZone,
      "Densidad Teórica ROM (g/cm³)": Number(rhoRom.toFixed(3)),
      "Módulo Young ROM (GPa)": Number(eRom.toFixed(1)),
      "Familia Metalúrgica": family,
      "Temperatura Homóloga (T/Tm)": Number(Math.max(0, (tempC + 273.15) / tmK).toFixed(4)),
    };
  }

  function evalSerializedTree(nodes, featVec) {
    let idx = 0;
    while (true) {
      const node = nodes[idx];
      if (node[0] === -1) return node[1];
      idx = featVec[node[0]] <= node[1] ? node[2] : node[3];
    }
  }

  function predictOfflineBrowser(formula, proc, tempC, testMode) {
    const raw = parseFormulaJS(formula);
    const tot = Object.values(raw).reduce((a, b) => a + b, 0);
    const norm = {};
    for (const [k, v] of Object.entries(raw)) norm[k] = v / tot;

    const desc = computeDescriptorsJS(norm, tempC);
    const cf = BUNDLE.compact_forest;

    const buildVec = (featNames, tVal) => {
      const dLocal = tVal === tempC ? desc : computeDescriptorsJS(norm, tVal);
      return featNames.map((fn) => {
        if (dLocal[fn] !== undefined) return dLocal[fn];
        if (fn === "Temperatura de Prueba (°C)") return tVal;
        if (fn.startsWith("frac_")) return norm[fn.slice(5)] || 0;
        if (fn.startsWith("proc_")) return fn.slice(5) === proc ? 1 : 0;
        if (fn.startsWith("test_")) return fn.slice(5) === testMode ? 1 : 0;
        return 0;
      });
    };

    const xp = buildVec(cf.phase_features, tempC);
    const nClasses = cf.phase_classes.length;
    const probSum = new Array(nClasses).fill(0);
    for (const tree of cf.phase_trees) {
      const leafProbs = evalSerializedTree(tree, xp);
      for (let c = 0; c < nClasses; c++) probSum[c] += leafProbs[c];
    }
    const probMap = {};
    let bestCls = cf.phase_classes[0], bestP = -1;
    cf.phase_classes.forEach((cls, i) => {
      const p = probSum[i] / cf.phase_trees.length;
      probMap[cls] = Number(p.toFixed(4));
      if (p > bestP) { bestP = p; bestCls = cls; }
    });

    const evalYsAtTemp = (tVal) => {
      const xy = buildVec(cf.ys_features, tVal);
      const preds = cf.ys_trees.map((tree) => evalSerializedTree(tree, xy));
      const mean = preds.reduce((a, b) => a + b, 0) / preds.length;
      return {
        mean,
        p15: quantile(preds, 0.15),
        p85: quantile(preds, 0.85),
      };
    };

    const curYs = evalYsAtTemp(tempC);
    const rho = desc["Densidad Teórica ROM (g/cm³)"];
    const tmK = desc["Temp. Fusión Teórica Tm (K)"];
    const curveTemps = [-196, -100, 25, 200, 400, 600, 800, 1000, 1200, 1400];
    const thermalCurve = curveTemps.map((tPt) => {
      const rPt = evalYsAtTemp(tPt);
      return {
        temp_c: tPt,
        homologous_t: Number(Math.max(0, (tPt + 273.15) / tmK).toFixed(3)),
        ys_pred_mpa: Number(rPt.mean.toFixed(1)),
        ys_p15_mpa: Number(rPt.p15.toFixed(1)),
        ys_p85_mpa: Number(rPt.p85.toFixed(1)),
      };
    });

    // Buscar 5 vecinos experimentales por similitud coseno
    const seenFormulas = new Set();
    const scored = [];
    for (const r of BUNDLE.records) {
      if (seenFormulas.has(r.formula)) continue;
      let rRaw;
      try { rRaw = parseFormulaJS(r.formula); } catch { continue; }
      const rTot = Object.values(rRaw).reduce((a, b) => a + b, 0);
      let dot = 0, na = 0, nb = 0;
      const allKeys = new Set([...Object.keys(norm), ...Object.keys(rRaw)]);
      for (const el of allKeys) {
        const ca = norm[el] || 0;
        const cb = (rRaw[el] || 0) / rTot;
        dot += ca * cb;
        na += ca * ca;
        nb += cb * cb;
      }
      const sim = dot / Math.max(1e-12, Math.sqrt(na * nb));
      seenFormulas.add(r.formula);
      scored.push({ sim, r });
    }
    scored.sort((a, b) => b.sim - a.sim);
    const neighbors = scored.slice(0, 5).map(({ sim, r }) => ({
      formula: r.formula,
      similarity_pct: Number((sim * 100).toFixed(1)),
      phase: r.phase,
      temp_c: r.temp_c,
      ys_mpa: r.ys,
      elong_pct: r.elong,
      doi: r.doi,
      year: r.year,
    }));

    const pretty = Object.entries(norm)
      .sort((a, b) => b[1] - a[1])
      .map(([el, c]) => `${el} ${(c * 100).toFixed(1)}%`)
      .join(" · ");

    return {
      formula_input: formula,
      pretty_composition: pretty,
      descriptors: desc,
      phase_prediction: {
        predicted_class: bestCls,
        probabilities: probMap,
        guo_vec_rule: desc["Fase Predicha (Regla VEC de Guo)"],
      },
      mechanical_prediction: {
        ys_mpa: Number(curYs.mean.toFixed(1)),
        ys_p15_mpa: Number(curYs.p15.toFixed(1)),
        ys_p85_mpa: Number(curYs.p85.toFixed(1)),
        specific_ys: Number((curYs.mean / rho).toFixed(1)),
      },
      thermal_curve: thermalCurve,
      nearest_experimental: neighbors,
    };
  }

  async function evaluateVirtualAlloy() {
    const formulaInput = document.getElementById("inputFormula").value.trim();
    const proc = document.getElementById("inputProc").value;
    const testMode = document.getElementById("inputTestMode").value;
    const tempC = parseFloat(document.getElementById("inputTempRange").value);
    const errEl = document.getElementById("formulaErrorMsg");

    try {
      const parsedRaw = parseFormulaJS(formulaInput);
      state.designerComp = parsedRaw;
      renderElementSliders();
      errEl.hidden = true;
    } catch (err) {
      errEl.textContent = err.message;
      errEl.hidden = false;
      return;
    }

    let result = null;
    if (state.pythonLive) {
      try {
        const resp = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            formula: formulaInput,
            processing_method: proc,
            test_temp_c: tempC,
            test_mode: testMode,
            include_thermal_curve: true,
          }),
        });
        const json = await resp.json();
        if (json.ok) result = json.result;
      } catch {
        // Si el servidor local se detuvo, continúa transparentemente con el motor autónomo
      }
    }

    if (!result) {
      result = predictOfflineBrowser(formulaInput, proc, tempC, testMode);
    }

    state.virtualPrediction = result;
    renderVirtualPredictionUI(result, tempC);
  }

  function renderVirtualPredictionUI(res, tempC) {
    const d = res.descriptors;
    const mp = res.mechanical_prediction;
    const pp = res.phase_prediction;

    document.getElementById("predFamilyBadge").textContent = `${d["Familia Metalúrgica"]} · ${d["Clase Entrópica"]}`;
    document.getElementById("predPrettyFormula").textContent = res.pretty_composition;
    document.getElementById("predZhangBadge").textContent = d["Zona de Zhang-Yang"];

    document.getElementById("predYsValue").textContent = `${Math.round(mp.ys_mpa)} MPa`;
    document.getElementById("predYsInterval").textContent =
      `Banda P15–P85 (${tempC} °C): ${Math.round(mp.ys_p15_mpa)} – ${Math.round(mp.ys_p85_mpa)} MPa`;
    document.getElementById("predSpecValue").textContent = `${mp.specific_ys} MPa·cm³/g`;
    document.getElementById("predDensityInfo").textContent =
      `ρ teórica ROM: ${d["Densidad Teórica ROM (g/cm³)"]} g/cm³ · E ≈ ${d["Módulo Young ROM (GPa)"]} GPa`;

    document.getElementById("predGuoHint").textContent = `Criterio VEC de Guo: ${phaseShort(pp.guo_vec_rule)}`;

    const colors = getThemeColors();
    const barsEl = document.getElementById("phaseProbBars");
    barsEl.innerHTML = [PHASE_BCC, PHASE_MULTI, PHASE_FCC]
      .map((cls) => {
        const pct = ((pp.probabilities[cls] || 0) * 100).toFixed(1);
        return `
          <div class="prob-row">
            <strong>${phaseShort(cls)}</strong>
            <div class="prob-track">
              <div class="prob-fill" style="width:${pct}%;background:${phaseColor(cls, colors)}"></div>
            </div>
            <span class="mono">${pct}%</span>
          </div>
        `;
      })
      .join("");

    const hrCards = [
      ["VEC Electrónico", d.VEC, d.VEC < 6.87 ? "Zona BCC (<6.87)" : d.VEC < 8 ? "Zona Dúplex" : "Zona FCC (≥8.0)"],
      ["Distorsión δ_r", `${d["Distorsión Reticular δ_r (%)"]}%`, d["Distorsión Reticular δ_r (%)"] <= 6.6 ? "≤ 6.6% (Estable SS)" : "> 6.6% (Riesgo Laves)"],
      ["Entalpía ΔH_mix", `${d["Entalpía de Mezcla ΔH_mix (kJ/mol)"]} kJ/mol`, "Modelo Miedema / Takeuchi"],
      ["Entropía ΔS_mix", `${d["Entropía de Mezcla (ΔS_mix / R)"]} R`, `${d["Entropía de Mezcla (J/mol·K)"]} J/mol·K`],
      ["Punto Fusión Tm", `${Math.round(d["Temp. Fusión Teórica Tm (°C)"])} °C`, `${Math.round(d["Temp. Fusión Teórica Tm (K)"])} K`],
      ["Temp. Homóloga", d["Temperatura Homóloga (T/Tm)"], d["Temperatura Homóloga (T/Tm)"] > 0.45 ? "Régimen difusivo" : "Régimen atérmico/frío"],
      ["Parámetro Ω", d["Parámetro Termodinámico Ω"], d["Parámetro Termodinámico Ω"] >= 1.1 ? "Ω ≥ 1.1 (Favorece SS)" : "Ω < 1.1"],
      ["Electroneg. Δχ", d["Diferencia Electronegatividad Δχ"], `χ media = ${d["Electronegatividad Promedio (χ)"]}`],
    ];
    document.getElementById("hrDescriptorsGrid").innerHTML = hrCards
      .map(([title, val, sub]) => `<div class="hr-mini-card"><small>${title}</small><strong>${val}</strong><span>${sub}</span></div>`)
      .join("");

    renderVirtualCurveCanvas(res.thermal_curve, tempC, pp.predicted_class);

    // Vecinos experimentales
    document.querySelector("#neighborsTable tbody").innerHTML = res.nearest_experimental
      .map(
        (n) => `
        <tr>
          <td class="mono"><strong>${n.formula}</strong></td>
          <td class="mono">${n.similarity_pct}%</td>
          <td><span class="phase-tag ${phaseTagClass(n.phase)}">${phaseShort(n.phase)}</span></td>
          <td class="mono">${fmtNum(n.temp_c, 0)}</td>
          <td class="mono"><strong>${fmtNum(n.ys_mpa, 0)}</strong></td>
          <td class="mono">${fmtNum(n.elong_pct, 1)}</td>
          <td><a href="https://doi.org/${n.doi}" target="_blank" rel="noopener noreferrer" class="btn-ghost small">DOI (${n.year}) ↗</a></td>
        </tr>`
      )
      .join("");
  }

  function renderVirtualCurveCanvas(curve, activeTempC, predPhase) {
    const setup = prepareCanvas("canvasVirtualCurve");
    if (!setup || !curve || !curve.length) return;
    const { ctx, w, h } = setup;
    const colors = getThemeColors();
    const pad = { top: 16, right: 20, bottom: 38, left: 54 };

    const yMax = Math.max(1200, Math.ceil(Math.max(...curve.map((c) => c.ys_p85_mpa)) / 200) * 200);
    const { sx, sy, plotW, plotH } = drawAxes(
      ctx, w, h, pad, -210, 1450, 0, yMax, "Temperatura (°C)", "σ̂_y (MPa)", colors, 6, 4
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, pad.top, plotW, plotH);
    ctx.clip();

    const mainCol = phaseColor(predPhase, colors);

    // Banda sombreada P15 - P85
    ctx.beginPath();
    curve.forEach((pt, idx) => {
      if (idx === 0) ctx.moveTo(sx(pt.temp_c), sy(pt.ys_p85_mpa));
      else ctx.lineTo(sx(pt.temp_c), sy(pt.ys_p85_mpa));
    });
    for (let i = curve.length - 1; i >= 0; i--) {
      ctx.lineTo(sx(curve[i].temp_c), sy(curve[i].ys_p15_mpa));
    }
    ctx.closePath();
    ctx.fillStyle = mainCol;
    ctx.globalAlpha = 0.17;
    ctx.fill();
    ctx.globalAlpha = 1;

    // Curva central
    ctx.strokeStyle = mainCol;
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    curve.forEach((pt, idx) => {
      if (idx === 0) ctx.moveTo(sx(pt.temp_c), sy(pt.ys_pred_mpa));
      else ctx.lineTo(sx(pt.temp_c), sy(pt.ys_pred_mpa));
    });
    ctx.stroke();

    // Marcador de temperatura seleccionada
    const xAct = sx(activeTempC);
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = colors.gold;
    ctx.beginPath();
    ctx.moveTo(xAct, pad.top);
    ctx.lineTo(xAct, pad.top + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.restore();
  }

  // =========================================================================
  // PESTAÑA 05: VALIDACIÓN MACHINE LEARNING (GROUPKFOLD)
  // =========================================================================
  function renderTabML() {
    const ph = BUNDLE.ml_evaluation.phase_classification;
    const ys = BUNDLE.ml_evaluation.ys_regression;

    document.getElementById("mlBenchmarkPills").innerHTML = `
      <div class="insp-stat"><small>Fase (Regla Guo vs ML GroupKFold)</small><strong>${(ph.guo_rule_3class_accuracy * 100).toFixed(1)}% → ${(ph.extratrees_groupkfold_accuracy * 100).toFixed(1)}%</strong></div>
      <div class="insp-stat"><small>Fase (CV Estratificada)</small><strong>${(ph.extratrees_stratified_kfold_accuracy * 100).toFixed(1)}%</strong></div>
      <div class="insp-stat"><small>YS GroupKFold (Fórmulas Inéditas)</small><strong>R² = ${ys.extratrees_groupkfold.r2} (MAE ${ys.extratrees_groupkfold.mae_mpa} MPa)</strong></div>
      <div class="insp-stat"><small>YS KFold Estándar</small><strong>R² = ${ys.extratrees_standard_kfold.r2} (MAE ${ys.extratrees_standard_kfold.mae_mpa} MPa)</strong></div>
    `;

    renderParityCanvas(ys.oof_predictions_sample);
    renderImportanceCanvas();
  }

  function renderParityCanvas(oofList) {
    const setup = prepareCanvas("canvasParity");
    if (!setup) return;
    const { ctx, w, h } = setup;
    const colors = getThemeColors();
    const pad = { top: 20, right: 22, bottom: 42, left: 56 };
    const { sx, sy, plotW, plotH } = drawAxes(
      ctx, w, h, pad, 0, 3500, 0, 3500,
      "Límite Elástico Experimental σ_y (MPa)", "Predicción Fuera de Muestra GroupKFold (MPa)", colors
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, pad.top, plotW, plotH);
    ctx.clip();

    // Diagonal identidad y = x
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = colors.gold;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(sx(0), sy(0));
    ctx.lineTo(sx(3500), sy(3500));
    ctx.stroke();
    ctx.setLineDash([]);

    const hits = [];
    for (const item of oofList) {
      const px = sx(item.actual_ys);
      const py = sy(item.pred_ys);
      ctx.beginPath();
      ctx.arc(px, py, 3.7, 0, Math.PI * 2);
      ctx.fillStyle = phaseColor(item.phase, colors);
      ctx.globalAlpha = 0.68;
      ctx.fill();
      hits.push({
        x: px,
        y: py,
        record: null,
        html: `
          <div class="mono" style="font-weight:700;color:#38bdf8">${item.formula}</div>
          <div><strong>Temp:</strong> ${item.temp_c} °C · <strong>Fase:</strong> ${phaseShort(item.phase)}</div>
          <div><strong>Experimental:</strong> ${item.actual_ys} MPa</div>
          <div><strong>Predicho (GroupKFold):</strong> ${item.pred_ys} MPa</div>
        `,
      });
    }
    ctx.restore();
    state.hitPoints.set("canvasParity", hits);
  }

  function renderImportanceCanvas() {
    const setup = prepareCanvas("canvasImportance");
    if (!setup) return;
    const { ctx, w, h } = setup;
    const colors = getThemeColors();
    const items =
      state.impTarget === "ys"
        ? BUNDLE.ml_evaluation.ys_regression.top_features.slice(0, 10)
        : BUNDLE.ml_evaluation.phase_classification.top_features.slice(0, 10);

    const pad = { top: 18, right: 48, bottom: 26, left: 215 };
    const plotW = w - pad.left - pad.right;
    const plotH = h - pad.top - pad.bottom;
    const maxVal = Math.max(...items.map((x) => x.importance)) * 1.12;
    const rowH = plotH / items.length;

    ctx.font = "600 11px 'Inter', sans-serif";
    items.forEach((it, idx) => {
      const y = pad.top + idx * rowH + 4;
      const bh = Math.max(10, rowH - 9);
      const bw = (it.importance / maxVal) * plotW;

      ctx.fillStyle = colors.text;
      ctx.textAlign = "right";
      ctx.fillText(it.feature, pad.left - 10, y + bh / 2 + 4);

      ctx.fillStyle = idx === 0 ? colors.gold : state.impTarget === "ys" ? colors.bcc : colors.fcc;
      ctx.globalAlpha = 0.85;
      ctx.beginPath();
      ctx.roundRect(pad.left, y, bw, bh, 4);
      ctx.fill();
      ctx.globalAlpha = 1;

      ctx.fillStyle = colors.axis;
      ctx.font = "11px 'JetBrains Mono', monospace";
      ctx.textAlign = "left";
      ctx.fillText(`${(it.importance * 100).toFixed(1)}%`, pad.left + bw + 6, y + bh / 2 + 4);
      ctx.font = "600 11px 'Inter', sans-serif";
    });
  }

  // --- Orquestador General de Renderizado ---
  function refreshActiveView() {
    const filtered = getFilteredRecords();
    if (state.activeTab === "tab-ashby") renderTabAshby(filtered);
    else if (state.activeTab === "tab-hume") renderTabHume(filtered);
    else if (state.activeTab === "tab-pareto") renderTabPareto(filtered);
    else if (state.activeTab === "tab-designer") {
      if (state.virtualPrediction) {
        renderVirtualPredictionUI(
          state.virtualPrediction,
          parseFloat(document.getElementById("inputTempRange").value)
        );
      } else {
        evaluateVirtualAlloy();
      }
    } else if (state.activeTab === "tab-ml") {
      renderTabML();
    }
  }

  async function probePythonEngine() {
    const badge = document.getElementById("engineStatusBadge");
    const txt = document.getElementById("engineStatusText");
    if (window.location.protocol.startsWith("http")) {
      try {
        const resp = await fetch("/api/health", { cache: "no-store" });
        if (resp.ok) {
          const data = await resp.json();
          if (data.status === "ok") {
            state.pythonLive = true;
            badge.classList.add("live");
            txt.textContent = `Motor Python Activo (Py ${data.python_version} · 200 árboles)`;
            return;
          }
        }
      } catch {
        // Modo estático
      }
    }
    state.pythonLive = false;
    badge.classList.remove("live");
    txt.textContent = "Motor Autónomo Integrado (Offline Ready)";
  }

  // --- Inicialización y Eventos ---
  function initEvents() {
    // Pestañas
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.getAttribute("data-tab");
        state.activeTab = target;
        document.querySelectorAll(".tab-btn").forEach((b) => {
          b.classList.toggle("active", b === btn);
          b.setAttribute("aria-selected", b === btn ? "true" : "false");
        });
        document.querySelectorAll(".tab-panel").forEach((panel) => {
          const show = panel.id === target;
          panel.hidden = !show;
          panel.classList.toggle("active", show);
        });
        document.getElementById("globalFilterBar").hidden =
          target === "tab-designer" || target === "tab-ml";
        refreshActiveView();
      });
    });

    // Tema claro / oscuro
    document.getElementById("themeToggleBtn").addEventListener("click", () => {
      state.theme = state.theme === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", state.theme);
      document.getElementById("themeToggleLabel").textContent =
        state.theme === "dark" ? "Modo Claro" : "Modo Oscuro";
      refreshActiveView();
    });

    // Filtros globales
    const bindFilter = (id, key) => {
      document.getElementById(id).addEventListener("input", (e) => {
        state.filters[key] = e.target.value;
        refreshActiveView();
      });
    };
    bindFilter("filterPhase", "phase");
    bindFilter("filterFamily", "family");
    bindFilter("filterRegime", "regime");
    bindFilter("filterTest", "test");
    bindFilter("filterSearch", "search");

    document.getElementById("resetFiltersBtn").addEventListener("click", () => {
      state.filters = { phase: "ALL", family: "ALL", regime: "ALL", test: "ALL", search: "" };
      document.getElementById("filterPhase").value = "ALL";
      document.getElementById("filterFamily").value = "ALL";
      document.getElementById("filterRegime").value = "ALL";
      document.getElementById("filterTest").value = "ALL";
      document.getElementById("filterSearch").value = "";
      refreshActiveView();
    });

    // Controles Ashby y Térmico
    document.getElementById("toggleRefAlloys").addEventListener("change", (e) => {
      state.showRefAlloys = e.target.checked;
      refreshActiveView();
    });
    document.getElementById("toggleIsoLines").addEventListener("change", (e) => {
      state.showIsoLines = e.target.checked;
      refreshActiveView();
    });
    document.querySelectorAll("[data-thermal-axis]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.thermalAxis = btn.getAttribute("data-thermal-axis");
        document.querySelectorAll("[data-thermal-axis]").forEach((b) => b.classList.toggle("active", b === btn));
        refreshActiveView();
      });
    });

    // Acciones del Inspector
    document.getElementById("btnAddToRadar").addEventListener("click", () => {
      if (state.selectedRecord) {
        addRecordToRadar(state.selectedRecord);
        document.querySelector('.tab-btn[data-tab="tab-pareto"]').click();
      }
    });
    document.getElementById("btnLoadInDesigner").addEventListener("click", () => {
      if (state.selectedRecord) {
        document.getElementById("inputFormula").value = state.selectedRecord.formula;
        if (state.selectedRecord.temp_c !== null) {
          const tClamped = Math.max(-196, Math.min(1400, Math.round(state.selectedRecord.temp_c)));
          document.getElementById("inputTempRange").value = tClamped;
          document.getElementById("inputTempLabel").textContent = `${tClamped} °C`;
        }
        document.querySelector('.tab-btn[data-tab="tab-designer"]').click();
        evaluateVirtualAlloy();
      }
    });

    // Controles Pareto y Catálogo
    document.querySelectorAll("[data-pareto-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.paretoMode = btn.getAttribute("data-pareto-mode");
        document.querySelectorAll("[data-pareto-mode]").forEach((b) => b.classList.toggle("active", b === btn));
        refreshActiveView();
      });
    });
    document.getElementById("resetRadarBtn").addEventListener("click", () => {
      initDefaultRadarArchetypes();
      renderRadarComparator();
    });
    document.getElementById("onlyParetoCheck").addEventListener("change", (e) => {
      state.onlyParetoCatalog = e.target.checked;
      refreshActiveView();
    });
    document.getElementById("exportCsvBtn").addEventListener("click", exportFilteredCsv);

    document.querySelectorAll("#catalogTable thead th[data-sort]").forEach((th) => {
      th.addEventListener("click", () => {
        const k = th.getAttribute("data-sort");
        if (state.catalogSort.key === k) {
          state.catalogSort.dir = state.catalogSort.dir === "desc" ? "asc" : "desc";
        } else {
          state.catalogSort = { key: k, dir: "desc" };
        }
        refreshActiveView();
      });
    });

    // Diseñador Virtual
    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.getElementById("inputFormula").value = btn.getAttribute("data-preset");
        document.getElementById("inputProc").value = btn.getAttribute("data-proc");
        document.getElementById("inputTestMode").value = btn.getAttribute("data-test");
        const t = btn.getAttribute("data-temp");
        document.getElementById("inputTempRange").value = t;
        document.getElementById("inputTempLabel").textContent = `${t} °C`;
        evaluateVirtualAlloy();
      });
    });

    document.getElementById("equiatomicBtn").addEventListener("click", () => {
      Object.keys(state.designerComp).forEach((el) => {
        state.designerComp[el] = 1.0;
      });
      syncFormulaFromSlidersAndPredict();
    });

    document.getElementById("virtualForm").addEventListener("submit", (e) => {
      e.preventDefault();
      evaluateVirtualAlloy();
    });
    document.getElementById("inputProc").addEventListener("change", evaluateVirtualAlloy);
    document.getElementById("inputTestMode").addEventListener("change", evaluateVirtualAlloy);
    document.getElementById("inputTempRange").addEventListener("input", (e) => {
      document.getElementById("inputTempLabel").textContent = `${e.target.value} °C`;
      evaluateVirtualAlloy();
    });

    // Pestaña ML
    document.querySelectorAll("[data-imp-target]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.impTarget = btn.getAttribute("data-imp-target");
        document.querySelectorAll("[data-imp-target]").forEach((b) => b.classList.toggle("active", b === btn));
        renderImportanceCanvas();
      });
    });

    // Interactividad de puntero en lienzos
    ["canvasAshby", "canvasThermal", "canvasZhang", "canvasPareto", "canvasParity"].forEach(
      attachCanvasInteractivity
    );

    window.addEventListener("resize", () => {
      window.requestAnimationFrame(refreshActiveView);
    });
  }

  async function bootstrap() {
    initDefaultRadarArchetypes();
    buildPeriodicTable();
    renderElementSliders();
    initEvents();
    await probePythonEngine();
    refreshActiveView();
  }

  bootstrap();
})();
