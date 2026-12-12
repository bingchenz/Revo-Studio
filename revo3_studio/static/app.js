/* Revo3 Studio v0.3.2 — 零依赖交互前端（完整可视化分析 · 实时录数 · 触觉标定采数） */
(() => {
  "use strict";

  const FINGERS = ["thumb", "index", "middle", "ring", "little"];
  const FINGER_CN = { thumb: "拇指", index: "食指", middle: "中指", ring: "无名指", little: "小指" };
  const SHAPE_CN = { cylinder: "圆柱体", hex_prism: "六棱柱", capsule: "胶囊", cube: "立方体", ball: "球体" };
  const FINGER_SPLITS = [0, 31, 52, 73, 94, 115];
  const FINGER_COLORS = {
    thumb: "#f43f5e",
    index: "#38bdf8",
    middle: "#10b981",
    ring: "#f59e0b",
    little: "#a855f7",
  };
  const GROUP_COLORS = ["#f43f5e", "#38bdf8", "#10b981", "#f59e0b", "#a855f7"];

  const SCOPE_GROUPS = [
    {
      id: "group:mcp5",
      label: "五指 MCP 同屏对比",
      joints: [
        "right_thumb_MCP_joint",
        "right_index_MCP_joint",
        "right_middle_MCP_joint",
        "right_ring_MCP_joint",
        "right_little_MCP_joint",
      ],
      shortNames: ["拇MCP", "食MCP", "中MCP", "无MCP", "小MCP"],
    },
    {
      id: "group:thumb5",
      label: "拇指全 5 关节同屏",
      joints: [
        "right_thumb_CMP_joint",
        "right_thumb_CMC_joint",
        "right_thumb_MCP_joint",
        "right_thumb_PIP_joint",
        "right_thumb_DIP_joint",
      ],
      shortNames: ["CMP", "CMC", "MCP", "PIP", "DIP"],
    },
    {
      id: "group:pip4",
      label: "四指 PIP 同屏对比",
      joints: [
        "right_index_PIP_joint",
        "right_middle_PIP_joint",
        "right_ring_PIP_joint",
        "right_little_PIP_joint",
      ],
      shortNames: ["食PIP", "中PIP", "无PIP", "小PIP"],
    },
    {
      id: "group:mpr4",
      label: "四指侧摆 MPR 同屏",
      joints: [
        "right_index_MPR_joint",
        "right_middle_MPR_joint",
        "right_ring_MPR_joint",
        "right_little_MPR_joint",
      ],
      shortNames: ["食MPR", "中MPR", "无MPR", "小MPR"],
    },
  ];

  // True right-handed orbit camera presets (yaw around Z, pitch elevation in X1-Z1 plane)
  const CAM_PRESETS = {
    reset: { yaw: -2.42, pitch: 0.36, zoom: 1.08 },
    front: { yaw: Math.PI, pitch: 0.18, zoom: 1.12 },
    side: { yaw: Math.PI * 0.5, pitch: 0.10, zoom: 1.12 },
    top: { yaw: Math.PI, pitch: 1.30, zoom: 1.18 },
  };

  let META = null;
  let TRIALS = [];
  let ACTIVE_TRIAL = null;
  let ACTIVE_FRAME_IDX = 0;
  let ACTIVE_FRAME_DATA = null;
  let PLAYING = false;
  let PLAY_TIMER = null;
  let LIVE_PAUSED = false;
  let LIVE_WS = null;
  let LAST_LIVE_FRAME = null;
  let LAST_CALIB_DATA = null;
  let CALIB_STATUS = null;
  let SHOW_VIDEO_MODE = false;
  let REVOLAB_STATUS = null;
  let ACTIVE_BRIDGE_JOB_ID = null;
  let BRIDGE_POLL_TIMER = null;

  let SCOPE_SELECTION = "group:mcp5"; // "group:..." or "joint:<idx>"
  let SCOPE_SERIES_CACHE = new Map(); // jointIdx -> series json (cleared on trial change)
  let SCOPE_HOVER_X = null;
  let SCOPE_DRAG = { active: false, startT: 0, curT: 0 };

  let REPLAY_DECK_MODE = "split"; // "split" | "bars" | "scopes"
  let BAR_FINGER_FILTER = "all";  // "all" | "thumb" | "index" | "middle" | "ring" | "little"
  let BAR_DISPLAY_MODE = "delta"; // "delta" | "raw" | "bits" | "xor"
  let BAR_SCALE_MODE = "600";     // "600" | "1200" | "auto"
  let CALIB_VIEW_MODE = "capture"; // "capture" | "analysis"
  let HOVERED_TAXEL = null;       // { finger, officialId } shared between 2D tactile map & 115-bar chart
  let REPLAY_BAR_HITBOXES = [];
  let REPLAY_FINGER_LBL_BOXES = [];

  let LAST_REC_TRIAL_ID = null;
  let LAST_SLICE_SUMMARY_PATH = "";
  let CALIB_CAD_HITBOXES = [];

  const autoLatch = { armed: true, holdStartMs: 0, busy: false, lastCaptureMs: 0, lastCaptureMsg: "", lastCommittedPulseSeq: 0 };
  const camLive = { ...CAM_PRESETS.reset, dragging: false, lx: 0, ly: 0 };
  const camReplay = { ...CAM_PRESETS.reset, dragging: false, lx: 0, ly: 0 };

  const $ = (id) => document.getElementById(id);

  function playBeep(freq = 880, durMs = 90) {
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      const ctx = new AC();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.value = freq;
      gain.gain.value = 0.08;
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + durMs / 1000);
      setTimeout(() => ctx.close().catch(() => {}), durMs + 80);
    } catch (_) {}
  }

  function _escapeHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function _inlineMd(text) {
    let s = _escapeHtml(text);
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    return s;
  }

  function renderMarkdownSafe(md) {
    const lines = String(md || "").replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let inCode = false;
    let codeBuf = [];
    let inUl = false;
    let inOl = false;
    let tableRows = [];

    const flushLists = () => {
      if (inUl) { out.push("</ul>"); inUl = false; }
      if (inOl) { out.push("</ol>"); inOl = false; }
    };
    const flushTable = () => {
      if (!tableRows.length) return;
      const parseCells = (row) => row.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      const hdr = parseCells(tableRows[0]);
      const bodyStart = (tableRows.length > 1 && /^[\s|:-]+$/.test(tableRows[1])) ? 2 : 1;
      let html = "<table><thead><tr>" + hdr.map((c) => `<th>${_inlineMd(c)}</th>`).join("") + "</tr></thead><tbody>";
      for (let i = bodyStart; i < tableRows.length; i++) {
        const cells = parseCells(tableRows[i]);
        html += "<tr>" + cells.map((c) => `<td>${_inlineMd(c)}</td>`).join("") + "</tr>";
      }
      html += "</tbody></table>";
      out.push(html);
      tableRows = [];
    };

    for (const raw of lines) {
      if (raw.trim().startsWith("```")) {
        flushLists(); flushTable();
        if (inCode) {
          out.push(`<pre><code>${_escapeHtml(codeBuf.join("\n"))}</code></pre>`);
          codeBuf = []; inCode = false;
        } else {
          inCode = true;
        }
        continue;
      }
      if (inCode) { codeBuf.push(raw); continue; }
      const t = raw.trim();
      if (t.startsWith("|") && t.endsWith("|")) {
        flushLists();
        tableRows.push(t);
        continue;
      }
      flushTable();
      if (!t) { flushLists(); continue; }
      if (/^---+$/.test(t)) { flushLists(); out.push("<hr/>"); continue; }
      const hm = t.match(/^(#{1,4})\s+(.+)$/);
      if (hm) {
        flushLists();
        const lvl = hm[1].length;
        out.push(`<h${lvl}>${_inlineMd(hm[2])}</h${lvl}>`);
        continue;
      }
      if (t.startsWith(">")) {
        flushLists();
        const body = t.replace(/^>\s?/, "").replace(/^\[!(TIP|NOTE|IMPORTANT|WARNING)\]\s*/i, "");
        if (body) out.push(`<blockquote>${_inlineMd(body)}</blockquote>`);
        continue;
      }
      const ulm = t.match(/^[-*]\s+(.+)$/);
      if (ulm) {
        if (inOl) { out.push("</ol>"); inOl = false; }
        if (!inUl) { out.push("<ul>"); inUl = true; }
        out.push(`<li>${_inlineMd(ulm[1])}</li>`);
        continue;
      }
      const olm = t.match(/^\d+\.\s+(.+)$/);
      if (olm) {
        if (inUl) { out.push("</ul>"); inUl = false; }
        if (!inOl) { out.push("<ol>"); inOl = true; }
        out.push(`<li>${_inlineMd(olm[1])}</li>`);
        continue;
      }
      flushLists();
      out.push(`<p>${_inlineMd(t)}</p>`);
    }
    flushLists(); flushTable();
    if (inCode) out.push(`<pre><code>${_escapeHtml(codeBuf.join("\n"))}</code></pre>`);
    return out.join("\n");
  }

  function openModalText(title, bodyText) {
    const panel = $("studio-modal-panel");
    if (panel) panel.classList.remove("wide-modal");
    $("modal-title").textContent = title;
    $("modal-body").className = "modal-body mono";
    $("modal-body").textContent = bodyText;
    $("studio-modal").classList.add("open");
  }

  function openModalMarkdown(title, mdText) {
    const panel = $("studio-modal-panel");
    if (panel) panel.classList.add("wide-modal");
    $("modal-title").textContent = title;
    $("modal-body").className = "modal-body md-view";
    $("modal-body").innerHTML = renderMarkdownSafe(mdText);
    $("studio-modal").classList.add("open");
  }

  function openModalImage(title, imgUrl, caption = "") {
    const panel = $("studio-modal-panel");
    if (panel) panel.classList.add("wide-modal");
    $("modal-title").textContent = title;
    $("modal-body").className = "modal-body mono";
    $("modal-body").innerHTML =
      `<img class="modal-img" src="${imgUrl}" alt="${title}" />` +
      (caption ? `<div class="hint-line" style="margin-top:8px;">${caption}</div>` : "");
    $("studio-modal").classList.add("open");
  }

  function closeModal() {
    $("studio-modal").classList.remove("open");
  }

  function applyCamPreset(cam, presetKey, redrawFn) {
    const p = CAM_PRESETS[presetKey] || CAM_PRESETS.reset;
    cam.yaw = p.yaw;
    cam.pitch = p.pitch;
    cam.zoom = p.zoom;
    if (redrawFn) redrawFn();
  }

  // ---------- HiDPI 画布适配 ----------
  function fitCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(10, Math.floor(rect.width));
    const h = Math.max(10, Math.floor(rect.height));
    if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
      canvas.width = Math.floor(w * dpr);
      canvas.height = Math.floor(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function bindOrbit(canvas, cam, redrawFn) {
    canvas.addEventListener("mousedown", (e) => {
      cam.dragging = true;
      cam.lx = e.clientX;
      cam.ly = e.clientY;
    });
    window.addEventListener("mouseup", () => {
      cam.dragging = false;
    });
    window.addEventListener("mousemove", (e) => {
      if (!cam.dragging) return;
      cam.yaw += (e.clientX - cam.lx) * 0.0085;
      cam.pitch = Math.max(-1.42, Math.min(1.42, cam.pitch + (e.clientY - cam.ly) * 0.0085));
      cam.lx = e.clientX;
      cam.ly = e.clientY;
      redrawFn();
    });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      cam.zoom = Math.max(0.45, Math.min(2.6, cam.zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
      redrawFn();
    }, { passive: false });
  }

  // ---------- 3D 完整交互场景渲染（修复真正仰俯角投影：正视/侧视/俯视精准对齐） ----------
  function renderHand3D(canvas, cam, fk, fkTarget, touchBits, opts = {}) {
    if (!canvas || !fk) return;
    const {
      showTarget = false,
      fkSim = null,
      simBits = null,
      simObject = null,
      showObject = true,
      showSimHand = true,
    } = opts;

    const { ctx, w, h } = fitCanvas(canvas);
    ctx.fillStyle = "#0c0f14";
    ctx.fillRect(0, 0, w, h);

    const center = simObject
      ? [simObject.center_mm[0] * 0.65 + 22, simObject.center_mm[1] * 0.5, simObject.center_mm[2] * 0.72 + 22]
      : [52, 0, 102];
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const scale = Math.min(w, h) * 0.0038 * cam.zoom;

    function proj(pt) {
      const x0 = pt[0] - center[0];
      const y0 = pt[1] - center[1];
      const z0 = pt[2] - center[2];
      // 1. Yaw around Z
      const x1 = x0 * cy - y0 * sy;
      const y1 = x0 * sy + y0 * cy;
      const z1 = z0;
      // 2. True elevation pitch in (x1, z1) viewing plane (camera looks from -x2 toward +x2)
      const x2 = x1 * cp - z1 * sp;
      const y2 = y1;
      const z2 = x1 * sp + z1 * cp;
      const depth = 460 + x2;
      const persp = 460 / Math.max(depth, 80);
      return {
        x: w * 0.5 + y2 * scale * persp,
        y: h * 0.52 - z2 * scale * persp,
        depth,
      };
    }

    // 1. Reference ground grid
    ctx.strokeStyle = "rgba(255,255,255,0.045)";
    ctx.lineWidth = 1;
    for (let g = -60; g <= 140; g += 25) {
      const a = proj([g, -85, 0]), b = proj([g, 85, 0]);
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    }
    for (let g = -75; g <= 75; g += 25) {
      const a = proj([-60, g, 0]), b = proj([140, g, 0]);
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    }

    // Coordinate axes
    const o = proj([0, 0, 0]);
    [[30, 0, 0, "#ef4444", "X掌"], [0, 30, 0, "#10b981", "Y拇"], [0, 0, 30, "#3b82f6", "Z尖"]].forEach(([ax, ay, az, col, lbl]) => {
      const p = proj([ax, ay, az]);
      ctx.strokeStyle = col; ctx.lineWidth = 1.3;
      ctx.beginPath(); ctx.moveTo(o.x, o.y); ctx.lineTo(p.x, p.y); ctx.stroke();
      ctx.fillStyle = col; ctx.font = "10px monospace"; ctx.fillText(lbl, p.x + 3, p.y);
    });

    // 2. Palm base polygon
    if (fk.chains_mm) {
      const palmPts = [];
      for (const f of FINGERS) {
        const ch = fk.chains_mm[f];
        if (ch && ch.length >= 2) palmPts.push(ch[1]);
      }
      if (palmPts.length >= 4) {
        const poly = [[0, 0, 12], ...palmPts].map(proj);
        ctx.save();
        ctx.fillStyle = simObject && simObject.palm_contact ? "rgba(239, 68, 68, 0.24)" : "rgba(56, 189, 248, 0.08)";
        ctx.strokeStyle = simObject && simObject.palm_contact ? "rgba(239, 68, 68, 0.65)" : "rgba(148, 163, 184, 0.22)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        poly.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }
    }

    // 3. World vertical axis & safety ring
    if (showObject && simObject && simObject.world_z && simObject.boundary_center_mm) {
      const bc = simObject.boundary_center_mm;
      const wz = simObject.world_z;
      const pBot = proj([bc[0] - wz[0] * 46, bc[1] - wz[1] * 46, bc[2] - wz[2] * 46]);
      const pTop = proj([bc[0] + wz[0] * 56, bc[1] + wz[1] * 56, bc[2] + wz[2] * 56]);
      ctx.save();
      ctx.strokeStyle = "rgba(250, 204, 21, 0.45)";
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(pBot.x, pBot.y); ctx.lineTo(pTop.x, pTop.y); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "rgba(250, 204, 21, 0.85)";
      ctx.font = "10px monospace";
      ctx.fillText("世界Z↑", pTop.x + 4, pTop.y + 3);

      const ref = Math.abs(wz[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
      const u1 = [wz[1] * ref[2] - wz[2] * ref[1], wz[2] * ref[0] - wz[0] * ref[2], wz[0] * ref[1] - wz[1] * ref[0]];
      const u1n = Math.hypot(u1[0], u1[1], u1[2]) || 1;
      u1[0] /= u1n; u1[1] /= u1n; u1[2] /= u1n;
      const u2 = [wz[1] * u1[2] - wz[2] * u1[1], wz[2] * u1[0] - wz[0] * u1[2], wz[0] * u1[1] - wz[1] * u1[0]];
      ctx.strokeStyle = "rgba(16, 185, 129, 0.24)";
      ctx.beginPath();
      for (let s = 0; s <= 24; s++) {
        const ang = (s / 24) * Math.PI * 2;
        const pp = proj([
          bc[0] + (Math.cos(ang) * u1[0] + Math.sin(ang) * u2[0]) * 24,
          bc[1] + (Math.cos(ang) * u1[1] + Math.sin(ang) * u2[1]) * 24,
          bc[2] + (Math.cos(ang) * u1[2] + Math.sin(ang) * u2[2]) * 24,
        ]);
        if (s === 0) ctx.moveTo(pp.x, pp.y); else ctx.lineTo(pp.x, pp.y);
      }
      ctx.stroke();
      ctx.restore();
    }

    // 4. Interactive object mesh with red spin reference meridian
    if (showObject && simObject && simObject.center_mm && simObject.axis_x && simObject.axis_y && simObject.axis_z) {
      const c = simObject.center_mm;
      const ax = simObject.axis_x, ay = simObject.axis_y, az = simObject.axis_z;
      const r = simObject.radius_mm || 30;
      const hh = (simObject.height_mm || 60) * 0.5;
      const nSeg = simObject.shape === "hex_prism" ? 6 : (simObject.shape === "cube" ? 4 : 16);
      const phase0 = simObject.shape === "cube" ? Math.PI * 0.25 : 0;

      const localToHand = (lx, ly, lz) => [
        c[0] + lx * ax[0] + ly * ay[0] + lz * az[0],
        c[1] + lx * ax[1] + ly * ay[1] + lz * az[1],
        c[2] + lx * ax[2] + ly * ay[2] + lz * az[2],
      ];

      const topRing = [], botRing = [];
      for (let i = 0; i < nSeg; i++) {
        const th = phase0 + (i / nSeg) * Math.PI * 2;
        const cx = r * Math.cos(th), cy2 = r * Math.sin(th);
        topRing.push(proj(localToHand(cx, cy2, hh)));
        botRing.push(proj(localToHand(cx, cy2, -hh)));
      }

      const faces = [];
      const baseRgb = simObject.palm_contact ? "239, 68, 68" : "245, 158, 11";
      for (let i = 0; i < nSeg; i++) {
        const j = (i + 1) % nSeg;
        const quad = [botRing[i], botRing[j], topRing[j], topRing[i]];
        const depth = (quad[0].depth + quad[1].depth + quad[2].depth + quad[3].depth) * 0.25;
        const alpha = i === 0 ? 0.34 : (0.10 + 0.08 * Math.abs(Math.cos((i / nSeg) * Math.PI)));
        faces.push({
          pts: quad,
          depth,
          fill: i === 0 ? "rgba(244, 63, 94, 0.30)" : `rgba(${baseRgb}, ${alpha.toFixed(2)})`,
          stroke: i === 0 ? "rgba(244, 63, 94, 0.72)" : `rgba(${baseRgb}, 0.26)`,
        });
      }
      faces.push({
        pts: topRing,
        depth: topRing.reduce((a, p) => a + p.depth, 0) / nSeg,
        fill: `rgba(${baseRgb}, 0.20)`,
        stroke: `rgba(${baseRgb}, 0.55)`,
      });
      faces.push({
        pts: botRing,
        depth: botRing.reduce((a, p) => a + p.depth, 0) / nSeg,
        fill: `rgba(${baseRgb}, 0.12)`,
        stroke: `rgba(${baseRgb}, 0.35)`,
      });

      faces.sort((a, b) => b.depth - a.depth);
      ctx.save();
      faces.forEach((f) => {
        ctx.fillStyle = f.fill;
        ctx.strokeStyle = f.stroke;
        ctx.lineWidth = 0.9;
        ctx.beginPath();
        f.pts.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      });

      const pBotC = proj(localToHand(0, 0, -hh));
      const pTopC = proj(localToHand(0, 0, hh));
      const pTopMark = proj(localToHand(r, 0, hh));
      const pBotMark = proj(localToHand(r, 0, -hh));
      ctx.strokeStyle = "#f43f5e";
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.moveTo(pBotMark.x, pBotMark.y);
      ctx.lineTo(pTopMark.x, pTopMark.y);
      ctx.lineTo(pTopC.x, pTopC.y);
      ctx.stroke();

      ctx.strokeStyle = "rgba(255, 255, 255, 0.55)";
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.moveTo(pBotC.x, pBotC.y);
      ctx.lineTo(pTopC.x, pTopC.y);
      ctx.stroke();
      ctx.restore();
    }

    // 5. Hand skeletons & 115 taxels
    function drawSkeleton(skeletonFk, color, lineW, dashed) {
      if (!skeletonFk || !skeletonFk.chains_mm) return;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = lineW;
      if (dashed) ctx.setLineDash([4, 3]);
      for (const finger of FINGERS) {
        const pts = skeletonFk.chains_mm[finger];
        if (!pts || pts.length < 2) continue;
        ctx.beginPath();
        pts.forEach((pt, idx) => {
          const p = proj(pt);
          if (idx === 0) ctx.moveTo(p.x, p.y); else ctx.lineTo(p.x, p.y);
        });
        ctx.stroke();
        if (!dashed) {
          pts.forEach((pt, idx) => {
            const p = proj(pt);
            ctx.fillStyle = idx === pts.length - 1 ? FINGER_COLORS[finger] : "#cbd5e1";
            ctx.beginPath();
            ctx.arc(p.x, p.y, idx === pts.length - 1 ? 3.4 : 2.1, 0, Math.PI * 2);
            ctx.fill();
          });
        }
      }
      ctx.restore();
    }

    if (showTarget && fkTarget) drawSkeleton(fkTarget, "rgba(226, 232, 240, 0.30)", 1.3, true);
    if (showSimHand && fkSim) {
      drawSkeleton(fkSim, "#f97316", 2.0, false);
      if (fkSim.taxels_mm && simBits) {
        FINGERS.forEach((finger, fIdx) => {
          const tPts = fkSim.taxels_mm[finger];
          if (!tPts) return;
          const offset = FINGER_SPLITS[fIdx];
          tPts.forEach((pt, i) => {
            if (simBits[offset + i] > 0.5) {
              const p = proj(pt);
              ctx.fillStyle = "rgba(244, 63, 94, 0.88)";
              ctx.beginPath(); ctx.arc(p.x, p.y, 2.3, 0, Math.PI * 2); ctx.fill();
            }
          });
        });
      }
    }
    drawSkeleton(fk, "#38bdf8", 2.4, false);

    if (fk.taxels_mm) {
      FINGERS.forEach((finger, fIdx) => {
        const tPts = fk.taxels_mm[finger];
        if (!tPts) return;
        const offset = FINGER_SPLITS[fIdx];
        tPts.forEach((pt, i) => {
          const lit = touchBits && touchBits[offset + i] > 0.5;
          const p = proj(pt);
          ctx.fillStyle = lit ? "#10b981" : "rgba(148,163,184,0.20)";
          ctx.beginPath(); ctx.arc(p.x, p.y, lit ? 2.9 : 1.1, 0, Math.PI * 2); ctx.fill();
        });
      });
    }
  }

  // ---------- 五指触觉对比热图 ----------
  const tactileHitboxes = new WeakMap();

  function renderTactilePanel(canvas, raw115, bits115, mode = "hybrid", simBits115 = null) {
    if (!canvas || !META) return;
    const { ctx, w, h } = fitCanvas(canvas);
    ctx.fillStyle = "#11151d";
    ctx.fillRect(0, 0, w, h);

    const effectiveMode = (mode === "xor" && !simBits115) ? "hybrid" : mode;
    const colW = w / 5;
    const boxes = [];
    FINGERS.forEach((finger, fIdx) => {
      const fMeta = META.hardware.fingers[finger];
      const uv = fMeta.uv_mm;
      const offset = FINGER_SPLITS[fIdx];
      const x0 = fIdx * colW;

      if (fIdx > 0) {
        ctx.strokeStyle = "rgba(255,255,255,0.06)";
        ctx.beginPath(); ctx.moveTo(x0, 6); ctx.lineTo(x0, h - 6); ctx.stroke();
      }

      let realLit = 0, simLit = 0;
      for (let i = 0; i < uv.length; i++) {
        if (bits115 && bits115[offset + i] > 0.5) realLit++;
        if (simBits115 && simBits115[offset + i] > 0.5) simLit++;
      }
      ctx.textAlign = "center";
      ctx.fillStyle = FINGER_COLORS[finger];
      ctx.font = "600 10.5px Inter, sans-serif";
      ctx.fillText(FINGER_CN[finger], x0 + colW * 0.5, 13);
      ctx.fillStyle = "#9aa5b6";
      ctx.font = "9.5px monospace";
      const hdrTxt = effectiveMode === "xor" ? `实${realLit}/仿${simLit}` : (effectiveMode === "sim" ? `仿${simLit}/${uv.length}` : `${realLit}/${uv.length}`);
      ctx.fillText(hdrTxt, x0 + colW * 0.5, 25);
      ctx.textAlign = "left";

      let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
      uv.forEach(([u, v]) => {
        if (u < minU) minU = u; if (u > maxU) maxU = u;
        if (v < minV) minV = v; if (v > maxV) maxV = v;
      });
      const padX = 10, padTop = 32, padBot = effectiveMode === "xor" ? 20 : 10;
      const availW = Math.max(20, colW - padX * 2);
      const availH = Math.max(20, h - padTop - padBot);
      const sc = Math.min(availW / Math.max(maxU - minU, 1), availH / Math.max(maxV - minV, 1));
      const cx0 = x0 + colW * 0.5;
      const cy0 = padTop + availH * 0.5;
      const midU = (minU + maxU) * 0.5, midV = (minV + maxV) * 0.5;
      const rad = Math.max(3.3, Math.min(6.0, sc * 1.1));

      uv.forEach(([u, v], i) => {
        const px = cx0 + (u - midU) * sc;
        const py = cy0 - (v - midV) * sc;
        const rawVal = raw115 ? raw115[offset + i] : 0;
        const bitVal = bits115 ? bits115[offset + i] > 0.5 : false;
        const sBit = simBits115 ? simBits115[offset + i] > 0.5 : false;
        const norm = Math.min(1, Math.max(0, rawVal / 500));

        let fill = "#1b2230", stroke = "rgba(255,255,255,0.12)", lw = 0.8;
        if (effectiveMode === "xor") {
          if (bitVal && sBit) { fill = "#10b981"; stroke = "#6ee7b7"; lw = 1.4; }
          else if (sBit && !bitVal) { fill = "#ef4444"; stroke = "#fca5a5"; lw = 1.4; }
          else if (bitVal && !sBit) { fill = "#38bdf8"; stroke = "#bae6fd"; lw = 1.4; }
        } else if (effectiveMode === "sim") {
          fill = sBit ? "#f97316" : "#1b2230";
        } else if (effectiveMode === "binary") {
          fill = bitVal ? "#10b981" : "#1b2230";
        } else {
          if (norm > 0.02) {
            const r = Math.round(30 + norm * 220);
            const g = Math.round(60 + (norm < 0.5 ? norm * 2 * 160 : (1 - norm) * 2 * 160));
            const b = Math.round(140 * (1 - norm));
            fill = `rgb(${r},${g},${b})`;
          }
          if (effectiveMode === "hybrid" && bitVal) { stroke = "#10b981"; lw = 1.8; }
        }
        ctx.fillStyle = fill;
        ctx.beginPath(); ctx.arc(px, py, rad, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.stroke();
        const offId = fMeta.official_ids[i];
        if (canvas.id === "replay-tactile-canvas" && HOVERED_TAXEL && HOVERED_TAXEL.finger === finger && HOVERED_TAXEL.officialId === offId) {
          ctx.strokeStyle = "#facc15";
          ctx.lineWidth = 2.2;
          ctx.beginPath(); ctx.arc(px, py, rad + 3.2, 0, Math.PI * 2); ctx.stroke();
        }
        boxes.push({ px, py, r: rad + 3, finger, officialId: offId, rawVal, bitVal, sBit });
      });
    });

    if (effectiveMode === "xor") {
      ctx.font = "9.5px sans-serif";
      const yLeg = h - 6;
      const items = [
        ["#10b981", "● 一致(1,1)"],
        ["#ef4444", "● 仿真过激活(0,1)"],
        ["#38bdf8", "● 仅实机(1,0)"],
      ];
      const gap = 10;
      const totalW = items.reduce((acc, [, txt]) => acc + ctx.measureText(txt).width, 0) + gap * (items.length - 1);
      let xLeg = Math.max(6, (w - totalW) * 0.5);
      items.forEach(([col, txt]) => {
        ctx.fillStyle = col;
        ctx.fillText(txt, xLeg, yLeg);
        xLeg += ctx.measureText(txt).width + gap;
      });
    }
    tactileHitboxes.set(canvas, boxes);
  }

  function bindTactileHover(canvas, labelEl) {
    canvas.addEventListener("mousemove", (e) => {
      const boxes = tactileHitboxes.get(canvas);
      if (!boxes) return;
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left, my = e.clientY - rect.top;
      const hit = boxes.find((b) => Math.hypot(mx - b.px, my - b.py) <= b.r);
      if (hit) {
        labelEl.textContent = `${FINGER_CN[hit.finger]} #${hit.officialId} · 实${hit.bitVal ? 1 : 0}/仿${hit.sBit ? 1 : 0} (ADC ${hit.rawVal.toFixed(0)})`;
        if (canvas.id === "replay-tactile-canvas") {
          const changed = !HOVERED_TAXEL || HOVERED_TAXEL.finger !== hit.finger || HOVERED_TAXEL.officialId !== hit.officialId;
          if (changed) {
            HOVERED_TAXEL = { finger: hit.finger, officialId: hit.officialId };
            redrawReplayTactile();
            renderReplaySensorBars();
          }
        }
      } else if (canvas.id === "replay-tactile-canvas" && HOVERED_TAXEL) {
        HOVERED_TAXEL = null;
        redrawReplayTactile();
        renderReplaySensorBars();
      }
    });
    if (canvas.id === "replay-tactile-canvas") {
      canvas.addEventListener("mouseleave", () => {
        if (HOVERED_TAXEL) {
          HOVERED_TAXEL = null;
          redrawReplayTactile();
          renderReplaySensorBars();
        }
      });
    }
  }

  function redrawReplayTactile() {
    if (!ACTIVE_FRAME_DATA) return;
    renderTactilePanel(
      $("replay-tactile-canvas"),
      ACTIVE_FRAME_DATA.touch_raw_115,
      ACTIVE_FRAME_DATA.touch_bits_115,
      $("replay-tactile-mode").value,
      ACTIVE_FRAME_DATA.sim_touch_bits_115
    );
  }

  // ---------- 回放区：按手指分组的 115 序号动态触觉条状图（全序号无省略 + 日志自有基线/阈值 + 4 种模式） ----------
  function renderReplaySensorBars() {
    const canvas = $("replay-bars-canvas");
    const scroller = $("replay-bars-scroll");
    if (!canvas || !META || REPLAY_DECK_MODE === "scopes") return;

    const fingersToShow = BAR_FINGER_FILTER === "all" ? FINGERS : [BAR_FINGER_FILTER];
    const slotsMin = BAR_FINGER_FILTER === "all" ? 31 : (META.hardware.fingers[fingersToShow[0]]?.official_ids?.length || 21);
    const padL = 56, padR = 12, padT = 18, padB = 8;
    // Guarantee pitch >= 15.5px so labelStep=1 ALWAYS renders every single sensor ID (1..31 / 1..21) cleanly
    const minCanvasW = padL + slotsMin * 15.5 + padR;
    const availW = scroller ? scroller.clientWidth : (canvas.parentElement ? canvas.parentElement.clientWidth : 520);
    const targetW = Math.max(availW, minCanvasW);
    const targetH = scroller ? Math.max(120, scroller.clientHeight) : Math.max(120, canvas.clientHeight || 180);
    canvas.style.width = `${Math.round(targetW)}px`;
    canvas.style.height = `${Math.round(targetH)}px`;

    const { ctx, w, h } = fitCanvas(canvas);
    ctx.fillStyle = "#0c0f14";
    ctx.fillRect(0, 0, w, h);

    REPLAY_BAR_HITBOXES = [];
    REPLAY_FINGER_LBL_BOXES = [];

    if (!ACTIVE_FRAME_DATA) {
      ctx.fillStyle = "#687487";
      ctx.font = "12px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("选择含触觉数据的试验日志后展示全 115 序号动态条状图", w * 0.5, h * 0.5);
      ctx.textAlign = "left";
      return;
    }

    const raw115 = ACTIVE_FRAME_DATA.touch_raw_115;
    const delta115 = ACTIVE_FRAME_DATA.touch_delta_115;
    const bits115 = ACTIVE_FRAME_DATA.touch_bits_115;
    const simBits115 = ACTIVE_FRAME_DATA.sim_touch_bits_115;
    const hasRaw = Array.isArray(raw115) && raw115.length === 115;
    const hasDelta = Array.isArray(delta115) && delta115.length === 115;
    const hasBits = Array.isArray(bits115) && bits115.length === 115;
    const mode = BAR_DISPLAY_MODE || "delta";
    const useAnalog = (mode === "delta" || mode === "raw") && (hasDelta || hasRaw);
    const analog115 = (mode === "delta" && hasDelta) ? delta115 : raw115;

    if (!hasRaw && !hasDelta && !hasBits) {
      ctx.fillStyle = "#687487";
      ctx.font = "12px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("当前日志不含指尖触觉通道（如空载扫频日志）", w * 0.5, h * 0.5);
      ctx.textAlign = "left";
      return;
    }

    const nRows = fingersToShow.length;
    const plotW = Math.max(40, w - padL - padR);
    const rowGap = nRows > 1 ? 5 : 4;
    const rowH = Math.max(24, (h - padT - padB - rowGap * (nRows - 1)) / nRows);

    // Strictly use THIS trial's own recorded thresholds (never leak Live Console threshold control!)
    const thOn = Number(ACTIVE_FRAME_DATA.touch_threshold_on ?? (ACTIVE_TRIAL && ACTIVE_TRIAL.touch_threshold_on) ?? 120) || 120;
    const thOff = Number(ACTIVE_FRAME_DATA.touch_threshold_off ?? (ACTIVE_TRIAL && ACTIVE_TRIAL.touch_threshold_off) ?? 70) || 70;

    let yMax = 1.0;
    if (useAnalog && analog115) {
      if (BAR_SCALE_MODE === "auto") {
        let peak = Math.max(200, thOn * 1.5);
        fingersToShow.forEach((f) => {
          const fi = FINGERS.indexOf(f);
          for (let k = FINGER_SPLITS[fi]; k < FINGER_SPLITS[fi + 1]; k++) {
            if (analog115[k] > peak) peak = analog115[k];
          }
        });
        yMax = Math.ceil(peak / 100) * 100;
      } else {
        yMax = Number(BAR_SCALE_MODE) || 600;
      }
    }

    ctx.font = "9.5px sans-serif";
    ctx.fillStyle = "#9aa5b6";
    const modeLabel =
      mode === "delta"
        ? (hasDelta ? `ΔADC 日志基线 (0–${yMax})` : `原始ADC (无基线回退 · 0–${yMax})`)
        : mode === "raw"
          ? `原始ADC (0–${yMax})`
          : mode === "xor"
            ? "真仿二值 XOR 差异（绿=共亮 · 青=仅实 · 橙=仅仿）"
            : "学生二值 vs 仿真二值";
    ctx.fillText(`${modeLabel} · 点左侧指名放大`, 8, 12);
    const legItems = mode === "xor"
      ? [
          ["#10b981", "■ 共亮(TP)"],
          ["#38bdf8", "■ 仅实机(FN)"],
          ["#f97316", "■ 仅仿真(FP)"],
        ]
      : [
          ["#10b981", "■ 实机1"],
          ["rgba(56,189,248,0.55)", "■ 亚阈值"],
          ["#a855f7", "■ 负漂<-120"],
          ["#f97316", "▬ 仿真1"],
          ["rgba(245,158,11,0.75)", `--- ${thOn}/${thOff}`],
        ];
    let lx = w - 8;
    ctx.textAlign = "right";
    for (let li = legItems.length - 1; li >= 0; li--) {
      const [col, txt] = legItems[li];
      const tw = ctx.measureText(txt).width;
      if (lx - tw < 240) break;
      ctx.fillStyle = col;
      ctx.fillText(txt, lx, 12);
      lx -= tw + 10;
    }
    ctx.textAlign = "left";

    const showPalmInset = BAR_FINGER_FILTER === "all" && w >= 520 && ACTIVE_FRAME_DATA.palm_pads_delta && Object.keys(ACTIVE_FRAME_DATA.palm_pads_delta).length > 0;
    const slotCountAll = 31;

    fingersToShow.forEach((finger, rIdx) => {
      const fIdx = FINGERS.indexOf(finger);
      const fMeta = META.hardware.fingers[finger];
      const ids = fMeta.official_ids; // 1..31 or 1..21
      const offset = FINGER_SPLITS[fIdx];
      const count = ids.length;
      const yTop = padT + rIdx * (rowH + rowGap);
      const labelH = nRows === 1 ? 18 : 13;
      const barAreaTop = yTop + 3;
      const barAreaH = Math.max(10, rowH - labelH - 3);
      const barBaseY = barAreaTop + barAreaH;

      const slots = BAR_FINGER_FILTER === "all" ? slotCountAll : count;
      const pitch = plotW / slots;
      const barW = Math.max(4.0, Math.min(26, pitch - (pitch > 12 ? 3.0 : 1.5)));
      const rowRightX = padL + count * pitch;

      ctx.fillStyle = "rgba(255,255,255,0.02)";
      ctx.fillRect(padL, yTop, rowRightX - padL, rowH);
      ctx.strokeStyle = "rgba(255,255,255,0.055)";
      ctx.strokeRect(padL, yTop, rowRightX - padL, rowH);

      let litCnt = 0, maxAdc = 0;
      for (let i = 0; i < count; i++) {
        if (hasBits && bits115[offset + i] > 0.5) litCnt++;
        if (useAnalog && analog115 && analog115[offset + i] > maxAdc) maxAdc = analog115[offset + i];
      }
      REPLAY_FINGER_LBL_BOXES.push({ x: 2, y: yTop, w: padL - 4, h: rowH, finger });
      ctx.fillStyle = FINGER_COLORS[finger];
      ctx.font = nRows === 1 ? "600 12px Inter, sans-serif" : "600 10.5px Inter, sans-serif";
      ctx.fillText(FINGER_CN[finger], 6, yTop + Math.min(16, rowH * 0.42));
      ctx.fillStyle = "#9aa5b6";
      ctx.font = "9.5px monospace";
      ctx.fillText(`${litCnt}/${count}`, 6, yTop + Math.min(28, rowH * 0.72));
      if (useAnalog && rowH >= 40) {
        ctx.fillStyle = maxAdc >= thOn ? "#10b981" : "#687487";
        ctx.fillText(`↑${maxAdc.toFixed(0)}`, 6, yTop + Math.min(40, rowH * 0.94));
      }

      if (useAnalog && thOn > 0 && thOn < yMax) {
        const yTh = barBaseY - (thOn / yMax) * barAreaH;
        ctx.save();
        ctx.strokeStyle = "rgba(245, 158, 11, 0.58)";
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.moveTo(padL, yTh); ctx.lineTo(rowRightX, yTh); ctx.stroke();
        ctx.restore();
      }

      // labelStep = 1 ALWAYS: every single official sensor index (1..31 / 1..21) is displayed cleanly
      for (let i = 0; i < count; i++) {
        const offId = ids[i];
        const signedVal = useAnalog && analog115 ? Number(analog115[offset + i]) : 0;
        const bitVal = hasBits ? bits115[offset + i] > 0.5 : false;
        const sBit = simBits115 ? simBits115[offset + i] > 0.5 : false;
        const isNegDrift = mode === "delta" && hasDelta && signedVal < -120;
        let bh = 0;
        let barCol = "rgba(56, 189, 248, 0.52)";
        if (mode === "xor") {
          if (bitVal && sBit) { bh = barAreaH * 0.85; barCol = "#10b981"; }
          else if (bitVal && !sBit) { bh = barAreaH * 0.85; barCol = "#38bdf8"; }
          else if (!bitVal && sBit) { bh = barAreaH * 0.85; barCol = "#f97316"; }
        } else if (mode === "bits") {
          if (bitVal) { bh = barAreaH * 0.82; barCol = "#10b981"; }
        } else {
          const dispVal = isNegDrift ? Math.abs(signedVal) : Math.max(0, signedVal);
          const frac = Math.min(1.0, dispVal / Math.max(yMax, 1e-6));
          bh = dispVal > 0 ? Math.max(2, frac * barAreaH) : 0;
          barCol = isNegDrift ? "#a855f7" : (bitVal ? "#10b981" : "rgba(56, 189, 248, 0.52)");
        }
        const bx = padL + i * pitch + (pitch - barW) * 0.5;
        const by = barBaseY - bh;

        const isHov = HOVERED_TAXEL && HOVERED_TAXEL.finger === finger && HOVERED_TAXEL.officialId === offId;
        if (isHov) {
          ctx.fillStyle = "rgba(250, 204, 21, 0.14)";
          ctx.fillRect(padL + i * pitch, yTop, pitch, rowH);
        }

        ctx.fillStyle = "rgba(255,255,255,0.06)";
        ctx.fillRect(bx, barBaseY - 1, barW, 1);

        if (bh > 0) {
          ctx.fillStyle = barCol;
          ctx.fillRect(bx, by, barW, bh);
          if (bitVal && mode !== "xor") {
            ctx.fillStyle = "#6ee7b7";
            ctx.fillRect(bx, by, barW, Math.min(2, bh));
          }
        }

        if (sBit && mode !== "xor") {
          ctx.fillStyle = "#f97316";
          ctx.fillRect(bx, barAreaTop, barW, 2.5);
        }

        if (isHov) {
          ctx.strokeStyle = "#facc15";
          ctx.lineWidth = 1.4;
          ctx.strokeRect(bx - 0.5, barAreaTop, barW + 1, barAreaH);
        }

        if (useAnalog && Math.abs(signedVal) >= 35 && pitch >= 20 && barAreaH >= 32) {
          ctx.fillStyle = isNegDrift ? "#d8b4fe" : (bitVal ? "#a7f3d0" : "#94a3b8");
          ctx.font = "8.5px monospace";
          ctx.textAlign = "center";
          ctx.fillText(signedVal.toFixed(0), bx + barW * 0.5, Math.max(barAreaTop + 8, by - 2));
        }

        ctx.fillStyle = isHov ? "#facc15" : (isNegDrift ? "#d8b4fe" : (bitVal ? "#e2e8f0" : "#78869b"));
        ctx.font = nRows === 1 ? "600 10px monospace" : "8.5px monospace";
        ctx.textAlign = "center";
        ctx.fillText(String(offId), bx + barW * 0.5, yTop + rowH - 2);

        REPLAY_BAR_HITBOXES.push({
          x: padL + i * pitch,
          y: yTop,
          w: pitch,
          h: rowH,
          finger,
          officialId: offId,
          rawVal: useAnalog ? signedVal : (bitVal ? 1 : 0),
          bitVal,
          sBit,
          hasRaw: useAnalog,
        });
      }
      ctx.textAlign = "left";
    });

    // Optional right-side inset in empty space of rows 2-5: Palm & 5 Finger Pads ΔADC dynamic bar chart!
    if (showPalmInset) {
      const pX0 = padL + 22.3 * (plotW / slotCountAll);
      const pW = padL + plotW - pX0;
      const pY0 = padT + 1 * (rowH + rowGap);
      const pH = 4 * rowH + 3 * rowGap;
      if (pW >= 110 && pH >= 80) {
        ctx.fillStyle = "rgba(23, 28, 38, 0.72)";
        ctx.fillRect(pX0, pY0, pW, pH);
        ctx.strokeStyle = "rgba(255,255,255,0.08)";
        ctx.strokeRect(pX0, pY0, pW, pH);

        ctx.fillStyle = "#9aa5b6";
        ctx.font = "600 10px Inter, sans-serif";
        ctx.fillText("掌心 & 指腹 ΔADC", pX0 + 8, pY0 + 14);

        const padOrder = [
          ["Palm", "掌心"],
          ["Tpad", "拇腹"],
          ["Ipad", "食腹"],
          ["Mpad", "中腹"],
          ["Rpad", "无腹"],
          ["Lpad", "小腹"],
        ];
        const pads = ACTIVE_FRAME_DATA.palm_pads_delta;
        const innerX = pX0 + 8, innerW = pW - 16;
        const innerY = pY0 + 22, innerH = pH - 42;
        const pPitch = innerW / padOrder.length;
        const pBarW = Math.max(8, pPitch - 6);
        const padMax = Math.max(300, yMax * 0.6);

        padOrder.forEach(([key, cn], idx) => {
          const val = Math.max(0, Number(pads[key]) || 0);
          const bh = val > 0 ? Math.max(2, Math.min(1, val / padMax) * innerH) : 0;
          const bx = innerX + idx * pPitch + (pPitch - pBarW) * 0.5;
          const by = innerY + innerH - bh;
          ctx.fillStyle = "rgba(255,255,255,0.05)";
          ctx.fillRect(bx, innerY, pBarW, innerH);
          if (bh > 0) {
            ctx.fillStyle = val >= 180 ? "#ef4444" : (val >= 120 ? "#f59e0b" : "rgba(56,189,248,0.6)");
            ctx.fillRect(bx, by, pBarW, bh);
          }
          ctx.textAlign = "center";
          ctx.fillStyle = val >= 120 ? "#f8fafc" : "#9aa5b6";
          ctx.font = "9px monospace";
          if (val >= 20) ctx.fillText(val.toFixed(0), bx + pBarW * 0.5, Math.max(innerY + 9, by - 2));
          ctx.fillStyle = "#9aa5b6";
          ctx.font = "9.5px sans-serif";
          ctx.fillText(cn, bx + pBarW * 0.5, pY0 + pH - 6);
        });
        ctx.textAlign = "left";
      }
    }
  }

  function setReplayDeckMode(mode) {
    REPLAY_DECK_MODE = mode;
    const deck = $("replay-bottom-deck");
    if (deck) deck.className = `bottom-deck mode-${mode}`;
    document.querySelectorAll("#replay-deck-modes .seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.deck === mode);
    });
    if ($("scope-joint-select")) $("scope-joint-select").style.display = mode === "bars" ? "none" : "";
    if ($("bar-finger-filter")) $("bar-finger-filter").style.display = mode === "scopes" ? "none" : "";
    if ($("bar-display-mode")) $("bar-display-mode").style.display = mode === "scopes" ? "none" : "";
    if ($("bar-scale-select")) $("bar-scale-select").style.display = mode === "scopes" ? "none" : "";
    setTimeout(() => {
      if (mode !== "bars") renderScopes();
      if (mode !== "scopes") renderReplaySensorBars();
    }, 10);
  }

  // ---------- 工作区 2：实时监控与录数 ----------
  function renderPadChips(el, padsObj, suffix = "") {
    if (!el) return;
    if (!padsObj || !Object.keys(padsObj).length) {
      el.innerHTML = "";
      return;
    }
    const labels = { Palm: "掌心", Tpad: "拇腹", Ipad: "食腹", Mpad: "中腹", Rpad: "无腹", Lpad: "小腹" };
    el.innerHTML = Object.entries(padsObj).map(([k, v]) => {
      const num = Number(v) || 0;
      const cls = suffix === "%" ? (num >= 20 ? "crit" : num >= 5 ? "hit" : "") : (num >= 180 ? "crit" : num >= 120 ? "hit" : "");
      return `<span class="pad-chip ${cls}">${labels[k] || k}:${num.toFixed(0)}${suffix}</span>`;
    }).join("");
  }

  function getClaimedSdkMap(finger, excludePtId) {
    const claimed = {};
    const sess = CALIB_STATUS && CALIB_STATUS.live_sessions ? CALIB_STATUS.live_sessions[finger] : null;
    const peaks = sess && sess.captured_peaks ? sess.captured_peaks : null;
    if (peaks) {
      for (const [offStr, sdkCh] of Object.entries(peaks)) {
        const offId = Number(offStr);
        const ch = Number(sdkCh);
        if (offId && ch && offId !== excludePtId) {
          claimed[ch] = offId;
        }
      }
    }
    return claimed;
  }

  function renderCalibLiveBars(finger, vals, th, top1, sepRatio, ptId, claimedBy) {
    const canvas = $("calib-live-bars-canvas");
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = canvas.clientWidth || 640;
    const h = canvas.clientHeight || 96;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const n = vals.length;
    if (!n) return;
    const padL = 34, padR = 10, padT = 16, padB = 20;
    const pw = Math.max(40, w - padL - padR);
    const ph = Math.max(24, h - padT - padB);
    const yMax = Math.max(th * 2.5, top1.val * 1.15, 300);

    // Threshold lines (trigger ON and release OFF = 0.45*th)
    const yTh = padT + ph * (1 - Math.min(1, th / yMax));
    const yRel = padT + ph * (1 - Math.min(1, (th * 0.45) / yMax));
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = "rgba(16, 185, 129, 0.75)";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(padL, yTh); ctx.lineTo(w - padR, yTh); ctx.stroke();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
    ctx.beginPath(); ctx.moveTo(padL, yRel); ctx.lineTo(w - padR, yRel); ctx.stroke();
    ctx.restore();

    ctx.fillStyle = "#94a3b8";
    ctx.font = "10px monospace";
    ctx.textAlign = "right";
    ctx.fillText(String(Math.round(th)), padL - 4, yTh + 3);
    ctx.fillText("0", padL - 4, padT + ph + 3);

    const step = pw / n;
    const bw = Math.max(4, step * 0.68);
    for (let i = 0; i < n; i++) {
      const ch = i + 1;
      const v = Math.max(0, Number(vals[i]) || 0);
      const bh = Math.min(ph, (v / yMax) * ph);
      const x = padL + i * step + (step - bw) * 0.5;
      const y = padT + ph - bh;
      const isTop = ch === top1.ch;
      const owner = claimedBy ? claimedBy[ch] : null;
      let fill = "#334155";
      if (v >= th) {
        if (owner) fill = "#ef4444";
        else fill = (isTop && sepRatio >= 1.5) ? "#10b981" : "#f59e0b";
      } else if (v >= th * 0.45) {
        fill = owner ? "#f87171" : "#38bdf8";
      } else if (v >= 10) {
        fill = "#475569";
      }

      ctx.fillStyle = fill;
      ctx.fillRect(x, y, bw, Math.max(1, bh));
      if (v >= 15) {
        ctx.fillStyle = (owner && v >= th) ? "#fecaca" : (isTop ? "#f8fafc" : "#cbd5e1");
        ctx.font = "9.5px monospace";
        ctx.textAlign = "center";
        ctx.fillText(String(Math.round(v)), x + bw * 0.5, Math.max(10, y - 3));
      } else if (owner) {
        ctx.fillStyle = "rgba(16, 185, 129, 0.72)";
        ctx.font = "9px monospace";
        ctx.textAlign = "center";
        ctx.fillText("✓", x + bw * 0.5, padT + ph - 4);
      }

      // Highlight matching channel index on X-axis for quick visual reference
      if (ch === ptId) {
        ctx.strokeStyle = "#fde047";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(x, h - 2);
        ctx.lineTo(x + bw, h - 2);
        ctx.stroke();
      }
      ctx.fillStyle = (owner && v >= th) ? "#fca5a5" : (ch === ptId ? "#fde047" : (isTop && v >= 20 ? "#f8fafc" : "#94a3b8"));
      ctx.font = ch === ptId ? "bold 10px monospace" : "9.5px monospace";
      ctx.textAlign = "center";
      ctx.fillText(String(ch), x + bw * 0.5, h - 6);
    }
    if ($("calib-bars-meta")) {
      const ownTxt = (claimedBy && claimedBy[top1.ch] && top1.val >= 20) ? ` [已被孔#${claimedBy[top1.ch]}占领]` : "";
      $("calib-bars-meta").textContent = `${FINGER_CN[finger]} ${n} 路 SDK 原始 ΔADC · 峰值 ${top1.val.toFixed(0)} @SDK#${top1.ch}${ownTxt}`;
    }
  }

  function updateCalibLivePeak(frame) {
    if (!$("ws-calib") || !$("ws-calib").classList.contains("active")) return;
    const finger = $("calib-finger") ? $("calib-finger").value : "thumb";
    const fIdx = FINGERS.indexOf(finger);
    if (fIdx < 0) return;
    const s0 = FINGER_SPLITS[fIdx], s1 = FINGER_SPLITS[fIdx + 1];
    const vec = frame.touch_delta_sdk_115 || frame.touch_delta_115 || frame.touch_raw_115;
    if (!vec || vec.length < s1) return;

    const slice = [];
    const ranked = [];
    let minVal = 0, minCh = 1;
    for (let i = s0; i < s1; i++) {
      const v = Number(vec[i]) || 0;
      const ch = i - s0 + 1;
      slice.push(v);
      ranked.push({ ch, val: v });
      if (v < minVal) { minVal = v; minCh = ch; }
    }
    ranked.sort((a, b) => b.val - a.val);
    const top1 = ranked[0] || { ch: 1, val: 0 };
    const top2 = ranked[1] || { ch: 2, val: 0 };
    const top3 = ranked[2] || { ch: 3, val: 0 };
    const sepRatio = top1.val / Math.max(top2.val, 1.0);

    const th = Math.max(20, Number($("auto-latch-th") ? $("auto-latch-th").value : 120) || 120);
    const relTh = th * 0.45;
    const isHw = frame.mode === "hardware";
    const baseOk = Boolean(frame.resources && frame.resources.baseline_active);
    const ptId = Number($("calib-point-id") ? $("calib-point-id").value : 1) || 1;
    const autoOn = Boolean($("chk-auto-latch") && $("chk-auto-latch").checked);
    const holdMs = 350;
    const claimedBy = getClaimedSdkMap(finger, ptId);
    const conflictOwner = (top1.val >= th && claimedBy[top1.ch]) ? claimedBy[top1.ch] : null;
    const negDrift = baseOk && minVal < -40;

    renderCalibLiveBars(finger, slice, th, top1, sepRatio, ptId, claimedBy);

    const pct = Math.min(100, Math.max(0, (top1.val / (th * 2.2)) * 100));
    if ($("calib-peak-fill")) {
      $("calib-peak-fill").style.width = `${pct.toFixed(1)}%`;
      $("calib-peak-fill").style.background = conflictOwner ? "#ef4444" : (top1.val >= th ? (sepRatio >= 1.5 ? "#10b981" : "#f59e0b") : "#38bdf8");
    }
    if ($("calib-live-readout")) {
      const armTxt = conflictOwner
        ? ` · 冲突(孔#${conflictOwner})`
        : (autoOn ? (autoLatch.armed ? " · 自动锁存就绪" : " · 请松开探针复归") : "");
      const sepTxt = top1.val >= 25 ? ` · 分离比 ${sepRatio.toFixed(1)}×` : "";
      $("calib-live-readout").textContent = `${FINGER_CN[finger]} 峰值 ${top1.val.toFixed(0)} ΔADC @SDK#${top1.ch}${sepTxt}${armTxt}`;
    }
    if ($("calib-top3-strip")) {
      if (top1.val < 15) {
        $("calib-top3-strip").innerHTML = `<span class="top3-chip">未按压（等待接触）</span>`;
      } else {
        const cls1 = conflictOwner ? "warn-ch" : (sepRatio >= 1.5 ? "primary-ch" : "warn-ch");
        $("calib-top3-strip").innerHTML =
          `<span class="top3-chip ${cls1}">#1 SDK${top1.ch}: ${top1.val.toFixed(0)}${conflictOwner ? ` (孔#${conflictOwner}已占)` : ""}</span>` +
          `<span class="top3-chip">#2 SDK${top2.ch}: ${top2.val.toFixed(0)}</span>` +
          `<span class="top3-chip">#3 SDK${top3.ch}: ${top3.val.toFixed(0)}</span>`;
      }
    }

    const freeMode = Boolean($("chk-calib-free-capture") && $("chk-calib-free-capture").checked);
    const blockConflict = Boolean(conflictOwner && !freeMode);
    const ps = frame.pulse_status || null;
    const pulseActive = Boolean(ps && ps.state === "active");

    // Backend Short-Pulse Auto-Commit (tap -> peak -> release, zero 350ms steady-hold, requires valid baseline!)
    const now = performance.now();
    if (!autoLatch.armed && top1.val < relTh && !pulseActive) {
      autoLatch.armed = true;
    }
    if (
      isHw && baseOk && autoOn && !autoLatch.busy &&
      ps && ps.completed_pulse && ps.completed_pulse.finger === finger &&
      ps.completed_pulse.pulse_seq > autoLatch.lastCommittedPulseSeq
    ) {
      const cp = ps.completed_pulse;
      const cpOwner = (cp.peak_max >= th && claimedBy[cp.peak_channel_1based]) ? claimedBy[cp.peak_channel_1based] : null;
      autoLatch.lastCommittedPulseSeq = cp.pulse_seq;
      if (!(cpOwner && !freeMode)) {
        autoLatch.busy = true;
        autoLatch.armed = false;
        commitShortPulseEvent(cp).finally(() => { autoLatch.busy = false; });
      }
    }

    // Traffic-Light Calibration Action HUD
    const hud = $("calib-action-hud");
    if (hud) {
      const tEl = $("calib-hud-title");
      const sEl = $("calib-hud-sub");
      const pEl = $("calib-hud-progress");
      const btnHw = $("btn-calib-quick-hw");
      const btnBs = $("btn-calib-quick-base");
      const btnCp = $("btn-calib-hud-capture");
      const btnSk = $("btn-calib-hud-skip");
      const justCaptured = (now - autoLatch.lastCaptureMs) < 1300;

      btnHw.style.display = isHw ? "none" : "";
      btnBs.style.display = (isHw && (!baseOk || negDrift)) ? "" : "none";
      btnBs.textContent = negDrift ? "重采空载基线" : "一键采空载基线";
      const showCaptureBtn = isHw && !blockConflict && (freeMode || (!autoOn && top1.val >= th));
      btnCp.style.display = showCaptureBtn ? "" : "none";
      btnCp.textContent = top1.val >= th ? "录入当前孔 (空格)" : "录无响应/当前值 (空格)";
      if (btnSk) btnSk.style.display = isHw ? "" : "none";

      let cls = "state-idle";
      if (!isHw) {
        cls = "state-danger";
        tEl.textContent = "⚠️ 当前为模拟演示源（假数据在自动跳动）— 请先连接真机再标定！";
        sEl.textContent = "点击右侧「一键连真机 (/dev/ttyUSB0)」切到真实灵巧手，空载数值将归零静止。";
        pEl.style.width = "0%";
      } else if (!baseOk) {
        cls = "state-warn";
        tEl.textContent = `🟡 真机已连 · 请先悬空手指点「一键采空载基线」（短脉冲自动录需有效基线）`;
        sEl.textContent = `当前未扣零峰值 ${top1.val.toFixed(0)} / 触发阈值 ${th} ΔADC（采完基线即可轻触松开自动录）`;
        pEl.style.width = `${Math.min(100, (top1.val / th) * 100).toFixed(0)}%`;
        pEl.style.background = "#f59e0b";
      } else if (blockConflict) {
        cls = "state-danger";
        tEl.textContent = `🚫 通道冲突！当前触发的是 SDK#${top1.ch}（已被【孔 #${conflictOwner}】占领），目标应按【孔 #${ptId}】`;
        sEl.textContent = `严格模式已拦截防误录！请改按物理孔 #${ptId}；或勾选左侧「自由全采」保留完整重叠矩阵。`;
        pEl.style.width = "100%";
        pEl.style.background = "#ef4444";
      } else if (autoOn && pulseActive) {
        cls = conflictOwner ? "state-warn" : "state-holding";
        const pkRun = ps.active_peak != null ? ps.active_peak : top1.val;
        tEl.textContent = `⚡ 正在记录短脉冲【${FINGER_CN[finger]} · 孔 #${ptId}】— 轻触到位后直接松手即自动录入！`;
        sEl.textContent = `无需稳压！后端正同步录制完整波形（当前已采 ${ps.active_frames || 1} 帧 · 脉冲峰 ${Number(pkRun).toFixed(0)} ΔADC · 回落至 <${ps.release_th} 即自动落盘）`;
        pEl.style.width = "100%";
        pEl.style.background = conflictOwner ? "#f59e0b" : "#10b981";
      } else if (!autoLatch.armed) {
        cls = justCaptured ? "state-ok" : "state-release";
        tEl.textContent = justCaptured && autoLatch.lastCaptureMsg
          ? `${autoLatch.lastCaptureMsg} — 请抬起探针`
          : `🔵 请松开探针回落至 < ${Math.round(relTh)} ΔADC，解锁下一孔【${FINGER_CN[finger]} · 孔 #${ptId}】`;
        sEl.textContent = `当前读数 ${top1.val.toFixed(0)} ΔADC（松手彻底脱离后自动准备下一孔）`;
        pEl.style.width = "100%";
        pEl.style.background = "#38bdf8";
      } else if (justCaptured && top1.val < th) {
        cls = "state-ok";
        tEl.textContent = `${autoLatch.lastCaptureMsg} → 请轻触下一孔【${FINGER_CN[finger]} · 孔 #${ptId}】`;
        sEl.textContent = `空载已复归 (${top1.val.toFixed(0)} ΔADC) · ${autoOn ? "短脉冲就绪：轻触一次并松开自动录入完整波形" : "压过阈值按空格录入；无响应孔直接按空格录 0"}`;
        pEl.style.width = "0%";
      } else if (top1.val >= th) {
        const chNote = conflictOwner
          ? `⚠️ 通道重叠：SDK#${top1.ch} 已在孔 #${conflictOwner} 出现过（自由全采保留真实串扰/错位数据）`
          : (top1.ch === ptId
            ? `命中 SDK#${top1.ch}（与孔号一致）`
            : `命中未占用新通道 SDK#${top1.ch}（双射标定允许跨号）`);
        cls = !conflictOwner ? "state-ready" : "state-warn";
        tEl.textContent = conflictOwner
          ? `🟠 通道重叠 (SDK#${top1.ch} 同孔#${conflictOwner}) — 自由全采可直接按【空格键】原样记录孔 #${ptId}`
          : `🟢 已触达阈值！按【空格键】录入【${FINGER_CN[finger]} · 孔 #${ptId}】（或勾选“轻触松开自动录”）`;
        sEl.textContent = `${chNote} · 峰值 ${top1.val.toFixed(0)} ΔADC · 分离比 ${sepRatio.toFixed(1)}×`;
        pEl.style.width = "100%";
        pEl.style.background = !conflictOwner ? "#10b981" : "#f59e0b";
      } else {
        cls = negDrift ? "state-warn" : "state-idle";
        tEl.textContent = `👉 目标【${FINGER_CN[finger]} · 孔 #${ptId}】：用 Ø1.6mm 探针轻触一次后直接松开`;
        const driftHint = negDrift ? ` · ⚠️ SDK#${minCh} 负基线 (${Math.round(minVal)})，建议重采基线` : "";
        sEl.textContent = `空载平稳 (${top1.val.toFixed(0)} / 阈值 ${th} ΔADC) · ${autoOn ? "短脉冲自动录已开启（免稳压）" : "可勾选“轻触松开自动录”或按空格手动录"} · 无响应孔按空格录 0${driftHint}`;
        pEl.style.width = `${Math.min(100, (top1.val / th) * 100).toFixed(0)}%`;
        pEl.style.background = "#38bdf8";
      }
      hud.className = `calib-hud ${cls}`;
    }
  }

  function redrawLive3D() {
    if (!LAST_LIVE_FRAME) return;
    const tgtOk = LAST_LIVE_FRAME.target_available !== false && Boolean(LAST_LIVE_FRAME.fk_target);
    renderHand3D($("live-3d-canvas"), camLive, LAST_LIVE_FRAME.fk, tgtOk ? LAST_LIVE_FRAME.fk_target : null, LAST_LIVE_FRAME.touch_bits_115, {
      showTarget: tgtOk && $("chk-live-ghost").checked,
    });
  }

  function renderLiveFrame(frame) {
    if (frame.error) {
      if ($("live-conn-msg")) {
        $("live-conn-msg").textContent = frame.error;
        $("live-conn-msg").style.color = "#f87171";
      }
      return;
    }
    LAST_LIVE_FRAME = frame;
    updateCalibLivePeak(frame);
    if (LIVE_PAUSED) return;

    const r = frame.resources || {};
    const hz = r.actual_hz != null ? Number(r.actual_hz).toFixed(1) : "20.0";
    const modeLbl = frame.mode === "hardware"
      ? `真机(${r.sdk_backend || ""})`
      : (frame.mode === "tail" ? `Tail(${r.tail_file ? r.tail_file.slice(0, 14) : "等待中"})` : "模拟源");
    if ($("live-status-text")) {
      $("live-status-text").textContent = `${modeLbl} · ${hz} Hz`;
      $("live-status-text").title = `mode=${frame.mode} port=${r.port || "—"} baud=${r.baudrate || "—"} profile=${r.profile_name || "—"}`;
    }
    if ($("res-mem")) $("res-mem").textContent = `内存 ${r.mem_used_pct ?? "—"}%`;
    if ($("live-baseline-msg") && r.baseline_active !== undefined) {
      $("live-baseline-msg").textContent = r.baseline_active
        ? `基线状态：已启用空载扣零${r.per_taxel_thresholds ? " · 115点独立阈值" : ""}`
        : `基线状态：未扣零（原始 ADC 直判${r.per_taxel_thresholds ? " · 115点阈值" : ""}）`;
      $("live-baseline-msg").style.color = r.baseline_active ? "#10b981" : "";
    }
    if ($("calib-conn-summary")) {
      const baseTxt = r.baseline_active ? "已采空载基线 ✓" : "未采空载基线";
      $("calib-conn-summary").textContent = `当前源: ${modeLbl} · ${baseTxt}`;
      $("calib-conn-summary").style.color = r.baseline_active ? "#10b981" : "#f59e0b";
    }

    if (r.recording) {
      $("rec-badge").className = "badge danger";
      $("rec-badge").textContent = `录制中 ${r.recorded_frames}f`;
      $("btn-rec-toggle").classList.add("recording");
      $("btn-rec-toggle").textContent = "停止录制";
      $("rec-path").textContent = r.record_path || "";
      $("rec-path").title = r.record_path || "";
    } else {
      $("rec-badge").className = "badge neutral";
      $("rec-badge").textContent = "待机";
      $("btn-rec-toggle").classList.remove("recording");
      $("btn-rec-toggle").textContent = "开始录制";
    }

    if ($("ws-live").classList.contains("active")) {
      redrawLive3D();
      renderTactilePanel($("live-tactile-canvas"), frame.touch_raw_115, frame.touch_bits_115, $("live-tactile-mode").value);
      if ($("live-3d-hud")) {
        const awCnt = Number(frame.anti_windup_count || (frame.anti_windup_clamped ? frame.anti_windup_clamped.length : 0));
        const awTxt = awCnt > 0 ? ` · AW限幅:${awCnt}关节` : "";
        const tailTxt = frame.mode === "tail" ? ` · Tail #${frame.tail_frame ?? 0} (静默${frame.tail_idle_s ?? 0}s)` : "";
        const tgtTxt = frame.target_available === false ? " · 直连模式（无策略目标）" : " · 橙虚线：目标关节";
        $("live-3d-hud").textContent = `青：实机关节${tgtTxt}${tailTxt}${awTxt}`;
      }
      renderPadChips($("live-pad-strip"), frame.palm_pads_delta, "");

      const order = META.hardware.default_policy_joint_order;
      let satCount = 0;
      const temps = frame.temp_c || [];
      const hasTgt = frame.target_available !== false && Array.isArray(frame.target_deg) && Array.isArray(frame.err_deg);
      $("live-joint-tbody").innerHTML = order.map((name, i) => {
        const cur = frame.current_ma[i];
        const tgtVal = hasTgt ? frame.target_deg[i] : null;
        const err = hasTgt ? frame.err_deg[i] : null;
        const tc = temps[i];
        const isCrit = Math.abs(cur) >= 570 || (err != null && Math.abs(err) >= 14) || (tc != null && tc >= 55);
        const isWarn = !isCrit && (Math.abs(cur) >= 510 || (err != null && Math.abs(err) >= 8) || (tc != null && tc >= 48));
        if (Math.abs(cur) >= 510) satCount++;
        return `<tr class="${isCrit ? "danger" : isWarn ? "warn" : ""}">
          <td>${name.replace("right_", "").replace("_joint", "")}</td>
          <td class="num">${frame.q_deg[i].toFixed(1)}</td>
          <td class="num">${tgtVal != null ? tgtVal.toFixed(1) : "—"}</td>
          <td class="num">${err != null ? `${err >= 0 ? "+" : ""}${err.toFixed(1)}` : "—"}</td>
          <td class="num">${cur.toFixed(0)}</td>
          <td class="num">${tc != null ? tc.toFixed(0) : "—"}</td>
        </tr>`;
      }).join("");
      const errCnt = frame.motor_error_count || 0;
      const hlCnt = frame.motor_highload_0x900_count || 0;
      const collOn = Boolean(frame.collision_active);
      const badgeParts = [];
      if (collOn) badgeParts.push("碰撞锁存");
      if (errCnt > 0) badgeParts.push(`${errCnt} 故障`);
      if (hlCnt > 0) badgeParts.push(`${hlCnt} 0x900`);
      badgeParts.push(`${satCount} 饱和`);
      $("live-sat-badge").textContent = badgeParts.join(" · ");
      $("live-sat-badge").className = `badge ${(collOn || errCnt > 0) ? "danger" : ((satCount > 0 || hlCnt > 0) ? "warn" : "neutral")}`;
    }
  }

  function connectLiveWS() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    LIVE_WS = new WebSocket(`${proto}://${location.host}/ws/live`);
    LIVE_WS.onmessage = (ev) => {
      try { renderLiveFrame(JSON.parse(ev.data)); } catch (_) {}
    };
    LIVE_WS.onclose = () => {
      if ($("live-status-dot")) $("live-status-dot").className = "status-dot warn";
      setTimeout(connectLiveWS, 1500);
    };
    LIVE_WS.onopen = () => {
      if ($("live-status-dot")) $("live-status-dot").className = "status-dot ok";
    };
  }

  // ---------- 工作区 1：仿真对齐回放（完整可视化分析） ----------
  async function loadTrialVault(keepActiveId = null, forceRefresh = false) {
    const res = await fetch(`/api/trials${forceRefresh ? "?refresh=true" : ""}`);
    const data = await res.json();
    TRIALS = data.trials || [];
    renderVaultList();

    const sel = $("parity-trial-select");
    if (sel) {
      const tactTrials = TRIALS.filter((t) => t.has_tactile && t.num_frames > 0);
      sel.innerHTML = tactTrials.length
        ? tactTrials.map((t) => `<option value="${t.trial_id}">${t.title} (${t.num_frames}帧${t.has_paired_sim ? "·含仿真" : ""})</option>`).join("")
        : `<option value="">未发现含触觉的真机包</option>`;
    }

    if (keepActiveId) {
      await selectTrial(keepActiveId);
      return;
    }
    if (!ACTIVE_TRIAL && TRIALS.length > 0) {
      const firstObjPaired = TRIALS.find((t) => t.has_sim_object && t.has_tactile && t.num_frames > 0);
      const firstPaired = firstObjPaired || TRIALS.find((t) => t.has_paired_sim && t.num_frames > 0);
      const firstValid = firstPaired || TRIALS.find((t) => t.num_frames > 0) || TRIALS[0];
      await selectTrial(firstValid.trial_id);
    }
  }

  function renderVaultList() {
    const q = ($("vault-search").value || "").toLowerCase();
    const showEmpty = $("chk-show-empty") && $("chk-show-empty").checked;
    const list = TRIALS.filter((t) => {
      if (!showEmpty && t.num_frames === 0) return false;
      return !q || `${t.title} ${t.task} ${t.object} ${t.anomaly_badges.join(" ")}`.toLowerCase().includes(q);
    });
    $("vault-list").innerHTML = list.map((t) => {
      const active = ACTIVE_TRIAL && ACTIVE_TRIAL.trial_id === t.trial_id ? "active" : "";
      const simTag = t.has_sim_object
        ? `<span class="badge ok">已对齐·含3D物体</span>`
        : (t.has_paired_sim ? `<span class="badge ok">已对齐关节</span>` : `<span class="badge neutral">待仿真复现</span>`);
      const anomTag = t.anomaly_count > 0
        ? `<span class="badge warn">${t.anomaly_count} 项异常</span>`
        : `<span class="badge neutral">正常</span>`;
      const objCn = SHAPE_CN[t.object] || (t.object === "unloaded" ? "空载扫频" : t.object);
      const scaleTxt = t.grasp_scale != null ? ` ×${Number(t.grasp_scale).toFixed(1)}` : "";
      const curTag = t.has_current ? `<span class="badge neutral">电流</span>` : "";
      return `<div class="vault-item ${active}" data-id="${t.trial_id}">
        <div class="vault-item-title" title="${t.path}">${t.title}</div>
        <div class="vault-item-meta mono">${objCn}${scaleTxt} · ${t.duration_s}s (${t.num_frames}帧)</div>
        <div class="vault-badges">${simTag}${curTag}${anomTag}</div>
      </div>`;
    }).join("") || `<div class="pane-body muted">当前筛选条件下无试验记录</div>`;

    $("vault-list").querySelectorAll(".vault-item").forEach((el) => {
      el.addEventListener("click", () => selectTrial(el.dataset.id));
    });
  }

  function redrawReplay3D() {
    if (!ACTIVE_FRAME_DATA) return;
    renderHand3D(
      $("replay-3d-canvas"),
      camReplay,
      ACTIVE_FRAME_DATA.fk,
      ACTIVE_FRAME_DATA.fk_target,
      ACTIVE_FRAME_DATA.touch_bits_115,
      {
        showTarget: $("chk-replay-tgt").checked,
        fkSim: ACTIVE_FRAME_DATA.fk_sim,
        simBits: ACTIVE_FRAME_DATA.sim_touch_bits_115,
        simObject: ACTIVE_FRAME_DATA.sim_object,
        showObject: $("chk-replay-obj").checked,
        showSimHand: $("chk-replay-sim").checked,
      }
    );
  }

  function switchReplayRightTab(tabName) {
    document.querySelectorAll("#replay-right-tabs .subtab-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.subtab === tabName);
    });
    ["anomalies", "joints", "bridge"].forEach((k) => {
      const panel = $(`rtab-${k}`);
      if (panel) panel.classList.toggle("active", k === tabName);
    });
  }

  async function fetchJointSeriesCached(jointIdx) {
    if (!ACTIVE_TRIAL || ACTIVE_TRIAL.num_frames === 0) return null;
    if (SCOPE_SERIES_CACHE.has(jointIdx)) return SCOPE_SERIES_CACHE.get(jointIdx);
    const res = await fetch(`/api/trials/${encodeURIComponent(ACTIVE_TRIAL.trial_id)}/joint_series/${jointIdx}`);
    if (!res.ok) return null;
    const data = await res.json();
    SCOPE_SERIES_CACHE.set(jointIdx, data);
    return data;
  }

  async function setScopeSelection(selValue) {
    SCOPE_SELECTION = selValue;
    if ($("scope-joint-select") && $("scope-joint-select").value !== selValue) {
      $("scope-joint-select").value = selValue;
    }
    if (!ACTIVE_TRIAL || !ACTIVE_TRIAL.joint_order || ACTIVE_TRIAL.num_frames === 0) {
      renderScopes();
      return;
    }
    if (selValue.startsWith("group:")) {
      const grp = SCOPE_GROUPS.find((g) => g.id === selValue);
      if (grp) {
        const idxs = grp.joints
          .map((jn) => ACTIVE_TRIAL.joint_order.indexOf(jn))
          .filter((i) => i >= 0);
        await Promise.all(idxs.map((i) => fetchJointSeriesCached(i)));
      }
    } else if (selValue.startsWith("joint:")) {
      const jIdx = Number(selValue.slice(6));
      if (Number.isFinite(jIdx)) await fetchJointSeriesCached(jIdx);
    }
    renderReplayAllJointsTable();
    renderScopes();
    renderReplaySensorBars();
  }

  async function loadPerFingerParityForActiveTrial() {
    const tb = $("replay-finger-parity-tbody");
    if (!tb) return;
    if (!ACTIVE_TRIAL || !ACTIVE_TRIAL.sim_paired_source) {
      tb.innerHTML = `<tr><td colspan="3" class="muted">含配对 PhysX 仿真后自动展示五指对齐明细</td></tr>`;
      return;
    }
    try {
      const res = await fetch("/api/calibration/parity/real", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ trial_id: ACTIVE_TRIAL.trial_id }),
      });
      if (!res.ok) {
        tb.innerHTML = `<tr><td colspan="3" class="muted">当前日志缺少配对二值触觉通道</td></tr>`;
        return;
      }
      const d = await res.json();
      const rows = FINGERS.map((f) => {
        const pf = d.per_finger[f];
        const afrPct = (pf.afr_gap * 100).toFixed(1);
        const cls = Math.abs(pf.afr_gap) > 0.15 || (pf.cop_error_mm != null && pf.cop_error_mm > 6.0) ? "warn" : "";
        return `<tr class="${cls}">
          <td>${FINGER_CN[f]}</td>
          <td class="num">${pf.afr_gap >= 0 ? "+" : ""}${afrPct}%</td>
          <td class="num">${pf.cop_error_mm != null ? pf.cop_error_mm.toFixed(1) + " mm" : "—"}</td>
        </tr>`;
      });
      tb.innerHTML = rows.join("");
    } catch (_) {
      tb.innerHTML = `<tr><td colspan="3" class="muted">分指对齐指标读取失败</td></tr>`;
    }
  }

  function renderReplayAllJointsTable() {
    const tbody = $("replay-all-joints");
    if (!tbody || !ACTIVE_TRIAL || !ACTIVE_FRAME_DATA) return;
    const order = ACTIVE_TRIAL.joint_order || [];
    const sortMode = $("replay-joint-sort") ? $("replay-joint-sort").value : "order";
    const selectedJointIdx = SCOPE_SELECTION.startsWith("joint:") ? Number(SCOPE_SELECTION.slice(6)) : -1;

    const hasTrack = Array.isArray(ACTIVE_FRAME_DATA.track_err_deg) && ACTIVE_FRAME_DATA.track_err_deg.length === order.length;
    const rows = order.map((name, i) => ({
      idx: i,
      name,
      q: ACTIVE_FRAME_DATA.q_deg[i],
      qs: ACTIVE_FRAME_DATA.sim_q_deg ? ACTIVE_FRAME_DATA.sim_q_deg[i] : null,
      u: ACTIVE_FRAME_DATA.target_deg[i],
      err: hasTrack ? ACTIVE_FRAME_DATA.track_err_deg[i] : ACTIVE_FRAME_DATA.err_deg[i],
      cmdErr: ACTIVE_FRAME_DATA.err_deg[i],
      cur: ACTIVE_FRAME_DATA.current_ma ? ACTIVE_FRAME_DATA.current_ma[i] : null,
    }));

    if (sortMode === "err") {
      rows.sort((a, b) => Math.abs(b.err) - Math.abs(a.err));
    } else if (sortMode === "current") {
      rows.sort((a, b) => Math.abs(b.cur ?? 0) - Math.abs(a.cur ?? 0));
    }

    tbody.innerHTML = rows.map((r) => {
      const isCrit = Math.abs(r.err) >= 12 || (r.cur != null && Math.abs(r.cur) >= 570);
      const isWarn = !isCrit && (Math.abs(r.err) >= 6 || (r.cur != null && Math.abs(r.cur) >= 510));
      const selCls = r.idx === selectedJointIdx ? "row-selected" : "";
      const rowCls = [isCrit ? "danger" : (isWarn ? "warn" : ""), selCls].filter(Boolean).join(" ");
      const errTip = hasTrack
        ? `跟差 u[t-1]-q[t]=${r.err >= 0 ? "+" : ""}${r.err.toFixed(2)}° · 本帧指令需求 u[t]-q[t]=${r.cmdErr >= 0 ? "+" : ""}${r.cmdErr.toFixed(2)}°`
        : `首帧指令需求 u[0]-q[0]=${r.cmdErr >= 0 ? "+" : ""}${r.cmdErr.toFixed(2)}°`;
      return `<tr class="${rowCls}" data-jidx="${r.idx}" title="${r.name} · ${errTip}（点击切主波形第 1 轨）">
        <td>${r.name.replace("right_", "").replace("_joint", "")}</td>
        <td class="num">${r.q.toFixed(1)}</td>
        <td class="num">${r.qs != null ? r.qs.toFixed(1) : "—"}</td>
        <td class="num">${r.u.toFixed(1)}</td>
        <td class="num">${r.err >= 0 ? "+" : ""}${r.err.toFixed(1)}</td>
        <td class="num">${r.cur != null ? r.cur.toFixed(0) : "—"}</td>
      </tr>`;
    }).join("");

    tbody.querySelectorAll("tr[data-jidx]").forEach((tr) => {
      tr.addEventListener("click", () => {
        setScopeSelection(`joint:${tr.dataset.jidx}`);
      });
    });
  }

  async function selectTrial(trialId, targetFrame = null) {
    stopPlay();
    const res = await fetch(`/api/trials/${encodeURIComponent(trialId)}`);
    if (!res.ok) return;
    ACTIVE_TRIAL = await res.json();
    ACTIVE_FRAME_IDX = 0;
    SHOW_VIDEO_MODE = false;
    SCOPE_SERIES_CACHE.clear();
    SCOPE_HOVER_X = null;
    renderVaultList();

    const objCn = SHAPE_CN[ACTIVE_TRIAL.object] || (ACTIVE_TRIAL.object === "unloaded" ? "空载" : ACTIVE_TRIAL.object);
    $("replay-title").textContent = `${ACTIVE_TRIAL.title} · ${objCn}`;
    const scrubber = $("replay-scrubber");
    scrubber.min = 0;
    scrubber.max = Math.max(0, ACTIVE_TRIAL.num_frames - 1);
    scrubber.value = 0;

    const vidEl = $("replay-sim-video");
    const vidBtn = $("btn-toggle-video");
    if (ACTIVE_TRIAL.has_sim_video) {
      vidEl.src = `/api/trials/${encodeURIComponent(ACTIVE_TRIAL.trial_id)}/video`;
      vidBtn.style.display = "inline-flex";
      vidBtn.textContent = "仿真视频";
    } else {
      vidBtn.style.display = "none";
      vidEl.style.display = "none";
      $("replay-3d-canvas").style.display = "block";
    }

    $("slice-t0").value = "0.00";
    $("slice-t1").value = Math.min(3.0, ACTIVE_TRIAL.duration_s).toFixed(2);
    updateSliceWindowHud();

    // Parity summary + async per-finger breakdown
    const sp = ACTIVE_TRIAL.sim_parity_summary;
    const om = ACTIVE_TRIAL.sim_object_meta;
    if (ACTIVE_TRIAL.sim_paired_source) {
      const pRows = [["配对仿真源", ACTIVE_TRIAL.sim_paired_source]];
      if (sp) {
        if (sp.time_aligned_taxel_iou != null) {
          pRows.push(["时间对齐触觉 IoU / 倍率", `${sp.time_aligned_taxel_iou} · ${sp.time_aligned_area_ratio}× (sim[k] vs real[k+1])`]);
        } else if (sp.taxel_iou != null) {
          pRows.push(["触觉 IoU / 过激活", `${sp.taxel_iou} · ${sp.area_ratio_sim_over_real}×`]);
        }
        if (sp.time_aligned_q_rmse_deg != null) {
          pRows.push(["时间对齐关节 RMSE", `${sp.time_aligned_q_rmse_deg}° (同帧均差 ${sp.mean_q_diff_deg}°)`]);
        } else if (sp.mean_q_diff_deg != null) {
          const uTxt = sp.target_align_err_deg != null ? ` (指令偏 ${sp.target_align_err_deg}°)` : "";
          pRows.push(["关节均差", `${sp.mean_q_diff_deg}°${uTxt}`]);
        }
        if (sp.replay_tactile_profile || sp.replay_clearance_mm != null) {
          pRows.push(["仿真皮肤配置", `${sp.replay_tactile_profile || "—"} · clearance=${sp.replay_clearance_mm ?? "?"}mm`]);
        }
        if (sp.physics_mismatch_warning) {
          pRows.push(["⚠ 回放物理错配", `<span style="color:#f59e0b;">${sp.physics_mismatch_warning}</span>`]);
        }
      }
      if (om) {
        pRows.push(["仿真交互物体", `${SHAPE_CN[om.shape] || om.shape} Ø${(om.radius_mm * 2).toFixed(0)}×${om.height_mm.toFixed(0)}mm`]);
      }
      $("real2sim-parity-tbody").innerHTML = pRows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
    } else {
      $("real2sim-parity-tbody").innerHTML = `<tr><td colspan="2" class="muted">尚未配对仿真，可在“复现 & AI切片”页运行 PhysX</td></tr>`;
    }
    loadPerFingerParityForActiveTrial();

    // Real hardware config summary & init health
    const ih = ACTIVE_TRIAL.init_health || {};
    const cfgRows = [];
    if (ih.mit_kp_summary) cfgRows.push(["MIT kp / kd", `${ih.mit_kp_summary} / ${ih.mit_kd_summary || "—"}`]);
    if (ih.hardware_profile) cfgRows.push(["关节 Profile", ih.hardware_profile]);
    if (ih.anti_windup_margin_deg != null || ih.anti_windup_active_pct != null) {
      const mTxt = ih.anti_windup_margin_deg != null ? `${ih.anti_windup_margin_deg}°` : "—";
      const awAct = ih.anti_windup_active_pct != null
        ? ` (触发 ${ih.anti_windup_active_frames ?? "?"}帧 / ${ih.anti_windup_active_pct}%)`
        : "";
      cfgRows.push(["防积分饱和 AW", `${mTxt}${awAct}`]);
    }
    if (ih.track_err_med_deg != null) {
      cfgRows.push(["跟踪残差 u[t-1]-q", `中位 ${ih.track_err_med_deg}° · P95 ${ih.track_err_p95_deg}°`]);
    }
    if (ih.arm_alignment_status) {
      const rv = Array.isArray(ih.arm_rotvec) ? ` [${ih.arm_rotvec.join(", ")}]` : "";
      cfgRows.push(["手臂对齐", `${ih.arm_alignment_status}${rv}`]);
    }
    if (ih.collision_frames != null || ih.motor_fault_frames) {
      const collN = ih.collision_frames || 0;
      const fltN = ih.motor_fault_frames || 0;
      cfgRows.push(["真实碰撞 / 故障", `${collN} 帧碰撞 · ${fltN} 帧故障${(collN || fltN) ? " ⚠" : ""}`]);
    }
    if (ih.highload_0x900_frames) {
      cfgRows.push(["高载状态 0x900", `${ih.highload_0x900_frames} 帧 (${ih.highload_0x900_pct}%)`]);
    }
    if (ih.baseline_neg_drift_channels) {
      cfgRows.push(["⚠ 基线负漂移", `<span style="color:#f59e0b;">${ih.baseline_neg_drift_channels}</span>`]);
    }
    if (ih.init_temp_max_c != null) cfgRows.push(["初始最高温", `${ih.init_temp_max_c} °C`]);
    $("trial-cfg-tbody").innerHTML = cfgRows.length
      ? cfgRows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("")
      : `<tr><td colspan="2" class="muted">无额外 MIT / 手臂配置记录</td></tr>`;
    renderPadChips($("replay-pad-strip"), ih.palm_pad_hit_pct, "%");

    const ihEntries = Object.entries(ih).filter(([, v]) => v !== null && v !== undefined && typeof v !== "object");
    $("init-health-tbody").innerHTML = ihEntries.length
      ? ihEntries.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("")
      : `<tr><td colspan="2" class="muted">无初始化记录</td></tr>`;

    // Populate Track 0 selector (multi-joint groups + all 21 individual joints)
    const jSel = $("scope-joint-select");
    if (jSel && ACTIVE_TRIAL.joint_order) {
      const groupOpts = SCOPE_GROUPS.map((g) => `<option value="${g.id}">${g.label}</option>`).join("");
      const singleOpts = ACTIVE_TRIAL.joint_order
        .map((jn, i) => `<option value="joint:${i}">${jn.replace("right_", "").replace("_joint", "")}</option>`)
        .join("");
      jSel.innerHTML =
        `<optgroup label="多关节同屏对比">${groupOpts}</optgroup>` +
        `<optgroup label="单关节详查 (实测/目标/仿真)">${singleOpts}</optgroup>`;
      jSel.value = SCOPE_SELECTION;
      if (!jSel.value) {
        SCOPE_SELECTION = "group:mcp5";
        jSel.value = SCOPE_SELECTION;
      }
      await setScopeSelection(SCOPE_SELECTION);
    }

    // Grouped anomalies (unclipped single-scroll stack!) + human events
    const anomTypeCn = {
      init_grasp_error: "初始抓握偏心",
      joint_tracking_lag: "关节跟踪滞后",
      current_saturation: "电机电流饱和",
      tactile_blank: "五指触觉全空",
      finger_zero_touch: "单指全程零触觉",
      bus_timing_jitter: "总线通信抖动",
      motor_fault_or_collision: "真实碰撞/异常故障",
      motor_highload_0x900: "高载状态 0x900",
      baseline_negative_drift: "基线系统负漂移",
      palm_contact_real: "实机掌心触发",
    };
    const allAnoms = ACTIVE_TRIAL.anomalies || [];
    const evs = ACTIVE_TRIAL.events || [];
    if ($("tab-anom-count")) {
      const totalCnt = allAnoms.length + evs.length;
      const hasAnyCrit = allAnoms.some((a) => a.severity === "critical");
      $("tab-anom-count").textContent = String(totalCnt);
      $("tab-anom-count").className = `badge mono ${hasAnyCrit ? "danger" : (totalCnt > 0 ? "warn" : "neutral")}`;
    }

    if ($("replay-events-list")) {
      $("replay-events-list").innerHTML = evs.length
        ? evs.map((ev, i) => `<div class="anomaly-row event-row" data-ev-idx="${i}">
            <div><b>[人工事件 #${ev.frame ?? "?"} · ${ev.elapsed_s ?? 0}s]</b> ${ev.label}</div>
            ${ev.detail ? `<div class="anomaly-row-msg">${ev.detail}</div>` : ""}
          </div>`).join("")
        : "";
      $("replay-events-list").querySelectorAll("[data-ev-idx]").forEach((el) => {
        el.addEventListener("click", () => {
          const ev = evs[Number(el.dataset.evIdx)];
          if (ev && ev.frame != null) seekFrame(Number(ev.frame));
        });
      });
    }

    if (!allAnoms.length) {
      $("anomaly-list").innerHTML = `<div class="muted" style="padding:4px 0;">未检出自动异常</div>`;
    } else {
      const byType = new Map();
      allAnoms.forEach((a, idx) => {
        if (!byType.has(a.type)) byType.set(a.type, []);
        byType.get(a.type).push({ ...a, _idx: idx });
      });
      $("anomaly-list").innerHTML = Array.from(byType.entries()).map(([tp, items], gIdx) => {
        const hasCrit = items.some((x) => x.severity === "critical");
        const rowsHtml = items.map((a) => {
          const dur = Math.max(0, Number(a.t_end) - Number(a.t_start)).toFixed(2);
          return `<div class="anomaly-row ${a.severity}" data-idx="${a._idx}">
            <div class="mono"><b>${a.t_start}s–${a.t_end}s</b> (${dur}s · #${a.frame_start}–${a.frame_end})</div>
            <div class="anomaly-row-msg">${a.message}</div>
          </div>`;
        }).join("");
        return `<details class="anom-group" ${gIdx === 0 ? "open" : ""}>
          <summary>
            <span class="anom-title-wrap">${anomTypeCn[tp] || tp}</span>
            <span class="badge ${hasCrit ? "danger" : "warn"} mono">${items.length}</span>
          </summary>
          <div class="anom-group-items">${rowsHtml}</div>
        </details>`;
      }).join("");
      $("anomaly-list").querySelectorAll(".anomaly-row").forEach((el) => {
        el.addEventListener("click", () => {
          const a = allAnoms[Number(el.dataset.idx)];
          seekFrame(a.frame_start);
          $("slice-t0").value = Math.max(0, a.t_start - 0.5).toFixed(2);
          $("slice-t1").value = Math.min(ACTIVE_TRIAL.duration_s, a.t_end + 0.5).toFixed(2);
          updateSliceWindowHud();
        });
      });
    }

    renderAnomalyBar();
    renderScopes();
    if (ACTIVE_TRIAL.num_frames > 0) {
      const initIdx = targetFrame !== null
        ? targetFrame
        : (ACTIVE_TRIAL.has_sim_object && ACTIVE_TRIAL.num_frames > 80 ? 75 : 0);
      await seekFrame(initIdx);
    }
  }

  async function seekFrame(idx) {
    if (!ACTIVE_TRIAL || ACTIVE_TRIAL.num_frames === 0) return;
    ACTIVE_FRAME_IDX = Math.max(0, Math.min(idx, ACTIVE_TRIAL.num_frames - 1));
    $("replay-scrubber").value = ACTIVE_FRAME_IDX;
    const res = await fetch(`/api/trials/${encodeURIComponent(ACTIVE_TRIAL.trial_id)}/frame/${ACTIVE_FRAME_IDX}`);
    if (!res.ok) return;
    ACTIVE_FRAME_DATA = await res.json();
    $("replay-time-hud").textContent = `${ACTIVE_FRAME_DATA.t_s.toFixed(2)}s / ${ACTIVE_TRIAL.duration_s.toFixed(2)}s (#${ACTIVE_FRAME_IDX})`;

    if (SHOW_VIDEO_MODE && ACTIVE_TRIAL.has_sim_video) {
      const vid = $("replay-sim-video");
      if (Number.isFinite(vid.duration) && vid.duration > 0) {
        vid.currentTime = Math.min(vid.duration, ACTIVE_FRAME_DATA.t_s);
      }
    } else {
      redrawReplay3D();
    }

    renderTactilePanel(
      $("replay-tactile-canvas"),
      ACTIVE_FRAME_DATA.touch_raw_115,
      ACTIVE_FRAME_DATA.touch_bits_115,
      $("replay-tactile-mode").value,
      ACTIVE_FRAME_DATA.sim_touch_bits_115
    );

    const obj = ACTIVE_FRAME_DATA.sim_object;
    if (obj) {
      const spTxt = ACTIVE_FRAME_DATA.sim_obj_speed_rad_s != null
        ? ` · ωz ${ACTIVE_FRAME_DATA.sim_obj_speed_rad_s.toFixed(2)} vs ${(ACTIVE_FRAME_DATA.command_rad_s ?? 0).toFixed(2)} rad/s`
        : "";
      const palmTxt = obj.palm_contact ? " · ⚠ 触掌" : "";
      $("replay-3d-hud").textContent = `青:实机 · 橙:仿真 · 金:${SHAPE_CN[obj.shape] || obj.shape} (倾角 ${obj.tilt_deg}°)${spTxt}${palmTxt}`;
    } else if (ACTIVE_FRAME_DATA.fk_sim) {
      $("replay-3d-hud").textContent = "青：实机手 · 橙：PhysX 仿真手";
    } else {
      $("replay-3d-hud").textContent = "青：实机手（未配对仿真，可在右侧“复现 & AI切片”中运行 PhysX）";
    }

    if (ACTIVE_FRAME_DATA.touch_bits_115) {
      const lit = ACTIVE_FRAME_DATA.touch_bits_115.reduce((a, b) => a + b, 0);
      if (ACTIVE_FRAME_DATA.sim_touch_bits_115) {
        const sLit = ACTIVE_FRAME_DATA.sim_touch_bits_115.reduce((a, b) => a + b, 0);
        $("replay-tactile-summary").textContent = `实${lit}/仿${sLit}`;
      } else {
        $("replay-tactile-summary").textContent = `${lit}/115`;
      }
    } else {
      $("replay-tactile-summary").textContent = "无触觉通道";
    }

    renderReplayAllJointsTable();

    if ($("replay-frame-flags")) {
      const flagParts = [];
      if (ACTIVE_FRAME_DATA.collision_active) flagParts.push("⚠ 真实碰撞锁存");
      else if (ACTIVE_FRAME_DATA.motor_fault) flagParts.push("⚠ 电机异常状态");
      if (ACTIVE_FRAME_DATA.motor_highload_0x900) flagParts.push("高载 0x900");
      const awCnt = Number(ACTIVE_FRAME_DATA.anti_windup_count || (ACTIVE_FRAME_DATA.anti_windup_clamped ? ACTIVE_FRAME_DATA.anti_windup_clamped.length : 0));
      if (awCnt > 0) {
        const awNames = (ACTIVE_FRAME_DATA.anti_windup_clamped && ACTIVE_FRAME_DATA.anti_windup_clamped.length)
          ? ACTIVE_FRAME_DATA.anti_windup_clamped.join(",")
          : `${awCnt}关节`;
        flagParts.push(`AW限幅: ${awNames}`);
      }
      if (ACTIVE_FRAME_DATA.palm_pads_delta) {
        const hitPads = Object.entries(ACTIVE_FRAME_DATA.palm_pads_delta)
          .filter(([, v]) => v > 120)
          .map(([k, v]) => `${k}=${v.toFixed(0)}`);
        if (hitPads.length) flagParts.push(`当前帧触压: ${hitPads.join(" ")}`);
      }
      $("replay-frame-flags").textContent = flagParts.join(" · ");
      $("replay-frame-flags").style.color = (ACTIVE_FRAME_DATA.collision_active || ACTIVE_FRAME_DATA.motor_fault) ? "#f87171" : "#f59e0b";
    }

    renderScopes();
    renderReplaySensorBars();
  }

  function renderAnomalyBar() {
    const canvas = $("scrubber-anomaly-bar");
    if (!canvas || !ACTIVE_TRIAL) return;
    const { ctx, w, h } = fitCanvas(canvas);
    ctx.fillStyle = "#0c0f14";
    ctx.fillRect(0, 0, w, h);
    const dur = Math.max(ACTIVE_TRIAL.duration_s, 1e-3);
    (ACTIVE_TRIAL.anomalies || []).forEach((a) => {
      const x0 = (a.t_start / dur) * w;
      const x1 = Math.max(x0 + 3, (a.t_end / dur) * w);
      ctx.fillStyle = a.severity === "critical" ? "rgba(220,38,38,0.75)" : "rgba(217,119,6,0.62)";
      ctx.fillRect(x0, 2, x1 - x0, h - 4);
    });
    (ACTIVE_TRIAL.events || []).forEach((ev) => {
      const tEv = ev.elapsed_s != null ? Number(ev.elapsed_s) : (ev.frame != null ? Number(ev.frame) / Math.max(ACTIVE_TRIAL.rate_hz || 20, 1) : null);
      if (tEv == null || !Number.isFinite(tEv)) return;
      const x = Math.max(1, Math.min(w - 2, (tEv / dur) * w));
      ctx.fillStyle = "#38bdf8";
      ctx.fillRect(x - 1, 0, 2.5, h);
    });
  }

  function _nearestSeriesIndex(ts, targetT) {
    let lo = 0, hi = ts.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (ts[mid] < targetT) lo = mid + 1; else hi = mid;
    }
    if (lo > 0 && Math.abs(ts[lo - 1] - targetT) < Math.abs(ts[lo] - targetT)) return lo - 1;
    return lo;
  }

  function renderScopes() {
    const canvas = $("replay-scopes-canvas");
    if (!canvas || !ACTIVE_TRIAL) return;
    const { ctx, w, h } = fitCanvas(canvas);
    ctx.fillStyle = "#0c0f14";
    ctx.fillRect(0, 0, w, h);

    const s = ACTIVE_TRIAL.series;
    const ts = s.t_s || [];
    if (ts.length < 2) return;
    const dur = Math.max(ts[ts.length - 1], 1e-3);
    const padL = 58, padR = 12, padT = 4, padB = 12;
    const plotW = Math.max(20, w - padL - padR);
    const numTracks = 4;
    const trackH = (h - padT - padB) / numTracks;

    // Highlight active slice window
    const s0 = Number($("slice-t0").value) || 0, s1 = Number($("slice-t1").value) || 0;
    const sx0 = padL + (Math.min(s0, s1) / dur) * plotW;
    const sx1 = padL + (Math.max(s0, s1) / dur) * plotW;
    ctx.fillStyle = "rgba(37, 99, 235, 0.16)";
    ctx.fillRect(sx0, padT, Math.max(2, sx1 - sx0), h - padT - padB);

    function drawTrack(idx, label, curves, yMaxHint) {
      const yTop = padT + idx * trackH + 2;
      const th = Math.max(12, trackH - 5);
      ctx.strokeStyle = "rgba(255,255,255,0.06)";
      ctx.strokeRect(padL, yTop, plotW, th);

      let ymax = yMaxHint || 1;
      let ymin = 0;
      curves.forEach((c) => c.vals.forEach((v) => {
        if (v > ymax) ymax = v;
        if (v < ymin) ymin = v;
      }));
      if (ymin < 0 && ymax < Math.abs(ymin)) ymax = Math.abs(ymin);

      ctx.fillStyle = "#9aa5b6";
      ctx.font = "10px monospace";
      ctx.fillText(label, 4, yTop + 10);
      ctx.fillText(ymax.toFixed(0), 4, yTop + 21);

      curves.forEach((c) => {
        if (!c.vals || !c.vals.length) return;
        ctx.strokeStyle = c.color;
        ctx.lineWidth = c.width || 1.25;
        ctx.beginPath();
        c.vals.forEach((v, k) => {
          if (k >= ts.length) return;
          const x = padL + (ts[k] / dur) * plotW;
          const y = yTop + th - ((v - ymin) / Math.max(ymax - ymin, 1e-6)) * th;
          if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();
      });

      let lx = padL + plotW - 4;
      ctx.font = "9.5px sans-serif";
      ctx.textAlign = "right";
      for (let ci = curves.length - 1; ci >= 0; ci--) {
        const c = curves[ci];
        if (!c.name || !c.vals || !c.vals.length) continue;
        ctx.fillStyle = c.color;
        ctx.fillText(c.name, lx, yTop + 10);
        lx -= ctx.measureText(c.name).width + 9;
      }
      ctx.textAlign = "left";
    }

    // Track 0: Multi-joint comparison group OR single joint (target / real / sim)
    let singleJointData = null;
    let track0Curves = [];
    let track0Label = "关节°";
    if (SCOPE_SELECTION.startsWith("group:")) {
      const grp = SCOPE_GROUPS.find((g) => g.id === SCOPE_SELECTION);
      if (grp && ACTIVE_TRIAL.joint_order) {
        track0Label = grp.id === "group:mcp5" ? "5MCP°" : (grp.id === "group:thumb5" ? "拇指°" : (grp.id === "group:pip4" ? "4PIP°" : "4MPR°"));
        grp.joints.forEach((jn, gi) => {
          const jIdx = ACTIVE_TRIAL.joint_order.indexOf(jn);
          const jd = jIdx >= 0 ? SCOPE_SERIES_CACHE.get(jIdx) : null;
          if (jd && jd.q_real_deg && jd.q_real_deg.length) {
            track0Curves.push({ name: grp.shortNames[gi], vals: jd.q_real_deg, color: GROUP_COLORS[gi % GROUP_COLORS.length] });
          }
        });
      }
    } else if (SCOPE_SELECTION.startsWith("joint:")) {
      const jIdx = Number(SCOPE_SELECTION.slice(6));
      singleJointData = SCOPE_SERIES_CACHE.get(jIdx) || null;
      if (singleJointData && singleJointData.q_real_deg && singleJointData.q_real_deg.length) {
        track0Label = singleJointData.joint_name.replace("right_", "").replace("_joint", "").slice(0, 7) + "°";
        track0Curves = [
          { name: "目标", vals: singleJointData.target_deg || [], color: "rgba(226,232,240,0.55)" },
          { name: "实机", vals: singleJointData.q_real_deg || [], color: "#38bdf8" },
        ];
        if (singleJointData.q_sim_deg && singleJointData.q_sim_deg.length) {
          track0Curves.push({ name: "仿真", vals: singleJointData.q_sim_deg, color: "#f97316" });
        }
      }
    }

    if (track0Curves.length) {
      drawTrack(0, track0Label, track0Curves, 30);
    } else {
      drawTrack(0, "偏差°", [
        { name: "最大偏差", vals: s.max_abs_err_deg || [], color: "#f59e0b" },
        { name: "拇指MCP", vals: s.thumb_mcp_err_deg || [], color: "#38bdf8" },
      ], 15);
    }

    // Track 1: Current mA (full hand peak + selected single joint if applicable)
    if (s.peak_current_ma && s.peak_current_ma.length) {
      const curCurves = [{ name: "全手峰值", vals: s.peak_current_ma, color: "#f97316" }];
      if (singleJointData && singleJointData.current_ma && singleJointData.current_ma.length) {
        curCurves.push({ name: "所选关节", vals: singleJointData.current_ma, color: "#38bdf8" });
      }
      drawTrack(1, "电流mA", curCurves, 600);
    } else {
      drawTrack(1, "最大差°", [{ name: "全手最大偏差", vals: s.max_abs_err_deg || [], color: "#f59e0b" }], 15);
    }

    // Track 2: Tactile active taxels
    if (s.sim_total_active_taxels && s.sim_total_active_taxels.length) {
      drawTrack(2, "触觉数", [
        { name: "仿真触发", vals: s.sim_total_active_taxels, color: "#ef4444" },
        { name: "实机触发", vals: s.real_total_active_taxels || [], color: "#38bdf8" },
      ], 25);
    } else if (s.real_total_active_taxels && s.real_total_active_taxels.length) {
      const fAct = s.finger_active_taxels || {};
      drawTrack(2, "触觉数", FINGERS.map((f) => ({ name: FINGER_CN[f], vals: fAct[f] || [], color: FINGER_COLORS[f] })), 10);
    } else {
      drawTrack(2, "动作RMS", [{ name: "Action RMS", vals: s.action_rms || [], color: "#a855f7" }], 1.0);
    }

    // Track 3: Sim object speed vs command (or loop lag ms)
    if (s.sim_obj_speed_rad_s && s.sim_obj_speed_rad_s.length) {
      drawTrack(3, "转速ωz", [
        { name: "目标指令", vals: s.command_rad_s || [], color: "rgba(226,232,240,0.55)" },
        { name: "仿真物体ωz", vals: s.sim_obj_speed_rad_s, color: "#f97316" },
      ], 1.0);
    } else {
      drawTrack(3, "延时ms", [{ name: "通信延时", vals: s.loop_lag_ms || [], color: "#2dd4bf" }], 25);
    }

    // Current playback cursor (solid white)
    if (ACTIVE_FRAME_DATA) {
      const cx = padL + (ACTIVE_FRAME_DATA.t_s / dur) * plotW;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.25;
      ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, h - padB); ctx.stroke();
    }

    // Interactive hover cursor (dashed cyan) + exact value readout
    if (SCOPE_HOVER_X != null && SCOPE_HOVER_X >= padL && SCOPE_HOVER_X <= padL + plotW) {
      ctx.save();
      ctx.strokeStyle = "rgba(56, 189, 248, 0.75)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(SCOPE_HOVER_X, padT); ctx.lineTo(SCOPE_HOVER_X, h - padB); ctx.stroke();
      ctx.restore();

      const frac = (SCOPE_HOVER_X - padL) / plotW;
      const k = _nearestSeriesIndex(ts, frac * dur);
      const parts = [`t=${ts[k].toFixed(2)}s`];
      if (track0Curves.length && track0Curves[0].vals[k] != null) {
        if (singleJointData) {
          const qv = singleJointData.q_real_deg[k];
          const uv = singleJointData.target_deg[k];
          parts.push(`实${qv}°/目${uv}°`);
        } else {
          const first3 = track0Curves.slice(0, 3).map((c) => `${c.name}:${c.vals[k]}°`).join(" ");
          parts.push(first3);
        }
      }
      if (s.peak_current_ma && s.peak_current_ma[k] != null) parts.push(`峰流${s.peak_current_ma[k]}mA`);
      if (s.real_total_active_taxels && s.real_total_active_taxels[k] != null) {
        const sAct = s.sim_total_active_taxels && s.sim_total_active_taxels[k] != null ? `/仿${s.sim_total_active_taxels[k]}` : "";
        parts.push(`触实${s.real_total_active_taxels[k]}${sAct}`);
      }
      if (s.sim_obj_speed_rad_s && s.sim_obj_speed_rad_s[k] != null) {
        parts.push(`ωz ${s.sim_obj_speed_rad_s[k]}`);
      } else if (s.loop_lag_ms && s.loop_lag_ms[k] != null) {
        parts.push(`延时${s.loop_lag_ms[k]}ms`);
      }
      if ($("scope-hover-readout")) $("scope-hover-readout").textContent = parts.join(" · ");
    }
  }

  function updateSliceWindowHud() {
    $("slice-window-hud").textContent = `切片窗：[${Number($("slice-t0").value).toFixed(2)}s, ${Number($("slice-t1").value).toFixed(2)}s]`;
    renderScopes();
    renderReplaySensorBars();
  }

  function stopPlay() {
    PLAYING = false;
    if (PLAY_TIMER) { clearInterval(PLAY_TIMER); PLAY_TIMER = null; }
    $("btn-play").textContent = "播放";
  }

  function togglePlay() {
    if (!ACTIVE_TRIAL || ACTIVE_TRIAL.num_frames <= 1) return;
    if (PLAYING) { stopPlay(); return; }
    PLAYING = true;
    $("btn-play").textContent = "暂停";
    const speed = Number($("replay-speed").value) || 1.0;
    const step = Math.max(1, Math.round(ACTIVE_TRIAL.rate_hz / 20));
    PLAY_TIMER = setInterval(() => {
      const next = ACTIVE_FRAME_IDX + step;
      if (next >= ACTIVE_TRIAL.num_frames) { stopPlay(); return; }
      seekFrame(next);
    }, Math.max(25, Math.round(50 / speed)));
  }

  // ---------- RevoLab PhysX 复现桥接 ----------
  function setBridgeRunningUI(jobId) {
    ACTIVE_BRIDGE_JOB_ID = jobId;
    const stopBtn = $("btn-stop-bridge");
    if (stopBtn) stopBtn.style.display = jobId ? "inline-flex" : "none";
  }

  function pollBridgeJob(jobId) {
    if (BRIDGE_POLL_TIMER) { clearInterval(BRIDGE_POLL_TIMER); BRIDGE_POLL_TIMER = null; }
    setBridgeRunningUI(jobId);
    const el = $("bridge-status");
    BRIDGE_POLL_TIMER = setInterval(async () => {
      try {
        const jr = await fetch(`/api/revolab/jobs/${jobId}`);
        if (!jr.ok) {
          clearInterval(BRIDGE_POLL_TIMER); BRIDGE_POLL_TIMER = null; setBridgeRunningUI(null);
          return;
        }
        const jd = await jr.json();
        if (jd.status === "running") {
          el.style.color = "#38bdf8";
          el.textContent = `${jd.gui ? "Isaac Sim 视口" : "PhysX"} 运行中 (${jobId})...\n${(jd.log_tail || "").split("\n").slice(-2).join("\n")}`;
        } else {
          clearInterval(BRIDGE_POLL_TIMER); BRIDGE_POLL_TIMER = null; setBridgeRunningUI(null);
          if (jd.status === "completed") {
            el.style.color = "#10b981";
            el.textContent = "PhysX 动作复现完成，正在刷新 3D 物体场景与触觉对齐...";
            await loadTrialVault(ACTIVE_TRIAL ? ACTIVE_TRIAL.trial_id : jd.trial_id);
          } else {
            el.style.color = "#f87171";
            el.textContent = `复现退出 (code=${jd.returncode})\n${jd.log_tail || ""}`;
          }
        }
      } catch (err) {
        clearInterval(BRIDGE_POLL_TIMER); BRIDGE_POLL_TIMER = null; setBridgeRunningUI(null);
        el.style.color = "#f87171";
        el.textContent = `状态轮询异常：${err}`;
      }
    }, 1500);
  }

  async function loadRevolabStatus() {
    try {
      const res = await fetch("/api/revolab/status");
      REVOLAB_STATUS = await res.json();
      const el = $("bridge-status");
      el.textContent = REVOLAB_STATUS.diagnosis_zh;
      el.style.color = REVOLAB_STATUS.ready ? "#10b981" : "#f59e0b";

      const sel = $("bridge-lt-cfg");
      const cfgs = REVOLAB_STATUS.available_low_torque_cfgs || [];
      sel.innerHTML = `<option value="">默认基准环境 (11/19 environment.pt)</option>` +
        cfgs.slice(-8).reverse().map((c) => `<option value="${c}">${c.split("/").pop()}</option>`).join("");

      if (REVOLAB_STATUS.active_job_id) pollBridgeJob(REVOLAB_STATUS.active_job_id);
    } catch (_) {}
  }

  async function triggerRevolabReplay(gui) {
    if (!ACTIVE_TRIAL) return;
    const el = $("bridge-status");
    el.style.color = "#9aa5b6";
    el.textContent = gui ? "正在拉起 Isaac Sim 3D 视口（含匹配物体与尺度）..." : "正在提交 RevoLab PhysX 后台复现...";
    const res = await fetch("/api/revolab/replay", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        trial_id: ACTIVE_TRIAL.trial_id,
        mode: $("bridge-mode").value,
        low_torque_cfg: $("bridge-lt-cfg").value || null,
        gui,
        record_video: !gui && Boolean($("chk-bridge-video") && $("chk-bridge-video").checked),
      }),
    });
    const d = await res.json();
    if (!res.ok) {
      el.style.color = "#f87171";
      el.textContent = d.detail || "启动失败";
      return;
    }
    if (!d.launched) {
      el.style.color = "#f59e0b";
      el.textContent = `${d.reason}\n\n可直接执行：\n${d.command}`;
      return;
    }
    el.style.color = "#38bdf8";
    el.textContent = `复现任务已启动 (${d.job_id})，等待 PhysX 初始化...`;
    pollBridgeJob(d.job_id);
  }

  async function stopActiveBridgeJob() {
    if (!ACTIVE_BRIDGE_JOB_ID) return;
    const jid = ACTIVE_BRIDGE_JOB_ID;
    const el = $("bridge-status");
    el.textContent = `正在停止任务 ${jid}...`;
    await fetch(`/api/revolab/jobs/${jid}/stop`, { method: "POST" });
    if (BRIDGE_POLL_TIMER) { clearInterval(BRIDGE_POLL_TIMER); BRIDGE_POLL_TIMER = null; }
    setBridgeRunningUI(null);
    el.style.color = "#f59e0b";
    el.textContent = `已手动停止复现任务 (${jid})`;
    await loadTrialVault(ACTIVE_TRIAL ? ACTIVE_TRIAL.trial_id : null);
  }

  function setCalibViewMode(mode) {
    CALIB_VIEW_MODE = mode === "analysis" ? "analysis" : "capture";
    const grid = $("calib-center-grid");
    if (grid) grid.className = `calib-center-grid view-${CALIB_VIEW_MODE}`;
    document.querySelectorAll("#calib-view-modes .seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.calibView === CALIB_VIEW_MODE);
    });
    const finger = $("calib-finger") ? $("calib-finger").value : "thumb";
    setTimeout(() => {
      renderCalibCADGuide(finger, (LAST_CALIB_DATA && LAST_CALIB_DATA.result && LAST_CALIB_DATA.result.finger === finger) ? LAST_CALIB_DATA.result.flagged_official_ids : []);
      if (CALIB_VIEW_MODE === "analysis") {
        if (LAST_CALIB_DATA && LAST_CALIB_DATA.response_matrix_preview && LAST_CALIB_DATA.result && LAST_CALIB_DATA.result.finger === finger) {
          renderCalibMatrix(LAST_CALIB_DATA.response_matrix_preview, LAST_CALIB_DATA.result);
        } else {
          clearCalibMatrixPlaceholder(finger);
        }
      }
    }, 15);
  }

  async function syncPulseConfigToBackend() {
    const finger = $("calib-finger") ? $("calib-finger").value : "index";
    const enabled = Boolean($("chk-auto-latch") && $("chk-auto-latch").checked);
    const trigger_th = Math.max(20, Number($("auto-latch-th") ? $("auto-latch-th").value : 100) || 100);
    try {
      await fetch("/api/calibration/live/pulse_config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled, finger, trigger_th }),
      });
    } catch (_) {}
  }

  async function commitShortPulseEvent(pulse) {
    const finger = $("calib-finger").value;
    const ptId = Number($("calib-point-id").value) || 1;
    const res = await fetch("/api/calibration/live/commit_pulse", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ finger, official_sensor_id: ptId, pulse }),
    });
    const d = await res.json();
    const st = $("calib-live-status");
    if (!res.ok) {
      if (st) { st.style.color = "#f87171"; st.textContent = d.detail || "短脉冲保存失败"; }
      return;
    }
    playBeep(1046, 85);
    autoLatch.armed = true;
    autoLatch.lastCaptureMs = performance.now();
    const durTxt = d.duration_ms != null ? ` · ${d.duration_ms}ms波形` : "";
    autoLatch.lastCaptureMsg = `✅ 短脉冲已录【${FINGER_CN[finger]} · 孔 #${d.official_sensor_id}】（SDK#${d.peak_channel_1based}=${d.peak_max}${durTxt}）`;
    if (st) {
      st.style.color = "#10b981";
      st.textContent = `${FINGER_CN[finger]} #${d.official_sensor_id} 短脉冲已保存（SDK#${d.peak_channel_1based} 峰 ${d.peak_max}${durTxt}）· 进度 ${d.captured_count}/${d.total_taxels}`;
    }
    const capSet = new Set(d.captured_ids || []);
    let nextId = null;
    for (let k = ptId + 1; k <= d.total_taxels; k++) {
      if (!capSet.has(k)) { nextId = k; break; }
    }
    if (nextId === null) {
      for (let k = 1; k <= d.total_taxels; k++) {
        if (!capSet.has(k)) { nextId = k; break; }
      }
    }
    if (nextId !== null) $("calib-point-id").value = nextId;
    await refreshCalibStatus();
  }

  async function undoLastCalibPoint() {
    const finger = $("calib-finger").value;
    const res = await fetch("/api/calibration/live/undo", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ finger }),
    });
    const d = await res.json();
    const st = $("calib-live-status");
    if (res.ok && d.undone_id != null) {
      $("calib-point-id").value = d.undone_id;
      if (st) {
        st.style.color = "#f59e0b";
        st.textContent = `已撤销最近录入的【${FINGER_CN[finger]} · 孔 #${d.undone_id}】（剩余 ${d.captured_count}/${d.total_taxels}）`;
      }
    } else if (st) {
      st.style.color = "#9aa5b6";
      st.textContent = `${FINGER_CN[finger]} 当前没有可撤销的点位。`;
    }
    await refreshCalibStatus();
  }

  // ---------- 工作区 3：115 点触觉标定采数 ----------
  function syncCalibPointMax() {
    const finger = $("calib-finger").value;
    const maxPt = finger === "thumb" ? 31 : 21;
    const inp = $("calib-point-id");
    if (inp) {
      inp.max = maxPt;
      if (Number(inp.value) > maxPt || Number(inp.value) < 1) inp.value = 1;
    }
    if ($("btn-calib-pose-isolate")) {
      $("btn-calib-pose-isolate").textContent = finger === "thumb" ? "弯起四指 (测拇指)" : `弯起相邻指 (留${FINGER_CN[finger]})`;
    }
    syncPulseConfigToBackend();
    renderCalibFingerPills();
    const realRes = CALIB_STATUS && CALIB_STATUS.real_results ? CALIB_STATUS.real_results[finger] : null;
    if (realRes) {
      LAST_CALIB_DATA = { source: "real_persisted", result: realRes, response_matrix_preview: null };
      renderCalibResult(LAST_CALIB_DATA);
    } else {
      $("calib-overall-badge").textContent = "待求解";
      $("calib-overall-badge").className = "badge neutral";
      renderCalibCADGuide(finger);
      clearCalibMatrixPlaceholder(finger);
    }
  }

  function clearCalibMatrixPlaceholder(finger) {
    const canvas = $("calib-matrix-canvas");
    if (!canvas) return;
    const { ctx, w, h } = fitCanvas(canvas);
    ctx.fillStyle = "#0c0f14";
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "#64748b";
    ctx.font = "12px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(`等待 ${FINGER_CN[finger]} 实测矩阵求解`, w * 0.5, h * 0.5 - 6);
    ctx.font = "11px monospace";
    ctx.fillText("采满全部孔位或导入实测 JSON 后展示对角矩阵", w * 0.5, h * 0.5 + 14);
    ctx.textAlign = "left";
  }

  function renderCalibFingerPills() {
    const el = $("calib-finger-pills");
    if (!el || !CALIB_STATUS) return;
    const curFinger = $("calib-finger").value;
    const passedMap = CALIB_STATUS.real_calibrated_fingers || {};
    const sessMap = CALIB_STATUS.live_sessions || {};
    const doneCount = FINGERS.filter((f) => passedMap[f] === true).length;

    el.innerHTML = FINGERS.map((f) => {
      const tot = f === "thumb" ? 31 : 21;
      const cap = sessMap[f] ? sessMap[f].captured_count : 0;
      const passed = passedMap[f] === true;
      const cls = [
        "fp-pill",
        f === curFinger ? "selected" : "",
        passed ? "done" : (cap > 0 ? "partial" : ""),
      ].filter(Boolean).join(" ");
      return `<div class="${cls}" data-finger="${f}" title="${FINGER_CN[f]}: 已采 ${cap}/${tot}${passed ? " (已通过)" : ""}">
        <div>${FINGER_CN[f].slice(0, 1)}</div>
        <div>${passed ? "✓" : `${cap}/${tot}`}</div>
      </div>`;
    }).join("");
    el.querySelectorAll(".fp-pill").forEach((p) => {
      p.addEventListener("click", () => {
        $("calib-finger").value = p.dataset.finger;
        syncCalibPointMax();
      });
    });

    if ($("calib-tri-counts")) {
      const curS = sessMap[curFinger];
      const curTot = curFinger === "thumb" ? 31 : 21;
      const capN = curS ? curS.captured_count : 0;
      const hitN = curS && curS.valid_hit_count != null ? curS.valid_hit_count : capN;
      const wfN = curS && curS.waveform_event_count ? ` · 波形${curS.waveform_event_count}` : "";
      const stale = (CALIB_STATUS.stale_fingers || []).includes(curFinger);
      const solveTxt = stale
        ? "⚠ 已改点需重求"
        : (passedMap[curFinger] === true ? "✓ 求解通过" : (passedMap[curFinger] === false ? "✗ 门控未过" : "未求解"));
      $("calib-tri-counts").textContent = `已采 ${capN}/${curTot} · 有效命中 ${hitN}${wfN} · ${solveTxt}`;
    }

    if ($("calib-export-progress")) {
      const staleAll = CALIB_STATUS.stale_fingers || [];
      const staleNote = staleAll.length ? `（⚠ 过期未重求：${staleAll.join(",")}）` : "";
      $("calib-export-progress").textContent = `五指实测完成度：${doneCount}/5 指${doneCount === 5 && !staleAll.length ? "（可导出 verified: true）" : "（未满 5 指或有过期求解将拦截）"}${staleNote}`;
      $("calib-export-progress").style.color = (doneCount === 5 && !staleAll.length) ? "#10b981" : "#f59e0b";
    }
    const wiz = $("calib-wizard-bar");
    if (wiz) {
      const hasBase = Boolean(CALIB_STATUS.baseline_active);
      const anyCap = Object.values(sessMap).some((s) => s.captured_count > 0) || doneCount > 0;
      const states = [
        hasBase ? "done" : "active",
        doneCount === 5 ? "done" : (hasBase ? "active" : ""),
        doneCount === 5 ? "done" : (anyCap ? "active" : ""),
        doneCount === 5 ? "active" : "",
      ];
      wiz.querySelectorAll(".wiz-step").forEach((stEl, idx) => {
        stEl.className = `wiz-step ${states[idx] || ""}`;
      });
    }
  }

  async function refreshCalibStatus() {
    try {
      const res = await fetch("/api/calibration/status");
      if (!res.ok) return;
      CALIB_STATUS = await res.json();
      renderCalibFingerPills();
      syncCalibPointMax();
    } catch (_) {}
  }

  async function captureLiveCalibPoint(fromAutoLatch = false) {
    const finger = $("calib-finger").value;
    const ptId = Number($("calib-point-id").value) || 1;
    const freeMode = Boolean($("chk-calib-free-capture") && $("chk-calib-free-capture").checked);
    let curPeakVal = 0;
    if (LAST_LIVE_FRAME) {
      const fIdx = FINGERS.indexOf(finger);
      const vec = LAST_LIVE_FRAME.touch_delta_sdk_115 || LAST_LIVE_FRAME.touch_delta_115;
      if (fIdx >= 0 && vec) {
        const s0 = FINGER_SPLITS[fIdx], s1 = FINGER_SPLITS[fIdx + 1];
        let bestCh = 1, bestVal = -1e9;
        for (let i = s0; i < s1; i++) {
          const v = Number(vec[i]) || 0;
          if (v > bestVal) { bestVal = v; bestCh = i - s0 + 1; }
        }
        curPeakVal = Math.max(0, bestVal);
        if (!fromAutoLatch && !freeMode && curPeakVal >= 30) {
          const claimedBy = getClaimedSdkMap(finger, ptId);
          if (claimedBy[bestCh]) {
            const ok = window.confirm(
              `通道冲突提醒：当前峰值是 SDK#${bestCh}，它已被【孔 #${claimedBy[bestCh]}】占领！\n` +
              `确定仍要把它录入到【孔 #${ptId}】吗？（按“取消”可防误录）`
            );
            if (!ok) return;
          }
        }
      }
    }
    // Use short window (3 frames ≈ 0.2s) when logging a zero/unresponsive hole so previous hole's peak never leaks in
    const winFrames = curPeakVal < 30 ? 3 : 8;
    const res = await fetch("/api/calibration/live/capture_point", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ finger, official_sensor_id: ptId, window_frames: winFrames }),
    });
    const d = await res.json();
    const st = $("calib-live-status");
    if (!res.ok) {
      st.style.color = "#f87171";
      st.textContent = d.detail || "捕获失败";
      return;
    }
    playBeep(fromAutoLatch ? 1046 : 880, 85);
    autoLatch.armed = false;
    autoLatch.lastCaptureMs = performance.now();
    const peakNote = d.peak_max < 15 ? `无响应 (${d.peak_max} ΔADC)` : `命中 SDK#${d.peak_channel_1based}，峰值 ${d.peak_max}`;
    autoLatch.lastCaptureMsg = `✅ 已录入【${FINGER_CN[finger]} · 孔 #${d.official_sensor_id}】（${peakNote}）`;
    st.style.color = d.peak_max < 15 ? "#f59e0b" : "#10b981";
    st.textContent = `${FINGER_CN[finger]} #${d.official_sensor_id} 已捕获${fromAutoLatch ? " [自动锁存]" : ""}（${peakNote}）· 进度 ${d.captured_count}/${d.total_taxels}`;

    const capSet = new Set(d.captured_ids || []);
    let nextId = null;
    for (let k = ptId + 1; k <= d.total_taxels; k++) {
      if (!capSet.has(k)) { nextId = k; break; }
    }
    if (nextId === null) {
      for (let k = 1; k <= d.total_taxels; k++) {
        if (!capSet.has(k)) { nextId = k; break; }
      }
    }
    if (nextId !== null) $("calib-point-id").value = nextId;
    await refreshCalibStatus();
  }

  async function solveLiveCalibFinger() {
    const finger = $("calib-finger").value;
    const res = await fetch("/api/calibration/live/solve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ finger }),
    });
    const d = await res.json();
    const st = $("calib-live-status");
    if (!res.ok) {
      st.style.color = "#f87171";
      st.textContent = d.detail || "求解失败";
      return;
    }
    LAST_CALIB_DATA = d;
    await refreshCalibStatus();
    renderCalibResult(LAST_CALIB_DATA);
    st.style.color = d.result.passed ? "#10b981" : "#f59e0b";
    st.textContent = d.result.passed
      ? `${FINGER_CN[finger]} 实测双射通过门控并已持久化保存`
      : `${FINGER_CN[finger]} 存在异常点位 [${d.result.flagged_official_ids.join(", ")}]，请点击对应红点重采`;
  }

  async function deleteSingleCalibPoint(finger, ptId) {
    const res = await fetch("/api/calibration/live/delete_point", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ finger, official_sensor_id: Number(ptId) }),
    });
    const d = await res.json();
    const st = $("calib-live-status");
    if (!res.ok) {
      if (st) { st.style.color = "#f87171"; st.textContent = d.detail || "删除失败"; }
      return;
    }
    if (st) {
      st.style.color = d.existed ? "#f59e0b" : "#9aa5b6";
      st.textContent = d.existed
        ? `已独立清空【${FINGER_CN[finger]} · 孔 #${ptId}】（剩余 ${d.captured_count}/${d.total_taxels}，不影响其它孔）`
        : `【${FINGER_CN[finger]} · 孔 #${ptId}】本来就未采集。`;
    }
    $("calib-point-id").value = ptId;
    await refreshCalibStatus();
  }

  function showSelectedCalibPointDetail(finger, ptId) {
    const st = $("calib-live-status");
    if (!st || !CALIB_STATUS || !CALIB_STATUS.live_sessions) return;
    const sess = CALIB_STATUS.live_sessions[finger];
    const det = sess && sess.captured_details ? sess.captured_details[String(ptId)] : null;
    if (!det) {
      st.style.color = "#9aa5b6";
      st.textContent = `当前目标：【${FINGER_CN[finger]} · 孔 #${ptId}】（尚未采集）`;
      return;
    }
    const mainTxt = det.peak_val < 15 ? `无响应 (${det.peak_val})` : `主峰 SDK#${det.peak_ch}=${det.peak_val}`;
    const nbTxt = det.top2_val >= 15 ? ` · 邻点 SDK#${det.top2_ch}=${det.top2_val}` : "";
    st.style.color = "#38bdf8";
    st.textContent = `孔 #${ptId} 已录：${mainTxt}${nbTxt}（点「删此孔」或右键可单清，直接按空格可覆盖重采）`;
  }

  async function resetLiveCalibFinger() {
    const finger = $("calib-finger").value;
    await fetch("/api/calibration/live/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ finger }),
    });
    $("calib-point-id").value = 1;
    $("calib-live-status").style.color = "";
    $("calib-live-status").textContent = `${FINGER_CN[finger]} 实测采点已清空（0 点）`;
    await refreshCalibStatus();
  }

  async function uploadRealMatrixJson(file) {
    const st = $("calib-live-status");
    try {
      const payload = JSON.parse(await file.text());
      const res = await fetch("/api/calibration/bijection/solve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          finger: payload.finger || $("calib-finger").value,
          response_matrix: payload.response_matrix,
          baseline_std: payload.baseline_std,
        }),
      });
      const d = await res.json();
      if (!res.ok) {
        st.style.color = "#f87171";
        st.textContent = `实测矩阵求解失败：${d.detail}`;
        return;
      }
      $("calib-finger").value = d.result.finger;
      LAST_CALIB_DATA = d;
      await refreshCalibStatus();
      renderCalibResult(LAST_CALIB_DATA);
      st.style.color = d.result.passed ? "#10b981" : "#f59e0b";
      st.textContent = `已导入实测矩阵 (${FINGER_CN[d.result.finger]})：${d.result.passed ? "通过全部 3 重门控" : "门控拦截，需检查标红点"}`;
    } catch (err) {
      st.style.color = "#f87171";
      st.textContent = `JSON 解析失败：${err}`;
    }
  }

  async function runCurrentThresholdsFromTrial() {
    const trialId = $("parity-trial-select").value;
    const outEl = $("calib-th-result");
    if (!trialId) return;
    const res = await fetch("/api/calibration/thresholds/from_trial", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ trial_id: trialId, unloaded_seconds: 1.0, contact_current_delta_ma: 45.0 }),
    });
    const d = await res.json();
    if (!res.ok) {
      outEl.style.color = "#f87171";
      outEl.textContent = d.detail || "阈值标定失败";
      return;
    }
    const parts = FINGERS.map((f) => {
      const pf = d.per_finger[f];
      return `${FINGER_CN[f]} ${pf.median_on}/${pf.median_off} (σ=${pf.median_noise_std}, 活跃${pf.active_taxels}/${pf.total_taxels})`;
    });
    outEl.style.color = "#10b981";
    outEl.textContent = `空载基线：${d.unloaded_source}\n活跃点 ${d.active_taxels_observed}/115\n${parts.join("\n")}`;
  }

  function renderCalibResult(data) {
    const r = data.result;
    const m = r.metrics || {};
    $("calib-overall-badge").textContent = r.passed ? "实测通过" : "数学门控拦截";
    $("calib-overall-badge").className = `badge ${r.passed ? "ok" : "danger"}`;
    const r2OffTxt = m.psf_fit_r2_offdiag != null ? `R²_offdiag=${m.psf_fit_r2_offdiag}` : `R²=${m.psf_fit_r2}`;
    const bndTxt = m.sigma_hit_bound ? " ⚠触边界" : "";
    $("calib-psf-meta").textContent = `PSF σ=${m.fitted_psf_sigma_mm}mm${bndTxt} (${r2OffTxt} · 全矩阵=${m.psf_fit_r2} · 双向对=${m.reciprocal_pair_count ?? 0})`;

    const rows = [
      ["门控 1A · 严格双射", `${r.gates.bijection ? "通过" : "失败"}${m.direct_hit_count != null ? ` (直击 ${m.direct_hit_count}/${r.n_taxels})` : ""}`],
      ["门控 1B · 最小信噪比", `${m.min_snr}σ (${r.gates.snr_and_separation ? "通过" : "失败"})`],
      ["门控 1B · 峰次分离比", `${m.min_separation_ratio}×`],
      ["门控 1C · 距离-串扰 r", `${m.spearman_r_dist_crosstalk} (${r.gates.spatial_monotonicity ? "通过" : "失败"})`],
      ["拟合 PSF σ / 非对角 R²", `${m.fitted_psf_sigma_mm}mm${bndTxt} · R²_off=${m.psf_fit_r2_offdiag ?? "—"} (双向对=${m.reciprocal_pair_count ?? 0})`],
    ];
    $("calib-gates-tbody").innerHTML = rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("");
    $("calib-flagged").textContent = r.flagged_official_ids.length
      ? `真异常孔位 ID: [${r.flagged_official_ids.join(", ")}] — 请点击左侧红点重采或右键单删！`
      : "无真异常 — 全部点位通过严格双射与局部空间检验（局部邻点重叠已保留为有效硅胶扩散数据）。";
    $("calib-flagged").style.color = r.flagged_official_ids.length ? "#f87171" : "#10b981";

    const cBox = $("calib-coupling-box");
    if (cBox) {
      const pairs = r.local_coupling_pairs || [];
      const gs = r.gain_summary || {};
      const lines = [];
      if (pairs.length) {
        const topStr = pairs.slice(0, 6).map((p) => `#${p.hole_id}→#${p.neighbor_id} (${Math.round(p.ratio * 100)}%, ${p.dist_mm}mm)`).join(" · ");
        lines.push(`有效局部耦合 (${pairs.length} 对，不计异常)：${topStr}`);
      } else {
        lines.push("有效局部耦合：0 对（各传感点极度孤立）");
      }
      if (gs.active_count > 0) {
        const lowStr = (gs.low_gain_ids && gs.low_gain_ids.length) ? ` · 低敏点 [${gs.low_gain_ids.join(",")}]` : "";
        lines.push(`单体增益范围：${gs.min_peak} ~ ${gs.max_peak} ΔADC（中位 ${gs.median_peak} · 离散 ${gs.dispersion_ratio}×${lowStr}）`);
      }
      cBox.style.color = "#38bdf8";
      cBox.textContent = lines.join("\n");
    }

    renderCalibCADGuide(r.finger, r.flagged_official_ids);
    if (data.response_matrix_preview) {
      renderCalibMatrix(data.response_matrix_preview, r);
    } else {
      clearCalibMatrixPlaceholder(r.finger);
    }
  }

  function renderCalibCADGuide(finger, flaggedIds = []) {
    const canvas = $("calib-cad-canvas");
    if (!canvas || !META) return;
    const { ctx, w, h } = fitCanvas(canvas);
    ctx.fillStyle = "#0c0f14";
    ctx.fillRect(0, 0, w, h);

    const fMeta = META.hardware.fingers[finger];
    if (!fMeta) return;
    const uv = fMeta.uv_mm;
    const sess = (CALIB_STATUS && CALIB_STATUS.live_sessions) ? CALIB_STATUS.live_sessions[finger] : null;
    const capSet = new Set(sess ? sess.captured_ids : []);
    const flaggedSet = new Set(flaggedIds || []);
    const targetId = Number($("calib-point-id") ? $("calib-point-id").value : 1);
    const isPassed = CALIB_STATUS && CALIB_STATUS.real_calibrated_fingers && CALIB_STATUS.real_calibrated_fingers[finger] === true;
    $("calib-cad-meta").textContent = `${FINGER_CN[finger]} · 已采 ${capSet.size}/${uv.length} · 间距 ${fMeta.nn_pitch_min_mm}mm`;

    let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
    uv.forEach(([u, v]) => {
      if (u < minU) minU = u; if (u > maxU) maxU = u;
      if (v < minV) minV = v; if (v > maxV) maxV = v;
    });
    const sc = Math.min((w - 64) / Math.max(maxU - minU, 1), (h - 64) / Math.max(maxV - minV, 1));
    const midU = (minU + maxU) * 0.5, midV = (minV + maxV) * 0.5;
    const rNode = Math.max(6.2, Math.min(10.0, sc * 1.04));

    const hitboxes = [];
    uv.forEach(([u, v], i) => {
      const px = w * 0.5 + (u - midU) * sc;
      const py = h * 0.5 - (v - midV) * sc;
      const offId = fMeta.official_ids[i];
      hitboxes.push({ offId, px, py, r: rNode + 4 });
      const bad = flaggedSet.has(offId);
      const isTgt = offId === targetId;
      const isCap = capSet.has(offId) || isPassed;

      if (isTgt) {
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 1.6;
        ctx.beginPath(); ctx.arc(px, py, rNode + 4.5, 0, Math.PI * 2); ctx.stroke();
      }
      ctx.fillStyle = bad
        ? "rgba(220,38,38,0.40)"
        : (isCap ? "rgba(16,185,129,0.28)" : (isTgt ? "rgba(56,189,248,0.28)" : "rgba(255,255,255,0.05)"));
      ctx.strokeStyle = bad ? "#f87171" : (isTgt ? "#38bdf8" : (isCap ? "#10b981" : "#475569"));
      ctx.lineWidth = isTgt ? 2.0 : 1.3;
      ctx.beginPath(); ctx.arc(px, py, rNode, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

      ctx.fillStyle = isCap || isTgt || bad ? "#f8fafc" : "#94a3b8";
      ctx.font = rNode < 7.8 ? "600 8px monospace" : "600 9.5px monospace";
      ctx.textAlign = "center";
      ctx.fillText(String(offId), px, py + 3);
    });
    ctx.textAlign = "left";
    ctx.fillStyle = "#9aa5b6";
    ctx.font = "10px sans-serif";
    ctx.fillText("青圈=目标 · 绿=已采/通过 · 红=真异常 · 左键选点 · 右键单删此孔", 10, h - 10);
    CALIB_CAD_HITBOXES = hitboxes;
  }

  function renderCalibMatrix(rawMat, r) {
    const canvas = $("calib-matrix-canvas");
    if (!canvas || !rawMat) return;
    const { ctx, w, h } = fitCanvas(canvas);
    ctx.fillStyle = "#0c0f14";
    ctx.fillRect(0, 0, w, h);

    const n = r.n_taxels;
    const perm = r.sdk_channel_ids_by_official_sensor_id.map((x) => x - 1);
    const pad = 28;
    const side = Math.min(w - pad * 2, h - pad * 2);
    const x0 = (w - side) * 0.5, y0 = (h - side) * 0.5;
    const cell = side / n;

    let maxV = 1;
    rawMat.forEach((row) => row.forEach((v) => { if (v > maxV) maxV = v; }));

    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const val = rawMat[i][perm[j]] / maxV;
        ctx.fillStyle = `rgb(${i === j ? Math.round(20 + val * 30) : Math.round(val * 240)},${Math.round(val * 210)},${Math.round(40 + val * 180)})`;
        ctx.fillRect(x0 + j * cell, y0 + i * cell, Math.max(1, cell - 0.5), Math.max(1, cell - 0.5));
      }
    }
    ctx.strokeStyle = "rgba(255,255,255,0.16)";
    ctx.strokeRect(x0, y0, side, side);
    ctx.fillStyle = "#9aa5b6";
    ctx.font = "10px sans-serif";
    ctx.fillText("匹配后 SDK 通道顺序 →", x0, y0 - 8);
    ctx.fillText("对角线 = 严格双射 · 近对角辉光 = 硅胶 PSF", x0, y0 + side + 16);
  }

  async function loadLiveProfilesAndTail() {
    try {
      const pRes = await fetch("/api/live/profiles");
      if (pRes.ok) {
        const pd = await pRes.json();
        const pSel = $("live-profile-select");
        if (pSel) {
          pSel.innerHTML = (pd.profiles || []).map((p) => {
            const offCnt = Object.keys(p.nonzero_offsets_deg || {}).length;
            const note = offCnt ? ` (${offCnt}项非零偏移)` : "";
            return `<option value="${p.path}" ${p.path === pd.active_path ? "selected" : ""}>${p.name}${note}</option>`;
          }).join("");
        }
      }
    } catch (_) {}
    try {
      const tRes = await fetch("/api/live/tail_candidates");
      if (tRes.ok) {
        const td = await tRes.json();
        const tSel = $("live-tail-select");
        if (tSel) {
          tSel.innerHTML = `<option value="">自动跟踪最新写入的 .jsonl</option>` +
            (td.candidates || []).map((c) => `<option value="${c.path}">${c.name} (${c.size_kb} KB)</option>`).join("");
        }
      }
    } catch (_) {}
  }

  async function uploadDroppedJsonl(file) {
    if (!file || !file.name.endsWith(".jsonl")) {
      alert("请拖入 .jsonl 格式的 Revo3 日志文件。");
      return;
    }
    const res = await fetch("/api/trials/upload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename: file.name, content: await file.text() }),
    });
    const d = await res.json();
    if (!res.ok) {
      alert(d.detail || "JSONL 加载失败");
      return;
    }
    await loadTrialVault(d.trial_id, false);
  }

  // ---------- 事件绑定 ----------
  function initListeners() {
    // Workspace main tabs
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".workspace").forEach((w) => w.classList.remove("active"));
        btn.classList.add("active");
        $(`ws-${btn.dataset.tab}`).classList.add("active");
        if (btn.dataset.tab === "replay" && ACTIVE_TRIAL) {
          setTimeout(() => { renderAnomalyBar(); renderScopes(); renderReplaySensorBars(); if (ACTIVE_FRAME_DATA) seekFrame(ACTIVE_FRAME_IDX); }, 20);
        }
        if (btn.dataset.tab === "calib") {
          setTimeout(() => refreshCalibStatus(), 20);
        }
      });
    });

    // Replay right-pane 3 subtabs
    document.querySelectorAll("#replay-right-tabs .subtab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchReplayRightTab(btn.dataset.subtab));
    });

    // Expand/collapse all anomaly groups
    if ($("btn-anom-expand-all")) {
      $("btn-anom-expand-all").addEventListener("click", () => {
        $("anomaly-list").querySelectorAll("details.anom-group").forEach((d) => { d.open = true; });
      });
    }
    if ($("btn-anom-collapse-all")) {
      $("btn-anom-collapse-all").addEventListener("click", () => {
        $("anomaly-list").querySelectorAll("details.anom-group").forEach((d) => { d.open = false; });
      });
    }

    // 21-joint table sort mode
    if ($("replay-joint-sort")) {
      $("replay-joint-sort").addEventListener("change", renderReplayAllJointsTable);
    }

    // Sidebar collapse toggles
    if ($("btn-toggle-left")) {
      $("btn-toggle-left").addEventListener("click", () => {
        document.querySelectorAll(".workspace").forEach((w) => w.classList.toggle("hide-left"));
        setTimeout(() => { renderScopes(); renderReplaySensorBars(); renderAnomalyBar(); if (ACTIVE_FRAME_DATA) redrawReplay3D(); }, 30);
      });
    }
    if ($("btn-toggle-right")) {
      $("btn-toggle-right").addEventListener("click", () => {
        document.querySelectorAll(".workspace").forEach((w) => w.classList.toggle("hide-right"));
        setTimeout(() => { renderScopes(); renderReplaySensorBars(); renderAnomalyBar(); if (ACTIVE_FRAME_DATA) redrawReplay3D(); }, 30);
      });
    }

    // Bottom deck mode switcher & 115-sensor bar chart interactions
    document.querySelectorAll("#replay-deck-modes .seg-btn").forEach((b) => {
      b.addEventListener("click", () => setReplayDeckMode(b.dataset.deck));
    });
    if ($("bar-finger-filter")) {
      $("bar-finger-filter").addEventListener("change", (e) => {
        BAR_FINGER_FILTER = e.target.value;
        renderReplaySensorBars();
      });
    }
    if ($("bar-display-mode")) {
      $("bar-display-mode").addEventListener("change", (e) => {
        BAR_DISPLAY_MODE = e.target.value;
        renderReplaySensorBars();
      });
    }
    if ($("bar-scale-select")) {
      $("bar-scale-select").addEventListener("change", (e) => {
        BAR_SCALE_MODE = e.target.value;
        renderReplaySensorBars();
      });
    }
    const barsCanvas = $("replay-bars-canvas");
    if (barsCanvas) {
      barsCanvas.addEventListener("mousemove", (e) => {
        const rect = barsCanvas.getBoundingClientRect();
        const mx = e.clientX - rect.left, my = e.clientY - rect.top;
        const lblHit = REPLAY_FINGER_LBL_BOXES.find((b) => mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h);
        barsCanvas.style.cursor = lblHit ? "pointer" : "default";
        const hit = REPLAY_BAR_HITBOXES.find((b) => mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h);
        if (hit) {
          if ($("scope-hover-readout")) {
            const valTxt = hit.hasRaw ? `ADC ${hit.rawVal.toFixed(1)}` : (hit.bitVal ? "二值 1" : "二值 0");
            $("scope-hover-readout").textContent = `${FINGER_CN[hit.finger]} #${hit.officialId} · ${valTxt} · 实机=${hit.bitVal ? 1 : 0} · 仿真=${hit.sBit ? 1 : 0}`;
          }
          const changed = !HOVERED_TAXEL || HOVERED_TAXEL.finger !== hit.finger || HOVERED_TAXEL.officialId !== hit.officialId;
          if (changed) {
            HOVERED_TAXEL = { finger: hit.finger, officialId: hit.officialId };
            redrawReplayTactile();
            renderReplaySensorBars();
          }
        } else if (HOVERED_TAXEL) {
          HOVERED_TAXEL = null;
          redrawReplayTactile();
          renderReplaySensorBars();
        }
      });
      barsCanvas.addEventListener("mouseleave", () => {
        if (HOVERED_TAXEL) {
          HOVERED_TAXEL = null;
          redrawReplayTactile();
          renderReplaySensorBars();
        }
        if ($("scope-hover-readout")) {
          $("scope-hover-readout").textContent = "悬停波形或条柱看精确读数 · 悬停条柱联动高亮上方点阵";
        }
      });
      barsCanvas.addEventListener("click", (e) => {
        const rect = barsCanvas.getBoundingClientRect();
        const mx = e.clientX - rect.left, my = e.clientY - rect.top;
        const lblHit = REPLAY_FINGER_LBL_BOXES.find((b) => mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h);
        if (lblHit) {
          BAR_FINGER_FILTER = BAR_FINGER_FILTER === lblHit.finger ? "all" : lblHit.finger;
          if ($("bar-finger-filter")) $("bar-finger-filter").value = BAR_FINGER_FILTER;
          renderReplaySensorBars();
        }
      });
    }
    window.addEventListener("resize", () => {
      if ($("ws-replay").classList.contains("active")) {
        renderAnomalyBar();
        renderScopes();
        renderReplaySensorBars();
        if (ACTIVE_FRAME_DATA) { redrawReplay3D(); redrawReplayTactile(); }
      }
    });

    // Modal & Guide & Hole-ID Map Preview
    if ($("btn-close-modal")) $("btn-close-modal").addEventListener("click", closeModal);
    if ($("studio-modal")) {
      $("studio-modal").addEventListener("click", (e) => { if (e.target === $("studio-modal")) closeModal(); });
    }
    if ($("btn-open-guide")) {
      $("btn-open-guide").addEventListener("click", async () => {
        openModalText("Revo3 Studio 中文操作教程", "正在加载 docs/USER_GUIDE_ZH.md ...");
        try {
          const r = await fetch("/api/docs/guide");
          openModalMarkdown("Revo3 Studio 中文操作教程", await r.text());
        } catch (err) {
          openModalText("Revo3 Studio 中文操作教程", `加载指南失败：${err}`);
        }
      });
    }
    if ($("btn-preview-id-map")) {
      $("btn-preview-id-map").addEventListener("click", () => {
        openModalImage(
          "Revo3 U21T 指尖定位指套 — 五视角孔位编号对照图（右手）",
          "/api/probes/jig_id_map",
          "装套时将宽背侧弹性槽对准指甲面（-X），轻推至顶穹贴合；食/中/无名/小指共用同一四指 21 孔指套。"
        );
      });
    }

    // Drag-and-drop JSONL onto trial vault
    const dz = $("vault-drop-zone");
    const fi = $("vault-file-input");
    if (dz && fi) {
      dz.addEventListener("click", () => fi.click());
      fi.addEventListener("change", (e) => {
        if (e.target.files && e.target.files[0]) uploadDroppedJsonl(e.target.files[0]);
        e.target.value = "";
      });
      dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("drop-active"); });
      dz.addEventListener("dragleave", () => dz.classList.remove("drop-active"));
      dz.addEventListener("drop", (e) => {
        e.preventDefault();
        dz.classList.remove("drop-active");
        if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) uploadDroppedJsonl(e.dataTransfer.files[0]);
      });
    }

    if ($("scope-joint-select")) {
      $("scope-joint-select").addEventListener("change", (e) => setScopeSelection(e.target.value));
    }

    // 3D Orbit & Quick Camera Presets (Replay + Live)
    bindOrbit($("live-3d-canvas"), camLive, redrawLive3D);
    bindOrbit($("replay-3d-canvas"), camReplay, redrawReplay3D);
    document.querySelectorAll(".view-preset-btn").forEach((b) => {
      b.addEventListener("click", () => applyCamPreset(camReplay, b.dataset.cam, redrawReplay3D));
    });
    document.querySelectorAll(".live-view-btn").forEach((b) => {
      b.addEventListener("click", () => applyCamPreset(camLive, b.dataset.cam, redrawLive3D));
    });

    $("chk-replay-obj").addEventListener("change", redrawReplay3D);
    $("chk-replay-sim").addEventListener("change", redrawReplay3D);
    $("chk-replay-tgt").addEventListener("change", redrawReplay3D);
    $("btn-toggle-video").addEventListener("click", () => {
      SHOW_VIDEO_MODE = !SHOW_VIDEO_MODE;
      $("replay-sim-video").style.display = SHOW_VIDEO_MODE ? "block" : "none";
      $("replay-3d-canvas").style.display = SHOW_VIDEO_MODE ? "none" : "block";
      $("btn-toggle-video").textContent = SHOW_VIDEO_MODE ? "返回3D场景" : "仿真视频";
      if (!SHOW_VIDEO_MODE) redrawReplay3D();
    });

    $("replay-tactile-mode").addEventListener("change", () => {
      if (ACTIVE_FRAME_DATA) {
        renderTactilePanel($("replay-tactile-canvas"), ACTIVE_FRAME_DATA.touch_raw_115, ACTIVE_FRAME_DATA.touch_bits_115, $("replay-tactile-mode").value, ACTIVE_FRAME_DATA.sim_touch_bits_115);
      }
    });
    bindTactileHover($("live-tactile-canvas"), $("live-tactile-hover"));
    bindTactileHover($("replay-tactile-canvas"), $("replay-tactile-summary"));

    // Live workspace controls
    $("btn-live-pause").addEventListener("click", () => {
      LIVE_PAUSED = !LIVE_PAUSED;
      $("btn-live-pause").textContent = LIVE_PAUSED ? "恢复刷新" : "暂停刷新";
    });
    $("live-mode-select").addEventListener("change", () => {
      const m = $("live-mode-select").value;
      if ($("live-hw-fields")) $("live-hw-fields").style.display = m === "hardware" ? "block" : "none";
      if ($("live-tail-fields")) $("live-tail-fields").style.display = m === "tail" ? "block" : "none";
      if (m === "tail") loadLiveProfilesAndTail();
    });
    $("btn-live-connect").addEventListener("click", async () => {
      const mode = $("live-mode-select").value;
      const tailCustom = $("live-tail-custom") ? $("live-tail-custom").value.trim() : "";
      const tailSel = $("live-tail-select") ? $("live-tail-select").value : "";
      const res = await fetch("/api/live/mode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode,
          backend: $("live-backend-select") ? $("live-backend-select").value : "revo3",
          port: $("live-port").value.trim() || null,
          slave_id: Number($("live-slave").value) || 127,
          baudrate: Number($("live-baud") ? $("live-baud").value : 5000000) || 5000000,
          profile_path: $("live-profile-select") ? $("live-profile-select").value : "",
          tail_path: mode === "tail" ? (tailCustom || tailSel || null) : null,
        }),
      });
      const d = await res.json();
      $("live-conn-msg").textContent = d.error || d.warning || d.message || `已连接 ${d.port || d.mode} (${d.sdk_backend || ""})`;
      $("live-conn-msg").style.color = d.error ? "#f87171" : (d.warning ? "#f59e0b" : "#10b981");
    });

    if ($("btn-live-health")) {
      $("btn-live-health").addEventListener("click", async () => {
        openModalText("设备只读健康体检", "正在读取设备状态（仅读寄存器，不下发任何运动指令）...");
        try {
          const r = await fetch("/api/live/health");
          $("modal-body").textContent = JSON.stringify(await r.json(), null, 2);
        } catch (err) {
          $("modal-body").textContent = `读取失败：${err}`;
        }
      });
    }

    async function doBaselineCapture(msgEl) {
      if (msgEl) { msgEl.style.color = "#9aa5b6"; msgEl.textContent = "正在采集 20 帧空载基线（请确保五指悬空无接触）..."; }
      const res = await fetch("/api/live/baseline/capture?frames=20", { method: "POST" });
      const d = await res.json();
      if (res.ok) {
        if (msgEl) {
          msgEl.style.color = "#10b981";
          msgEl.textContent = `空载基线已锁存 (${d.frames}帧 · σ中位=${d.baseline_std_median})`;
        }
        await refreshCalibStatus();
      } else if (msgEl) {
        msgEl.style.color = "#f87171";
        msgEl.textContent = d.detail || "基线采集失败";
      }
    }
    if ($("btn-baseline-capture")) $("btn-baseline-capture").addEventListener("click", () => doBaselineCapture($("live-baseline-msg")));
    if ($("btn-calib-baseline")) $("btn-calib-baseline").addEventListener("click", () => doBaselineCapture($("calib-live-status")));
    if ($("btn-baseline-clear")) {
      $("btn-baseline-clear").addEventListener("click", async () => {
        await fetch("/api/live/baseline/clear", { method: "POST" });
        $("live-baseline-msg").style.color = "";
        $("live-baseline-msg").textContent = "基线状态：未扣零（原始 ADC 直判）";
        await refreshCalibStatus();
      });
    }

    $("btn-rec-toggle").addEventListener("click", async () => {
      const isRec = $("btn-rec-toggle").classList.contains("recording");
      if (isRec) {
        const res = await fetch("/api/live/record/stop", { method: "POST" });
        const d = await res.json();
        LAST_REC_TRIAL_ID = d.trial_id || null;
        if ($("btn-open-last-rec")) $("btn-open-last-rec").style.display = LAST_REC_TRIAL_ID ? "inline-flex" : "none";
        await loadTrialVault(null, true);
      } else {
        LAST_REC_TRIAL_ID = null;
        if ($("btn-open-last-rec")) $("btn-open-last-rec").style.display = "none";
        await fetch("/api/live/record/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ task: $("rec-task").value, object_name: $("rec-obj").value }),
        });
      }
    });
    if ($("btn-open-last-rec")) {
      $("btn-open-last-rec").addEventListener("click", async () => {
        if (!LAST_REC_TRIAL_ID) return;
        document.querySelector('.tab-btn[data-tab="replay"]').click();
        await loadTrialVault(LAST_REC_TRIAL_ID, false);
      });
    }

    $("btn-th-apply").addEventListener("click", async () => {
      const res = await fetch(`/api/live/thresholds?on=${encodeURIComponent($("th-on").value)}&off=${encodeURIComponent($("th-off").value)}`, { method: "POST" });
      const d = await res.json();
      const el = $("live-th-msg");
      if (el) {
        el.style.color = res.ok ? "#10b981" : "#f87171";
        el.textContent = res.ok ? `已应用阈值：开=${d.threshold_on} / 关=${d.threshold_off}` : `应用失败：${d.detail || "要求 关 < 开"}`;
      }
    });

    async function sendEventTag(label) {
      const res = await fetch("/api/live/event", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label }),
      });
      const ev = await res.json();
      const row = document.createElement("div");
      row.textContent = `[t=${ev.elapsed_s}s #${ev.frame}] ${ev.label}`;
      $("live-events-list").prepend(row);
    }
    document.querySelectorAll("#ws-live .chip-btn").forEach((b) => {
      b.addEventListener("click", () => sendEventTag(b.dataset.ev));
    });

    // Replay transport & clickable anomaly bar
    $("btn-refresh-trials").addEventListener("click", () => loadTrialVault(ACTIVE_TRIAL ? ACTIVE_TRIAL.trial_id : null, true));
    $("vault-search").addEventListener("input", renderVaultList);
    $("chk-show-empty").addEventListener("change", renderVaultList);
    $("btn-play").addEventListener("click", togglePlay);
    $("btn-step-prev").addEventListener("click", () => { stopPlay(); seekFrame(ACTIVE_FRAME_IDX - 1); });
    $("btn-step-next").addEventListener("click", () => { stopPlay(); seekFrame(ACTIVE_FRAME_IDX + 1); });
    $("replay-scrubber").addEventListener("input", (e) => { stopPlay(); seekFrame(Number(e.target.value)); });
    $("scrubber-anomaly-bar").addEventListener("click", (e) => {
      if (!ACTIVE_TRIAL || ACTIVE_TRIAL.num_frames === 0) return;
      const rect = e.target.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(10, rect.width)));
      stopPlay();
      seekFrame(Math.round(frac * (ACTIVE_TRIAL.num_frames - 1)));
    });

    $("slice-t0").addEventListener("input", updateSliceWindowHud);
    $("slice-t1").addEventListener("input", updateSliceWindowHud);
    $("btn-slice-around").addEventListener("click", () => {
      if (!ACTIVE_TRIAL || !ACTIVE_FRAME_DATA) return;
      $("slice-t0").value = Math.max(0, ACTIVE_FRAME_DATA.t_s - 1.5).toFixed(2);
      $("slice-t1").value = Math.min(ACTIVE_TRIAL.duration_s, ACTIVE_FRAME_DATA.t_s + 1.5).toFixed(2);
      updateSliceWindowHud();
    });

    // Interactive scopes: hover readout + click seek + Shift-drag slice box!
    const scopesCanvas = $("replay-scopes-canvas");
    function _scopeClientXToTime(clientX) {
      const rect = scopesCanvas.getBoundingClientRect();
      const lx = clientX - rect.left;
      const frac = Math.max(0, Math.min(1, (lx - 58) / Math.max(10, rect.width - 70)));
      const ts = (ACTIVE_TRIAL && ACTIVE_TRIAL.series && ACTIVE_TRIAL.series.t_s) || [];
      const dur = ts.length > 1 ? ts[ts.length - 1] : (ACTIVE_TRIAL ? ACTIVE_TRIAL.duration_s : 0);
      return { lx, frac, t: frac * dur };
    }
    scopesCanvas.addEventListener("mousemove", (e) => {
      if (!ACTIVE_TRIAL || ACTIVE_TRIAL.num_frames === 0) return;
      const { lx, t } = _scopeClientXToTime(e.clientX);
      SCOPE_HOVER_X = lx;
      if (SCOPE_DRAG.active) {
        SCOPE_DRAG.curT = t;
        $("slice-t0").value = Math.min(SCOPE_DRAG.startT, SCOPE_DRAG.curT).toFixed(2);
        $("slice-t1").value = Math.max(SCOPE_DRAG.startT, SCOPE_DRAG.curT).toFixed(2);
        updateSliceWindowHud();
      } else {
        renderScopes();
      }
    });
    scopesCanvas.addEventListener("mouseleave", () => {
      SCOPE_HOVER_X = null;
      if ($("scope-hover-readout")) $("scope-hover-readout").textContent = "悬停查看精确数值 · 点击跳转 · Shift+拖拽框选切片";
      renderScopes();
    });
    scopesCanvas.addEventListener("mousedown", (e) => {
      if (!ACTIVE_TRIAL || ACTIVE_TRIAL.num_frames === 0) return;
      const { frac, t } = _scopeClientXToTime(e.clientX);
      if (e.shiftKey) {
        SCOPE_DRAG = { active: true, startT: t, curT: t };
        $("slice-t0").value = t.toFixed(2);
        $("slice-t1").value = t.toFixed(2);
        updateSliceWindowHud();
        return;
      }
      const s = ACTIVE_TRIAL.series || {};
      const ts = s.t_s || [];
      const fIdx = s.frame_indices || [];
      if (ts.length > 1 && fIdx.length === ts.length) {
        seekFrame(fIdx[_nearestSeriesIndex(ts, t)]);
      } else {
        seekFrame(Math.round(frac * (ACTIVE_TRIAL.num_frames - 1)));
      }
    });
    window.addEventListener("mouseup", () => {
      if (SCOPE_DRAG.active) SCOPE_DRAG.active = false;
    });

    $("slice-tag-chips").querySelectorAll(".chip-btn").forEach((b) => {
      b.addEventListener("click", () => b.classList.toggle("selected"));
    });

    $("btn-export-slice").addEventListener("click", async () => {
      if (!ACTIVE_TRIAL) return;
      const tags = Array.from($("slice-tag-chips").querySelectorAll(".chip-btn.selected")).map((b) => b.dataset.tag);
      const res = await fetch("/api/slices/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          trial_id: ACTIVE_TRIAL.trial_id,
          t_start: Number($("slice-t0").value) || 0,
          t_end: Number($("slice-t1").value) || 1,
          tags,
          note: $("slice-note").value.trim(),
        }),
      });
      const d = await res.json();
      if (res.ok) {
        LAST_SLICE_SUMMARY_PATH = d.summary_md || d.slice_dir || "";
        $("slice-export-result").style.color = "#10b981";
        $("slice-export-result").textContent = `已导出切片 -> ${d.slice_dir}\n摘要路径：${d.summary_md}`;
        if ($("btn-copy-slice-path")) $("btn-copy-slice-path").style.display = "inline-flex";
      } else {
        $("slice-export-result").style.color = "#f87171";
        $("slice-export-result").textContent = `导出失败：${d.detail}`;
      }
    });
    if ($("btn-copy-slice-path")) {
      $("btn-copy-slice-path").addEventListener("click", async () => {
        if (!LAST_SLICE_SUMMARY_PATH) return;
        try {
          await navigator.clipboard.writeText(LAST_SLICE_SUMMARY_PATH);
          $("btn-copy-slice-path").textContent = "已复制路径 ✓";
          setTimeout(() => { $("btn-copy-slice-path").textContent = "复制摘要路径发给 AI"; }, 1600);
        } catch (_) {
          window.prompt("复制以下路径发给 AI：", LAST_SLICE_SUMMARY_PATH);
        }
      });
    }

    $("btn-run-physx").addEventListener("click", () => triggerRevolabReplay(false));
    $("btn-run-gui").addEventListener("click", () => triggerRevolabReplay(true));
    if ($("btn-stop-bridge")) $("btn-stop-bridge").addEventListener("click", stopActiveBridgeJob);

    // Calibration controls
    $("calib-finger").addEventListener("change", syncCalibPointMax);
    $("calib-point-id").addEventListener("input", () => renderCalibCADGuide($("calib-finger").value));
    $("calib-cad-canvas").addEventListener("click", (e) => {
      const rect = e.target.getBoundingClientRect();
      const mx = e.clientX - rect.left, my = e.clientY - rect.top;
      const hit = CALIB_CAD_HITBOXES.find((b) => Math.hypot(mx - b.px, my - b.py) <= b.r);
      if (hit) {
        $("calib-point-id").value = hit.offId;
        const finger = $("calib-finger").value;
        renderCalibCADGuide(finger);
        showSelectedCalibPointDetail(finger, hit.offId);
      }
    });
    $("calib-cad-canvas").addEventListener("contextmenu", (e) => {
      e.preventDefault();
      const rect = e.target.getBoundingClientRect();
      const mx = e.clientX - rect.left, my = e.clientY - rect.top;
      const hit = CALIB_CAD_HITBOXES.find((b) => Math.hypot(mx - b.px, my - b.py) <= b.r);
      if (hit) {
        deleteSingleCalibPoint($("calib-finger").value, hit.offId);
      }
    });
    if ($("btn-calib-capture-pt")) $("btn-calib-capture-pt").addEventListener("click", () => captureLiveCalibPoint(false));
    if ($("btn-calib-undo")) $("btn-calib-undo").addEventListener("click", undoLastCalibPoint);
    if ($("btn-calib-delete-pt")) {
      $("btn-calib-delete-pt").addEventListener("click", () => {
        deleteSingleCalibPoint($("calib-finger").value, Number($("calib-point-id").value) || 1);
      });
    }
    document.querySelectorAll("#calib-view-modes .seg-btn").forEach((b) => {
      b.addEventListener("click", () => setCalibViewMode(b.dataset.calibView));
    });
    if ($("chk-auto-latch")) $("chk-auto-latch").addEventListener("change", syncPulseConfigToBackend);
    if ($("auto-latch-th")) $("auto-latch-th").addEventListener("change", syncPulseConfigToBackend);
    if ($("btn-calib-live-solve")) {
      $("btn-calib-live-solve").addEventListener("click", async () => {
        await solveLiveCalibFinger();
        setCalibViewMode("analysis");
      });
    }
    if ($("btn-calib-live-reset")) $("btn-calib-live-reset").addEventListener("click", resetLiveCalibFinger);
    if ($("calib-matrix-file")) {
      $("calib-matrix-file").addEventListener("change", (e) => {
        if (e.target.files && e.target.files[0]) uploadRealMatrixJson(e.target.files[0]);
        e.target.value = "";
      });
    }
    if ($("btn-calib-thresholds")) $("btn-calib-thresholds").addEventListener("click", runCurrentThresholdsFromTrial);
    if ($("btn-download-th-yaml")) {
      $("btn-download-th-yaml").addEventListener("click", () => window.open("/api/calibration/thresholds.yaml", "_blank"));
    }
    if ($("btn-apply-th-live")) {
      $("btn-apply-th-live").addEventListener("click", async () => {
        const res = await fetch("/api/calibration/thresholds/apply_live", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ use_per_taxel: true }),
        });
        const d = await res.json();
        const el = $("calib-th-result");
        if (res.ok) {
          $("th-on").value = d.threshold_on;
          $("th-off").value = d.threshold_off;
          el.style.color = "#10b981";
          el.textContent = `已将 115 点独立滞回阈值回填实时监控（中位 on=${d.threshold_on} / off=${d.threshold_off}）`;
        } else {
          el.style.color = "#f87171";
          el.textContent = d.detail || "回填失败";
        }
      });
    }
    if ($("btn-calib-quick-hw")) {
      $("btn-calib-quick-hw").addEventListener("click", async () => {
        const btn = $("btn-calib-quick-hw");
        btn.disabled = true;
        btn.textContent = "正在连接 /dev/ttyUSB0...";
        try {
          const res = await fetch("/api/live/mode", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              mode: "hardware",
              port: "/dev/ttyUSB0",
              slave_id: 127,
              baudrate: 5000000,
              backend: "revo3",
            }),
          });
          const d = await res.json();
          if (d.connected) {
            if ($("live-mode-select")) $("live-mode-select").value = "hardware";
            if ($("live-port")) $("live-port").value = d.port || "/dev/ttyUSB0";
            if ($("live-hw-fields")) $("live-hw-fields").style.display = "";
            await refreshCalibStatus();
          } else {
            alert(d.error || "连接 /dev/ttyUSB0 失败，请到「实时监控与录数」页检查串口路径。");
          }
        } catch (err) {
          alert("连接异常: " + err);
        } finally {
          btn.disabled = false;
          btn.textContent = "一键连真机 (/dev/ttyUSB0)";
        }
      });
    }
    if ($("btn-calib-quick-base")) {
      $("btn-calib-quick-base").addEventListener("click", () => {
        if ($("btn-calib-baseline")) $("btn-calib-baseline").click();
      });
    }
    if ($("btn-calib-hud-capture")) {
      $("btn-calib-hud-capture").addEventListener("click", () => captureLiveCalibPoint(false));
    }
    const updateIsolateBtnLabel = () => {
      const btn = $("btn-calib-pose-isolate");
      if (!btn || !$("calib-finger")) return;
      const f = $("calib-finger").value;
      btn.textContent = f === "thumb" ? "弯起四指 (测拇指)" : `弯起相邻指 (留${FINGER_CN[f]})`;
    };
    async function triggerCalibHandPose(pose) {
      const btns = [$("btn-calib-pose-isolate"), $("btn-calib-pose-open"), $("btn-calib-pose-relax")].filter(Boolean);
      const st = $("calib-pose-status");
      btns.forEach((b) => { b.disabled = true; });
      if (st) {
        st.style.color = "#38bdf8";
        st.textContent = pose === "relax" ? "正在下发零力矩卸力..." : `正在平滑移动至【${pose === "open" ? "五指伸直" : FINGER_CN[pose] + "隔离姿态"}】...`;
      }
      try {
        const res = await fetch("/api/calibration/hand_pose", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ pose, duration_s: 1.0 }),
        });
        const d = await res.json();
        if (!res.ok) {
          if (st) {
            st.style.color = "#f87171";
            st.textContent = d.detail || "姿态控制失败";
          }
          return;
        }
        if (st) {
          st.style.color = pose === "relax" ? "#f59e0b" : "#10b981";
          const tInfo = d.max_temp_c != null ? ` · 最高温 ${d.max_temp_c}°C` : "";
          st.textContent = `姿态：${d.label_zh}${tInfo}`;
        }
      } catch (err) {
        if (st) {
          st.style.color = "#f87171";
          st.textContent = "姿态控制通信异常: " + err;
        }
      } finally {
        btns.forEach((b) => { b.disabled = false; });
      }
    }
    if ($("calib-finger")) {
      $("calib-finger").addEventListener("change", updateIsolateBtnLabel);
      updateIsolateBtnLabel();
    }
    if ($("btn-calib-pose-isolate")) {
      $("btn-calib-pose-isolate").addEventListener("click", () => {
        const f = $("calib-finger") ? $("calib-finger").value : "index";
        triggerCalibHandPose(f);
      });
    }
    if ($("btn-calib-pose-open")) {
      $("btn-calib-pose-open").addEventListener("click", () => triggerCalibHandPose("open"));
    }
    if ($("btn-calib-pose-relax")) {
      $("btn-calib-pose-relax").addEventListener("click", () => triggerCalibHandPose("relax"));
    }
    if ($("btn-calib-hud-skip")) {
      $("btn-calib-hud-skip").addEventListener("click", () => {
        const finger = $("calib-finger").value;
        const maxPt = finger === "thumb" ? 31 : 21;
        const cur = Number($("calib-point-id").value) || 1;
        const sess = CALIB_STATUS && CALIB_STATUS.live_sessions ? CALIB_STATUS.live_sessions[finger] : null;
        const capSet = new Set(sess && sess.captured_ids ? sess.captured_ids : []);
        let nextId = null;
        for (let k = cur + 1; k <= maxPt; k++) {
          if (!capSet.has(k)) { nextId = k; break; }
        }
        if (nextId === null) {
          for (let k = 1; k < cur; k++) {
            if (!capSet.has(k)) { nextId = k; break; }
          }
        }
        $("calib-point-id").value = nextId !== null ? nextId : ((cur % maxPt) + 1);
        renderCalibCADGuide(finger);
      });
    }
    $("btn-download-map").addEventListener("click", async () => {
      const stRes = await fetch("/api/calibration/status");
      const st = await stRes.json();
      const realMap = st.real_calibrated_fingers || {};
      const realCount = Object.keys(realMap).length;
      if (st.complete_5_fingers) {
        window.open("/api/calibration/sensor_map.yaml", "_blank");
      } else if (realCount > 0) {
        const missing = FINGERS.filter((f) => realMap[f] !== true).map((f) => FINGER_CN[f]).join("、");
        const ok = window.confirm(`当前仅完成 ${realCount}/5 指（未完成：${missing}）。\n确认导出“部分排查版（verified: false，不建议直接上真机）”的 sensor_map.yaml 吗？`);
        if (ok) window.open("/api/calibration/sensor_map.yaml?allow_partial=true", "_blank");
      } else {
        alert("当前尚未完成任何手指的真实按压采集，请先在 Step 2 完成逐孔采集并求解。");
      }
    });

    // Global keyboard shortcuts
    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") { closeModal(); return; }
      if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
      if ($("ws-live").classList.contains("active")) {
        const keyMap = { "1": "speed_drop", "2": "edge_jam", "3": "touch_blank", "4": "object_slip", "5": "recovered" };
        if (keyMap[e.key]) sendEventTag(keyMap[e.key]);
      } else if ($("ws-replay").classList.contains("active") && ACTIVE_TRIAL) {
        if (e.key === " ") { e.preventDefault(); togglePlay(); }
        if (e.key === "ArrowLeft") { stopPlay(); seekFrame(ACTIVE_FRAME_IDX - 1); }
        if (e.key === "ArrowRight") { stopPlay(); seekFrame(ACTIVE_FRAME_IDX + 1); }
        if (e.key === "[" && ACTIVE_FRAME_DATA) { $("slice-t0").value = ACTIVE_FRAME_DATA.t_s.toFixed(2); updateSliceWindowHud(); }
        if (e.key === "]" && ACTIVE_FRAME_DATA) { $("slice-t1").value = ACTIVE_FRAME_DATA.t_s.toFixed(2); updateSliceWindowHud(); }
      } else if ($("ws-calib").classList.contains("active")) {
        const maxPt = $("calib-finger").value === "thumb" ? 31 : 21;
        const cur = Number($("calib-point-id").value) || 1;
        if (e.key === " ") { e.preventDefault(); captureLiveCalibPoint(false); }
        if (e.key === "ArrowLeft") { e.preventDefault(); $("calib-point-id").value = Math.max(1, cur - 1); renderCalibCADGuide($("calib-finger").value); }
        if (e.key === "ArrowRight") { e.preventDefault(); $("calib-point-id").value = Math.min(maxPt, cur + 1); renderCalibCADGuide($("calib-finger").value); }
      }
    });
  }

  async function boot() {
    const res = await fetch("/api/meta");
    META = await res.json();
    initListeners();
    if ($("live-hw-fields")) $("live-hw-fields").style.display = "none";
    connectLiveWS();
    await loadLiveProfilesAndTail();
    await loadRevolabStatus();
    await loadTrialVault();
    await refreshCalibStatus();

    const params = new URLSearchParams(window.location.search);
    const tab = params.get("tab");
    if (tab && ["live", "replay", "calib"].includes(tab)) {
      const btn = document.querySelector(`.tab-btn[data-tab="${tab}"]`);
      if (btn) btn.click();
    }
    const frameParam = params.get("frame");
    if (frameParam !== null && ACTIVE_TRIAL) {
      const fIdx = Number(frameParam);
      if (Number.isFinite(fIdx)) setTimeout(() => seekFrame(fIdx), 80);
    }
  }

  boot();
})();
