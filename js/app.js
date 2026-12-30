// Main interactive controller for 颜趣 FaceLab
import {
  ensureImageLandmarker,
  ensureVideoLandmarker,
  ensureSsdDetector,
  ensureLandmark68,
  detectImage,
  detectAllFaces,
  cropFaceAvatar,
  detectVideoFrame,
  loadImageToCanvas,
} from "./detector.js?v=20261230e";
import {
  extractEssentialModel,
  compareEssentialModels,
  analyzeSmile,
  computeLaughMeter,
  analyzeMirrorAndAngle,
  getIsotropicPoints,
} from "./faceModel.js?v=20261230e";
import {
  ensureIdentityNet,
  computeIdentityDescriptor,
  compareIdentityDescriptors,
} from "./identityNet.js?v=20261230e";
import {
  drawWireframeOverlay,
  drawMirrorTriptych,
  drawLaughEcg,
  drawGroupSmileOverlay,
  drawGroupSelectionOverlay,
  exportReportPoster,
} from "./renderers.js?v=20261230e";

const COLD_JOKES = [
  "为什么北极熊不吃企鹅？—— 因为它们在地球两头，点外卖运费太贵了。",
  "小明去剪头发，理发师问：想剪个什么样的？小明说：帅一点。理发师沉默了三秒：我们只理发，不做整容。",
  "一只鸭子走进药店问：有鸭蛋吗？老板说没有。第二天又问，第三天老板怒了：再问我把你嘴粘上！第四天鸭子问：有胶水吗？老板：没有。鸭子：那有鸭蛋吗？",
  "为什么电脑会冷？—— 因为它开着很多 Windows。",
  "医生对病人说：坏消息是你只有 10 秒可活了。病人：什么？！还有 10 秒？医生：9、8、7…",
  "如果生活把你压垮了，千万别灰心，你还可以试着躺平，这样压强更小。",
  "为什么数学书总是不开心？—— 因为它有太多问题（problems）。",
  "面试官：你最大的优点是什么？我：诚实。面试官：我觉得诚实不算优点。我：我不在乎你怎么想。",
];

const state = {
  modelReady: false,
  activeTab: "smile",
  smileSub: "judge",
  cmpMode: "personal",

  // Tab 1A Smile Judge (single + group unified)
  smileCanvas: null,
  smileMode: "single",
  smileResult: null,
  smileGroupItems: [],
  smileGroupAnnotated: null,
  smileHighlightIdx: -1,

  // Tab 1B Laugh Challenge
  challengeStream: null,
  challengeRunning: false,
  challengeRaf: null,
  challengeStartTs: 0,
  challengeLastVideoTs: -1,
  challengeHistory: [],
  challengePeak: 0,
  challengeBurstCanvas: null,
  challengeBurstTime: null,
  challengeJokeTimer: null,
  challengeJokeIdx: 0,

  // Tab 2 Mirror
  mirrorCanvasSrc: null,
  mirrorResult: null,

  // Tab 3 Compare (pair)
  pairA: null, // { canvas, model }
  pairB: null,
  lastPairCompare: null,

  // Tab 3 Trend (4 solo photos OR 2 group photos)
  trendType: "single", // 'single' | 'group'
  trend: { T1A: null, T1B: null, T2A: null, T2B: null },
  trendGroup: { early: null, recent: null }, // { canvas, faces: [{det, model, avatar, bbox}], selected: [i0, i1] }
  trendGroupSwapped: false,
  trendGroupAutoSwapped: false,
  lastTrendResult: null,

  // Camera modal
  camStream: null,
  camTargetCallback: null,
  camCountdownTimer: null,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function setBanner(type, text) {
  const el = $("#modelStatus");
  el.className = "status-banner" + (type ? ` ${type}` : "");
  el.innerHTML = type === "loading"
    ? `<div class="spinner"></div><span>${escapeHtml(text)}</span>`
    : `<span>${escapeHtml(text)}</span>`;
}

function showInlineError(container, msg) {
  container.innerHTML = `<div class="debias-note warn" style="margin:0;">⚠️ ${escapeHtml(msg)}</div>`;
}

function stopChallenge() {
  state.challengeRunning = false;
  if (state.challengeRaf) {
    cancelAnimationFrame(state.challengeRaf);
    state.challengeRaf = null;
  }
  if (state.challengeJokeTimer) {
    clearInterval(state.challengeJokeTimer);
    state.challengeJokeTimer = null;
  }
  if (state.challengeStream) {
    state.challengeStream.getTracks().forEach((t) => t.stop());
    state.challengeStream = null;
  }
  const v = $("#challengeVideo");
  if (v) v.srcObject = null;
  $("#challengeStartBtn").disabled = false;
  $("#challengeStopBtn").disabled = true;
}

function stopModalCam() {
  if (state.camCountdownTimer) {
    clearInterval(state.camCountdownTimer);
    state.camCountdownTimer = null;
  }
  if (state.camStream) {
    state.camStream.getTracks().forEach((t) => t.stop());
    state.camStream = null;
  }
  $("#camVideo").srcObject = null;
  $("#camCountdown").textContent = "";
  $("#camModal").classList.remove("open");
}

async function openCameraModal(title, onCapture) {
  stopChallenge();
  state.camTargetCallback = onCapture;
  $("#camModalTitle").textContent = title;
  $("#camModal").classList.add("open");
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 720 }, height: { ideal: 540 } },
      audio: false,
    });
    state.camStream = stream;
    $("#camVideo").srcObject = stream;
  } catch (err) {
    stopModalCam();
    alert("无法开启摄像头（请确认已授权权限或改用上传照片）：" + (err.message || err));
  }
}

function grabVideoCanvas(videoEl, mirror = true) {
  const w = videoEl.videoWidth || 640;
  const h = videoEl.videoHeight || 480;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  if (mirror) {
    ctx.translate(w, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(videoEl, 0, 0, w, h);
  return c;
}

function renderPreviewCanvas(previewEl, srcCanvas, poseText = "") {
  previewEl.innerHTML = "";
  const disp = document.createElement("canvas");
  disp.width = srcCanvas.width;
  disp.height = srcCanvas.height;
  disp.getContext("2d").drawImage(srcCanvas, 0, 0);
  previewEl.appendChild(disp);
  if (poseText) {
    const b = document.createElement("div");
    b.className = "slot-pose-badge";
    b.textContent = poseText;
    previewEl.appendChild(b);
  }
}

// ==================== TAB NAVIGATION ====================
function initTabs() {
  $$(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      if (target !== "smile" || state.smileSub !== "challenge") {
        stopChallenge();
      }
      state.activeTab = target;
      $$(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      $$(".panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${target}`));
    });
  });

  $$("[data-smile-sub]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sub = btn.dataset.smileSub;
      if (sub !== "challenge") stopChallenge();
      state.smileSub = sub;
      $$("[data-smile-sub]").forEach((b) => b.classList.toggle("active", b === btn));
      $("#smile-sub-judge").classList.toggle("active", sub === "judge");
      $("#smile-sub-challenge").classList.toggle("active", sub === "challenge");
    });
  });

  $$("[data-cmp-sub]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.cmpSub;
      state.cmpMode = mode;
      $$("[data-cmp-sub]").forEach((b) => b.classList.toggle("active", b === btn));
      const isTrend = mode === "trend";
      $("#cmp-mode-pair").style.display = isTrend ? "none" : "block";
      $("#cmp-mode-trend").style.display = isTrend ? "block" : "none";
      $("#cmpResultCard").style.display = "none";

      if (mode === "personal") {
        $("#cmpPairTitle").textContent = "跨角度跨表情 · 个人面部变化对比";
        $("#cmpPairDesc").textContent = "3D 颅骨刚体对齐 + 52 维表情去偏 + 正面化上中脸纹理，看清最本质的结构变化";
        $("#cmpLabelA").textContent = "以前的照片";
        $("#cmpLabelB").textContent = "现在的照片";
      } else if (mode === "couple") {
        $("#cmpPairTitle").textContent = "双人夫妻相 & 撞脸实验室";
        $("#cmpPairDesc").textContent = "拆解「静态本质骨相相似度」与「笑容神态同频度」，自带 3D 线框叠加";
        $("#cmpLabelA").textContent = "TA 1 的照片";
        $("#cmpLabelB").textContent = "TA 2 的照片";
      }
      if (!isTrend && state.pairA && state.pairB) {
        runPairComparison();
      }
      if (isTrend) {
        syncTrendRunButton();
      }
    });
  });

  $$("[data-trend-type]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const t = btn.dataset.trendType;
      state.trendType = t;
      $$("[data-trend-type]").forEach((b) => b.classList.toggle("active", b === btn));
      $("#trendSingleWrap").style.display = t === "single" ? "block" : "none";
      $("#trendGroupWrap").style.display = t === "group" ? "block" : "none";
      $("#cmpResultCard").style.display = "none";
      syncTrendRunButton();
      if (t === "group" && state.trendGroup.early && state.trendGroup.recent) {
        applyTrendGroupAndCompare(false);
      } else if (t === "single" && ["T1A", "T1B", "T2A", "T2B"].every((k) => Boolean(state.trend[k]))) {
        runTrendComparison();
      }
    });
  });
}

// ==================== TAB 1A: SMILE JUDGE (SINGLE + GROUP UNIFIED) ====================
function assignGroupSmileRoles(items) {
  items.forEach((it, idx) => {
    it.idx = idx;
    it.isFakeKing = false;
    it.isRealKing = false;
  });
  const maxPolite = Math.max(...items.map((it) => it.result.politeSmileScore));
  const maxMouth = Math.max(...items.map((it) => it.result.mouthScore));
  const allPokerFace = maxPolite < 15 && maxMouth < 22;
  const noFakeSuspect = maxPolite < 15;

  let fakeIdx = -1;
  if (!noFakeSuspect) {
    fakeIdx = 0;
    for (let i = 1; i < items.length; i++) {
      const a = items[i].result;
      const b = items[fakeIdx].result;
      const scoreA = a.politeSmileScore * 100 + (a.mouthScore - a.eyeCheekScore);
      const scoreB = b.politeSmileScore * 100 + (b.mouthScore - b.eyeCheekScore);
      if (scoreA > scoreB) fakeIdx = i;
    }
    items[fakeIdx].isFakeKing = true;
  }

  let realIdx = -1;
  if (!allPokerFace) {
    realIdx = items.findIndex((_, i) => i !== fakeIdx);
    if (realIdx < 0) realIdx = 0;
    for (let i = 0; i < items.length; i++) {
      if (i === fakeIdx && items.length > 1) continue;
      if (items[i].result.realSmileScore > items[realIdx].result.realSmileScore) {
        realIdx = i;
      }
    }
    items[realIdx].isRealKing = true;
  }

  return { allPokerFace, noFakeSuspect, fakeIdx, realIdx };
}

function renderGroupSmileResult(sourceCanvas, items, filteredCount = 0) {
  const area = $("#smileResultArea");
  const roles = assignGroupSmileRoles(items);
  const fakeKing = roles.fakeIdx >= 0 ? items[roles.fakeIdx] : null;
  const realKing = roles.realIdx >= 0 ? items[roles.realIdx] : items[0];

  // Draw annotated group image into left preview & store copy for export
  const annotated = document.createElement("canvas");
  drawGroupSmileOverlay(annotated, sourceCanvas, items, state.smileHighlightIdx);
  state.smileGroupAnnotated = annotated;
  renderPreviewCanvas(
    $("#smilePreview"),
    annotated,
    `共检测到 ${items.length} 人 · 点击右侧成员可高亮定位`
  );

  const ranked = [...items].sort((a, b) => {
    if (b.result.politeSmileScore !== a.result.politeSmileScore) {
      return b.result.politeSmileScore - a.result.politeSmileScore;
    }
    return a.result.realSmileScore - b.result.realSmileScore;
  });

  const filterNote = filteredCount > 0 ? `（已忽略 ${filteredCount} 位路人）` : "";
  const bannerMsg = roles.allPokerFace
    ? `🗿 全员高冷扑克脸！共识别 ${items.length} 人${filterNote}，本场合照大家都很严肃，未抓到任何假笑营业人员。`
    : roles.noFakeSuspect
      ? `😇 全员走心派！共识别 ${items.length} 人${filterNote}，大家营业感均低于 15%，本场没有明显假笑嫌疑人！`
      : `👥 已自动开启【合照抓假笑模式】：共识别出 <strong>${items.length} 张人脸</strong>${filterNote}，按「职场营业指数」从高到低排雷！`;

  const leftSpotHtml = fakeKing
    ? `
      <div class="spotlight-card">
        <div class="face-avatar" id="spotFakeAvatar"></div>
        <div class="spotlight-body">
          <div class="spotlight-title">👑 本场假笑嫌疑王 · #${fakeKing.idx + 1}</div>
          <div class="spotlight-score" style="color:var(--coral);">营业 ${fakeKing.result.politeSmileScore}%</div>
          <div class="spotlight-sub">${escapeHtml(fakeKing.result.badge)} · 眼神 ${fakeKing.result.eyeCheekScore}</div>
        </div>
      </div>`
    : `
      <div class="spotlight-card real">
        <div class="face-avatar" id="spotFakeAvatar"></div>
        <div class="spotlight-body">
          <div class="spotlight-title">${roles.allPokerFace ? "🗿 本场最淡定 · #" + (items[0].idx + 1) : "😇 全员零假笑嫌疑"}</div>
          <div class="spotlight-score" style="color:var(--cyan);">${roles.allPokerFace ? "全员扑克脸" : "全员真性情"}</div>
          <div class="spotlight-sub">最高营业指数仅 ${Math.max(...items.map((it) => it.result.politeSmileScore))}%</div>
        </div>
      </div>`;

  area.innerHTML = `
    <div class="debias-note">${bannerMsg}</div>

    <div class="spotlight-grid">
      ${leftSpotHtml}
      <div class="spotlight-card real">
        <div class="face-avatar" id="spotRealAvatar"></div>
        <div class="spotlight-body">
          <div class="spotlight-title">${roles.allPokerFace ? "🙂 相对最松弛 · #" + (realKing.idx + 1) : "☀️ 本场最走心真笑 · #" + (realKing.idx + 1)}</div>
          <div class="spotlight-score" style="color:var(--mint);">真笑 ${realKing.result.realSmileScore} 分</div>
          <div class="spotlight-sub">${escapeHtml(realKing.result.badge)} · 眼神 ${realKing.result.eyeCheekScore}</div>
        </div>
      </div>
    </div>

    <div style="font-size:12.5px;font-weight:700;color:var(--text-muted);margin-bottom:8px;">全员假笑排雷榜（点击人物高亮定位${items.length >= 3 ? " · 点右侧 ✕ 可忽略背景路人" : ""}）</div>
    <div class="group-rank-list" id="groupRankList"></div>
  `;

  const mountAvatar = (host, avCanvas) => {
    const c = document.createElement("canvas");
    c.width = avCanvas.width;
    c.height = avCanvas.height;
    c.getContext("2d").drawImage(avCanvas, 0, 0);
    host.appendChild(c);
  };
  mountAvatar($("#spotFakeAvatar"), (fakeKing || items[0]).avatar);
  mountAvatar($("#spotRealAvatar"), realKing.avatar);

  const listEl = $("#groupRankList");
  ranked.forEach((it, rankIdx) => {
    const wrap = document.createElement("div");
    wrap.className = "group-member-wrap";

    const row = document.createElement("button");
    row.type = "button";
    row.className =
      "group-member-row" +
      (it.isFakeKing ? " fake-king" : "") +
      (state.smileHighlightIdx === it.idx ? " selected" : "");

    const avWrap = document.createElement("div");
    avWrap.className = "face-avatar";
    avWrap.style.width = "46px";
    avWrap.style.height = "46px";
    mountAvatar(avWrap, it.avatar);

    const tag = it.isFakeKing
      ? `<span class="badge coral" style="padding:2px 8px;font-size:11px;">👑 假笑王</span>`
      : it.isRealKing
        ? `<span class="badge mint" style="padding:2px 8px;font-size:11px;">☀️ 最真笑</span>`
        : `<span class="badge" style="padding:2px 8px;font-size:11px;">${escapeHtml(it.result.badge)}</span>`;

    const info = document.createElement("div");
    info.className = "group-member-info";
    info.innerHTML = `
      <div class="group-member-head">
        <strong>No.${rankIdx + 1} · 人物 #${it.idx + 1}</strong>
        ${tag}
      </div>
      <div class="group-mini-stats">
        <span>营业 <strong style="color:var(--coral);">${it.result.politeSmileScore}%</strong></span>
        <span>真笑 <strong style="color:var(--mint);">${it.result.realSmileScore}</strong></span>
        <span>眼神 <strong>${it.result.eyeCheekScore}</strong></span>
        <span>嘴角 <strong>${it.result.mouthScore}</strong></span>
      </div>
    `;

    row.appendChild(avWrap);
    row.appendChild(info);
    row.addEventListener("click", () => {
      state.smileHighlightIdx = state.smileHighlightIdx === it.idx ? -1 : it.idx;
      renderGroupSmileResult(sourceCanvas, items, filteredCount);
    });
    wrap.appendChild(row);

    // Allow dropping unwanted background passersby when >= 3 people remain
    if (items.length >= 3) {
      const dropBtn = document.createElement("button");
      dropBtn.type = "button";
      dropBtn.className = "group-drop-btn";
      dropBtn.title = "忽略此人（路人）";
      dropBtn.textContent = "✕";
      dropBtn.addEventListener("click", () => {
        const remaining = items.filter((x) => x !== it);
        state.smileGroupItems = remaining;
        state.smileHighlightIdx = -1;
        renderGroupSmileResult(sourceCanvas, remaining, filteredCount + 1);
      });
      wrap.appendChild(dropBtn);
    }

    listEl.appendChild(wrap);
  });
}

async function handleSmileInput(fileOrUrl) {
  const area = $("#smileResultArea");
  area.innerHTML = `<div class="result-placeholder">正在本地双引擎扫描人脸（支持单人 &amp; 最多 16 人合照 / 口罩帽子遮挡）...</div>`;
  try {
    const canvas = fileOrUrl instanceof HTMLCanvasElement
      ? fileOrUrl
      : await loadImageToCanvas(fileOrUrl, 1280);
    state.smileCanvas = canvas;
    state.smileHighlightIdx = -1;
    $("#smileSlot").classList.add("has-image");
    renderPreviewCanvas($("#smilePreview"), canvas);

    const faces = await detectAllFaces(canvas, { filterPassersby: true });
    $("#smileExportBtn").disabled = false;

    if (faces.length === 1) {
      state.smileMode = "single";
      state.smileGroupItems = [];
      state.smileGroupAnnotated = null;
      const res = analyzeSmile(faces[0], canvas);
      state.smileResult = res;

      const toneClass = res.badgeTone || "cyan";
      area.innerHTML = `
        <div class="hero-score-box">
          <div>
            <div style="font-size:12px;color:var(--text-muted);font-weight:600;">真笑含金量（杜氏微笑指数）</div>
            <div><span class="hero-number">${res.realSmileScore}</span><span class="hero-unit">/ 100</span></div>
          </div>
          <div style="text-align:right;max-width:300px;">
            <span class="badge ${toneClass}">${escapeHtml(res.badge)}</span>
            <p class="verdict-text">${escapeHtml(res.verdict)}</p>
          </div>
        </div>

        <div class="kpi-grid">
          <div class="kpi-card">
            <div class="k-label">职场营业指数</div>
            <div class="k-val" style="color:var(--coral);">${res.politeSmileScore}%</div>
          </div>
          <div class="kpi-card">
            <div class="k-label">眼神诚实度</div>
            <div class="k-val" style="color:var(--mint);">${res.eyeCheekScore}</div>
          </div>
          <div class="kpi-card">
            <div class="k-label">笑容对称度</div>
            <div class="k-val" style="color:var(--cyan);">${res.symmetryScore}</div>
          </div>
        </div>

        <div class="metric-list">
          <div class="metric-row">
            <div class="metric-row-head"><strong>嘴角提拉强度</strong><span>${res.mouthScore} / 100（左 ${res.smileL}% · 右 ${res.smileR}%）</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:${res.mouthScore}%"></div></div>
          </div>
          <div class="metric-row">
            <div class="metric-row-head"><strong>眼周 / 苹果肌发力（真笑关键）</strong><span>${res.eyeCheekScore} / 100</span></div>
            <div class="bar-track"><div class="bar-fill mint" style="width:${res.eyeCheekScore}%"></div></div>
          </div>
          <div class="metric-row">
            <div class="metric-row-head"><strong>嘴眼脱节度（营业感线索）</strong><span>${res.politeSmileScore} / 100</span></div>
            <div class="bar-track"><div class="bar-fill coral" style="width:${res.politeSmileScore}%"></div></div>
          </div>
        </div>
      `;
      return;
    }

    // Multi-face group mode (2..16 faces)
    state.smileMode = "group";
    const items = faces.map((f, idx) => ({
      idx,
      bbox: f.bbox,
      result: analyzeSmile(f, canvas),
      avatar: cropFaceAvatar(canvas, f.bbox, 0.34, 160),
      isFakeKing: false,
      isRealKing: false,
    }));

    state.smileGroupItems = items;
    state.smileResult = items[0].result;
    renderGroupSmileResult(canvas, items, faces.filteredCount || 0);
  } catch (err) {
    showInlineError(area, err.message || String(err));
  }
}

// ==================== TAB 1B: 30S TRY-NOT-TO-LAUGH ====================
const LAUGH_THRESHOLD = 32;
const CHALLENGE_SEC = 30;

async function startChallenge() {
  stopChallenge();
  $("#challengeResultBox").style.display = "none";
  $("#challengeResultBox").innerHTML = "";
  state.challengeHistory = [];
  state.challengePeak = 0;
  state.challengeBurstCanvas = null;
  state.challengeBurstTime = null;
  state.challengeLastVideoTs = -1;
  state.challengeJokeIdx = Math.floor(Math.random() * COLD_JOKES.length);
  drawLaughEcg($("#laughEcgCanvas"), [], LAUGH_THRESHOLD);

  try {
    await ensureVideoLandmarker();
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    state.challengeStream = stream;
    const video = $("#challengeVideo");
    video.srcObject = stream;
    await video.play();
  } catch (err) {
    showInlineError($("#challengeResultBox"), "无法开启摄像头：" + (err.message || err));
    $("#challengeResultBox").style.display = "block";
    return;
  }

  state.challengeRunning = true;
  state.challengeStartTs = performance.now();
  $("#challengeStartBtn").disabled = true;
  $("#challengeStopBtn").disabled = false;
  $("#jokeBanner").textContent = COLD_JOKES[state.challengeJokeIdx];

  state.challengeJokeTimer = setInterval(() => {
    state.challengeJokeIdx = (state.challengeJokeIdx + 1) % COLD_JOKES.length;
    $("#jokeBanner").textContent = COLD_JOKES[state.challengeJokeIdx];
  }, 5500);

  const loop = (now) => {
    if (!state.challengeRunning) return;
    const elapsed = (now - state.challengeStartTs) / 1000;
    const remain = Math.max(0, CHALLENGE_SEC - elapsed);
    $("#challengeTimer").textContent = `⏱️ ${remain.toFixed(1)}s`;

    const video = $("#challengeVideo");
    if (video.readyState >= 2 && video.currentTime !== state.challengeLastVideoTs) {
      state.challengeLastVideoTs = video.currentTime;
      const det = detectVideoFrame(video, now);
      if (det) {
        const meter = computeLaughMeter(det.blendshapesMap);
        state.challengeHistory.push(meter);
        if (meter > state.challengePeak) state.challengePeak = meter;
        $("#challengeMeterText").textContent = `波动值 ${meter} / 100`;
        drawLaughEcg($("#laughEcgCanvas"), state.challengeHistory, LAUGH_THRESHOLD);

        if (meter >= LAUGH_THRESHOLD && elapsed > 0.6) {
          state.challengeBurstCanvas = grabVideoCanvas(video, true);
          state.challengeBurstTime = elapsed;
          finishChallenge(false);
          return;
        }
      }
    }

    if (remain <= 0) {
      finishChallenge(true);
      return;
    }
    state.challengeRaf = requestAnimationFrame(loop);
  };
  state.challengeRaf = requestAnimationFrame(loop);
}

function finishChallenge(survived) {
  stopChallenge();
  const box = $("#challengeResultBox");
  box.style.display = "block";

  if (survived) {
    box.innerHTML = `
      <div class="delta-banner">
        <div>
          <span class="badge mint">🏆 憋笑挑战通关！铁面宗师</span>
          <p class="verdict-text">成功扛住 30 秒冷笑话轰炸！全场最高波动仅 ${state.challengePeak} / 100，表情管理堪称教科书级别。</p>
        </div>
        <button class="btn btn-coral btn-sm" id="retryChallengeBtn" type="button">再来一局</button>
      </div>
    `;
  } else {
    const t = (state.challengeBurstTime || 0).toFixed(1);
    box.innerHTML = `
      <div class="split-layout">
        <div class="canvas-frame" id="burstSnapHost"></div>
        <div>
          <span class="badge coral">💥 第 ${t} 秒破功抓拍！</span>
          <p class="verdict-text" style="margin-top:8px;">嘴角/苹果肌波动飙到 <strong>${state.challengePeak} / 100</strong>，超过警戒线 ${LAUGH_THRESHOLD}，被当场捕获！</p>
          <p style="font-size:12.5px;color:var(--text-muted);margin-top:10px;">这张破功照只存在你本地浏览器里，不会上传。</p>
          <div class="btn-row" style="margin-top:12px;">
            <button class="btn btn-coral btn-sm" id="retryChallengeBtn" type="button">不服重战</button>
            <button class="btn btn-sm" id="burstExportBtn" type="button">🖼️ 导出破功通缉令</button>
          </div>
        </div>
      </div>
    `;
    if (state.challengeBurstCanvas) {
      $("#burstSnapHost").appendChild(state.challengeBurstCanvas);
      $("#burstExportBtn").addEventListener("click", () => {
        exportReportPoster({
          filename: "facelab-bust-challenge.png",
          title: "憋笑挑战 · 破功抓拍通缉令",
          subtitle: `坚持时间：${t} 秒 · 峰值波动 ${state.challengePeak}/100`,
          headlineLabel: "憋笑坚持时长",
          headlineValue: `${t}s`,
          badgeText: "当场破功！",
          verdict: "嘴角没绷住，已被本地 AI 捕获",
          visualCanvas: state.challengeBurstCanvas,
          bars: [
            { label: "破功峰值波动", value: state.challengePeak, color: "#fb7185" },
            { label: "警戒阈值", value: LAUGH_THRESHOLD, color: "#22d3ee" },
          ],
          notes: ["不服就来测测你能憋几秒！"],
        });
      });
    }
  }
  const retry = $("#retryChallengeBtn");
  if (retry) retry.addEventListener("click", startChallenge);
}

// ==================== TAB 2: MIRROR TRIPTYCH ====================
async function handleMirrorInput(fileOrUrl) {
  const area = $("#mirrorResultArea");
  area.innerHTML = `<div class="result-placeholder">正在本地校正歪头并拼接羽化三联图...</div>`;
  try {
    const canvas = fileOrUrl instanceof HTMLCanvasElement
      ? fileOrUrl
      : await loadImageToCanvas(fileOrUrl, 960);
    state.mirrorCanvasSrc = canvas;
    const det = await detectImage(canvas);
    const res = analyzeMirrorAndAngle(det, canvas);
    state.mirrorResult = res;

    drawMirrorTriptych($("#mirrorCanvas"), res);
    $("#mirrorExportBtn").disabled = false;

    area.innerHTML = `
      <div class="hero-score-box">
        <div>
          <div style="font-size:12px;color:var(--text-muted);font-weight:600;">3D 骨相对称度</div>
          <div><span class="hero-number">${res.symmetryScore}</span><span class="hero-unit">/ 100</span></div>
        </div>
        <div style="text-align:right;max-width:440px;">
          <span class="badge mint">${escapeHtml(res.badge)}</span>
          <p class="verdict-text">${escapeHtml(res.angleAdvice)}</p>
        </div>
      </div>

      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="k-label">已自动校正倾斜</div>
          <div class="k-val" style="color:var(--cyan);">${res.rollDeg > 0 ? "+" : ""}${res.rollDeg}°</div>
        </div>
        <div class="kpi-card">
          <div class="k-label">三庭比例（估算）</div>
          <div class="k-val" style="font-size:18px;color:var(--violet);">${res.thirds[0]} : ${res.thirds[1]} : ${res.thirds[2]}</div>
        </div>
        <div class="kpi-card">
          <div class="k-label">脸宽 / 眼宽比</div>
          <div class="k-val" style="color:var(--amber);">${res.faceEyesRatio} 眼</div>
        </div>
      </div>

      <ul class="insight-list">
        <li>${escapeHtml(res.leftLabelDiff)}（左右颧宽差异 ${Math.abs(res.cheekDiffPct).toFixed(1)}%）</li>
        <li class="mint">标准美学三庭参考约为 33 : 33 : 33，五眼比例约为 5.0 眼；自然微差正是个人辨识度来源。</li>
      </ul>
    `;
  } catch (err) {
    showInlineError(area, err.message || String(err));
  }
}

// ==================== TAB 3: ESSENTIAL FACE COMPARISON ====================
async function setPairSlot(which, fileOrUrl) {
  const preview = $(`#cmpPreview${which}`);
  const slot = $(`#cmpSlot${which}`);
  preview.innerHTML = `<div class="slot-empty"><span class="icon">⏳</span>提取本质骨相中...</div>`;
  try {
    const canvas = fileOrUrl instanceof HTMLCanvasElement
      ? fileOrUrl
      : await loadImageToCanvas(fileOrUrl, 960);
    const det = await detectImage(canvas);
    const P = getIsotropicPoints(det.landmarks, det.width, det.height);
    const desc = await computeIdentityDescriptor(canvas, P);
    const model = extractEssentialModel(det, canvas, desc);
    if (which === "A") state.pairA = { canvas, model };
    else state.pairB = { canvas, model };

    slot.classList.add("has-image");
    const occTags = [];
    if (model.quality?.hasSunglasses) occTags.push("🕶️ 墨镜遮挡");
    if (model.quality?.hasMask) occTags.push("😷 口罩遮挡");
    const occSuffix = occTags.length ? ` · ${occTags.join(" ")}` : "";
    renderPreviewCanvas(
      preview,
      canvas,
      `偏转 ${model.pose.yawDeg}° · 俯仰 ${model.pose.pitchDeg}°${occSuffix}`
    );

    const ready = Boolean(state.pairA && state.pairB);
    $("#cmpRunPairBtn").disabled = !ready;
    if (ready) {
      runPairComparison();
    }
  } catch (err) {
    preview.innerHTML = `<div class="slot-empty" style="color:#fda4af;">⚠️ ${escapeHtml(err.message || err)}</div>`;
  }
}

function runPairComparison() {
  if (!state.pairA || !state.pairB) return;
  const mode = state.cmpMode === "couple" ? "couple" : "personal";
  const res = compareEssentialModels(state.pairA.model, state.pairB.model, mode);
  state.lastPairCompare = res;

  $("#cmpResultCard").style.display = "block";
  $("#cmpExportBtn").disabled = false;

  const isPersonal = mode === "personal";
  const heroLabel = isPersonal ? "本质骨相变化度（≤ 5% 为正常拍摄误差）" : "综合夫妻相指数";
  const heroNum = isPersonal ? (res.withinNoiseFloor ? "< 3%" : `${res.changePct}%`) : `${res.overallSim}`;
  const heroUnit = isPersonal
    ? (res.withinNoiseFloor ? `（实测波动 ${res.changePct}% · 骨相一致）` : `（骨相相似度 ${res.boneSim}）`)
    : "/ 100";
  const labelA = isPersonal ? "图 A · 以前" : "图 A · TA1";
  const labelB = isPersonal ? "图 B · 现在" : "图 B · TA2";

  const barsHtml = Object.values(res.groupScores)
    .map(
      (g) => `
      <div class="metric-row" style="${g.occluded ? "opacity:0.58;" : ""}">
        <div class="metric-row-head"><strong>${escapeHtml(g.label)}</strong><span>${g.occluded ? "已排除" : `${g.score} / 100`}</span></div>
        <div class="bar-track"><div class="bar-fill ${g.occluded ? "" : g.score < 60 ? "coral" : g.score >= 78 ? "mint" : ""}" style="width:${g.score}%"></div></div>
      </div>`
    )
    .join("");

  const insightsHtml = res.insights
    .map((it) => `<li class="${it.tone || ""}">${escapeHtml(it.text)}</li>`)
    .join("");

  const occlusionHtml = res.occlusionNotice
    ? `<div class="debias-note warn">${escapeHtml(res.occlusionNotice)}</div>`
    : "";

  $("#cmpResultContent").innerHTML = `
    ${occlusionHtml}
    <div class="debias-note ${res.yawWarn && !res.eyeOccluded ? "warn" : ""}">🧭 ${escapeHtml(res.debiasSummary)}</div>

    <div class="hero-score-box">
      <div>
        <div style="font-size:12px;color:var(--text-muted);font-weight:600;">${escapeHtml(heroLabel)}</div>
        <div><span class="hero-number">${escapeHtml(heroNum)}</span><span class="hero-unit">${escapeHtml(heroUnit)}</span></div>
      </div>
      <div style="text-align:right;max-width:440px;">
        <span class="badge ${res.withinNoiseFloor ? "mint" : isPersonal ? "cyan" : "coral"}">${escapeHtml(res.badge)}</span>
        <p class="verdict-text">${escapeHtml(res.verdict)}</p>
      </div>
    </div>

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="k-label">${
          !isPersonal
            ? "气质脸缘指数"
            : res.anyOccluded
              ? "全脸像素特征（遮挡降权）"
              : `深度身份特征相似${res.euclidDist !== null ? ` (d=${res.euclidDist})` : ""}`
        }</div>
        <div class="k-val" style="color:var(--cyan);">${
          !isPersonal
            ? res.coupleAffinitySim
            : res.identitySim !== null
              ? res.identitySim
              : res.boneSim
        }</div>
      </div>
      <div class="kpi-card">
        <div class="k-label">${res.anyOccluded ? "无遮挡 3D 骨相几何" : "3D 骨相几何相似"}</div>
        <div class="k-val" style="color:var(--mint);">${res.geomSim}</div>
      </div>
      <div class="kpi-card">
        <div class="k-label">神态气质同频度</div>
        <div class="k-val" style="color:var(--coral);">${res.vibeSim}</div>
      </div>
    </div>

    <div class="split-layout">
      <div>
        <div class="canvas-frame">
          <canvas id="wireframeCanvas" width="680" height="540"></canvas>
        </div>
        <div class="legend-row">
          <span><i class="legend-dot" style="background:var(--cyan);"></i>${escapeHtml(labelA)}</span>
          <span><i class="legend-dot" style="background:var(--coral);"></i>${escapeHtml(labelB)}</span>
        </div>
      </div>
      <div>
        <h3 class="card-title" style="margin-bottom:10px;">6 维本质结构拆解</h3>
        <div class="metric-list" style="margin-bottom:14px;">${barsHtml}</div>
        <h3 class="card-title" style="margin-bottom:8px;">直观变化 / 相似洞察</h3>
        <ul class="insight-list">${insightsHtml}</ul>
      </div>
    </div>
  `;

  drawWireframeOverlay($("#wireframeCanvas"), state.pairA.model, state.pairB.model, labelA, labelB);
}

function syncTrendRunButton() {
  const ready = state.trendType === "group"
    ? Boolean(
        state.trendGroup.early?.selected?.length === 2 &&
        state.trendGroup.recent?.selected?.length === 2
      )
    : ["T1A", "T1B", "T2A", "T2B"].every((k) => Boolean(state.trend[k]));
  $("#trendRunBtn").disabled = !ready;
}

// 4-Photo Solo Trend ("越来越像了吗")
async function setTrendSlot(key, fileOrUrl) {
  const preview = $(`#trendPreview${key}`);
  const slot = $(`#trendSlot${key}`);
  preview.innerHTML = `<div class="slot-empty"><span class="icon">⏳</span>分析中...</div>`;
  try {
    const canvas = fileOrUrl instanceof HTMLCanvasElement
      ? fileOrUrl
      : await loadImageToCanvas(fileOrUrl, 960);
    const det = await detectImage(canvas);
    const P = getIsotropicPoints(det.landmarks, det.width, det.height);
    const desc = await computeIdentityDescriptor(canvas, P);
    const model = extractEssentialModel(det, canvas, desc);
    state.trend[key] = { canvas, model };
    slot.classList.add("has-image");
    renderPreviewCanvas(preview, canvas, `偏转 ${model.pose.yawDeg}°`);

    syncTrendRunButton();
    if (["T1A", "T1B", "T2A", "T2B"].every((k) => Boolean(state.trend[k]))) {
      runTrendComparison();
    }
  } catch (err) {
    preview.innerHTML = `<div class="slot-empty" style="color:#fda4af;">⚠️ ${escapeHtml(err.message || err)}</div>`;
  }
}

// 2-Group-Photo Trend ("早期合照 vs 近期合照")
function renderTrendGroupCard(period) {
  const entry = state.trendGroup[period];
  if (!entry) return;
  const isEarly = period === "early";
  const previewEl = $(isEarly ? "#trendGroupPreviewEarly" : "#trendGroupPreviewRecent");
  const facesEl = $(isEarly ? "#trendGroupFacesEarly" : "#trendGroupFacesRecent");

  // Labels reflect current cross-period alignment
  const labels = isEarly
    ? ["TA1", "TA2"]
    : state.trendGroupSwapped
      ? ["TA2", "TA1"]
      : ["TA1", "TA2"];

  const annotated = document.createElement("canvas");
  drawGroupSelectionOverlay(annotated, entry.canvas, entry.faces, entry.selected, labels);
  renderPreviewCanvas(
    previewEl,
    annotated,
    `识别到 ${entry.faces.length} 人 · 已选 #${entry.selected[0] + 1} 与 #${entry.selected[1] + 1}`
  );

  facesEl.innerHTML = "";
  entry.faces.forEach((f, idx) => {
    const selPos = entry.selected.indexOf(idx);
    const chip = document.createElement("button");
    chip.type = "button";
    const visualRole = selPos === -1 ? -1 : (isEarly ? selPos : (state.trendGroupSwapped ? 1 - selPos : selPos));
    chip.className = "face-pick-chip" + (visualRole === 0 ? " sel-0" : visualRole === 1 ? " sel-1" : "");

    const av = document.createElement("canvas");
    av.width = f.avatar.width;
    av.height = f.avatar.height;
    av.getContext("2d").drawImage(f.avatar, 0, 0);
    chip.appendChild(av);

    const span = document.createElement("span");
    span.textContent = selPos !== -1 ? `#${idx + 1} ${labels[selPos]}` : `#${idx + 1} 选我`;
    chip.appendChild(span);

    chip.addEventListener("click", () => {
      if (entry.faces.length <= 2) return;
      if (selPos !== -1) return;
      // Replace second slot and keep sorted left-to-right
      entry.selected = [entry.selected[0], idx].sort((a, b) => a - b);
      renderTrendGroupCard(period);
      if (state.trendGroup.early && state.trendGroup.recent) {
        applyTrendGroupAndCompare(true);
      }
    });
    facesEl.appendChild(chip);
  });
}

function applyTrendGroupAndCompare(autoAlign = true) {
  const early = state.trendGroup.early;
  const recent = state.trendGroup.recent;
  if (!early || !recent || early.selected.length < 2 || recent.selected.length < 2) return;

  const e0 = early.faces[early.selected[0]];
  const e1 = early.faces[early.selected[1]];
  const r0 = recent.faces[recent.selected[0]];
  const r1 = recent.faces[recent.selected[1]];

  if (autoAlign) {
    // Auto-detect whether left/right positions swapped between early and recent group photos
    const d00 = compareIdentityDescriptors(e0.model.identityDesc, r0.model.identityDesc);
    const d11 = compareIdentityDescriptors(e1.model.identityDesc, r1.model.identityDesc);
    const d01 = compareIdentityDescriptors(e0.model.identityDesc, r1.model.identityDesc);
    const d10 = compareIdentityDescriptors(e1.model.identityDesc, r0.model.identityDesc);

    if (d00 && d11 && d01 && d10) {
      const straight = d00.euclidDist + d11.euclidDist;
      const swapped = d01.euclidDist + d10.euclidDist;
      state.trendGroupSwapped = swapped + 0.03 < straight;
      state.trendGroupAutoSwapped = state.trendGroupSwapped;
    } else {
      const sStraight =
        compareEssentialModels(e0.model, r0.model, "personal").boneSim +
        compareEssentialModels(e1.model, r1.model, "personal").boneSim;
      const sSwapped =
        compareEssentialModels(e0.model, r1.model, "personal").boneSim +
        compareEssentialModels(e1.model, r0.model, "personal").boneSim;
      state.trendGroupSwapped = sSwapped > sStraight + 2;
      state.trendGroupAutoSwapped = state.trendGroupSwapped;
    }
  }

  const matchedR_A = state.trendGroupSwapped ? r1 : r0;
  const matchedR_B = state.trendGroupSwapped ? r0 : r1;

  state.trend.T1A = { canvas: e0.avatar, model: e0.model };
  state.trend.T1B = { canvas: e1.avatar, model: e1.model };
  state.trend.T2A = { canvas: matchedR_A.avatar, model: matchedR_A.model };
  state.trend.T2B = { canvas: matchedR_B.avatar, model: matchedR_B.model };

  renderTrendGroupCard("early");
  renderTrendGroupCard("recent");

  $("#trendPairBar").style.display = "flex";
  $("#trendPairStatus").textContent = state.trendGroupSwapped
    ? "✅ ResNet-34 已自动对齐同一人（检测到两张合照左右站位互换，已自动纠正配对）"
    : "✅ ResNet-34 已自动对齐两张合照中的 TA1 与 TA2（左右站位一致）";

  syncTrendRunButton();
  runTrendComparison();
}

async function setTrendGroupSlot(period, fileOrUrl) {
  const isEarly = period === "early";
  const previewEl = $(isEarly ? "#trendGroupPreviewEarly" : "#trendGroupPreviewRecent");
  const slotEl = $(isEarly ? "#trendGroupSlotEarly" : "#trendGroupSlotRecent");
  const facesEl = $(isEarly ? "#trendGroupFacesEarly" : "#trendGroupFacesRecent");
  previewEl.innerHTML = `<div class="slot-empty"><span class="icon">⏳</span>正在从合照中识别并提取人脸特征...</div>`;
  facesEl.innerHTML = "";

  try {
    const canvas = fileOrUrl instanceof HTMLCanvasElement
      ? fileOrUrl
      : await loadImageToCanvas(fileOrUrl, 1280);
    const detFaces = await detectAllFaces(canvas);
    if (detFaces.length < 2) {
      throw new Error("这张照片只检测到 1 张人脸，请上传至少 2 人的合照，或切换回「4 张单人照」模式。");
    }

    const faces = [];
    for (const det of detFaces) {
      const P = getIsotropicPoints(det.landmarks, det.width, det.height);
      const desc = await computeIdentityDescriptor(canvas, P);
      const model = extractEssentialModel(det, canvas, desc);
      const avatar = cropFaceAvatar(canvas, det.bbox, 0.34, 220);
      faces.push({ det, bbox: det.bbox, model, avatar });
    }

    // Auto-select top 2 largest faces, kept in left-to-right order
    const top2 = faces
      .map((f, idx) => ({ idx, area: f.bbox.area }))
      .sort((a, b) => b.area - a.area)
      .slice(0, 2)
      .map((x) => x.idx)
      .sort((a, b) => a - b);

    state.trendGroup[period] = { canvas, faces, selected: top2 };
    slotEl.classList.add("has-image");
    renderTrendGroupCard(period);
    syncTrendRunButton();

    if (state.trendGroup.early && state.trendGroup.recent) {
      applyTrendGroupAndCompare(true);
    }
  } catch (err) {
    previewEl.innerHTML = `<div class="slot-empty" style="color:#fda4af;">⚠️ ${escapeHtml(err.message || err)}</div>`;
  }
}

function runTrendComparison() {
  const { T1A, T1B, T2A, T2B } = state.trend;
  if (!T1A || !T1B || !T2A || !T2B) return;

  const early = compareEssentialModels(T1A.model, T1B.model, "couple");
  const recent = compareEssentialModels(T2A.model, T2B.model, "couple");
  const changeA = compareEssentialModels(T1A.model, T2A.model, "personal");
  const changeB = compareEssentialModels(T1B.model, T2B.model, "personal");

  const deltaSim = Math.round((recent.overallSim - early.overallSim) * 10) / 10;
  const deltaBone = Math.round((recent.boneSim - early.boneSim) * 10) / 10;
  state.lastTrendResult = { early, recent, changeA, changeB, deltaSim, deltaBone };
  $("#trendExportBtn").disabled = false;

  $("#cmpResultCard").style.display = "block";
  const sign = deltaSim > 0 ? "+" : "";
  const trendTitle = deltaSim >= 2
    ? `📈 确实越来越像了！相似度上升 ${sign}${deltaSim} 分`
    : deltaSim <= -2
      ? `📉 近期反而更有反差感（变化 ${deltaSim} 分）`
      : `⚖️ 相似度非常稳定（波动 ${sign}${deltaSim} 分）`;

  $("#cmpResultContent").innerHTML = `
    <div class="delta-banner">
      <div>
        <span class="badge mint">${escapeHtml(trendTitle)}</span>
        <p class="verdict-text">已分别剥离两人在不同时期的角度与表情干扰：纯骨相相似度变化 <strong>${deltaBone > 0 ? "+" : ""}${deltaBone} 分</strong>。</p>
      </div>
    </div>

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="k-label">早期夫妻相</div>
        <div class="k-val" style="color:var(--cyan);">${early.overallSim}</div>
      </div>
      <div class="kpi-card">
        <div class="k-label">近期夫妻相</div>
        <div class="k-val" style="color:var(--coral);">${recent.overallSim}</div>
      </div>
      <div class="kpi-card">
        <div class="k-label">升温变化值</div>
        <div class="k-val" style="color:${deltaSim >= 0 ? "var(--mint)" : "var(--amber)"};">${sign}${deltaSim}</div>
      </div>
    </div>

    <div class="split-layout">
      <div>
        <div class="canvas-frame"><canvas id="trendWireEarly" width="680" height="540"></canvas></div>
        <p style="text-align:center;font-size:12px;color:var(--text-muted);margin:6px 0 0;">早期两人本质骨相叠加（${early.boneSim} 分）</p>
      </div>
      <div>
        <div class="canvas-frame"><canvas id="trendWireRecent" width="680" height="540"></canvas></div>
        <p style="text-align:center;font-size:12px;color:var(--text-muted);margin:6px 0 0;">近期两人本质骨相叠加（${recent.boneSim} 分）</p>
      </div>
    </div>

    <ul class="insight-list" style="margin-top:14px;">
      <li>TA1 自身跨期变化度：<strong>${changeA.changePct}%</strong>（骨相稳固度 ${changeA.boneSim}）</li>
      <li class="coral">TA2 自身跨期变化度：<strong>${changeB.changePct}%</strong>（骨相稳固度 ${changeB.boneSim}）</li>
      <li class="mint">提示：情侣共同生活后，表情肌肉习惯（神态同频度）往往比骨相更容易趋同（早期 ${early.vibeSim} → 近期 ${recent.vibeSim}）。</li>
    </ul>
  `;

  drawWireframeOverlay($("#trendWireEarly"), T1A.model, T1B.model, "早期 TA1", "早期 TA2");
  drawWireframeOverlay($("#trendWireRecent"), T2A.model, T2B.model, "近期 TA1", "近期 TA2");
}

// ==================== WIRE EVENTS ====================
function initEvents() {
  // Smile judge
  $("#smileFile").addEventListener("change", (e) => {
    const f = e.target.files?.[0];
    if (f) handleSmileInput(f);
    e.target.value = "";
  });
  $("#smileCamBtn").addEventListener("click", () => {
    openCameraModal("拍一张笑脸测假笑", (canvas) => handleSmileInput(canvas));
  });
  $$("[data-smile-sample]").forEach((btn) => {
    btn.addEventListener("click", () => handleSmileInput(btn.dataset.smileSample));
  });
  $("#smileExportBtn").addEventListener("click", () => {
    if (!state.smileCanvas) return;
    if (state.smileMode === "group" && state.smileGroupItems.length >= 2) {
      const fakeKing = state.smileGroupItems.find((it) => it.isFakeKing) || null;
      const realKing = state.smileGroupItems.find((it) => it.isRealKing) || state.smileGroupItems[0];
      const ranked = [...state.smileGroupItems].sort(
        (a, b) => b.result.politeSmileScore - a.result.politeSmileScore
      );
      exportReportPoster({
        filename: "facelab-group-smile-report.png",
        title: "合照假笑抓包报告书",
        subtitle: `共检测 ${state.smileGroupItems.length} 人 · 谁在真笑、谁在营业一目了然`,
        headlineLabel: fakeKing ? `假笑嫌疑王（人物 #${fakeKing.idx + 1}）` : "全员零假笑嫌疑",
        headlineValue: fakeKing ? `营业 ${fakeKing.result.politeSmileScore}%` : "全员过关",
        badgeText: fakeKing ? `最走心真笑：#${realKing.idx + 1}` : "未抓到假笑人员",
        verdict: fakeKing ? fakeKing.result.verdict : "本场合照大家都很坦诚（或全员高冷扑克脸）！",
        visualCanvas: state.smileGroupAnnotated || state.smileCanvas,
        bars: ranked.slice(0, 6).map((it) => ({
          label: `人物 #${it.idx + 1}（${it.isFakeKing ? "假笑嫌疑王" : it.isRealKing ? "最真笑" : it.result.badge}）· 营业感`,
          value: it.result.politeSmileScore,
          color: it.isFakeKing ? "#fb7185" : it.isRealKing ? "#34d399" : "#22d3ee",
        })),
        notes: fakeKing
          ? [
              `👑 假笑嫌疑王：人物 #${fakeKing.idx + 1}（营业 ${fakeKing.result.politeSmileScore}% / 眼神 ${fakeKing.result.eyeCheekScore}）`,
              `☀️ 最走心真笑：人物 #${realKing.idx + 1}（真笑含金量 ${realKing.result.realSmileScore} 分）`,
            ]
          : [
              `本场未检出明显假笑人员（最高营业指数仅 ${ranked[0].result.politeSmileScore}%）`,
              `☀️ 最走心表现：人物 #${realKing.idx + 1}（真笑含金量 ${realKing.result.realSmileScore} 分）`,
            ],
      });
      return;
    }
    if (!state.smileResult) return;
    const r = state.smileResult;
    exportReportPoster({
      filename: "facelab-smile-report.png",
      title: "假笑鉴定报告书",
      subtitle: "基于杜氏微笑原理 · 嘴角 vs 眼周苹果肌协同检测",
      headlineLabel: "真笑含金量",
      headlineValue: `${r.realSmileScore} / 100`,
      badgeText: r.badge,
      verdict: r.verdict,
      thumbs: [{ img: state.smileCanvas, label: "待检笑脸" }],
      bars: [
        { label: "嘴角提拉强度", value: r.mouthScore, color: "#22d3ee" },
        { label: "眼周苹果肌诚实度", value: r.eyeCheekScore, color: "#34d399" },
        { label: "职场营业感指数", value: r.politeSmileScore, color: "#fb7185" },
        { label: "左右笑容对称度", value: r.symmetryScore, color: "#a78bfa" },
      ],
      notes: ["敢不敢发给朋友比比谁的笑容更真诚？"],
    });
  });

  // Challenge
  $("#challengeStartBtn").addEventListener("click", startChallenge);
  $("#challengeStopBtn").addEventListener("click", () => {
    stopChallenge();
    $("#challengeTimer").textContent = "⏱️ 30.0s";
  });

  // Mirror
  $("#mirrorFile").addEventListener("change", (e) => {
    const f = e.target.files?.[0];
    if (f) handleMirrorInput(f);
    e.target.value = "";
  });
  $("#mirrorCamBtn").addEventListener("click", () => {
    openCameraModal("拍一张正脸照看左右脸差异", (canvas) => handleMirrorInput(canvas));
  });
  $$("[data-mirror-sample]").forEach((btn) => {
    btn.addEventListener("click", () => handleMirrorInput(btn.dataset.mirrorSample));
  });
  $("#mirrorExportBtn").addEventListener("click", () => {
    if (!state.mirrorResult) return;
    const r = state.mirrorResult;
    exportReportPoster({
      filename: "facelab-mirror-report.png",
      title: "全左脸 vs 全右脸照妖镜",
      subtitle: `已自动校正头部倾斜 ${r.rollDeg}° · 三庭比例 ${r.thirds.join(":")}`,
      headlineLabel: "3D 骨相对称度",
      headlineValue: `${r.symmetryScore} / 100`,
      badgeText: r.badge,
      verdict: r.angleAdvice,
      visualCanvas: $("#mirrorCanvas"),
      bars: [
        { label: "3D 对称度", value: r.symmetryScore, color: "#22d3ee" },
        { label: "五眼协调参考", value: Math.max(20, Math.round(100 - Math.abs(r.faceEyesRatio - 5) * 24)), color: "#a78bfa" },
      ],
      notes: [r.leftLabelDiff, r.angleAdvice],
    });
  });

  // Compare pair
  $("#cmpFileA").addEventListener("change", (e) => {
    if (e.target.files?.[0]) setPairSlot("A", e.target.files[0]);
    e.target.value = "";
  });
  $("#cmpFileB").addEventListener("change", (e) => {
    if (e.target.files?.[0]) setPairSlot("B", e.target.files[0]);
    e.target.value = "";
  });
  $$("[data-cmp-cam]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const which = btn.dataset.cmpCam;
      openCameraModal(`拍摄图 ${which}`, (canvas) => setPairSlot(which, canvas));
    });
  });
  $("#cmpRunPairBtn").addEventListener("click", runPairComparison);
  $$("[data-pair-preset]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const p = btn.dataset.pairPreset;
      if (p === "same") {
        await Promise.all([
          setPairSlot("A", "./samples/person_a_1.jpg"),
          setPairSlot("B", "./samples/person_a_2.jpg"),
        ]);
      } else if (p === "diff") {
        await Promise.all([
          setPairSlot("A", "./samples/person_a_1.jpg"),
          setPairSlot("B", "./samples/person_c_1.jpg"),
        ]);
      } else if (p === "ab") {
        await Promise.all([
          setPairSlot("A", "./samples/person_a_1.jpg"),
          setPairSlot("B", "./samples/person_b_1.jpg"),
        ]);
      }
    });
  });
  $("#cmpExportBtn").addEventListener("click", () => {
    if (!state.lastPairCompare || !state.pairA || !state.pairB) return;
    const r = state.lastPairCompare;
    const isPersonal = r.mode === "personal";
    exportReportPoster({
      filename: isPersonal ? "facelab-face-change.png" : "facelab-couple-match.png",
      title: isPersonal ? "跨角度本质骨相变化报告" : "双人夫妻相检测报告",
      subtitle: r.posterSubtitle || r.debiasSummary,
      headlineLabel: isPersonal ? "本质骨相变化度（≤5% 为正常拍摄误差）" : "综合夫妻相指数",
      headlineValue: isPersonal ? (r.withinNoiseFloor ? "< 3%" : `${r.changePct}%`) : `${r.overallSim} / 100`,
      badgeText: r.badge,
      verdict: r.verdict,
      thumbs: [
        { img: state.pairA.canvas, label: isPersonal ? "图 A · 以前" : "图 A · TA1" },
        { img: state.pairB.canvas, label: isPersonal ? "图 B · 现在" : "图 B · TA2" },
      ],
      visualCanvas: $("#wireframeCanvas"),
      bars: Object.values(r.groupScores).map((g) => ({
        label: g.label,
        value: g.score,
        color: g.occluded ? "#64748b" : g.score >= 78 ? "#34d399" : g.score < 60 ? "#fb7185" : "#22d3ee",
      })),
      notes: r.insights.map((it) => it.text),
    });
  });

  // Trend 4-photo & 2-group-photo
  ["T1A", "T1B", "T2A", "T2B"].forEach((k) => {
    $(`#trendFile${k}`).addEventListener("change", (e) => {
      if (e.target.files?.[0]) setTrendSlot(k, e.target.files[0]);
      e.target.value = "";
    });
  });
  $$("[data-trend-cam]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const k = btn.dataset.trendCam;
      openCameraModal(`拍摄槽位 ${k}`, (canvas) => setTrendSlot(k, canvas));
    });
  });
  $("#trendGroupFileEarly").addEventListener("change", (e) => {
    if (e.target.files?.[0]) setTrendGroupSlot("early", e.target.files[0]);
    e.target.value = "";
  });
  $("#trendGroupFileRecent").addEventListener("change", (e) => {
    if (e.target.files?.[0]) setTrendGroupSlot("recent", e.target.files[0]);
    e.target.value = "";
  });
  $$("[data-trend-group-cam]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = btn.dataset.trendGroupCam;
      openCameraModal(p === "early" ? "拍摄早期双人合照" : "拍摄近期双人合照", (canvas) =>
        setTrendGroupSlot(p, canvas)
      );
    });
  });
  $("#trendSwapPairBtn").addEventListener("click", () => {
    if (!state.trendGroup.early || !state.trendGroup.recent) return;
    state.trendGroupSwapped = !state.trendGroupSwapped;
    applyTrendGroupAndCompare(false);
  });
  $("#trendRunBtn").addEventListener("click", () => {
    if (state.trendType === "group") applyTrendGroupAndCompare(false);
    else runTrendComparison();
  });
  $("#trendSampleBtn").addEventListener("click", async () => {
    await Promise.all([
      setTrendSlot("T1A", "./samples/person_a_1.jpg"),
      setTrendSlot("T1B", "./samples/person_b_1.jpg"),
      setTrendSlot("T2A", "./samples/person_a_2.jpg"),
      setTrendSlot("T2B", "./samples/person_b_2.jpg"),
    ]);
  });
  $("#trendGroupSampleBtn").addEventListener("click", async () => {
    await Promise.all([
      setTrendGroupSlot("early", "./samples/couple_early.jpg"),
      setTrendGroupSlot("recent", "./samples/couple_recent.jpg"),
    ]);
  });
  $("#trendExportBtn").addEventListener("click", () => {
    if (!state.lastTrendResult) return;
    const r = state.lastTrendResult;
    const sign = r.deltaSim > 0 ? "+" : "";
    const thumbs = state.trendType === "group" && state.trendGroup.early && state.trendGroup.recent
      ? [
          { img: state.trendGroup.early.canvas, label: `早期合照（${r.early.overallSim} 分）` },
          { img: state.trendGroup.recent.canvas, label: `近期合照（${r.recent.overallSim} 分）` },
        ]
      : [
          { img: state.trend.T1A.canvas, label: "早期 TA1" },
          { img: state.trend.T1B.canvas, label: "早期 TA2" },
          { img: state.trend.T2A.canvas, label: "近期 TA1" },
          { img: state.trend.T2B.canvas, label: "近期 TA2" },
        ];
    exportReportPoster({
      filename: "facelab-couple-trend.png",
      title: "越来越像了吗 · 夫妻相升温报告",
      subtitle: `早期 ${r.early.overallSim} 分 → 近期 ${r.recent.overallSim} 分（已剥离角度与表情干扰）`,
      headlineLabel: "相似度升温变化",
      headlineValue: `${sign}${r.deltaSim} 分`,
      badgeText: r.deltaSim >= 2 ? "真的越来越像了！" : r.deltaSim <= -2 ? "越来越有反差萌" : "夫妻相稳如磐石",
      verdict: `纯骨相变化 ${r.deltaBone > 0 ? "+" : ""}${r.deltaBone} 分 · 神态同频 ${r.early.vibeSim} → ${r.recent.vibeSim}`,
      thumbs,
      visualCanvas: $("#trendWireRecent"),
      bars: [
        { label: "早期综合夫妻相", value: r.early.overallSim, color: "#22d3ee" },
        { label: "近期综合夫妻相", value: r.recent.overallSim, color: "#fb7185" },
        { label: "TA1 跨期骨相稳固度", value: r.changeA.boneSim, color: "#34d399" },
        { label: "TA2 跨期骨相稳固度", value: r.changeB.boneSim, color: "#a78bfa" },
      ],
      notes: [
        `TA1 自身变化度 ${r.changeA.changePct}% · TA2 自身变化度 ${r.changeB.changePct}%`,
        "100% 本地 ResNet-34 + 3D 骨相模型自动对齐计算",
      ],
    });
  });

  // Poster preview modal close handlers (WeChat / mobile long-press friendly)
  const closePosterModal = () => $("#posterModal").classList.remove("open");
  $("#posterCloseBtn").addEventListener("click", closePosterModal);
  $("#posterCloseBtn2").addEventListener("click", closePosterModal);
  $("#posterModal").addEventListener("click", (e) => {
    if (e.target === $("#posterModal")) closePosterModal();
  });

  // Camera modal controls
  $("#camCloseBtn").addEventListener("click", stopModalCam);
  $("#camSnapNowBtn").addEventListener("click", () => {
    if (!state.camStream || !state.camTargetCallback) return;
    const c = grabVideoCanvas($("#camVideo"), true);
    const cb = state.camTargetCallback;
    stopModalCam();
    cb(c);
  });
  $("#camCountdownBtn").addEventListener("click", () => {
    if (!state.camStream || !state.camTargetCallback || state.camCountdownTimer) return;
    let count = 3;
    $("#camCountdown").textContent = String(count);
    state.camCountdownTimer = setInterval(() => {
      count -= 1;
      if (count <= 0) {
        const c = grabVideoCanvas($("#camVideo"), true);
        const cb = state.camTargetCallback;
        stopModalCam();
        cb(c);
      } else {
        $("#camCountdown").textContent = String(count);
      }
    }, 800);
  });
}

// ==================== BOOT ====================
async function boot() {
  initTabs();
  initEvents();
  drawLaughEcg($("#laughEcgCanvas"), [], LAUGH_THRESHOLD);

  setBanner("loading", "正在本地初始化双引擎 AI 人脸模型（MediaPipe + WIDER-FACE SSD + ResNet-34）...");
  try {
    await ensureImageLandmarker();
    ensureSsdDetector().catch((err) => console.warn("SSD preload skipped:", err));
    ensureLandmark68().catch((err) => console.warn("Landmark68 preload skipped:", err));
    ensureIdentityNet().catch((err) => console.warn("Identity net preload skipped:", err));
    state.modelReady = true;
    setBanner("ready", "✅ 本地双引擎 AI 就绪！支持多人合照、戴口罩/帽子/遮挡识别，所有照片仅在浏览器本地处理。");
  } catch (err) {
    setBanner("error", "⚠️ 本地 AI 引擎加载失败：" + (err.message || err));
  }
}

boot();
