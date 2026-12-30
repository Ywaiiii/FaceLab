// Canvas renderers & high-DPI shareable poster card generator for 颜趣 FaceLab.

const WIRE_CHAINS = {
  oval: [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10],
  leftBrow: [70, 63, 105, 66, 107],
  rightBrow: [336, 296, 334, 293, 300],
  leftEye: [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7, 33],
  rightEye: [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382, 362],
  noseBridge: [168, 6, 197, 195, 5, 4, 1, 2],
  noseBase: [98, 97, 2, 326, 327],
  outerLip: [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 61],
};

function drawMesh(ctx, canonPts, cx, cy, scale, stroke, lineWidth, alpha = 1) {
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = stroke;
  ctx.lineWidth = lineWidth;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  for (const chain of Object.values(WIRE_CHAINS)) {
    ctx.beginPath();
    for (let i = 0; i < chain.length; i++) {
      const p = canonPts[chain[i]];
      if (!p) continue;
      const x = cx + p[0] * scale;
      const y = cy + p[1] * scale;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
  ctx.restore();
}

export function drawWireframeOverlay(canvas, modelA, modelB, labelA = "图 A", labelB = "图 B") {
  const W = 680;
  const H = 540;
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = "#080d16";
  ctx.fillRect(0, 0, W, H);

  // Subtle grid
  ctx.strokeStyle = "rgba(255,255,255,0.04)";
  ctx.lineWidth = 1;
  for (let x = 0; x < W; x += 34) {
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
  }
  for (let y = 0; y < H; y += 34) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
  }

  const cx = W / 2;
  const cy = H * 0.43;
  const scale = 152;

  // Midline axis
  ctx.save();
  ctx.setLineDash([5, 6]);
  ctx.strokeStyle = "rgba(255,255,255,0.16)";
  ctx.beginPath();
  ctx.moveTo(cx, 26);
  ctx.lineTo(cx, H - 40);
  ctx.stroke();
  ctx.restore();

  // Draw glow + crisp lines
  drawMesh(ctx, modelA.canonical, cx, cy, scale, "#22d3ee", 5.5, 0.14);
  drawMesh(ctx, modelB.canonical, cx, cy, scale, "#fb7185", 5.5, 0.14);
  drawMesh(ctx, modelA.canonical, cx, cy, scale, "#22d3ee", 2.1, 0.95);
  drawMesh(ctx, modelB.canonical, cx, cy, scale, "#fb7185", 2.1, 0.95);

  // Legend top-left
  ctx.font = "600 13px 'PingFang SC','Microsoft YaHei',sans-serif";
  ctx.fillStyle = "#22d3ee";
  ctx.fillRect(18, 18, 14, 4);
  ctx.fillStyle = "#e2e8f0";
  ctx.fillText(labelA, 38, 25);

  ctx.fillStyle = "#fb7185";
  ctx.fillRect(18, 38, 14, 4);
  ctx.fillStyle = "#e2e8f0";
  ctx.fillText(labelB, 38, 45);

  ctx.fillStyle = "rgba(148,163,184,0.8)";
  ctx.font = "12px 'PingFang SC','Microsoft YaHei',sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("已消除 3D 俯仰/偏转/远近缩放差异 · 叠加显示本质骨相轮廓", cx, H - 14);
  ctx.textAlign = "left";
}

export function drawMirrorTriptych(canvas, mirrorResult) {
  const { leftOnlyCanvas, originalCanvas, rightOnlyCanvas } = mirrorResult;
  const pw = originalCanvas.width;
  const ph = originalCanvas.height;
  const gap = 10;
  const padX = 14;
  const padTop = 14;
  const labelH = 44;

  const W = padX * 2 + pw * 3 + gap * 2;
  const H = padTop + ph + labelH;
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = "#080d16";
  ctx.fillRect(0, 0, W, H);

  const panels = [
    { img: leftOnlyCanvas, title: "全左脸拼接", sub: "更偏哪侧？", color: "#22d3ee" },
    { img: originalCanvas, title: "真实的你", sub: "已校正歪头", color: "#f8fafc" },
    { img: rightOnlyCanvas, title: "全右脸拼接", sub: "气质大不同", color: "#fb7185" },
  ];

  panels.forEach((p, idx) => {
    const x = padX + idx * (pw + gap);
    ctx.drawImage(p.img, x, padTop, pw, ph);

    ctx.strokeStyle = idx === 1 ? "rgba(255,255,255,0.28)" : "rgba(255,255,255,0.12)";
    ctx.lineWidth = idx === 1 ? 2 : 1;
    ctx.strokeRect(x, padTop, pw, ph);

    // Subtle midline ticks
    if (idx !== 1) {
      ctx.save();
      ctx.strokeStyle = "rgba(255,255,255,0.22)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(x + pw / 2, padTop);
      ctx.lineTo(x + pw / 2, padTop + ph);
      ctx.stroke();
      ctx.restore();
    }

    ctx.textAlign = "center";
    ctx.fillStyle = p.color;
    ctx.font = "700 18px 'PingFang SC','Microsoft YaHei',sans-serif";
    ctx.fillText(p.title, x + pw / 2, padTop + ph + 28);
  });
  ctx.textAlign = "left";
}

export function drawLaughEcg(canvas, history, threshold = 32) {
  const W = 680;
  const H = 128;
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = "#060a10";
  ctx.fillRect(0, 0, W, H);

  // Horizontal grid
  ctx.strokeStyle = "rgba(255,255,255,0.06)";
  ctx.lineWidth = 1;
  for (let y = 24; y < H; y += 26) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
  }

  // Threshold line
  const thY = H - 14 - (threshold / 100) * (H - 28);
  ctx.save();
  ctx.setLineDash([6, 5]);
  ctx.strokeStyle = "rgba(251, 113, 133, 0.72)";
  ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(0, thY); ctx.lineTo(W, thY); ctx.stroke();
  ctx.fillStyle = "#fda4af";
  ctx.font = "600 11px 'PingFang SC','Microsoft YaHei',sans-serif";
  ctx.fillText(`破功警戒线 ${threshold}`, 10, thY - 5);
  ctx.restore();

  if (!history || history.length < 2) return;

  const maxPts = 100;
  const slice = history.slice(-maxPts);
  const stepX = W / (maxPts - 1);
  const startX = W - (slice.length - 1) * stepX;

  ctx.save();
  ctx.lineWidth = 2.6;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.strokeStyle = slice[slice.length - 1] >= threshold ? "#fb7185" : "#22d3ee";
  ctx.beginPath();
  for (let i = 0; i < slice.length; i++) {
    const x = startX + i * stepX;
    const v = Math.max(0, Math.min(100, slice[i]));
    const y = H - 14 - (v / 100) * (H - 28);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.restore();
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function drawCoverImage(ctx, img, x, y, w, h, r = 16) {
  ctx.save();
  roundRect(ctx, x, y, w, h, r);
  ctx.clip();
  const iw = img.width || img.naturalWidth || 1;
  const ih = img.height || img.naturalHeight || 1;
  const ir = iw / ih;
  const br = w / h;
  let sx = 0, sy = 0, sw = iw, sh = ih;
  if (ir > br) {
    sw = ih * br;
    sx = (iw - sw) / 2;
  } else {
    sh = iw / br;
    sy = (ih - sh) / 2;
  }
  ctx.drawImage(img, sx, sy, sw, sh, x, y, w, h);
  ctx.restore();
  ctx.strokeStyle = "rgba(255,255,255,0.16)";
  ctx.lineWidth = 2;
  roundRect(ctx, x, y, w, h, r);
  ctx.stroke();
}

function wrapLines(ctx, text, maxWidth, maxLines = 2) {
  if (!text) return [];
  const lines = [];
  let cur = "";
  for (const ch of String(text)) {
    const next = cur + ch;
    if (ctx.measureText(next).width > maxWidth && cur.length > 0) {
      lines.push(cur);
      cur = ch;
      if (lines.length === maxLines - 1) {
        // Fit remaining onto last line with ellipsis if needed
        break;
      }
    } else {
      cur = next;
    }
  }
  const restIdx = lines.join("").length;
  let last = String(text).slice(restIdx);
  if (ctx.measureText(last).width > maxWidth) {
    while (last.length > 1 && ctx.measureText(last + "…").width > maxWidth) {
      last = last.slice(0, -1);
    }
    last += "…";
  }
  if (last) lines.push(last);
  return lines.slice(0, maxLines);
}

export function exportReportPoster({
  filename = "facelab-report.png",
  title,
  subtitle,
  headlineLabel,
  headlineValue,
  badgeText,
  verdict,
  visualCanvas = null,
  thumbs = [],
  bars = [],
  notes = [],
}) {
  const W = 1080;
  const hasThumbs = thumbs && thumbs.length > 0;
  const hasVisual = Boolean(visualCanvas);
  const barRows = Math.min(bars.length, 6);
  const noteRows = Math.min(notes.length, 3);

  let visualH = 0;
  if (hasVisual) {
    const ratio = visualCanvas.height / Math.max(1, visualCanvas.width);
    visualH = Math.min(460, Math.round(960 * ratio)) + 26;
  }
  let thumbsH = hasThumbs ? 290 : 0;
  const H = 240 + thumbsH + visualH + 184 + barRows * 56 + noteRows * 54 + 90;

  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");

  const grad = ctx.createLinearGradient(0, 0, W, H);
  grad.addColorStop(0, "#0b1120");
  grad.addColorStop(0.55, "#11192c");
  grad.addColorStop(1, "#181427");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, W, H);

  // Accent bar
  const barGrad = ctx.createLinearGradient(0, 0, W, 0);
  barGrad.addColorStop(0, "#22d3ee");
  barGrad.addColorStop(0.5, "#818cf8");
  barGrad.addColorStop(1, "#fb7185");
  ctx.fillStyle = barGrad;
  ctx.fillRect(0, 0, W, 10);

  let y = 62;
  ctx.fillStyle = "#22d3ee";
  ctx.font = "700 24px 'PingFang SC','Microsoft YaHei',sans-serif";
  ctx.fillText("颜趣 FaceLab · 本地 AI 趣味检测报告", 60, y);

  y += 56;
  ctx.fillStyle = "#f8fafc";
  ctx.font = "800 44px 'PingFang SC','Microsoft YaHei',sans-serif";
  ctx.fillText(title, 60, y);

  y += 36;
  ctx.fillStyle = "#94a3b8";
  ctx.font = "500 21px 'PingFang SC','Microsoft YaHei',sans-serif";
  const subLines = wrapLines(ctx, subtitle, 960, 2);
  subLines.forEach((line, idx) => {
    ctx.fillText(line, 60, y + idx * 28);
  });
  y += subLines.length * 28 + 20;

  if (hasThumbs) {
    const gap = 22;
    const count = thumbs.length;
    const tw = Math.floor((960 - gap * (count - 1)) / count);
    const th = 236;
    thumbs.forEach((t, i) => {
      const tx = 60 + i * (tw + gap);
      drawCoverImage(ctx, t.img, tx, y, tw, th, 16);
      if (t.label) {
        ctx.fillStyle = "#cbd5e1";
        ctx.font = "600 19px 'PingFang SC','Microsoft YaHei',sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(t.label, tx + tw / 2, y + th + 28);
        ctx.textAlign = "left";
      }
    });
    y += thumbsH;
  }

  if (hasVisual) {
    const ratio = visualCanvas.height / Math.max(1, visualCanvas.width);
    const drawH = Math.min(460, Math.round(960 * ratio));
    const drawW = Math.round(drawH / ratio);
    const drawX = Math.round((W - drawW) / 2);
    ctx.save();
    roundRect(ctx, drawX, y, drawW, drawH, 16);
    ctx.clip();
    ctx.drawImage(visualCanvas, drawX, y, drawW, drawH);
    ctx.restore();
    ctx.strokeStyle = "rgba(255,255,255,0.14)";
    ctx.lineWidth = 2;
    roundRect(ctx, drawX, y, drawW, drawH, 16);
    ctx.stroke();
    y += drawH + 28;
  }

  // Hero Score Card (taller to fit 2-line wrapped verdict cleanly with zero clipping)
  ctx.fillStyle = "rgba(255,255,255,0.06)";
  roundRect(ctx, 60, y, 960, 162, 22);
  ctx.fill();
  ctx.strokeStyle = "rgba(34,211,238,0.35)";
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.fillStyle = "#94a3b8";
  ctx.font = "600 20px 'PingFang SC','Microsoft YaHei',sans-serif";
  ctx.fillText(headlineLabel, 92, y + 48);

  ctx.fillStyle = "#67e8f9";
  ctx.font = "800 66px 'PingFang SC','Microsoft YaHei',sans-serif";
  ctx.fillText(String(headlineValue), 92, y + 122);

  if (badgeText) {
    ctx.fillStyle = "#fb7185";
    ctx.font = "700 24px 'PingFang SC','Microsoft YaHei',sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(badgeText, 988, y + 54);
    ctx.textAlign = "left";
  }
  if (verdict) {
    ctx.fillStyle = "#e2e8f0";
    ctx.font = "500 19px 'PingFang SC','Microsoft YaHei',sans-serif";
    ctx.textAlign = "right";
    const vLines = wrapLines(ctx, verdict, 540, 2);
    vLines.forEach((line, idx) => {
      ctx.fillText(line, 988, y + 96 + idx * 28);
    });
    ctx.textAlign = "left";
  }
  y += 192;

  // Bars
  for (let i = 0; i < barRows; i++) {
    const b = bars[i];
    ctx.fillStyle = "#e2e8f0";
    ctx.font = "600 21px 'PingFang SC','Microsoft YaHei',sans-serif";
    ctx.fillText(b.label, 64, y + 22);
    ctx.textAlign = "right";
    ctx.fillStyle = "#94a3b8";
    ctx.fillText(`${Math.round(b.value)} / 100`, 1016, y + 22);
    ctx.textAlign = "left";

    ctx.fillStyle = "rgba(255,255,255,0.09)";
    roundRect(ctx, 64, y + 32, 952, 14, 7);
    ctx.fill();
    const fillW = Math.max(8, Math.round(952 * Math.max(0, Math.min(100, b.value)) / 100));
    ctx.fillStyle = b.color || "#22d3ee";
    roundRect(ctx, 64, y + 32, fillW, 14, 7);
    ctx.fill();
    y += 56;
  }

  y += 14;
  for (let i = 0; i < noteRows; i++) {
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "500 19px 'PingFang SC','Microsoft YaHei',sans-serif";
    const nLines = wrapLines(ctx, `• ${notes[i]}`, 948, 2);
    nLines.forEach((line, idx) => {
      ctx.fillText(line, 68, y + 24 + idx * 25);
    });
    y += nLines.length * 25 + 14;
  }

  // Footer
  ctx.fillStyle = "rgba(148,163,184,0.72)";
  ctx.font = "500 18px 'PingFang SC','Microsoft YaHei',sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("100% 浏览器本地算力运算 · 照片未上传至任何服务器 · 仅供娱乐与日常记录", W / 2, H - 30);

  const dataUrl = canvas.toDataURL("image/png");

  // Show in-page <img> preview modal so mobile/WeChat users can long-press to save or forward!
  const modal = document.getElementById("posterModal");
  const previewImg = document.getElementById("posterPreviewImg");
  const dlLink = document.getElementById("posterDownloadBtn");
  if (modal && previewImg && dlLink) {
    previewImg.src = dataUrl;
    dlLink.href = dataUrl;
    dlLink.download = filename;
    modal.classList.add("open");
  } else {
    const link = document.createElement("a");
    link.download = filename;
    link.href = dataUrl;
    link.click();
  }
  return { dataUrl, filename };
}


/**
 * Draw annotated group photo for multi-person fake-smile detection.
 */
export function drawGroupSmileOverlay(canvas, sourceCanvas, scoredFaces, highlightIdx = -1) {
  const W = sourceCanvas.width;
  const H = sourceCanvas.height;
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(sourceCanvas, 0, 0);

  const scale = Math.max(0.85, Math.min(1.6, W / 720));

  scoredFaces.forEach((item, idx) => {
    const { bbox, result, isFakeKing, isRealKing } = item;
    const padX = bbox.w * 0.14;
    const padY = bbox.h * 0.18;
    const x = Math.max(4, bbox.x - padX);
    const y = Math.max(4, bbox.y - padY);
    const w = Math.min(W - x - 4, bbox.w + padX * 2);
    const h = Math.min(H - y - 4, bbox.h + padY * 2);

    const isHighlighted = idx === highlightIdx;
    const color = isFakeKing
      ? "#fb7185"
      : isRealKing
        ? "#34d399"
        : result.politeSmileScore >= 38
          ? "#fbbf24"
          : "#22d3ee";

    ctx.save();
    if (isHighlighted) {
      ctx.shadowColor = "#ffffff";
      ctx.shadowBlur = 18 * scale;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = Math.round(6 * scale);
      roundRect(ctx, x - 3, y - 3, w + 6, h + 6, Math.round(14 * scale));
      ctx.stroke();
      ctx.shadowBlur = 0;
    }

    ctx.strokeStyle = color;
    ctx.lineWidth = Math.round((isFakeKing || isRealKing || isHighlighted ? 4 : 2.8) * scale);
    roundRect(ctx, x, y, w, h, Math.round(12 * scale));
    ctx.stroke();

    // Label pill
    const tagText = isFakeKing
      ? `#${idx + 1} 👑 假笑嫌疑王`
      : isRealKing
        ? `#${idx + 1} ☀️ 最真笑`
        : result.hasMask
          ? `#${idx + 1} 😷 口罩`
          : result.mouthScore < 16
            ? `#${idx + 1} 🗿 扑克脸`
            : `#${idx + 1} 营业 ${result.politeSmileScore}%`;

    const fontSize = Math.round(15 * scale);
    ctx.font = `800 ${fontSize}px 'PingFang SC','Microsoft YaHei',sans-serif`;
    const tw = ctx.measureText(tagText).width;
    const pillW = tw + Math.round(18 * scale);
    const pillH = Math.round(28 * scale);
    const pillX = Math.max(4, Math.min(W - pillW - 4, x));
    const pillY = y >= pillH + 8 ? y - pillH - 6 : y + 6;

    ctx.fillStyle = "rgba(8, 13, 22, 0.88)";
    roundRect(ctx, pillX, pillY, pillW, pillH, Math.round(8 * scale));
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(1.5, 2 * scale);
    roundRect(ctx, pillX, pillY, pillW, pillH, Math.round(8 * scale));
    ctx.stroke();

    ctx.fillStyle = color;
    ctx.textBaseline = "middle";
    ctx.fillText(tagText, pillX + Math.round(9 * scale), pillY + pillH * 0.52);
    ctx.restore();
  });
}

/**
 * Draw annotated group photo for Tab 3 2-group-photo couple trend comparison.
 */
export function drawGroupSelectionOverlay(canvas, sourceCanvas, faces, selectedIndices = [0, 1], labels = ["TA1", "TA2"]) {
  const W = sourceCanvas.width;
  const H = sourceCanvas.height;
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(sourceCanvas, 0, 0);

  const scale = Math.max(0.85, Math.min(1.5, W / 720));

  faces.forEach((f, idx) => {
    const { bbox } = f;
    const padX = bbox.w * 0.14;
    const padY = bbox.h * 0.18;
    const x = Math.max(4, bbox.x - padX);
    const y = Math.max(4, bbox.y - padY);
    const w = Math.min(W - x - 4, bbox.w + padX * 2);
    const h = Math.min(H - y - 4, bbox.h + padY * 2);

    const selSlot = selectedIndices.indexOf(idx);
    const isSel = selSlot !== -1;
    const roleLabel = isSel ? labels[selSlot] : "";
    const color = !isSel
      ? "rgba(148,163,184,0.65)"
      : roleLabel === "TA2"
        ? "#fb7185"
        : "#22d3ee";

    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.round((isSel ? 4 : 2) * scale);
    if (!isSel) ctx.setLineDash([6, 4]);
    roundRect(ctx, x, y, w, h, Math.round(12 * scale));
    ctx.stroke();
    ctx.setLineDash([]);

    const tagText = isSel ? `#${idx + 1} ${labels[selSlot]}` : `#${idx + 1}`;
    const fontSize = Math.round(15 * scale);
    ctx.font = `800 ${fontSize}px 'PingFang SC','Microsoft YaHei',sans-serif`;
    const tw = ctx.measureText(tagText).width;
    const pillW = tw + Math.round(16 * scale);
    const pillH = Math.round(26 * scale);
    const pillX = Math.max(4, Math.min(W - pillW - 4, x));
    const pillY = y >= pillH + 6 ? y - pillH - 5 : y + 6;

    ctx.fillStyle = "rgba(8, 13, 22, 0.88)";
    roundRect(ctx, pillX, pillY, pillW, pillH, Math.round(7 * scale));
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8;
    roundRect(ctx, pillX, pillY, pillW, pillH, Math.round(7 * scale));
    ctx.stroke();

    ctx.fillStyle = isSel ? color : "#cbd5e1";
    ctx.textBaseline = "middle";
    ctx.fillText(tagText, pillX + Math.round(8 * scale), pillY + pillH * 0.52);
    ctx.restore();
  });
}
