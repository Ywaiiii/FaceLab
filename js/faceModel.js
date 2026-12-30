// Core Pose- & Expression-Invariant Essential Face Model + Smile & Mirror Analytics
// All computation runs 100% locally in browser JS.
import { compareIdentityDescriptors } from "./identityNet.js?v=20261230e";

const vSub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const vAdd = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const vScale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const vDot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const vCross = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const vLen = (a) => Math.hypot(a[0], a[1], a[2]);
const vNorm = (a) => {
  const l = vLen(a) || 1e-8;
  return [a[0] / l, a[1] / l, a[2] / l];
};
const dist3 = (a, b) => vLen(vSub(a, b));
const dist2 = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const midPt = (a, b) => vScale(vAdd(a, b), 0.5);
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));

function getBS(map, name) {
  return map && typeof map[name] === "number" ? map[name] : 0;
}

export function getIsotropicPoints(landmarks, W, H) {
  return landmarks.map((lm) => [lm.x * W, lm.y * H, lm.z * W]);
}

function buildCanonicalFrame(P) {
  const eyeL = midPt(P[33], P[133]);
  const eyeR = midPt(P[362], P[263]);
  const eyeMid = midPt(eyeL, eyeR);
  const scale = dist3(eyeR, eyeL) || 1;

  // Orthonormal cranial basis from ocular axis & nasal bridge (relatively rigid under expression)
  const e_x = vNorm(vSub(eyeR, eyeL));
  const nasalDown = vSub(P[2], P[168]);
  // Gram-Schmidt orthogonalize nasalDown against e_x
  let e_y = vNorm(vSub(nasalDown, vScale(e_x, vDot(nasalDown, e_x))));
  // Ensure e_y points downward (towards chin)
  if (vDot(e_y, vSub(P[152], eyeMid)) < 0) {
    e_y = vScale(e_y, -1);
  }
  let e_z = vNorm(vCross(e_x, e_y));
  // Ensure e_z points outward toward camera (nose tip protrudes in +z)
  if (vDot(e_z, vSub(P[1], eyeMid)) < 0) {
    e_z = vScale(e_z, -1);
  }

  const canonical = P.map((pt) => {
    const d = vSub(pt, eyeMid);
    return [vDot(d, e_x) / scale, vDot(d, e_y) / scale, vDot(d, e_z) / scale];
  });

  // Compute approximate head pose angles (degrees)
  const yawDeg = Math.atan2(e_x[2], e_x[0]) * (180 / Math.PI);
  const pitchDeg = -Math.atan2(e_y[2], e_y[1]) * (180 / Math.PI);
  const rollDeg = Math.atan2(eyeR[1] - eyeL[1], eyeR[0] - eyeL[0]) * (180 / Math.PI);

  return {
    canonical,
    eyeL,
    eyeR,
    eyeMid,
    scale,
    basis: { e_x, e_y, e_z },
    pose: {
      yawDeg: Math.round(yawDeg * 10) / 10,
      pitchDeg: Math.round(pitchDeg * 10) / 10,
      rollDeg: Math.round(rollDeg * 10) / 10,
    },
  };
}

/**
 * Extract a frontalized 64x64 upper+mid face HOG descriptor (brows, eyes, nose, upper cheeks).
 * Excludes mouth so smiling / speaking minimally perturbs identity matching.
 */
function extractFrontalHOG(sourceCanvas, P) {
  const eyeL = midPt(P[33], P[133]);
  const eyeR = midPt(P[362], P[263]);
  const dx = eyeR[0] - eyeL[0];
  const dy = eyeR[1] - eyeL[1];
  const eyeDist = Math.hypot(dx, dy) || 1;
  const angle = Math.atan2(dy, dx);

  // Align left eye to (18, 28) and right eye to (46, 28) on 64x64 patch
  const targetDist = 28;
  const s = targetDist / eyeDist;
  const size = 64;
  const off = document.createElement("canvas");
  off.width = size;
  off.height = size;
  const ctx = off.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#808080";
  ctx.fillRect(0, 0, size, size);

  ctx.save();
  ctx.translate(32, 28);
  ctx.rotate(-angle);
  ctx.scale(s, s);
  ctx.translate(-(eyeL[0] + eyeR[0]) * 0.5, -(eyeL[1] + eyeR[1]) * 0.5);
  ctx.drawImage(sourceCanvas, 0, 0);
  ctx.restore();

  const imgData = ctx.getImageData(0, 0, size, size).data;
  const gray = new Float32Array(size * size);
  let sum = 0;
  for (let i = 0; i < size * size; i++) {
    const g = 0.299 * imgData[i * 4] + 0.587 * imgData[i * 4 + 1] + 0.114 * imgData[i * 4 + 2];
    gray[i] = g;
    sum += g;
  }
  const mean = sum / (size * size);
  let sq = 0;
  for (let i = 0; i < size * size; i++) {
    const d = gray[i] - mean;
    sq += d * d;
  }
  const std = Math.sqrt(sq / (size * size)) || 1;
  for (let i = 0; i < size * size; i++) {
    gray[i] = (gray[i] - mean) / std;
  }

  // Compute 6x6 cell x 8 unsigned orientation bins over [y: 6..54, x: 4..60]
  // Finer spatial grid separates individual brow/eye/nose bridge geometry sharply.
  const cellsX = 6;
  const cellsY = 6;
  const bins = 8;
  const hog = new Float32Array(cellsX * cellsY * bins);
  const x0 = 4, x1 = 60, y0 = 6, y1 = 54;
  const cw = (x1 - x0) / cellsX;
  const ch = (y1 - y0) / cellsY;

  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const gx = gray[y * size + (x + 1)] - gray[y * size + (x - 1)];
      const gy = gray[(y + 1) * size + x] - gray[(y - 1) * size + x];
      const mag = Math.hypot(gx, gy);
      let theta = Math.atan2(gy, gx);
      if (theta < 0) theta += Math.PI;
      if (theta >= Math.PI) theta -= Math.PI;

      const cx = clamp(Math.floor((x - x0) / cw), 0, cellsX - 1);
      const cy = clamp(Math.floor((y - y0) / ch), 0, cellsY - 1);
      const bin = clamp(Math.floor((theta / Math.PI) * bins), 0, bins - 1);
      hog[(cy * cellsX + cx) * bins + bin] += mag;
    }
  }

  // Soft clamp & L2 normalize
  let norm = 0;
  for (let i = 0; i < hog.length; i++) norm += hog[i] * hog[i];
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < hog.length; i++) {
    hog[i] = Math.min(hog[i] / norm, 0.22);
  }
  norm = 0;
  for (let i = 0; i < hog.length; i++) norm += hog[i] * hog[i];
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < hog.length; i++) hog[i] /= norm;

  return Array.from(hog);
}

function cosineSim(a, b) {
  let dot = 0, na = 0, nb = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na * nb) || 1e-8);
}

function samplePatchRgb(imgData, imgW, imgH, cx, cy, rx, ry) {
  const x0 = clamp(Math.floor(cx - rx), 0, imgW - 1);
  const x1 = clamp(Math.ceil(cx + rx), 0, imgW - 1);
  const y0 = clamp(Math.floor(cy - ry), 0, imgH - 1);
  const y1 = clamp(Math.ceil(cy + ry), 0, imgH - 1);
  let r = 0, g = 0, b = 0, cnt = 0;
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const idx = (y * imgW + x) * 4;
      r += imgData[idx];
      g += imgData[idx + 1];
      b += imgData[idx + 2];
      cnt++;
    }
  }
  if (!cnt) return { r: 128, g: 128, b: 128, luma: 128 };
  const mr = r / cnt, mg = g / cnt, mb = b / cnt;
  return { r: mr, g: mg, b: mb, luma: 0.299 * mr + 0.587 * mg + 0.114 * mb };
}

function rgbDist(a, b) {
  return Math.hypot(a.r - b.r, a.g - b.g, a.b - b.b);
}

/**
 * Detect sunglasses, lower-face mask occlusion, frame-edge clipping, and face area ratio
 * locally from pixel RGB/luminance relative to the person's own skin (skin-tone invariant).
 */
function detectPhotoQuality(sourceCanvas, P, width, height) {
  const chinClipped = P[152][1] > height * 0.965;
  const foreheadClipped = P[10][1] < height * 0.025;
  const sideClipped = P[234][0] < width * 0.02 || P[454][0] > width * 0.98;

  const faceW = Math.max(1, Math.abs(P[454][0] - P[234][0]));
  const faceH = Math.max(1, Math.abs(P[152][1] - P[10][1]));
  const faceAreaRatio = Math.round(((faceW * faceH) / Math.max(1, width * height)) * 1000) / 1000;

  let hasSunglasses = false;
  let hasMask = false;
  let eyeDarkRatio = 1;
  let underEyeRatio = 1;
  let maskColorShift = 0;

  try {
    const ctx = sourceCanvas.getContext("2d", { willReadFrequently: true });
    const imgData = ctx.getImageData(0, 0, width, height).data;
    const eyeL = midPt(P[33], P[133]);
    const eyeR = midPt(P[362], P[263]);
    const eyeW = 0.5 * (dist2(P[33], P[133]) + dist2(P[362], P[263])) || 20;

    // 1) Sunglasses detection: compare eye + under-eye orbital zone against lower cheek / nose tip
    const lowerCheekL = samplePatchRgb(imgData, width, height, P[207][0], P[207][1], eyeW * 0.3, eyeW * 0.25);
    const lowerCheekR = samplePatchRgb(imgData, width, height, P[427][0], P[427][1], eyeW * 0.3, eyeW * 0.25);
    const noseTip = samplePatchRgb(imgData, width, height, P[4][0], P[4][1], eyeW * 0.22, eyeW * 0.2);
    const skinRef = Math.max(35, (lowerCheekL.luma + lowerCheekR.luma + noseTip.luma) / 3);

    const eyeBoxL = samplePatchRgb(imgData, width, height, eyeL[0], eyeL[1], eyeW * 0.42, eyeW * 0.28);
    const eyeBoxR = samplePatchRgb(imgData, width, height, eyeR[0], eyeR[1], eyeW * 0.42, eyeW * 0.28);
    const eyeMean = 0.5 * (eyeBoxL.luma + eyeBoxR.luma);

    const underL = samplePatchRgb(imgData, width, height, eyeL[0], P[145][1] + eyeW * 0.36, eyeW * 0.36, eyeW * 0.22);
    const underR = samplePatchRgb(imgData, width, height, eyeR[0], P[374][1] + eyeW * 0.36, eyeW * 0.36, eyeW * 0.22);
    const underMean = 0.5 * (underL.luma + underR.luma);

    eyeDarkRatio = Math.round((eyeMean / skinRef) * 100) / 100;
    underEyeRatio = Math.round((underMean / skinRef) * 100) / 100;

    hasSunglasses =
      (eyeDarkRatio < 0.64 && underEyeRatio < 0.78) ||
      (underEyeRatio < 0.66 && eyeDarkRatio < 0.72);

    // 2) Mask / lower-face occlusion detection: compare upper skin (forehead + upper cheeks) vs mouth/chin/lower cheeks
    const forehead = samplePatchRgb(imgData, width, height, P[151][0], P[151][1], eyeW * 0.45, eyeW * 0.25);
    const upperCheekL = samplePatchRgb(imgData, width, height, P[118][0], P[118][1], eyeW * 0.28, eyeW * 0.2);
    const upperCheekR = samplePatchRgb(imgData, width, height, P[347][0], P[347][1], eyeW * 0.28, eyeW * 0.2);
    const upperSkin = {
      r: (forehead.r + upperCheekL.r + upperCheekR.r) / 3,
      g: (forehead.g + upperCheekL.g + upperCheekR.g) / 3,
      b: (forehead.b + upperCheekL.b + upperCheekR.b) / 3,
    };

    const mouthCenter = midPt(P[13], P[14]);
    const mouthPatch = samplePatchRgb(imgData, width, height, mouthCenter[0], mouthCenter[1], eyeW * 0.36, eyeW * 0.22);
    const chinPatch = samplePatchRgb(imgData, width, height, P[199][0], P[199][1], eyeW * 0.32, eyeW * 0.22);
    const lowerAvg = {
      r: (mouthPatch.r + chinPatch.r + lowerCheekL.r + lowerCheekR.r) / 4,
      g: (mouthPatch.g + chinPatch.g + lowerCheekL.g + lowerCheekR.g) / 4,
      b: (mouthPatch.b + chinPatch.b + lowerCheekL.b + lowerCheekR.b) / 4,
    };

    // Real bare faces have distinct lip-to-chin color contrast AND lower cheeks close to upper cheeks;
    // masked faces show uniform fabric color across mouth/chin/lower cheeks differing strongly from upper skin.
    const upperToLowerDist = rgbDist(upperSkin, lowerAvg);
    const lipToChinDist = rgbDist(mouthPatch, chinPatch);
    const lowerSpread = (rgbDist(mouthPatch, lowerCheekL) + rgbDist(mouthPatch, lowerCheekR) + lipToChinDist) / 3;
    maskColorShift = Math.round(upperToLowerDist);

    // Exclude dark beards & cast neck shadows by requiring clear uniform fabric color across lower face
    hasMask =
      (upperToLowerDist > 64 && lowerSpread < 21 && lipToChinDist < 18) ||
      (upperToLowerDist > 85 && lowerSpread < 28 && lipToChinDist < 22);
  } catch {
    // Non-fatal fallback
  }

  return {
    hasSunglasses,
    hasMask,
    eyeDarkRatio,
    underEyeRatio,
    maskColorShift,
    faceAreaRatio,
    chinClipped,
    foreheadClipped,
    sideClipped,
  };
}

/**
 * Extract the pose- & expression-invariant Essential Face Model.
 */
export function extractEssentialModel(det, sourceCanvas, identityDesc = null) {
  const { landmarks, blendshapesMap, width, height } = det;
  const P = getIsotropicPoints(landmarks, width, height);
  const frame = buildCanonicalFrame(P);
  const C = frame.canonical;
  const bs = blendshapesMap || {};
  const quality = detectPhotoQuality(sourceCanvas, P, width, height);

  // Key expression magnitudes for debiasing
  const smile = 0.5 * (getBS(bs, "mouthSmileLeft") + getBS(bs, "mouthSmileRight"));
  const jawOpen = getBS(bs, "jawOpen");
  const pucker = getBS(bs, "mouthPucker");
  const puff = getBS(bs, "cheekPuff");
  const blink = 0.5 * (getBS(bs, "eyeBlinkLeft") + getBS(bs, "eyeBlinkRight"));
  const squint = 0.5 * (getBS(bs, "eyeSquintLeft") + getBS(bs, "eyeSquintRight"));
  const browUp = getBS(bs, "browInnerUp") * 0.5 + 0.25 * (getBS(bs, "browOuterUpLeft") + getBS(bs, "browOuterUpRight"));
  const browDown = 0.5 * (getBS(bs, "browDownLeft") + getBS(bs, "browDownRight"));

  // Helper 2D/3D canonical distances
  const d2 = (i, j) => dist2(C[i], C[j]);
  const d3 = (i, j) => dist3(C[i], C[j]);
  const xSpan = (i, j) => Math.abs(C[j][0] - C[i][0]);

  // 1) Jaw & Face Contour (compensated for jawOpen, smile, cheekPuff)
  const rawCheekW = xSpan(234, 454);
  const rawMidJawW = xSpan(172, 397);
  const rawLowJawW = xSpan(149, 378);
  const rawFaceLen = Math.max(0.5, C[152][1] - C[10][1]);
  const cheekWidth = rawCheekW / (1 + 0.045 * smile + 0.07 * puff);
  const midJawWidth = rawMidJawW / (1 + 0.025 * smile + 0.05 * puff);
  const lowerJawWidth = rawLowJawW / (1 + 0.015 * smile);
  const faceLength = rawFaceLen / (1 + 0.24 * jawOpen);
  const jawTaper = lowerJawWidth / (cheekWidth || 1);

  // 2) Eyes & Brows (compensated for blink/squint/brow motion)
  const innerCanthusRatio = xSpan(133, 362);
  const eyeW_L = d2(33, 133);
  const eyeW_R = d2(362, 263);
  const eyeWidth = 0.5 * (eyeW_L + eyeW_R);
  const eyeSlantL = (C[33][1] - C[133][1]) / (eyeW_L || 1);
  const eyeSlantR = (C[263][1] - C[362][1]) / (eyeW_R || 1);
  const eyeSlant = 0.5 * (eyeSlantL + eyeSlantR);
  const rawEyeOpen = 0.5 * (d2(159, 145) + d2(386, 374)) / (eyeWidth || 1);
  const eyeOpenRatio = rawEyeOpen / Math.max(0.35, 1 - 0.62 * blink - 0.28 * squint);
  const rawBrowH = 0.5 * (Math.abs(C[159][1] - C[105][1]) + Math.abs(C[386][1] - C[334][1]));
  const browHeight = rawBrowH / (1 + 0.16 * browUp - 0.12 * browDown);

  // 3) Nose (most rigid expression-invariant anchor)
  const noseLength = Math.max(0.2, C[2][1] - C[168][1]);
  const noseWidth = xSpan(129, 358);
  const noseAspect = noseWidth / (noseLength || 1);
  const noseProjection = Math.max(0.05, C[1][2] - 0.5 * (C[129][2] + C[358][2]));

  // 4) Mouth (compensated for smile & pucker)
  const rawMouthW = xSpan(61, 291);
  const mouthWidth = rawMouthW / Math.max(0.7, 1 + 0.28 * smile - 0.20 * pucker);
  const philtrumLen = Math.max(0.05, C[0][1] - C[2][1]) / (1 - 0.14 * smile + 0.08 * jawOpen);
  const upperLipThick = Math.max(0.02, C[13][1] - C[0][1]);
  const lowerLipThick = Math.max(0.02, C[17][1] - C[14][1]);

  // 5) Facial Proportions (Thirds)
  const midThird = Math.max(0.2, C[2][1] - C[168][1]);
  const lowerThird = Math.max(0.2, C[152][1] - C[2][1]) / (1 + 0.28 * jawOpen);
  const midThirdRatio = midThird / (midThird + lowerThird);
  const lowerThirdRatio = lowerThird / (midThird + lowerThird);
  const mouthToJawRatio = mouthWidth / (midJawWidth || 1);

  // 6) Canonical L/R Symmetry residuals
  const eyeSymRes = Math.abs(Math.abs(C[33][0]) - Math.abs(C[263][0])) + Math.abs(C[33][1] - C[263][1]);
  const cheekSymRes = Math.abs(Math.abs(C[234][0]) - Math.abs(C[454][0])) + Math.abs(C[234][1] - C[454][1]);
  const jawSymRes = Math.abs(Math.abs(C[172][0]) - Math.abs(C[397][0])) + Math.abs(C[172][1] - C[397][1]);

  const groups = {
    jawContour: [cheekWidth, midJawWidth, lowerJawWidth, jawTaper, faceLength],
    eyeBrow: [innerCanthusRatio, eyeWidth, eyeSlant, eyeOpenRatio, browHeight],
    nose: [noseLength, noseWidth, noseAspect, noseProjection],
    mouth: [mouthWidth, philtrumLen, upperLipThick, lowerLipThick],
    proportions: [midThirdRatio, lowerThirdRatio, mouthToJawRatio],
    symmetry: [eyeSymRes, cheekSymRes, jawSymRes],
  };

  // Compact blendshape vector (sorted keys for deterministic vibe comparison)
  const bsKeys = Object.keys(bs).sort();
  const blendVector = bsKeys.map((k) => bs[k]);

  const hog = extractFrontalHOG(sourceCanvas, P);

  // Keep minimal canonical points array (only needed indices still accessed cleanly by index)
  return {
    canonical: C,
    rawP: P,
    pose: frame.pose,
    expression: {
      smile: Math.round(smile * 100),
      jawOpen: Math.round(jawOpen * 100),
      pucker: Math.round(pucker * 100),
      puff: Math.round(puff * 100),
      blink: Math.round(blink * 100),
      browUp: Math.round(browUp * 100),
      browDown: Math.round(browDown * 100),
    },
    metrics: {
      cheekWidth,
      midJawWidth,
      lowerJawWidth,
      jawTaper,
      faceLength,
      eyeOpenRatio,
      browHeight,
      noseWidth,
      noseLength,
      mouthWidth,
      symAvg: (eyeSymRes + cheekSymRes + jawSymRes) / 3,
      d3_check: d3(10, 152),
    },
    groups,
    blendVector,
    hog,
    identityDesc,
    quality,
  };
}

const GROUP_META = {
  jawContour: { label: "脸型骨相", sigma: 0.145, weight: 0.25 },
  eyeBrow: { label: "眉眼架构", sigma: 0.088, weight: 0.23 },
  nose: { label: "鼻部比例", sigma: 0.11, weight: 0.22 },
  mouth: { label: "唇形人中", sigma: 0.105, weight: 0.12 },
  proportions: { label: "三庭比例", sigma: 0.06, weight: 0.12 },
  symmetry: { label: "左右对称", sigma: 0.085, weight: 0.06 },
};

// Rigid cranial landmarks (full, lower/mid when wearing sunglasses, upper/mid when wearing mask).
const RIGID_ANCHORS = [10, 168, 6, 197, 5, 4, 1, 2, 98, 327, 129, 358, 33, 133, 362, 263, 234, 454, 172, 397, 152];
const LOWER_RIGID_ANCHORS = [6, 197, 5, 4, 1, 2, 98, 327, 129, 358, 234, 454, 172, 397, 152];
const UPPER_RIGID_ANCHORS = [10, 168, 6, 197, 5, 4, 33, 133, 362, 263, 234, 454];

function rigidAnchorSimilarity(canonA, canonB, anchorList = RIGID_ANCHORS) {
  let sq = 0;
  for (const idx of anchorList) {
    const a = canonA[idx], b = canonB[idx];
    const dx = a[0] - b[0];
    const dy = a[1] - b[1];
    const dz = (a[2] - b[2]) * 0.5;
    sq += dx * dx + dy * dy + dz * dz;
  }
  const rms = Math.sqrt(sq / anchorList.length);
  return clamp(100 * Math.exp(-Math.pow(rms / 0.145, 1.55)), 5, 99);
}

function groupSimilarity(arrA, arrB, sigma) {
  let sq = 0;
  for (let i = 0; i < arrA.length; i++) {
    const d = arrA[i] - arrB[i];
    sq += d * d;
  }
  const rms = Math.sqrt(sq / arrA.length);
  return Math.round(clamp(100 * Math.exp(-Math.pow(rms / sigma, 1.5)), 5, 99.5) * 10) / 10;
}

/**
 * Compare two Essential Face Models with automatic occlusion adaptation & capture noise floor.
 * mode: 'personal' | 'couple'
 */
export function compareEssentialModels(modelA, modelB, mode = "personal") {
  const qA = modelA.quality || {};
  const qB = modelB.quality || {};
  const glassesA = Boolean(qA.hasSunglasses);
  const glassesB = Boolean(qB.hasSunglasses);
  const maskA = Boolean(qA.hasMask);
  const maskB = Boolean(qB.hasMask);
  const eyeOccluded = glassesA || glassesB;
  const mouthOccluded = maskA || maskB;
  const anyOccluded = eyeOccluded || mouthOccluded;
  const chinClipped = Boolean(qA.chinClipped || qB.chinClipped);
  const yawDiff = Math.round(Math.abs(modelA.pose.yawDeg - modelB.pose.yawDeg) * 10) / 10;
  const pitchDiff = Math.round(Math.abs(modelA.pose.pitchDeg - modelB.pose.pitchDeg) * 10) / 10;

  // Detect large camera-distance / close-up wide-angle ratio mismatch
  const areaA = qA.faceAreaRatio || 0.25;
  const areaB = qB.faceAreaRatio || 0.25;
  const distanceRatio = Math.round((Math.max(areaA, areaB) / Math.max(0.02, Math.min(areaA, areaB))) * 10) / 10;
  const distanceMismatch = distanceRatio >= 2.2;

  const groupScores = {};
  let weightedStruct = 0;
  let totalW = 0;
  let bestKey = null, bestScore = -1;
  let worstKey = null, worstScore = 101;

  for (const [key, meta] of Object.entries(GROUP_META)) {
    const sc = groupSimilarity(modelA.groups[key], modelB.groups[key], meta.sigma);
    const isOccludedGroup =
      (eyeOccluded && key === "eyeBrow") ||
      (mouthOccluded && (key === "mouth" || key === "jawContour"));
    groupScores[key] = {
      label: isOccludedGroup ? `${meta.label}（遮挡·不计总分）` : meta.label,
      score: sc,
      occluded: isOccludedGroup,
    };
    if (!isOccludedGroup) {
      let w = meta.weight;
      if (chinClipped && (key === "jawContour" || key === "proportions")) {
        w *= 0.72;
      }
      if (mouthOccluded && key === "proportions") {
        w *= 0.55;
      }
      weightedStruct += sc * w;
      totalW += w;
      if (sc > bestScore) { bestScore = sc; bestKey = key; }
      if (sc < worstScore) { worstScore = sc; worstKey = key; }
    }
  }
  if (!bestKey) bestKey = "nose";
  if (!worstKey) worstKey = "nose";

  const structSim = weightedStruct / (totalW || 1);
  const anchorSet = eyeOccluded && !mouthOccluded
    ? LOWER_RIGID_ANCHORS
    : mouthOccluded && !eyeOccluded
      ? UPPER_RIGID_ANCHORS
      : RIGID_ANCHORS;
  const anchorSim = rigidAnchorSimilarity(modelA.canonical, modelB.canonical, anchorSet);
  const geomSim = Math.round(clamp(0.66 * structSim + 0.34 * anchorSim, 5, 99) * 10) / 10;

  // Fine 6x6 HOG cosine similarity (fallback when identity embedding unavailable)
  const rawHogCos = cosineSim(modelA.hog, modelB.hog);
  const hogSim = clamp(((rawHogCos - 0.56) / (0.91 - 0.56)) * 100, 6, 99);

  // ResNet-34 128-dim deep identity similarity (strict scale for personal identity verification)
  const idRes = compareIdentityDescriptors(modelA.identityDesc, modelB.identityDesc);
  const identitySim = idRes ? idRes.identitySim : null;
  const euclidDist = idRes ? idRes.euclidDist : null;

  // Dedicated Couple Affinity Scale: two distinct people (especially cross-gender couples)
  // naturally sit in ResNet-34 d ∈ [0.55, 1.15], so map to a human-intuitive 42..98 affinity scale.
  const coupleAffinitySim = euclidDist !== null
    ? Math.round(
        clamp(100 * Math.exp(-Math.pow(Math.max(0, euclidDist - 0.30) / 0.88, 1.75)), 38, 98) * 10
      ) / 10
    : geomSim;

  // Blendshape vibe similarity (0-100)
  const rawVibe = modelA.blendVector.length && modelB.blendVector.length
    ? cosineSim(modelA.blendVector, modelB.blendVector)
    : 0.5;
  const vibeSim = Math.round(clamp(rawVibe * 100, 5, 99) * 10) / 10;

  // Pure static bone & identity similarity (auto adapt when wearing sunglasses or mask!)
  let boneSim;
  if (anyOccluded) {
    boneSim = mode === "personal"
      ? geomSim
      : Math.round(clamp(0.25 * coupleAffinitySim + 0.75 * geomSim, 35, 98) * 10) / 10;
  } else if (mode === "couple") {
    boneSim = Math.round(clamp(0.52 * coupleAffinitySim + 0.48 * geomSim, 35, 98) * 10) / 10;
  } else {
    boneSim = identitySim !== null
      ? Math.round(clamp(0.64 * identitySim + 0.36 * geomSim, 5, 99) * 10) / 10
      : Math.round(clamp(0.62 * geomSim + 0.38 * hogSim, 5, 99) * 10) / 10;
  }

  // Overall score tailored cleanly by mode
  const overallSim = mode === "couple"
    ? Math.round(clamp(0.82 * boneSim + 0.18 * vibeSim, 40, 98) * 10) / 10
    : boneSim;

  // Personal mode applies a natural single-shot capture noise floor (~6% normal, ~12% under occlusion)
  const rawDiff = clamp(100 - boneSim, 0, 95);
  const noiseFloor = anyOccluded ? 12.0 : 6.0;
  const effectiveDiff = rawDiff <= noiseFloor
    ? (rawDiff / noiseFloor) * 2.5
    : 2.5 + (rawDiff - noiseFloor) * 0.92;
  const changePct = Math.round(clamp(effectiveDiff, 0, 95) * 10) / 10;
  const withinNoiseFloor = mode === "personal" && changePct < 5.0;

  // Directional deltas (B relative to A)
  const pctDelta = (a, b) => ((b - a) / (Math.abs(a) || 1e-6)) * 100;
  const jawDelta = pctDelta(modelA.metrics.midJawWidth, modelB.metrics.midJawWidth);
  const cheekDelta = pctDelta(modelA.metrics.cheekWidth, modelB.metrics.cheekWidth);
  const eyeDelta = pctDelta(modelA.metrics.eyeOpenRatio, modelB.metrics.eyeOpenRatio);
  const symDelta = (modelA.metrics.symAvg - modelB.metrics.symAvg) * 100;
  const browDelta = pctDelta(modelA.metrics.browHeight, modelB.metrics.browHeight);

  const noticeParts = [];
  if (eyeOccluded) {
    noticeParts.push(
      `🕶️ 检测到${glassesA && glassesB ? "两张照片均" : glassesA ? "图 A " : "图 B "}佩戴了墨镜 / 眼部有遮挡：已自动切换为【免遮挡骨相模式】，排除眉眼干扰、重点比对无遮挡骨相（摘下眼镜正面拍精度最高）。`
    );
  }
  if (mouthOccluded) {
    noticeParts.push(
      `😷 检测到${maskA && maskB ? "两张照片均" : maskA ? "图 A " : "图 B "}佩戴口罩 / 下半脸有遮挡：已自动排除唇部与下颌遮挡干扰，重点依据眉眼与鼻梁比对（摘下口罩精度最高）。`
    );
  }
  const occlusionNotice = noticeParts.join(" ");

  const qualityHints = [];
  if (distanceMismatch) {
    qualityHints.push(
      `📏 两张照片拍摄距离差异较大（人脸画面占比相差 ${distanceRatio} 倍），近距离前置广角镜头容易产生“鼻大脸窄”透视变形，相近距离拍会更准。`
    );
  }
  if (chinClipped) {
    qualityHints.push("有照片下巴贴近画面边缘，已适当降低脸长权重；稍微拿远一点拍全脸会更稳。");
  }
  if (pitchDiff >= 6.5) {
    qualityHints.push(`两张照片的拍摄俯仰角相差 ${pitchDiff}°，手机高低角度不同会造成轻微的透视视觉差异。`);
  }

  const insights = [];
  if (mode === "personal") {
    if (eyeOccluded) {
      insights.push({
        tone: "coral",
        text: "墨镜遮挡了眼部像素，系统已自动排除眉眼与全脸像素干扰，结果基于无遮挡的鼻唇与下颌骨相得出。",
      });
    }
    if (mouthOccluded) {
      insights.push({
        tone: "coral",
        text: "口罩遮挡了下半脸区域，系统已自动排除唇部与下颌分项，仅依据上半脸无遮挡结构对比。",
      });
    }
    if (withinNoiseFloor) {
      insights.push({
        tone: "mint",
        text: "本质骨相几乎完全重合！正常连拍因镜头距离、呼吸微动或俯仰角细微差异，通常会有 1%–5% 的测量波动，不代表脸部真的变了。",
      });
      if (qualityHints.length > 0) {
        insights.push({ tone: "cyan", text: qualityHints[0] });
      }
    } else {
      if (!chinClipped && !mouthOccluded && yawDiff < 12 && Math.abs(jawDelta) >= 4.5) {
        insights.push({
          tone: jawDelta < 0 ? "mint" : "coral",
          text: jawDelta < 0
            ? `下颌轮廓收窄约 ${Math.abs(jawDelta).toFixed(1)}%（线条更紧致/显瘦）`
            : `下颌轮廓增宽约 ${jawDelta.toFixed(1)}%（可能受水肿、体重波动或镜头远近透视影响）`,
        });
      }
      if (!mouthOccluded && yawDiff < 12 && Math.abs(cheekDelta) >= 5.0) {
        insights.push({
          tone: "cyan",
          text: cheekDelta < 0
            ? `颧颊宽度略收约 ${Math.abs(cheekDelta).toFixed(1)}%`
            : `颧颊饱满度提升约 ${cheekDelta.toFixed(1)}%`,
        });
      }
      if (!eyeOccluded && pitchDiff < 7 && Math.abs(eyeDelta) >= 12.0) {
        insights.push({
          tone: eyeDelta > 0 ? "mint" : "coral",
          text: eyeDelta > 0
            ? `去眨眼修正后，眼裂明显睁大 ${eyeDelta.toFixed(1)}%（更有精神感）`
            : `去眨眼修正后，眼裂略收窄 ${Math.abs(eyeDelta).toFixed(1)}%（或受低头俯拍视角影响）`,
        });
      }
      if (yawDiff < 8 && Math.abs(symDelta) >= 3.2) {
        insights.push({
          tone: symDelta > 0 ? "mint" : "coral",
          text: symDelta > 0
            ? `左右面部对称度有所提升`
            : `左右对称偏差轻微增大（建议保持正对镜头复测）`,
        });
      }
      for (const qh of qualityHints) {
        insights.push({ tone: "cyan", text: qh });
      }
      if (insights.length === 0) {
        insights.push({
          tone: "mint",
          text: changePct < 14
            ? "骨相比例与轮廓高度稳固，小幅数值波动主要来自拍摄光线、焦距距离或瞬时神态差异。"
            : "存在一定可感知差异，可能来自阶段性状态变化、妆造/配饰或两张照片拍摄视角与光线差异。",
        });
      }
    }
  } else {
    if (anyOccluded) {
      insights.push({
        tone: "coral",
        text: "检测到面部遮挡物，已自动排除遮挡分项，重点依据无遮挡骨相计算夫妻相。",
      });
    }
    insights.push({
      tone: "mint",
      text: `最相似部位：【${groupScores[bestKey].label}】（${groupScores[bestKey].score} 分）`,
    });
    insights.push({
      tone: "coral",
      text: `互补差异最大：【${groupScores[worstKey].label}】（${groupScores[worstKey].score} 分）`,
    });
    const toneHint = vibeSim >= 72
      ? "两人的神态/笑容气场非常同步，很有“同频感”！"
      : "虽然瞬时表情不同，但已自动剥离表情看本质骨相。";
    insights.push({ tone: "cyan", text: toneHint });
    if (distanceMismatch) {
      insights.push({ tone: "cyan", text: qualityHints[0] });
    }
  }

  let verdict = "";
  let badge = "";
  if (mode === "personal") {
    if (withinNoiseFloor) {
      badge = anyOccluded ? "无遮挡区基本一致（建议无遮挡复测）" : "基本无变化 · 正常误差内";
      verdict = anyOccluded
        ? "无遮挡区域骨相高度一致！摘下墨镜/口罩正面拍可测得最高精度。"
        : "同一时期正常拍摄误差带内（≤5%），骨相几乎完全一致！";
    } else if (changePct < 15) {
      badge = anyOccluded ? "免遮挡区稳固 · 建议无遮挡复测" : "骨相高度一致";
      verdict = anyOccluded
        ? "无遮挡区骨相高度稳固！遮挡物会覆盖部分参考点引入误差，建议无遮挡复测。"
        : "本质面部结构非常稳定，仅有轻微拍摄视角或状态波动。";
    } else if (changePct < 28) {
      badge = "轻度微妙变化";
      verdict = "五官底子一致，软组织状态、妆造或拍摄角度带来小幅差异。";
    } else {
      badge = "显著阶段变化";
      verdict = "差异较为明显，可能是较大跨度的状态变化、妆造差异或并非同一人。";
    }
  } else {
    if (overallSim >= 86) {
      badge = "失散多年级别 · 灵魂撞脸";
      verdict = "骨相和气质高度神似，说是双胞胎/天选夫妻相都有人信！";
    } else if (overallSim >= 75) {
      badge = "天生夫妻相 · 越看越般配";
      verdict = "五官比例与神态协调度极高，同框合影自带满满 CP 感。";
    } else if (overallSim >= 64) {
      badge = "默契互补 CP · 氛围感拉满";
      verdict = "各自有鲜明辨识度，但关键结构与神态气场暗暗呼应。";
    } else {
      badge = "反差萌搭档 · 各美其美";
      verdict = "骨相轮廓风格分明，属于视觉上互补感很强的反差组合！";
    }
  }

  const maxYaw = Math.max(Math.abs(modelA.pose.yawDeg), Math.abs(modelB.pose.yawDeg));
  const yawWarn = maxYaw > 30 || anyOccluded;
  const debiasSummary = `已校准姿态与表情：图 A 偏转 ${modelA.pose.yawDeg}° / 俯仰 ${modelA.pose.pitchDeg}° · 图 B 偏转 ${modelB.pose.yawDeg}° / 俯仰 ${modelB.pose.pitchDeg}°` +
    (maxYaw > 30 ? "（⚠️ 侧脸偏转超过 30°，建议换更正面的照片）" : "");
  const posterSubtitle = anyOccluded
    ? `免遮挡骨相模式 · 图A偏转${modelA.pose.yawDeg}° / 图B偏转${modelB.pose.yawDeg}°`
    : `已校准角度与表情 · 图A偏转${modelA.pose.yawDeg}° / 图B偏转${modelB.pose.yawDeg}°`;

  return {
    mode,
    overallSim,
    boneSim,
    geomSim,
    identitySim,
    coupleAffinitySim,
    euclidDist,
    hogSim: Math.round(hogSim * 10) / 10,
    structSim: Math.round(structSim * 10) / 10,
    vibeSim,
    changePct,
    rawDiff: Math.round(rawDiff * 10) / 10,
    withinNoiseFloor,
    eyeOccluded,
    mouthOccluded,
    anyOccluded,
    occlusionNotice,
    chinClipped,
    distanceMismatch,
    distanceRatio,
    pitchDiff,
    yawDiff,
    groupScores,
    mostAlike: groupScores[bestKey],
    mostDifferent: groupScores[worstKey],
    insights,
    verdict,
    badge,
    debiasSummary,
    posterSubtitle,
    yawWarn,
    deltas: { jawDelta, cheekDelta, eyeDelta, symDelta, browDelta },
  };
}

/**
 * Feature 1A: Duchenne Real-Smile vs Workplace Polite-Smile Analyzer.
 * Supports masked faces gracefully (evaluates eye-smile / smize instead of false fake-smile).
 */
export function analyzeSmile(det, sourceCanvas = null) {
  const bs = det.blendshapesMap || {};
  let hasMask = false;
  if (sourceCanvas && det.landmarks) {
    try {
      const P = getIsotropicPoints(det.landmarks, det.width, det.height);
      const q = detectPhotoQuality(sourceCanvas, P, det.width, det.height);
      hasMask = Boolean(q.hasMask);
    } catch {
      hasMask = false;
    }
  }

  const smileL = getBS(bs, "mouthSmileLeft");
  const smileR = getBS(bs, "mouthSmileRight");
  const cheekL = getBS(bs, "cheekSquintLeft");
  const cheekR = getBS(bs, "cheekSquintRight");
  const eyeSqL = getBS(bs, "eyeSquintLeft");
  const eyeSqR = getBS(bs, "eyeSquintRight");
  const dimple = 0.5 * (getBS(bs, "mouthDimpleLeft") + getBS(bs, "mouthDimpleRight"));
  const stretch = 0.5 * (getBS(bs, "mouthStretchLeft") + getBS(bs, "mouthStretchRight"));
  const press = 0.5 * (getBS(bs, "mouthPressLeft") + getBS(bs, "mouthPressRight"));
  const frown = 0.5 * (getBS(bs, "mouthFrownLeft") + getBS(bs, "mouthFrownRight"));
  const jawOpen = getBS(bs, "jawOpen");

  const mouthRaw = 0.5 * (smileL + smileR);
  const cheekRaw = 0.5 * (cheekL + cheekR);
  const eyeSqRaw = 0.5 * (eyeSqL + eyeSqR);
  // MediaPipe cheekSquint/eyeSquint values are subtle (~0.18-0.38 on real laughs, <0.12 on polite smiles).
  const eyeCheekRaw = 0.52 * cheekRaw + 0.48 * eyeSqRaw;

  const mouthScore = hasMask ? 0 : Math.round(clamp(mouthRaw * 110, 0, 100));
  const eyeCheekScore = Math.round(clamp((eyeCheekRaw - 0.03) * 320, 0, 100));

  if (hasMask) {
    const eyeSmileScore = Math.round(clamp(eyeCheekScore * 0.95, 0, 100));
    const isSmize = eyeCheekScore >= 38;
    const diffEye = Math.abs(eyeSqL - eyeSqR) + Math.abs(cheekL - cheekR);
    return {
      hasMask: true,
      mouthScore: 0,
      eyeCheekScore,
      realSmileScore: isSmize ? Math.max(58, eyeSmileScore) : Math.round(eyeSmileScore * 0.7),
      politeSmileScore: 0,
      symmetryScore: Math.round(clamp(100 - diffEye * 110, 40, 100)),
      smileL: 0,
      smileR: 0,
      jawOpen: 0,
      badge: isSmize ? "😷 口罩弯弯笑眼" : "😷 口罩遮挡 · 仅看眼神",
      badgeTone: isSmize ? "mint" : "cyan",
      verdict: isSmize
        ? "虽然戴着口罩，但眼周笑意藏不住！已切换眼周评估模式，不计入嘴部假笑嫌疑。"
        : "检测到口罩遮挡下半脸，系统已自动按眼周神态评估，不误判为假笑。",
    };
  }

  // Duchenne real smile requires both mouth pull AND orbicularis oculi (cheek/eye squint)
  const synergy = Math.min(mouthScore, eyeCheekScore * 1.15);
  const realSmileScore = mouthScore < 15
    ? Math.round(mouthScore * 0.6)
    : Math.round(clamp(0.38 * mouthScore + 0.62 * eyeCheekScore + 0.14 * synergy - 20 * press, 0, 100));

  // Polite/fake smile: strong mouth pull, weak eye/cheek engagement, plus stretch/press cues
  const lag = Math.max(0, mouthScore - eyeCheekScore * 1.02);
  const politeSmileScore = mouthScore < 16
    ? 0
    : Math.round(clamp(lag * 1.05 + stretch * 48 + press * 32 - jawOpen * 18, 0, 100));

  // Symmetry between left and right smile + eye squint
  const diffMouth = Math.abs(smileL - smileR);
  const diffCheek = Math.abs(cheekL - cheekR);
  const symmetryScore = Math.round(clamp(100 - (diffMouth * 120 + diffCheek * 100), 10, 100));

  let badge = "";
  let badgeTone = "cyan";
  let verdict = "";

  if (mouthScore < 16 && frown > 0.25) {
    badge = "微醺严肃派";
    badgeTone = "amber";
    verdict = "嘴角略微下压，看起来正在认真思考人生（或刚看完工资条）。";
  } else if (mouthScore < 16) {
    badge = "高冷扑克脸";
    badgeTone = "cyan";
    verdict = "表情管理满分！没有一丝嘴角波动，去玩憋笑挑战绝对能拿冠军。";
  } else if (realSmileScore >= 72 && politeSmileScore <= 32) {
    badge = "纯度爆表 · 发自肺腑";
    badgeTone = "mint";
    verdict = "眼周苹果肌同步发力，是标准的杜氏真笑！快乐藏都藏不住。";
  } else if (politeSmileScore >= 46 && eyeCheekScore < 42) {
    badge = "资深打工人 · 标准营业笑";
    badgeTone = "coral";
    verdict = "嘴角到位了，但眼神还在“已读乱回”。完美适配电梯遇老板、亲戚敬酒场景！";
  } else if (mouthScore >= 50 && dimple > 0.25 && eyeCheekScore < 55) {
    badge = "礼貌而不失尴尬";
    badgeTone = "amber";
    verdict = "笑容弧度克制且标准，像是刚听完一个不好笑的冷笑话。";
  } else if (mouthScore >= 35) {
    badge = "温柔含蓄笑";
    badgeTone = "mint";
    verdict = "嘴角与眼尾配合自然，属于自带亲和力的松弛感微笑。";
  } else {
    badge = "浅浅微笑 · 情绪克制";
    badgeTone = "cyan";
    verdict = "有一丢丢笑意，但还在矜持范围内。";
  }

  return {
    hasMask: false,
    mouthScore,
    eyeCheekScore,
    realSmileScore,
    politeSmileScore,
    symmetryScore,
    smileL: Math.round(smileL * 100),
    smileR: Math.round(smileR * 100),
    jawOpen: Math.round(jawOpen * 100),
    badge,
    badgeTone,
    verdict,
  };
}

/**
 * Feature 1B: Instant laugh bust meter for live Try-Not-To-Laugh challenge (0-100).
 */
export function computeLaughMeter(bs) {
  if (!bs) return 0;
  const smile = 0.5 * (getBS(bs, "mouthSmileLeft") + getBS(bs, "mouthSmileRight"));
  const cheek = 0.5 * (getBS(bs, "cheekSquintLeft") + getBS(bs, "cheekSquintRight"));
  const dimple = 0.5 * (getBS(bs, "mouthDimpleLeft") + getBS(bs, "mouthDimpleRight"));
  const jawOpen = getBS(bs, "jawOpen");
  const energy = smile * 1.15 + cheek * 0.75 + dimple * 0.55 + Math.max(0, jawOpen - 0.14) * 0.8;
  return Math.round(clamp(energy * 100, 0, 100));
}

/**
 * Feature 2: Mirror Triptych ("全左脸 | 真实的你 | 全右脸") + Facial Thirds & Best Angle advice.
 */
export function analyzeMirrorAndAngle(det, sourceCanvas) {
  const { landmarks, width, height } = det;
  const P = getIsotropicPoints(landmarks, width, height);
  const eyeL = midPt(P[33], P[133]);
  const eyeR = midPt(P[362], P[263]);
  const rollRad = Math.atan2(eyeR[1] - eyeL[1], eyeR[0] - eyeL[0]);
  const rollDeg = rollRad * (180 / Math.PI);

  // Rotate sourceCanvas around midline nose bridge (P[168]) to upright
  const pivot = P[168];
  const cos = Math.cos(-rollRad);
  const sin = Math.sin(-rollRad);
  const rotPt = (pt) => [
    pivot[0] + (pt[0] - pivot[0]) * cos - (pt[1] - pivot[1]) * sin,
    pivot[1] + (pt[0] - pivot[0]) * sin + (pt[1] - pivot[1]) * cos,
  ];

  const upright = document.createElement("canvas");
  upright.width = width;
  upright.height = height;
  const uctx = upright.getContext("2d");
  uctx.fillStyle = "#0a0f18";
  uctx.fillRect(0, 0, width, height);
  uctx.save();
  uctx.translate(pivot[0], pivot[1]);
  uctx.rotate(-rollRad);
  uctx.translate(-pivot[0], -pivot[1]);
  uctx.drawImage(sourceCanvas, 0, 0);
  uctx.restore();

  const rTop = rotPt(P[10]);
  const rChin = rotPt(P[152]);
  const rLeft = rotPt(P[234]);
  const rRight = rotPt(P[454]);
  const rMidX = 0.5 * (rotPt(P[168])[0] + rotPt(P[1])[0]);

  const faceH = Math.max(80, rChin[1] - rTop[1]);
  const faceW = Math.max(60, Math.abs(rRight[0] - rLeft[0]));
  const halfCropW = Math.round(Math.max(faceW * 0.78, faceH * 0.52));
  const cropH = Math.round(faceH * 1.48);
  const cropTop = Math.round(rTop[1] - faceH * 0.30);

  // Normalize panel output size
  const panelW = 300;
  const panelH = Math.round(panelW * (cropH / (halfCropW * 2)));
  const scaleOut = panelW / (halfCropW * 2);

  const originalCanvas = document.createElement("canvas");
  originalCanvas.width = panelW;
  originalCanvas.height = panelH;
  const octx = originalCanvas.getContext("2d");
  octx.fillStyle = "#0a0f18";
  octx.fillRect(0, 0, panelW, panelH);
  octx.drawImage(
    upright,
    rMidX - halfCropW,
    cropTop,
    halfCropW * 2,
    cropH,
    0,
    0,
    panelW,
    panelH
  );

  // Helper to build feathered mirror panel: side = 'left' (viewer left) or 'right' (viewer right)
  function buildMirroredPanel(side) {
    const c = document.createElement("canvas");
    c.width = panelW;
    c.height = panelH;
    const ctx = c.getContext("2d");
    const mid = Math.floor(panelW / 2);

    // Draw full half from source side onto its native side
    if (side === "left") {
      // Viewer's left half (subject's anatomical right in non-mirrored photo)
      ctx.drawImage(originalCanvas, 0, 0, mid, panelH, 0, 0, mid, panelH);
      // Mirror onto viewer's right half
      ctx.save();
      ctx.translate(panelW, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(originalCanvas, 0, 0, mid, panelH, 0, 0, mid, panelH);
      ctx.restore();
    } else {
      // Viewer's right half
      ctx.drawImage(originalCanvas, mid, 0, panelW - mid, panelH, mid, 0, panelW - mid, panelH);
      // Mirror onto viewer's left half
      ctx.save();
      ctx.translate(panelW, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(originalCanvas, mid, 0, panelW - mid, panelH, mid, 0, panelW - mid, panelH);
      ctx.restore();
    }

    // Soft 8px linear feather along midline to eliminate harsh seam
    const feather = 6;
    const origData = octx.getImageData(mid - feather, 0, feather * 2, panelH);
    const mirData = ctx.getImageData(mid - feather, 0, feather * 2, panelH);
    for (let y = 0; y < panelH; y++) {
      for (let x = 0; x < feather * 2; x++) {
        const distFromMid = Math.abs(x - feather) / feather; // 0 at center, 1 at edge
        const wOrig = 0.35 * (1 - distFromMid);
        const idx = (y * feather * 2 + x) * 4;
        mirData.data[idx] = Math.round(mirData.data[idx] * (1 - wOrig) + origData.data[idx] * wOrig);
        mirData.data[idx + 1] = Math.round(mirData.data[idx + 1] * (1 - wOrig) + origData.data[idx + 1] * wOrig);
        mirData.data[idx + 2] = Math.round(mirData.data[idx + 2] * (1 - wOrig) + origData.data[idx + 2] * wOrig);
      }
    }
    ctx.putImageData(mirData, mid - feather, 0);
    return c;
  }

  const leftOnlyCanvas = buildMirroredPanel("left");
  const rightOnlyCanvas = buildMirroredPanel("right");

  // Symmetry & proportions in canonical 3D frame
  const frame = buildCanonicalFrame(P);
  const C = frame.canonical;
  const pairs = [
    [33, 263], [133, 362], [105, 334], [234, 454], [172, 397], [61, 291], [129, 358],
  ];
  let errSum = 0;
  for (const [a, b] of pairs) {
    errSum += Math.abs(Math.abs(C[a][0]) - Math.abs(C[b][0])) + Math.abs(C[a][1] - C[b][1]);
  }
  const avgErr = errSum / pairs.length;
  const symmetryScore = Math.round(clamp(100 - avgErr * 165, 25, 99));

  // Subtle fullness comparison (viewer-left vs viewer-right)
  const r234 = rotPt(P[234]);
  const r454 = rotPt(P[454]);
  const leftCheekW = Math.abs(rMidX - r234[0]);
  const rightCheekW = Math.abs(r454[0] - rMidX);
  const cheekDiffPct = ((rightCheekW - leftCheekW) / (0.5 * (leftCheekW + rightCheekW) || 1)) * 100;

  // Facial Thirds (approx hairline estimated from forehead height)
  const foreheadApprox = Math.max(0.4, (C[2][1] - C[168][1]) * 0.92);
  const midThird = Math.max(0.2, C[2][1] - C[168][1]);
  const lowerThird = Math.max(0.2, C[152][1] - C[2][1]);
  const total3 = foreheadApprox + midThird + lowerThird;
  const thirds = [
    Math.round((foreheadApprox / total3) * 100),
    Math.round((midThird / total3) * 100),
    Math.round((lowerThird / total3) * 100),
  ];

  // Five-Eyes ratio (outer eye width / face width at zygoma)
  const eyeW = 0.5 * (dist2(C[33], C[133]) + dist2(C[362], C[263]));
  const faceEyesRatio = (dist2(C[234], C[454]) / (eyeW || 1));

  // Personalized angle suggestion
  const slimmerSide = Math.abs(cheekDiffPct) < 2.0
    ? "balanced"
    : cheekDiffPct > 0
      ? "画面左侧"
      : "画面右侧";

  let angleAdvice = "";
  let badge = "";
  if (symmetryScore >= 88) {
    badge = "左右高度对称 · 正脸杀手";
    angleAdvice = "你的正脸对称度非常优秀！拍证件照和正脸怼脸自拍几乎零压力，微抬头 3° 眼神更有光。";
  } else if (slimmerSide === "balanced") {
    badge = "自然灵动 · 均衡脸型";
    angleAdvice = "左右脸宽度非常接近！建议自拍时轻微侧转 10°–15° 配合自然光，立体感会更出片。";
  } else {
    badge = `${slimmerSide}轮廓更紧致`;
    angleAdvice = `轻微将【${slimmerSide}】朝向镜头（约侧转 12°–18°、微低头 4°），视觉上会显得更精致立体！`;
  }

  // Note: leftOnlyCanvas is viewer's left side mirrored, rightOnlyCanvas is viewer's right side mirrored
  const leftLabelDiff = cheekDiffPct > 2.2
    ? "左侧偏瘦削利落，右侧偏饱满柔和"
    : cheekDiffPct < -2.2
      ? "右侧偏瘦削利落，左侧偏饱满柔和"
      : "左右两版轮廓非常接近，气场差异主要在微表情";

  return {
    leftOnlyCanvas,
    originalCanvas,
    rightOnlyCanvas,
    symmetryScore,
    rollDeg: Math.round(rollDeg * 10) / 10,
    thirds,
    faceEyesRatio: Math.round(faceEyesRatio * 100) / 100,
    cheekDiffPct: Math.round(cheekDiffPct * 10) / 10,
    leftLabelDiff,
    angleAdvice,
    badge,
    scaleOut,
  };
}
