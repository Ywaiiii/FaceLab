// Hybrid Multi-Stage Browser-Local Face Detector (100% local, zero external CDN).
// Layer 1: MediaPipe FaceLandmarker (478 3D landmarks + 52 blendshapes, low-threshold sweep)
// Layer 2: WIDER-FACE SsdMobilenetv1 (multi-tile sweep for small/distant/hat/mask/occluded faces)
//          -> zoomed & neighbor-isolated MediaPipe refinement
// Layer 3: faceLandmark68Net unconditional fallback for extreme mask+cap+occlusion cases.
import { FilesetResolver, FaceLandmarker } from "../vendor/mediapipe/vision_bundle.mjs";
import * as faceapi from "../vendor/face-api/face-api.esm.js";

const WASM_PATH = "./vendor/mediapipe/wasm";
const MODEL_PATH = "./vendor/mediapipe/face_landmarker.task";
const FACEAPI_URI = "./vendor/face-api";

let _visionPromise = null;
let _imageLandmarker = null;
let _multiFaceLandmarker = null;
let _cropLandmarker = null;
let _videoLandmarker = null;
let _ssdPromise = null;
let _lm68Promise = null;

async function getVision() {
  if (!_visionPromise) {
    _visionPromise = FilesetResolver.forVisionTasks(WASM_PATH);
  }
  return _visionPromise;
}

async function createLandmarker(runningMode, numFaces = 1, minConf = 0.22) {
  const vision = await getVision();
  const opts = {
    runningMode,
    numFaces,
    minFaceDetectionConfidence: minConf,
    minFacePresenceConfidence: minConf,
    minTrackingConfidence: minConf,
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: true,
  };
  try {
    return await FaceLandmarker.createFromOptions(vision, {
      ...opts,
      baseOptions: { modelAssetPath: MODEL_PATH, delegate: "GPU" },
    });
  } catch (_gpuErr) {
    return await FaceLandmarker.createFromOptions(vision, {
      ...opts,
      baseOptions: { modelAssetPath: MODEL_PATH, delegate: "CPU" },
    });
  }
}

export async function ensureImageLandmarker() {
  if (!_imageLandmarker) {
    _imageLandmarker = await createLandmarker("IMAGE", 1, 0.16);
  }
  return _imageLandmarker;
}

export async function ensureMultiFaceLandmarker() {
  if (!_multiFaceLandmarker) {
    _multiFaceLandmarker = await createLandmarker("IMAGE", 16, 0.20);
  }
  return _multiFaceLandmarker;
}

async function ensureCropLandmarker() {
  if (!_cropLandmarker) {
    _cropLandmarker = await createLandmarker("IMAGE", 4, 0.10);
  }
  return _cropLandmarker;
}

export async function ensureVideoLandmarker() {
  if (!_videoLandmarker) {
    _videoLandmarker = await createLandmarker("VIDEO", 1, 0.25);
  }
  return _videoLandmarker;
}

export async function ensureSsdDetector() {
  if (!_ssdPromise) {
    _ssdPromise = faceapi.nets.ssdMobilenetv1.loadFromUri(FACEAPI_URI).catch((err) => {
      _ssdPromise = null;
      throw err;
    });
  }
  await _ssdPromise;
  return faceapi.nets.ssdMobilenetv1;
}

export async function ensureLandmark68() {
  if (!_lm68Promise) {
    _lm68Promise = faceapi.nets.faceLandmark68Net.loadFromUri(FACEAPI_URI).catch((err) => {
      _lm68Promise = null;
      throw err;
    });
  }
  await _lm68Promise;
  return faceapi.nets.faceLandmark68Net;
}

function blendshapesToMap(faceBlendshapes, idx = 0) {
  const map = {};
  if (!faceBlendshapes || !faceBlendshapes[idx] || !faceBlendshapes[idx].categories) {
    return map;
  }
  for (const cat of faceBlendshapes[idx].categories) {
    map[cat.categoryName] = cat.score;
  }
  return map;
}

export function computeFaceBbox(landmarks, width, height) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const lm of landmarks) {
    const px = lm.x * width;
    const py = lm.y * height;
    if (px < minX) minX = px;
    if (py < minY) minY = py;
    if (px > maxX) maxX = px;
    if (py > maxY) maxY = py;
  }
  const w = Math.max(1, maxX - minX);
  const h = Math.max(1, maxY - minY);
  return {
    x: minX,
    y: minY,
    w,
    h,
    cx: minX + w * 0.5,
    cy: minY + h * 0.5,
    area: w * h,
  };
}

export function cropFaceAvatar(canvas, bbox, padRatio = 0.34, outSize = 180) {
  const side = Math.max(bbox.w, bbox.h) * (1 + padRatio * 2);
  const sx = bbox.cx - side * 0.5;
  const sy = bbox.cy - side * 0.52;
  const out = document.createElement("canvas");
  out.width = outSize;
  out.height = outSize;
  const ctx = out.getContext("2d");
  ctx.fillStyle = "#0a0f18";
  ctx.fillRect(0, 0, outSize, outSize);
  ctx.drawImage(canvas, sx, sy, side, side, 0, 0, outSize, outSize);
  return out;
}

function boxIoU(a, b) {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w);
  const y2 = Math.min(a.y + a.h, b.y + b.h);
  const iw = Math.max(0, x2 - x1);
  const ih = Math.max(0, y2 - y1);
  const inter = iw * ih;
  if (inter <= 0) return { iou: 0, contain: 0 };
  const areaA = Math.max(1, a.w * a.h);
  const areaB = Math.max(1, b.w * b.h);
  return {
    iou: inter / (areaA + areaB - inter),
    contain: inter / Math.min(areaA, areaB),
  };
}

function isSameFaceBox(a, b) {
  const { iou, contain } = boxIoU(a, b);
  if (iou >= 0.24) return true;
  const dist = Math.hypot(a.cx - b.cx, a.cy - b.cy);
  const ref = Math.max(a.w, a.h, b.w, b.h) || 1;
  const sizeRatio = Math.min(a.w, b.w) / Math.max(1, Math.max(a.w, b.w));
  if (contain >= 0.52 && dist < ref * 0.48 && sizeRatio >= 0.42) return true;
  if (dist < Math.min(a.w, b.w) * 0.45 && sizeRatio >= 0.52) return true;
  return false;
}

function getEyeMid(landmarks, W, H) {
  if (!landmarks || landmarks.length <= 362) return null;
  const x = (landmarks[33].x + landmarks[133].x + landmarks[362].x + landmarks[263].x) * 0.25 * W;
  const y = (landmarks[33].y + landmarks[133].y + landmarks[362].y + landmarks[263].y) * 0.25 * H;
  return { x, y };
}

function isSameDetectedFace(fa, fb) {
  if (isSameFaceBox(fa.bbox, fb.bbox)) return true;
  const ea = getEyeMid(fa.landmarks, fa.width, fa.height);
  const eb = getEyeMid(fb.landmarks, fb.width, fb.height);
  if (ea && eb) {
    const eyeDist = Math.hypot(ea.x - eb.x, ea.y - eb.y);
    const minW = Math.min(fa.bbox.w, fb.bbox.w);
    if (eyeDist < minW * 0.52) return true;
  }
  return false;
}

function deduplicateDetectedFaces(faces) {
  // Prefer native MediaPipe 478 detections over 68-pt fallback, then larger/clearer boxes
  const ranked = [...faces].sort((a, b) => {
    const fa = a.fromFallback ? 0 : 1;
    const fb = b.fromFallback ? 0 : 1;
    if (fa !== fb) return fb - fa;
    return b.bbox.area - a.bbox.area;
  });
  const kept = [];
  for (const f of ranked) {
    if (!kept.some((prev) => isSameDetectedFace(prev, f))) {
      kept.push(f);
    }
  }
  return kept;
}

function nmsBoxes(boxes) {
  const sorted = [...boxes].sort((a, b) => b.score - a.score);
  const kept = [];
  for (const box of sorted) {
    let dup = false;
    for (const prev of kept) {
      if (isSameFaceBox(prev, box)) {
        dup = true;
        break;
      }
    }
    if (!dup) kept.push(box);
  }
  return kept;
}

async function detectSsdBoxes(canvas, { multiTile = true, minConfidence = 0.20 } = {}) {
  try {
    await ensureSsdDetector();
  } catch (err) {
    console.warn("SSD face detector unavailable:", err);
    return [];
  }

  const W = canvas.width;
  const H = canvas.height;
  const opts = new faceapi.SsdMobilenetv1Options({ minConfidence, maxResults: 24 });
  const raw = [];

  const pushDetections = (dets, offsetX, offsetY, scaleX = 1, scaleY = 1) => {
    for (const d of dets) {
      const b = d.box;
      const x = offsetX + b.x * scaleX;
      const y = offsetY + b.y * scaleY;
      const w = b.width * scaleX;
      const h = b.height * scaleY;
      const ar = w / Math.max(1, h);
      if (w < 18 || h < 18 || ar < 0.38 || ar > 2.2) continue;
      raw.push({
        x,
        y,
        w,
        h,
        cx: x + w * 0.5,
        cy: y + h * 0.5,
        area: w * h,
        score: d.score,
      });
    }
  };

  // Pass 1: full image
  const fullDets = await faceapi.detectAllFaces(canvas, opts);
  pushDetections(fullDets, 0, 0);

  // Pass 2: overlapping tiles to catch small back-row faces in wide-angle group selfies
  if (multiTile && Math.max(W, H) >= 260) {
    const tiles = W >= H
      ? [
          { x: 0, y: 0, w: Math.round(W * 0.62), h: H },
          { x: Math.round(W * 0.38), y: 0, w: W - Math.round(W * 0.38), h: H },
          { x: Math.round(W * 0.16), y: 0, w: Math.round(W * 0.68), h: Math.round(H * 0.72) },
        ]
      : [
          { x: 0, y: 0, w: W, h: Math.round(H * 0.62) },
          { x: 0, y: Math.round(H * 0.38), w: W, h: H - Math.round(H * 0.38) },
          { x: Math.round(W * 0.14), y: 0, w: Math.round(W * 0.72), h: Math.round(H * 0.58) },
        ];

    const tileCanvas = document.createElement("canvas");
    const tctx = tileCanvas.getContext("2d");
    for (const t of tiles) {
      if (t.w < 120 || t.h < 120) continue;
      tileCanvas.width = t.w;
      tileCanvas.height = t.h;
      tctx.clearRect(0, 0, t.w, t.h);
      tctx.drawImage(canvas, t.x, t.y, t.w, t.h, 0, 0, t.w, t.h);
      const tdets = await faceapi.detectAllFaces(tileCanvas, opts);
      pushDetections(tdets, t.x, t.y);
    }
  }

  return nmsBoxes(raw);
}

/**
 * Convert dlib/face-api 68 landmarks into a geometrically faithful 478-point MediaPipe
 * landmark proxy + estimated blendshapes when extreme mask+cap+occlusion blocks BlazeFace.
 */
function buildMediaPipeProxyFrom68(pts68, W, H) {
  const lerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
  const mid = (a, b) => lerp(a, b, 0.5);

  const p = pts68.map((q) => [q.x, q.y]);
  const eyeL = mid(p[36], p[39]);
  const eyeR = mid(p[42], p[45]);
  const eyeDist = Math.hypot(eyeR[0] - eyeL[0], eyeR[1] - eyeL[1]) || 40;
  const faceCenter = p[30];

  // Initialize all 478 points to neutral face center
  const lms = new Array(478);
  for (let i = 0; i < 478; i++) {
    lms[i] = { x: faceCenter[0] / W, y: faceCenter[1] / H, z: 0 };
  }

  const setPt = (idx, xy, zRel = 0) => {
    lms[idx] = {
      x: xy[0] / W,
      y: xy[1] / H,
      z: (zRel * eyeDist) / W,
    };
  };

  // Sample polyline of length N into a target MediaPipe index array
  const mapChain = (indices, poly, zRel = 0) => {
    const m = indices.length;
    const n = poly.length;
    for (let i = 0; i < m; i++) {
      const pos = m === 1 ? 0 : (i / (m - 1)) * (n - 1);
      const lo = Math.floor(pos);
      const hi = Math.min(n - 1, lo + 1);
      const t = pos - lo;
      setPt(indices[i], lerp(poly[lo], poly[hi], t), zRel);
    }
  };

  // Brows
  mapChain([70, 63, 105, 66, 107], [p[17], p[18], p[19], p[20], p[21]], -0.02);
  mapChain([336, 296, 334, 293, 300], [p[22], p[23], p[24], p[25], p[26]], -0.02);

  // Left eye upper & lower eyelids
  mapChain([33, 246, 161, 160, 159, 158, 157, 173, 133], [p[36], p[37], p[38], p[39]], -0.01);
  mapChain([133, 155, 154, 153, 145, 144, 163, 7, 33], [p[39], p[40], p[41], p[36]], -0.01);
  setPt(33, p[36], -0.01);
  setPt(133, p[39], -0.01);
  setPt(159, mid(p[37], p[38]), -0.01);
  setPt(145, mid(p[40], p[41]), -0.01);

  // Right eye upper & lower eyelids
  mapChain([362, 398, 384, 385, 386, 387, 388, 466, 263], [p[42], p[43], p[44], p[45]], -0.01);
  mapChain([263, 249, 390, 373, 374, 380, 381, 382, 362], [p[45], p[46], p[47], p[42]], -0.01);
  setPt(362, p[42], -0.01);
  setPt(263, p[45], -0.01);
  setPt(386, mid(p[43], p[44]), -0.01);
  setPt(374, mid(p[46], p[47]), -0.01);

  // Nose bridge & base (keep vertical axis 168->2 at z=0 so canonical pitch stays neutral)
  const noseBridge = [p[27], p[28], p[29], p[30], p[33]];
  mapChain([168, 6, 197, 195, 5, 4, 1, 2], noseBridge, -0.02);
  setPt(168, p[27], 0.0);
  setPt(4, lerp(p[29], p[30], 0.65), -0.07);
  setPt(1, p[30], -0.09);
  setPt(2, p[33], 0.0);
  setPt(129, p[31], 0.0);
  setPt(98, p[31], 0.0);
  setPt(97, p[32], -0.02);
  setPt(326, p[34], -0.02);
  setPt(327, p[35], 0.0);
  setPt(358, p[35], 0.0);

  // Outer & inner lips
  mapChain([61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291], [p[48], p[49], p[50], p[51], p[52], p[53], p[54]], -0.05);
  mapChain([291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61], [p[54], p[55], p[56], p[57], p[58], p[59], p[48]], -0.05);
  setPt(61, p[48], -0.03);
  setPt(291, p[54], -0.03);
  setPt(0, p[51], -0.06);
  setPt(17, p[57], -0.05);
  setPt(13, p[62], -0.05);
  setPt(14, p[66], -0.05);

  // Extrapolate forehead oval above brows along cranial up axis
  const browMid = mid(p[21], p[22]);
  const upVec = [p[27][0] - p[33][0], p[27][1] - p[33][1]];
  const upLen = Math.hypot(upVec[0], upVec[1]) || eyeDist * 0.6;
  const ux = upVec[0] / upLen;
  const uy = upVec[1] / upLen;
  const fhDist = eyeDist * 0.82;
  const topForehead = [browMid[0] + ux * fhDist, browMid[1] + uy * fhDist];
  const midForehead = [browMid[0] + ux * fhDist * 0.52, browMid[1] + uy * fhDist * 0.52];

  setPt(10, topForehead, 0.02);
  setPt(151, midForehead, 0.0);

  // Full oval clockwise from top forehead (10) -> right side -> chin (152) -> left side -> 10
  const rx = p[16][0] - browMid[0];
  const lx = p[0][0] - browMid[0];
  const rightTempleTop = [browMid[0] + rx * 0.72 + ux * fhDist * 0.85, browMid[1] + uy * fhDist * 0.85];
  const rightTemple = [p[16][0] + ux * fhDist * 0.35, p[16][1] + uy * fhDist * 0.35];
  const leftTemple = [p[0][0] + ux * fhDist * 0.35, p[0][1] + uy * fhDist * 0.35];
  const leftTempleTop = [browMid[0] + lx * 0.72 + ux * fhDist * 0.85, browMid[1] + uy * fhDist * 0.85];

  mapChain([10, 338, 297, 332, 284, 251, 389, 356, 454], [topForehead, rightTempleTop, rightTemple, p[16], p[15]], 0.06);
  mapChain([454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152], [p[15], p[14], p[13], p[12], p[11], p[10], p[9], p[8]], 0.04);
  mapChain([152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234], [p[8], p[7], p[6], p[5], p[4], p[3], p[2], p[1]], 0.04);
  mapChain([234, 127, 162, 21, 54, 103, 67, 109, 10], [p[1], p[0], leftTemple, leftTempleTop, topForehead], 0.06);

  // Explicit key anchors used by faceModel.js
  setPt(234, p[1], 0.08);
  setPt(454, p[15], 0.08);
  setPt(172, p[4], 0.04);
  setPt(397, p[12], 0.04);
  setPt(149, p[6], 0.02);
  setPt(378, p[10], 0.02);
  setPt(152, p[8], 0.0);
  setPt(199, mid(p[8], p[57]), -0.02);

  // Cheek sample points for sunglasses / mask quality detector
  setPt(118, lerp(mid(p[40], p[41]), p[2], 0.45), 0.0);
  setPt(347, lerp(mid(p[46], p[47]), p[14], 0.45), 0.0);
  setPt(207, lerp(p[48], p[4], 0.55), 0.0);
  setPt(427, lerp(p[54], p[12], 0.55), 0.0);

  // Estimate smile & eye squint blendshapes geometrically
  const mouthW = Math.hypot(p[54][0] - p[48][0], p[54][1] - p[48][1]);
  const mouthMidY = 0.5 * (p[51][1] + p[57][1]);
  const cornerLift = (mouthMidY - 0.5 * (p[48][1] + p[54][1])) / eyeDist;
  const mouthRatio = mouthW / eyeDist;
  const estSmile = Math.max(0, Math.min(1, (mouthRatio - 0.72) * 1.8 + cornerLift * 3.5));

  const eyeOpenL = Math.hypot(mid(p[37], p[38])[0] - mid(p[40], p[41])[0], mid(p[37], p[38])[1] - mid(p[40], p[41])[1]) /
    (Math.hypot(p[39][0] - p[36][0], p[39][1] - p[36][1]) || 1);
  const eyeOpenR = Math.hypot(mid(p[43], p[44])[0] - mid(p[46], p[47])[0], mid(p[43], p[44])[1] - mid(p[46], p[47])[1]) /
    (Math.hypot(p[45][0] - p[42][0], p[45][1] - p[42][1]) || 1);
  const avgEyeOpen = 0.5 * (eyeOpenL + eyeOpenR);
  const estSquint = Math.max(0, Math.min(0.7, (0.31 - avgEyeOpen) * 2.2));
  const jawOpen = Math.max(0, Math.min(1, (Math.hypot(p[66][0] - p[62][0], p[66][1] - p[62][1]) / eyeDist - 0.06) * 2.4));

  return {
    landmarks: lms,
    blendshapesMap: {
      mouthSmileLeft: estSmile,
      mouthSmileRight: estSmile,
      cheekSquintLeft: estSquint * 0.85,
      cheekSquintRight: estSquint * 0.85,
      eyeSquintLeft: estSquint,
      eyeSquintRight: estSquint,
      jawOpen,
    },
    matrix: null,
    bbox: computeFaceBbox(lms, W, H),
    width: W,
    height: H,
    fromFallback: true,
  };
}

/**
 * Refine an SSD bounding box by cropping & zooming into it so MediaPipe sees a centered,
 * full-scale face (even for back-row friends, caps, masks, or hands near chin).
 */
async function refineBoxWithLandmarker(canvas, box, { fallbackMinScore = 0.48 } = {}) {
  const W = canvas.width;
  const H = canvas.height;
  const lm = await ensureCropLandmarker();

  const tryCrop = (padFactor, isolateNeighbors) => {
    const srcSide = Math.max(box.w, box.h) * (1 + padFactor * 2);
    const sx = box.cx - srcSide * 0.5;
    const sy = box.cy - srcSide * 0.5;
    const outSize = 320;

    const crop = document.createElement("canvas");
    crop.width = outSize;
    crop.height = outSize;
    const ctx = crop.getContext("2d");
    ctx.fillStyle = "#101620";
    ctx.fillRect(0, 0, outSize, outSize);
    ctx.drawImage(canvas, sx, sy, srcSide, srcSide, 0, 0, outSize, outSize);

    if (isolateNeighbors) {
      // Softly darken neighboring faces outside the target head ellipse so BlazeFace locks onto target
      const rx = ((box.w / srcSide) * outSize) * 0.92;
      const ry = ((box.h / srcSide) * outSize) * 0.98;
      const rInner = Math.max(rx, ry) * 0.72;
      const rOuter = Math.max(rx, ry) * 1.28;
      const grad = ctx.createRadialGradient(
        outSize * 0.5, outSize * 0.5, rInner,
        outSize * 0.5, outSize * 0.5, rOuter
      );
      grad.addColorStop(0, "rgba(16, 22, 32, 0)");
      grad.addColorStop(1, "rgba(16, 22, 32, 0.94)");
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, outSize, outSize);
    }

    const res = lm.detect(crop);
    if (!res.faceLandmarks || res.faceLandmarks.length === 0) return null;

    let best = null;
    let bestDist = Infinity;
    for (let i = 0; i < res.faceLandmarks.length; i++) {
      const mapped = res.faceLandmarks[i].map((pt) => ({
        x: (sx + pt.x * srcSide) / W,
        y: (sy + pt.y * srcSide) / H,
        z: (pt.z * srcSide) / W,
      }));
      const fbox = computeFaceBbox(mapped, W, H);
      const dist = Math.hypot(fbox.cx - box.cx, fbox.cy - box.cy);
      const maxAllow = Math.max(box.w, box.h) * 0.58;
      const sizeRatio = fbox.w / Math.max(1, box.w);
      if (dist <= maxAllow && sizeRatio >= 0.42 && sizeRatio <= 2.35 && dist < bestDist) {
        bestDist = dist;
        best = {
          landmarks: mapped,
          blendshapesMap: blendshapesToMap(res.faceBlendshapes, i),
          matrix:
            res.facialTransformationMatrixes && res.facialTransformationMatrixes[i]
              ? res.facialTransformationMatrixes[i].data
              : null,
          bbox: fbox,
          width: W,
          height: H,
        };
      }
    }
    return best;
  };

  // Attempt 1: natural context zoomed crop
  const a1 = tryCrop(0.65, false);
  if (a1) return a1;

  // Attempt 2: neighbor-isolated vignette crop (crucial for tightly packed crowds!)
  const a2 = tryCrop(0.55, true);
  if (a2) return a2;

  // Attempt 3: unconditional 68-landmark regression for heavy mask + cap + occlusion
  // Requires high SSD confidence in group photos so background objects never create false positives.
  if (box.score >= fallbackMinScore) {
    try {
      const lm68Net = await ensureLandmark68();
      const pad = 0.26;
      const srcSide = Math.max(box.w, box.h) * (1 + pad * 2);
      const sx = box.cx - srcSide * 0.5;
      const sy = box.cy - srcSide * 0.5;
      const outSize = 224;
      const crop = document.createElement("canvas");
      crop.width = outSize;
      crop.height = outSize;
      const ctx = crop.getContext("2d");
      ctx.fillStyle = "#101620";
      ctx.fillRect(0, 0, outSize, outSize);
      ctx.drawImage(canvas, sx, sy, srcSide, srcSide, 0, 0, outSize, outSize);

      const lm68 = await lm68Net.detectLandmarks(crop);
      const pos = lm68 && lm68.positions ? lm68.positions : null;
      if (pos && pos.length === 68) {
        const scale = srcSide / outSize;
        const ptsFull = pos.map((pt) => ({
          x: sx + pt.x * scale,
          y: sy + pt.y * scale,
        }));
        return buildMediaPipeProxyFrom68(ptsFull, W, H);
      }
    } catch (err) {
      console.warn("68-landmark fallback failed:", err);
    }
  }

  return null;
}

export async function detectImage(canvas) {
  const lm = await ensureImageLandmarker();
  const res = lm.detect(canvas);
  if (res.faceLandmarks && res.faceLandmarks.length > 0) {
    const landmarks = res.faceLandmarks[0];
    return {
      landmarks,
      blendshapesMap: blendshapesToMap(res.faceBlendshapes, 0),
      matrix:
        res.facialTransformationMatrixes && res.facialTransformationMatrixes[0]
          ? res.facialTransformationMatrixes[0].data
          : null,
      bbox: computeFaceBbox(landmarks, canvas.width, canvas.height),
      width: canvas.width,
      height: canvas.height,
    };
  }

  // Fallback for masked, hatted, occluded, or distant single portraits:
  // 1) WIDER-FACE SSD on image (+ tiles)
  let ssdBoxes = await detectSsdBoxes(canvas, { multiTile: true, minConfidence: 0.18 });

  // 2) If portrait is tightly edge-cropped (forehead/chin touching border), retry SSD with dark padding
  if (ssdBoxes.length === 0) {
    const padX = Math.round(canvas.width * 0.30);
    const padY = Math.round(canvas.height * 0.30);
    const padded = document.createElement("canvas");
    padded.width = canvas.width + padX * 2;
    padded.height = canvas.height + padY * 2;
    const pctx = padded.getContext("2d");
    pctx.fillStyle = "#101620";
    pctx.fillRect(0, 0, padded.width, padded.height);
    pctx.drawImage(canvas, padX, padY);
    const pBoxes = await detectSsdBoxes(padded, { multiTile: false, minConfidence: 0.16 });
    ssdBoxes = pBoxes.map((b) => ({
      ...b,
      x: b.x - padX,
      y: b.y - padY,
      cx: b.cx - padX,
      cy: b.cy - padY,
    }));
  }

  if (ssdBoxes.length > 0) {
    // Pick most prominent face (balance confidence & size)
    ssdBoxes.sort((a, b) => b.score * Math.sqrt(b.area) - a.score * Math.sqrt(a.area));
    for (const box of ssdBoxes.slice(0, 3)) {
      const refined = await refineBoxWithLandmarker(canvas, box, { fallbackMinScore: 0.24 });
      if (refined) return refined;
    }
  }

  throw new Error("未检测到清晰人脸，请换一张正面或光线均匀的照片再试。");
}

export async function detectAllFaces(canvas, options = {}) {
  const { filterPassersby = true } = options;
  const W = canvas.width;
  const H = canvas.height;

  // Pass 1: Fast full-frame MediaPipe multi-face sweep (deduplicate self-overlaps)
  const lm = await ensureMultiFaceLandmarker();
  const res = lm.detect(canvas);
  let faces = deduplicateDetectedFaces(
    (res.faceLandmarks || []).map((landmarks, idx) => ({
      landmarks,
      blendshapesMap: blendshapesToMap(res.faceBlendshapes, idx),
      matrix:
        res.facialTransformationMatrixes && res.facialTransformationMatrixes[idx]
          ? res.facialTransformationMatrixes[idx].data
          : null,
      bbox: computeFaceBbox(landmarks, W, H),
      width: W,
      height: H,
    }))
  );

  // Pass 2: WIDER-FACE SSD multi-tile sweep to rescue back-row, capped, masked, or partially occluded faces
  const ssdBoxes = await detectSsdBoxes(canvas, { multiTile: true, minConfidence: 0.25 });
  for (const box of ssdBoxes) {
    const alreadyCovered = faces.some((f) => isSameFaceBox(f.bbox, box));
    if (alreadyCovered) continue;

    // Strict fallback threshold in multi-face scenes prevents background decor false positives
    const refined = await refineBoxWithLandmarker(canvas, box, { fallbackMinScore: 0.48 });
    if (!refined) continue;

    if (!faces.some((f) => isSameDetectedFace(f, refined))) {
      faces.push(refined);
    }
  }

  faces = deduplicateDetectedFaces(faces);

  if (faces.length === 0) {
    // Last-resort single-face padded fallback
    try {
      const single = await detectImage(canvas);
      faces.push(single);
    } catch (_e) {
      throw new Error("未检测到清晰人脸，请换一张清晰正面照片再试。");
    }
  }

  // Gentle passerby filter: only drop truly microscopic distant background specs,
  // NEVER drop valid back-row friends in wide-angle group selfies!
  let filteredCount = 0;
  if (filterPassersby && faces.length >= 2) {
    const maxArea = Math.max(...faces.map((f) => f.bbox.area));
    const imgArea = Math.max(1, W * H);
    const kept = faces.filter((f) => {
      const minDim = Math.min(f.bbox.w, f.bbox.h);
      if (minDim < 20) return false;
      return f.bbox.area >= maxArea * 0.025 || f.bbox.area >= imgArea * 0.0025;
    });
    if (kept.length >= 1 && kept.length < faces.length) {
      filteredCount = faces.length - kept.length;
      faces = kept;
    }
  }

  // Cap to 16 largest faces if huge crowd
  if (faces.length > 16) {
    faces.sort((a, b) => b.bbox.area - a.bbox.area);
    faces = faces.slice(0, 16);
  }

  // Sort left-to-right for intuitive numbering (#1, #2, #3...)
  faces.sort((a, b) => a.bbox.cx - b.bbox.cx);
  faces.filteredCount = filteredCount;
  return faces;
}

export function detectVideoFrame(videoEl, timestampMs) {
  if (!_videoLandmarker) return null;
  const res = _videoLandmarker.detectForVideo(videoEl, timestampMs);
  if (!res.faceLandmarks || res.faceLandmarks.length === 0) {
    return null;
  }
  return {
    landmarks: res.faceLandmarks[0],
    blendshapesMap: blendshapesToMap(res.faceBlendshapes, 0),
    width: videoEl.videoWidth,
    height: videoEl.videoHeight,
  };
}

function drawToBoundedCanvas(source, srcW, srcH, maxSide = 960) {
  let w = srcW;
  let h = srcH;
  if (Math.max(w, h) > maxSide) {
    const s = maxSide / Math.max(w, h);
    w = Math.round(w * s);
    h = Math.round(h * s);
  }
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(source, 0, 0, w, h);
  return canvas;
}

export async function loadImageToCanvas(fileOrUrl, maxSide = 960) {
  if (typeof fileOrUrl === "string") {
    const img = new Image();
    img.crossOrigin = "anonymous";
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = () => reject(new Error("图片加载失败，请检查文件是否损坏。"));
      img.src = fileOrUrl;
    });
    return drawToBoundedCanvas(img, img.naturalWidth, img.naturalHeight, maxSide);
  }

  if (typeof createImageBitmap === "function") {
    try {
      const bmp = await createImageBitmap(fileOrUrl, { imageOrientation: "from-image" });
      const c = drawToBoundedCanvas(bmp, bmp.width, bmp.height, maxSide);
      bmp.close();
      return c;
    } catch (_err) {
      // Fallback below
    }
  }
  const url = URL.createObjectURL(fileOrUrl);
  try {
    const img = new Image();
    await new Promise((resolve, reject) => {
      img.onload = resolve;
      img.onerror = () => reject(new Error("无法解码此图片格式，请上传 JPG/PNG/WebP。"));
      img.src = url;
    });
    return drawToBoundedCanvas(img, img.naturalWidth, img.naturalHeight, maxSide);
  } finally {
    URL.revokeObjectURL(url);
  }
}
