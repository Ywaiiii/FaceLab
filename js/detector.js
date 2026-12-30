// Self-hosted MediaPipe Face Landmarker wrapper (100% local, zero external CDN).
import { FilesetResolver, FaceLandmarker } from "../vendor/mediapipe/vision_bundle.mjs";

const WASM_PATH = "./vendor/mediapipe/wasm";
const MODEL_PATH = "./vendor/mediapipe/face_landmarker.task";

let _visionPromise = null;
let _imageLandmarker = null;
let _multiFaceLandmarker = null;
let _videoLandmarker = null;

async function getVision() {
  if (!_visionPromise) {
    _visionPromise = FilesetResolver.forVisionTasks(WASM_PATH);
  }
  return _visionPromise;
}

async function createLandmarker(runningMode, numFaces = 1) {
  const vision = await getVision();
  const baseOptions = {
    modelAssetPath: MODEL_PATH,
    delegate: "GPU",
  };
  try {
    return await FaceLandmarker.createFromOptions(vision, {
      baseOptions,
      runningMode,
      numFaces,
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true,
    });
  } catch (_gpuErr) {
    // Graceful CPU fallback when WebGL delegate is unavailable.
    return await FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: MODEL_PATH,
        delegate: "CPU",
      },
      runningMode,
      numFaces,
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true,
    });
  }
}

export async function ensureImageLandmarker() {
  if (!_imageLandmarker) {
    _imageLandmarker = await createLandmarker("IMAGE", 1);
  }
  return _imageLandmarker;
}

export async function ensureMultiFaceLandmarker() {
  if (!_multiFaceLandmarker) {
    _multiFaceLandmarker = await createLandmarker("IMAGE", 12);
  }
  return _multiFaceLandmarker;
}

export async function ensureVideoLandmarker() {
  if (!_videoLandmarker) {
    _videoLandmarker = await createLandmarker("VIDEO", 1);
  }
  return _videoLandmarker;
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

export async function detectImage(canvas) {
  const lm = await ensureImageLandmarker();
  const res = lm.detect(canvas);
  if (!res.faceLandmarks || res.faceLandmarks.length === 0) {
    throw new Error("未检测到清晰人脸，请换一张正面、光线均匀的照片再试。");
  }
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

export async function detectAllFaces(canvas, options = {}) {
  const { filterPassersby = true } = options;
  const lm = await ensureMultiFaceLandmarker();
  const res = lm.detect(canvas);
  if (!res.faceLandmarks || res.faceLandmarks.length === 0) {
    throw new Error("未检测到清晰人脸，请换一张清晰正面照片再试。");
  }
  let faces = res.faceLandmarks.map((landmarks, idx) => ({
    landmarks,
    blendshapesMap: blendshapesToMap(res.faceBlendshapes, idx),
    matrix:
      res.facialTransformationMatrixes && res.facialTransformationMatrixes[idx]
        ? res.facialTransformationMatrixes[idx].data
        : null,
    bbox: computeFaceBbox(landmarks, canvas.width, canvas.height),
    width: canvas.width,
    height: canvas.height,
  }));

  // Auto-filter tiny distant background passersby when >= 2 faces exist
  let filteredCount = 0;
  if (filterPassersby && faces.length >= 2) {
    const maxArea = Math.max(...faces.map((f) => f.bbox.area));
    const imgArea = Math.max(1, canvas.width * canvas.height);
    const kept = faces.filter(
      (f) => f.bbox.area >= maxArea * 0.14 || f.bbox.area >= imgArea * 0.01
    );
    if (kept.length >= 1 && kept.length < faces.length) {
      filteredCount = faces.length - kept.length;
      faces = kept;
    }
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

  // Handle Blob/File with EXIF orientation when createImageBitmap is supported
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
