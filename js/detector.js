// Self-hosted MediaPipe Face Landmarker wrapper (100% local, zero external CDN).
import { FilesetResolver, FaceLandmarker } from "../vendor/mediapipe/vision_bundle.mjs";

const WASM_PATH = "./vendor/mediapipe/wasm";
const MODEL_PATH = "./vendor/mediapipe/face_landmarker.task";

let _visionPromise = null;
let _imageLandmarker = null;
let _videoLandmarker = null;

async function getVision() {
  if (!_visionPromise) {
    _visionPromise = FilesetResolver.forVisionTasks(WASM_PATH);
  }
  return _visionPromise;
}

async function createLandmarker(runningMode) {
  const vision = await getVision();
  const baseOptions = {
    modelAssetPath: MODEL_PATH,
    delegate: "GPU",
  };
  try {
    return await FaceLandmarker.createFromOptions(vision, {
      baseOptions,
      runningMode,
      numFaces: 1,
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
      numFaces: 1,
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true,
    });
  }
}

export async function ensureImageLandmarker() {
  if (!_imageLandmarker) {
    _imageLandmarker = await createLandmarker("IMAGE");
  }
  return _imageLandmarker;
}

export async function ensureVideoLandmarker() {
  if (!_videoLandmarker) {
    _videoLandmarker = await createLandmarker("VIDEO");
  }
  return _videoLandmarker;
}

function blendshapesToMap(faceBlendshapes) {
  const map = {};
  if (!faceBlendshapes || !faceBlendshapes[0] || !faceBlendshapes[0].categories) {
    return map;
  }
  for (const cat of faceBlendshapes[0].categories) {
    map[cat.categoryName] = cat.score;
  }
  return map;
}

export async function detectImage(canvas) {
  const lm = await ensureImageLandmarker();
  const res = lm.detect(canvas);
  if (!res.faceLandmarks || res.faceLandmarks.length === 0) {
    throw new Error("未检测到清晰人脸，请换一张正面、光线均匀的照片再试。");
  }
  return {
    landmarks: res.faceLandmarks[0],
    blendshapesMap: blendshapesToMap(res.faceBlendshapes),
    matrix:
      res.facialTransformationMatrixes && res.facialTransformationMatrixes[0]
        ? res.facialTransformationMatrixes[0].data
        : null,
    width: canvas.width,
    height: canvas.height,
  };
}

export function detectVideoFrame(videoEl, timestampMs) {
  if (!_videoLandmarker) return null;
  const res = _videoLandmarker.detectForVideo(videoEl, timestampMs);
  if (!res.faceLandmarks || res.faceLandmarks.length === 0) {
    return null;
  }
  return {
    landmarks: res.faceLandmarks[0],
    blendshapesMap: blendshapesToMap(res.faceBlendshapes),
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
