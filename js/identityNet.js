// Self-hosted ResNet-34 128-dim face identity embedding (100% browser-local, zero CDN).
import * as faceapi from "../vendor/face-api/face-api.esm.js";

const MODEL_URI = "./vendor/face-api";
let _loadPromise = null;

export async function ensureIdentityNet() {
  if (!_loadPromise) {
    _loadPromise = faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URI).catch((err) => {
      _loadPromise = null;
      throw err;
    });
  }
  await _loadPromise;
  return faceapi.nets.faceRecognitionNet;
}

function midPt(a, b) {
  return [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
}

/**
 * Render an upright similarity-aligned 150x150 crop matching dlib/face-api ResNet-34 input.
 * Uses MediaPipe isotropic landmarks P[i] = [x*W, y*H, z*W].
 */
export function alignFace150(sourceCanvas, P) {
  const eyeL = midPt(P[33], P[133]);
  const eyeR = midPt(P[362], P[263]);
  const eyeMid = midPt(eyeL, eyeR);
  const dx = eyeR[0] - eyeL[0];
  const dy = eyeR[1] - eyeL[1];
  const eyeDist = Math.hypot(dx, dy) || 1;
  const angle = Math.atan2(dy, dx);

  const SIZE = 150;
  const targetEyeDist = 48;
  const scale = targetEyeDist / eyeDist;

  const out = document.createElement("canvas");
  out.width = SIZE;
  out.height = SIZE;
  const ctx = out.getContext("2d");
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, SIZE, SIZE);

  ctx.save();
  ctx.translate(SIZE * 0.5, 56);
  ctx.rotate(-angle);
  ctx.scale(scale, scale);
  ctx.translate(-eyeMid[0], -eyeMid[1]);
  ctx.drawImage(sourceCanvas, 0, 0);
  ctx.restore();

  return out;
}

export async function computeIdentityDescriptor(sourceCanvas, P) {
  try {
    const net = await ensureIdentityNet();
    const aligned = alignFace150(sourceCanvas, P);
    const desc = await net.computeFaceDescriptor(aligned);
    return desc instanceof Float32Array ? desc : new Float32Array(desc);
  } catch (err) {
    console.warn("Identity embedding unavailable, falling back to geometric model:", err);
    return null;
  }
}

export function compareIdentityDescriptors(descA, descB) {
  if (!descA || !descB || descA.length !== descB.length) return null;
  let sq = 0;
  for (let i = 0; i < descA.length; i++) {
    const d = descA[i] - descB[i];
    sq += d * d;
  }
  const euclidDist = Math.sqrt(sq);
  const sim = Math.max(
    5,
    Math.min(99, 100 * Math.exp(-Math.pow(Math.max(0, euclidDist - 0.14) / 0.56, 2.0)))
  );
  return {
    euclidDist: Math.round(euclidDist * 1000) / 1000,
    identitySim: Math.round(sim * 10) / 10,
  };
}
