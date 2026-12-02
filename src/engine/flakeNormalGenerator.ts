import { TEXTURE_ARRAY_SIZE } from './textureRegistry';

export interface FlakeNormalMapOptions {
  flakeAmount: number;
  flakeScale: number;
  flakeIrregularity: number;
  flakeNormalStrength: number;
}

function fract(x: number): number {
  return x - Math.floor(x);
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / Math.max(1e-6, edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

function hash23(ix: number, iy: number, seedOffset: number): [number, number, number] {
  let px = fract(ix * 0.1031 + seedOffset * 0.0137);
  let py = fract(iy * 0.103 + seedOffset * 0.0293);
  let pz = fract((ix + iy) * 0.0973 + seedOffset * 0.0419);
  const d = px * (py + 33.33) + py * (px + 33.33) + pz * (pz + 33.33);
  px += d;
  py += d;
  pz += d;
  return [
    fract((px + py) * pz),
    fract((px + pz) * py),
    fract((py + pz) * px),
  ];
}

interface OctaveGrid {
  period: number;
  jitterX: Float32Array;
  jitterY: Float32Array;
  present: Uint8Array;
  radius: Float32Array;
  axisX: Float32Array;
  axisY: Float32Array;
  tiltX: Float32Array;
  tiltY: Float32Array;
}

function buildOctaveGrid(
  period: number,
  density: number,
  irreg: number,
  maxTilt: number,
  seedOffset: number
): OctaveGrid {
  const count = period * period;
  const jitterX = new Float32Array(count);
  const jitterY = new Float32Array(count);
  const present = new Uint8Array(count);
  const radius = new Float32Array(count);
  const axisX = new Float32Array(count);
  const axisY = new Float32Array(count);
  const tiltX = new Float32Array(count);
  const tiltY = new Float32Array(count);

  const regularRadius = 0.14 + (0.42 - 0.14) * density;
  const presenceProb =
    irreg <= 0.001
      ? 1.0
      : Math.min(
          1.0,
          1.0 + (Math.min(0.96, density * 0.96) - 1.0) * smoothstep(0.0, 0.35, irreg)
        );

  for (let cy = 0; cy < period; cy++) {
    for (let cx = 0; cx < period; cx++) {
      const idx = cy * period + cx;
      const [jx, jy] = hash23(cx, cy, seedOffset);
      const [h1x, h1y, h1z] = hash23(cx + 17, cy + 31, seedOffset + 7.13);
      const [h2x, h2y, h2z] = hash23(cx + 43, cy + 11, seedOffset + 43.21);

      jitterX[idx] = 0.5 + ((0.12 + 0.76 * jx) - 0.5) * irreg;
      jitterY[idx] = 0.5 + ((0.12 + 0.76 * jy) - 0.5) * irreg;
      present[idx] = h1x <= presenceProb ? 1 : 0;

      const irregRadius =
        (0.19 + (0.48 - 0.19) * (h1y * h1y * 0.55 + h1y * 0.45)) *
        (0.75 + 0.37 * density);
      radius[idx] = regularRadius + (irregRadius - regularRadius) * irreg;

      const angle = h2y * Math.PI * 2.0;
      axisX[idx] = Math.cos(angle);
      axisY[idx] = Math.sin(angle);

      const tiltMag = Math.pow(h1z, 1.55) * maxTilt * (0.1 + 0.9 * irreg);
      const azim = h2z * Math.PI * 2.0;
      tiltX[idx] = Math.cos(azim) * tiltMag;
      tiltY[idx] = Math.sin(azim) * tiltMag;
    }
  }

  return {
    period,
    jitterX,
    jitterY,
    present,
    radius,
    axisX,
    axisY,
    tiltX,
    tiltY,
  };
}

function evalOctave2D(
  u: number,
  v: number,
  grid: OctaveGrid,
  irreg: number,
  nStr: number
): [number, number, number] {
  const period = grid.period;
  const tau = Math.PI * 2.0;

  // Periodic domain warp so output remains 100% seamless across UV edges
  const wx =
    u * period +
    irreg *
      (0.24 * Math.sin(v * tau * 2.0 + 0.5) + 0.13 * Math.cos(v * tau * 3.0 + 2.2));
  const wy =
    v * period +
    irreg *
      (0.24 * Math.sin(u * tau * 2.0 + 1.9) + 0.13 * Math.cos(u * tau * 3.0 + 0.7));

  const bx = Math.floor(wx);
  const by = Math.floor(wy);
  const fx = wx - bx;
  const fy = wy - by;

  let d1Sq = 100.0;
  let d2Sq = 100.0;
  let bestIdx = 0;
  let bestDx = 0;
  let bestDy = 0;

  for (let oy = -1; oy <= 1; oy++) {
    const wrappedY = (((by + oy) % period) + period) % period;
    const rowOff = wrappedY * period;
    for (let ox = -1; ox <= 1; ox++) {
      const wrappedX = (((bx + ox) % period) + period) % period;
      const idx = rowOff + wrappedX;
      const dx = fx - (ox + grid.jitterX[idx]);
      const dy = fy - (oy + grid.jitterY[idx]);
      const distSq = dx * dx + dy * dy;
      if (distSq < d1Sq) {
        d2Sq = d1Sq;
        d1Sq = distSq;
        bestIdx = idx;
        bestDx = dx;
        bestDy = dy;
      } else if (distSq < d2Sq) {
        d2Sq = distSq;
      }
    }
  }

  if (grid.present[bestIdx] === 0) {
    return [0, 0, 0];
  }

  const d1 = Math.sqrt(Math.max(1e-8, d1Sq));
  const d2 = Math.sqrt(Math.max(d1Sq, d2Sq));
  const edgeGap = d2 - d1;

  const dirX = bestDx / Math.max(1e-4, d1);
  const dirY = bestDy / Math.max(1e-4, d1);
  const ax = grid.axisX[bestIdx];
  const ay = grid.axisY[bestIdx];
  const proj = bestDx * ax + bestDy * ay;
  const elong = 1.0 + (0.74 + 0.52 * Math.abs(dirX * ax + dirY * ay) - 1.0) * irreg;
  const chipWarp = irreg * 0.065 * Math.sin(proj * 21.0 + grid.radius[bestIdx] * 12.0);
  const shapedDist = d1 * elong + chipWarp;

  const targetRadius = grid.radius[bestIdx];
  const radialMask = 1.0 - smoothstep(targetRadius * 0.72, targetRadius, shapedDist);
  const borderMask = 1.0 + (smoothstep(0.025, 0.11, edgeGap) - 1.0) * irreg;
  const cov = radialMask * borderMask;

  if (cov <= 0.005) {
    return [0, 0, 0];
  }

  const edgeNorm = smoothstep(targetRadius * 0.48, targetRadius, shapedDist);
  let sx = (grid.tiltX[bestIdx] + dirX * (0.36 * edgeNorm)) * nStr;
  let sy = (grid.tiltY[bestIdx] + dirY * (0.36 * edgeNorm)) * nStr;
  const sLen = Math.hypot(sx, sy);
  if (sLen > 1.35) {
    const scale = 1.35 / sLen;
    sx *= scale;
    sy *= scale;
  }

  return [cov, sx * cov, sy * cov];
}

/**
 * Synthesizes a seamless tileable tangent-space normal map (bottom-up RGBA bytes
 * matching WebGL2 engine texture convention) from the current flake settings.
 */
export function generateFlakeNormalMapRgba(
  options: FlakeNormalMapOptions,
  size = TEXTURE_ARRAY_SIZE
): Uint8Array {
  const rgba = new Uint8Array(size * size * 4);
  const density = Math.max(0, Math.min(1, options.flakeAmount));
  const irreg = Math.max(0, Math.min(1, options.flakeIrregularity));
  const nStr = Math.max(0, Math.min(2, options.flakeNormalStrength));

  if (density <= 0.001 || nStr <= 0.001) {
    for (let i = 0; i < size * size; i++) {
      const p = i * 4;
      rgba[p] = 128;
      rgba[p + 1] = 128;
      rgba[p + 2] = 255;
      rgba[p + 3] = 255;
    }
    return rgba;
  }

  const basePeriod = Math.round(Math.max(8, Math.min(96, options.flakeScale * 0.25)));
  const finePeriod = Math.min(140, Math.round(basePeriod * 2.2));
  const fineMix = smoothstep(0.0, 0.35, irreg);

  const grid1 = buildOctaveGrid(basePeriod, density, irreg, 0.29, 1.0);
  const grid2 =
    fineMix > 0.001
      ? buildOctaveGrid(finePeriod, Math.min(1, density * 0.92), irreg, 0.21, 19.7)
      : null;

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const [cov1, sx1, sy1] = evalOctave2D(u, v, grid1, irreg, nStr);

      let slopeX = sx1;
      let slopeY = sy1;

      if (grid2 && fineMix > 0.001) {
        const [cov2, sx2, sy2] = evalOctave2D(u, v, grid2, irreg, nStr);
        const w2 = cov2 * (1.0 - cov1 * 0.72) * fineMix;
        const wSum = cov1 + w2;
        if (wSum > 1e-4) {
          const n1Weight = cov1 / wSum;
          const n2Weight = w2 / wSum;
          const ox1 = cov1 > 1e-4 ? sx1 / cov1 : 0;
          const oy1 = cov1 > 1e-4 ? sy1 / cov1 : 0;
          const ox2 = cov2 > 1e-4 ? sx2 / cov2 : 0;
          const oy2 = cov2 > 1e-4 ? sy2 / cov2 : 0;
          const totalCov = Math.min(1, cov1 + w2 * 0.85);
          slopeX = (ox1 * n1Weight + ox2 * n2Weight) * totalCov;
          slopeY = (oy1 * n1Weight + oy2 * n2Weight) * totalCov;
        }
      }

      // Tangent-space normal N = normalize(slopeX, slopeY, 1.0)
      const invLen = 1.0 / Math.hypot(slopeX, slopeY, 1.0);
      const nx = slopeX * invLen;
      const ny = slopeY * invLen;
      const nz = 1.0 * invLen;

      const p = (y * size + x) * 4;
      rgba[p] = Math.max(0, Math.min(255, Math.round((nx * 0.5 + 0.5) * 255)));
      rgba[p + 1] = Math.max(0, Math.min(255, Math.round((ny * 0.5 + 0.5) * 255)));
      rgba[p + 2] = Math.max(0, Math.min(255, Math.round((nz * 0.5 + 0.5) * 255)));
      rgba[p + 3] = 255;
    }
  }

  return rgba;
}
