import { BVHBuildResult, BVHMeshRange, MeshData, RawPrimitive, SceneObject } from './types';
import { resolveEffectiveMaterial } from './materialUtils';
import {
  computeSmoothNormals,
  createBoxMesh,
  createCylinderMesh,
  createPlaneMesh,
  createPrismMesh,
  createSphereMesh,
} from './meshGenerators';

export const PROCEDURAL_PRIM_TYPES: Record<string, number> = {
  sphere: 1,
  box: 2,
  plane: 3,
  cylinder: 4,
  toroid: 5,
};

const builtinCache: Record<string, MeshData> = {};
const smoothNormalsCache = new WeakMap<MeshData, Map<number, Float32Array>>();

export function getCachedSmoothNormals(mesh: MeshData, smoothAngle: number): Float32Array {
  const quantizedAngle = Math.round((Number.isFinite(smoothAngle) ? smoothAngle : 60) * 100);
  let byAngle = smoothNormalsCache.get(mesh);
  if (!byAngle) {
    byAngle = new Map<number, Float32Array>();
    smoothNormalsCache.set(mesh, byAngle);
  }
  let cached = byAngle.get(quantizedAngle);
  if (!cached) {
    cached = computeSmoothNormals(mesh, smoothAngle);
    byAngle.set(quantizedAngle, cached);
  }
  return cached;
}

export function getBuiltinMesh(type: SceneObject['meshType']): MeshData {
  if (!builtinCache[type]) {
    switch (type) {
      case 'box':
        builtinCache[type] = createBoxMesh();
        break;
      case 'plane':
        builtinCache[type] = createPlaneMesh();
        break;
      case 'sphere':
        builtinCache[type] = createSphereMesh(24, 36);
        break;
      case 'prism':
        builtinCache[type] = createPrismMesh();
        break;
      case 'cylinder':
        builtinCache[type] = createCylinderMesh(32);
        break;
      default:
        builtinCache[type] = createBoxMesh();
    }
  }
  return builtinCache[type];
}

export function hexToLinearRGB(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  const r = parseInt(clean.substring(0, 2), 16) / 255;
  const g = parseInt(clean.substring(2, 4), 16) / 255;
  const b = parseInt(clean.substring(4, 6), 16) / 255;
  return [Math.pow(r, 2.2), Math.pow(g, 2.2), Math.pow(b, 2.2)];
}

function eulerToMatrix(rxDeg: number, ryDeg: number, rzDeg: number): Float32Array {
  const deg2rad = Math.PI / 180;
  const x = rxDeg * deg2rad;
  const y = ryDeg * deg2rad;
  const z = rzDeg * deg2rad;

  const cx = Math.cos(x), sx = Math.sin(x);
  const cy = Math.cos(y), sy = Math.sin(y);
  const cz = Math.cos(z), sz = Math.sin(z);

  return new Float32Array([
    cy * cz + sy * sx * sz, -cy * sz + sy * sx * cz, sy * cx,
    cx * sz,                cx * cz,                 -sx,
    -sy * cz + cy * sx * sz, sy * sz + cy * sx * cz, cy * cx,
  ]);
}

const PROCEDURAL_TEX_MAP: Record<string, number> = {
  none: 0,
  checker: 1,
  marble: 2,
  wood: 3,
  noise: 4,
  scratches: 5,
  grass: 6,
  gravel: 7,
  fabric: 8,
};

// 16 RGBA32F texels (64 floats) per material
export function packMaterialBuffer(objects: SceneObject[]): Float32Array {
  const visibleObjects = objects.filter((o) => o.visible);
  const matData = new Float32Array(Math.max(1, visibleObjects.length) * 64);

  visibleObjects.forEach((obj, matIdx) => {
    const base = matIdx * 64;
    const eff = resolveEffectiveMaterial(obj);
    const hasEmission = eff.emissionIntensity > 0.001;
    const alb = hexToLinearRGB(hasEmission ? eff.emissionColor : obj.albedo);
    const sssRgb = hexToLinearRGB(eff.subsurfaceColor || '#ff7744');
    const sheenRgb = hexToLinearRGB(eff.sheenColor || '#ffffff');
    const procRgb2 = hexToLinearRGB(eff.proceduralColor2 || '#232730');
    const flakeRgb = hexToLinearRGB(eff.flakeColor || '#e2e8f0');
    const radiusScale = Math.max(0.02, eff.subsurfaceRadius);
    const rot = eulerToMatrix(obj.rotation[0], obj.rotation[1], obj.rotation[2]);

    // Texel 0: albedo.rgb, emissionIntensity
    matData[base + 0] = alb[0];
    matData[base + 1] = alb[1];
    matData[base + 2] = alb[2];
    matData[base + 3] = eff.emissionIntensity;

    // Texel 1: roughness, metallic, IOR, packed feature flags (bit0 = transmissive)
    const procTypeVal = PROCEDURAL_TEX_MAP[eff.proceduralTexType] ?? 0;
    const matFlags =
      (eff.transmissive ? 1 : 0) |
      (eff.subsurface > 0.001 ? 2 : 0) |
      (eff.iridescence > 0.001 ? 4 : 0) |
      (eff.sheen > 0.001 ? 8 : 0) |
      (eff.anisotropy > 0.001 || eff.translucency > 0.001 ? 16 : 0) |
      (eff.retroreflection > 0.001 || eff.flakeAmount > 0.001 || eff.roughnessMapId >= 0 ? 32 : 0) |
      (procTypeVal > 0 || eff.metallicMapId >= 0 ? 64 : 0);
    matData[base + 4] = obj.roughness;
    matData[base + 5] = eff.metallic;
    matData[base + 6] = Math.max(0.01, eff.IOR);
    matData[base + 7] = matFlags;

    // Texel 2: dispersion, clearcoat, coatRoughness, focusPower
    matData[base + 8] = eff.dispersion;
    matData[base + 9] = eff.clearcoat;
    matData[base + 10] = eff.coatRoughness;
    matData[base + 11] = eff.focusPower;

    // Texel 3: tiling.x, tiling.y, albedoMapId, normalMapId
    matData[base + 12] = eff.tiling[0];
    matData[base + 13] = eff.tiling[1];
    matData[base + 14] = eff.albedoMapId;
    matData[base + 15] = eff.normalMapId;

    // Texel 4: subsurface, ssRadiusR, ssRadiusG, ssRadiusB
    matData[base + 16] = eff.subsurface;
    matData[base + 17] = Math.max(0.01, sssRgb[0] * radiusScale);
    matData[base + 18] = Math.max(0.01, sssRgb[1] * radiusScale);
    matData[base + 19] = Math.max(0.01, sssRgb[2] * radiusScale);

    // Texel 5: subsurfaceAnisotropy, iridescence, iridescenceThickness, iridescenceIOR
    matData[base + 20] = eff.subsurfaceAnisotropy;
    matData[base + 21] = eff.iridescence;
    matData[base + 22] = eff.iridescenceThickness;
    matData[base + 23] = Math.max(1.01, eff.iridescenceIOR);

    // Texel 6: sheen, sheenColorR, sheenColorG, sheenColorB
    matData[base + 24] = eff.sheen;
    matData[base + 25] = sheenRgb[0];
    matData[base + 26] = sheenRgb[1];
    matData[base + 27] = sheenRgb[2];

    // Texel 7: sheenRoughness, anisotropy, anisotropyRotation, translucency
    matData[base + 28] = Math.max(0.05, eff.sheenRoughness);
    matData[base + 29] = Math.min(0.98, Math.max(0, eff.anisotropy));
    matData[base + 30] = eff.anisotropyRotation;
    matData[base + 31] = eff.translucency;

    // Texel 8: retroreflection, flakeAmount, flakeScale, roughnessMapId
    matData[base + 32] = eff.retroreflection;
    matData[base + 33] = eff.flakeAmount;
    matData[base + 34] = Math.max(5, eff.flakeScale);
    matData[base + 35] = eff.roughnessMapId;

    // Texel 9: procType, procScale, procBump, procRoughMod
    matData[base + 36] = PROCEDURAL_TEX_MAP[eff.proceduralTexType] ?? 0;
    matData[base + 37] = Math.max(0.05, eff.proceduralScale ?? 2.5);
    matData[base + 38] = eff.proceduralBump;
    matData[base + 39] = eff.proceduralRoughnessMod;

    // Texel 10: procColor2.rgb, metallicMapId
    matData[base + 40] = procRgb2[0];
    matData[base + 41] = procRgb2[1];
    matData[base + 42] = procRgb2[2];
    matData[base + 43] = eff.metallicMapId;

    // Texels 11..13: inverse rigid rotation rows (col0..2 of R) + objPosition
    matData[base + 44] = rot[0];
    matData[base + 45] = rot[3];
    matData[base + 46] = rot[6];
    matData[base + 47] = obj.position[0];

    matData[base + 48] = rot[1];
    matData[base + 49] = rot[4];
    matData[base + 50] = rot[7];
    matData[base + 51] = obj.position[1];

    matData[base + 52] = rot[2];
    matData[base + 53] = rot[5];
    matData[base + 54] = rot[8];
    matData[base + 55] = obj.position[2];

    // Texel 14: flakeColor.rgb, flakeIrregularity
    matData[base + 56] = flakeRgb[0];
    matData[base + 57] = flakeRgb[1];
    matData[base + 58] = flakeRgb[2];
    matData[base + 59] = Math.min(1, Math.max(0, eff.flakeIrregularity ?? 0.85));

    // Texel 15: flakeNormalStrength, proceduralSeed, proceduralDensity, packed(detailSize, irregularity)
    const procDensity = Math.min(1, Math.max(0, eff.proceduralDensity ?? 0.55));
    const procSize = Math.min(1, Math.max(0, eff.proceduralDetailSize ?? 0.5));
    const procIrreg = Math.min(1, Math.max(0, eff.proceduralIrregularity ?? 0.6));
    const qSize = Math.round(procSize * 1000);
    const qIrreg = 0.002 + procIrreg * 0.994;
    matData[base + 60] = Math.min(2, Math.max(0, eff.flakeNormalStrength ?? 1.0));
    matData[base + 61] = Math.min(100, Math.max(0, eff.proceduralSeed ?? 0));
    matData[base + 62] = procDensity;
    matData[base + 63] = qSize + qIrreg;
  });

  return matData;
}

const SAH_BINS = 8;

function boxArea(
  minX: number, minY: number, minZ: number,
  maxX: number, maxY: number, maxZ: number
): number {
  const dx = Math.max(0, maxX - minX);
  const dy = Math.max(0, maxY - minY);
  const dz = Math.max(0, maxZ - minZ);
  return 2.0 * (dx * dy + dy * dz + dz * dx);
}

function buildPrimitiveMatrices(
  rot: Float32Array,
  px: number,
  py: number,
  pz: number,
  sx: number,
  sy: number,
  sz: number
): { worldMat: Float32Array; invMat: Float32Array } {
  const safeSx = Math.abs(sx) > 1e-6 ? sx : sx >= 0 ? 1e-6 : -1e-6;
  const safeSy = Math.abs(sy) > 1e-6 ? sy : sy >= 0 ? 1e-6 : -1e-6;
  const safeSz = Math.abs(sz) > 1e-6 ? sz : sz >= 0 ? 1e-6 : -1e-6;
  const isx = 1 / safeSx;
  const isy = 1 / safeSy;
  const isz = 1 / safeSz;

  // Column-major 4x4 world matrix: T * R * S
  const worldMat = new Float32Array([
    rot[0] * safeSx, rot[3] * safeSx, rot[6] * safeSx, 0,
    rot[1] * safeSy, rot[4] * safeSy, rot[7] * safeSy, 0,
    rot[2] * safeSz, rot[5] * safeSz, rot[8] * safeSz, 0,
    px,              py,              pz,              1,
  ]);

  // A = S^-1 * R^T (row-major 3x3)
  const a00 = rot[0] * isx, a01 = rot[3] * isx, a02 = rot[6] * isx;
  const a10 = rot[1] * isy, a11 = rot[4] * isy, a12 = rot[7] * isy;
  const a20 = rot[2] * isz, a21 = rot[5] * isz, a22 = rot[8] * isz;

  const tx = -(a00 * px + a01 * py + a02 * pz);
  const ty = -(a10 * px + a11 * py + a12 * pz);
  const tz = -(a20 * px + a21 * py + a22 * pz);

  // Column-major 4x4 inverse matrix
  const invMat = new Float32Array([
    a00, a10, a20, 0,
    a01, a11, a21, 0,
    a02, a12, a22, 0,
    tx,  ty,  tz,  1,
  ]);

  return { worldMat, invMat };
}

function estimatePrimitiveArea(
  primType: number,
  sx: number,
  sy: number,
  sz: number,
  majorR: number,
  minorR: number
): number {
  const ax = Math.abs(sx), ay = Math.abs(sy), az = Math.abs(sz);
  switch (primType) {
    case 1: {
      // Sphere (r = 0.5 -> axes a=0.5*ax, b=0.5*ay, c=0.5*az)
      const a = 0.5 * ax, b = 0.5 * ay, c = 0.5 * az;
      const p = 1.6075;
      return 4 * Math.PI * Math.pow((Math.pow(a * b, p) + Math.pow(a * c, p) + Math.pow(b * c, p)) / 3, 1 / p);
    }
    case 2: // Box [-0.5, 0.5]^3
      return 2 * (ax * ay + ay * az + az * ax);
    case 3: // Plane 1x1
      return ax * az;
    case 4: {
      // Cylinder r=0.5, h=1
      const rx = 0.5 * ax, rz = 0.5 * az;
      const cap = Math.PI * rx * rz;
      const circum = Math.PI * Math.sqrt(2 * (rx * rx + rz * rz));
      return 2 * cap + circum * ay;
    }
    case 5: {
      // Toroid
      const avgScale = (ax + ay + az) / 3;
      return 4 * Math.PI * Math.PI * majorR * minorR * avgScale * avgScale;
    }
    default:
      return 1;
  }
}

interface LeafBuildItem {
  primType: number; // 0 = triangle, 1..5 = procedural primitive
  a: number;        // v0 or primIdx
  b: number;        // v1
  c: number;        // v2
  matID: number;
  flags: number;
  minX: number; minY: number; minZ: number;
  maxX: number; maxY: number; maxZ: number;
  cx: number; cy: number; cz: number;
}

export function buildSceneBVH(
  objects: SceneObject[],
  assetMeshCache: Map<string, MeshData> = new Map(),
  minTrianglesPerNode = 4
): BVHBuildResult {
  const buildStart = performance.now();

  const vertList: number[] = [];
  const normList: number[] = [];
  const uvList: number[] = [];
  const tanList: number[] = [];
  const itemList: LeafBuildItem[] = [];
  const rawPrimitives: RawPrimitive[] = [];
  const objectIndexByMaterial: string[] = [];
  const meshObjectRanges: Record<string, BVHMeshRange> = {};
  let meshTriangleCount = 0;

  const visibleObjects = objects.filter((o) => o.visible);

  visibleObjects.forEach((obj, matIdx) => {
    objectIndexByMaterial.push(obj.id);

    const rot = eulerToMatrix(obj.rotation[0], obj.rotation[1], obj.rotation[2]);
    const [px, py, pz] = obj.position;
    const [sx, sy, sz] = obj.scale;

    // Bit 16: transmissive, subsurface, translucency, or plane (needs backface/double-sided exit hits)
    const effMat = resolveEffectiveMaterial(obj);
    const needsBackface =
      effMat.transmissive ||
      effMat.subsurface > 0.001 ||
      effMat.translucency > 0.001 ||
      obj.meshType === 'plane'
        ? 1
        : 0;

    const procType = PROCEDURAL_PRIM_TYPES[obj.meshType];
    if (procType !== undefined) {
      const minorR =
        procType === 5
          ? Math.max(0.04, Math.min(0.45, obj.toroidTubeRatio ?? 0.15))
          : 0.5;
      const majorR = procType === 5 ? 0.5 - minorR : 0.5;
      const { worldMat, invMat } = buildPrimitiveMatrices(rot, px, py, pz, sx, sy, sz);
      const area = estimatePrimitiveArea(procType, sx, sy, sz, majorR, minorR);
      const primIdx = rawPrimitives.length;

      rawPrimitives.push({
        primType: procType,
        worldMat,
        invMat,
        majorR,
        minorR,
        area,
        materialID: matIdx,
        flags: needsBackface,
      });

      let hx = 0.5, hy = 0.5, hz = 0.5;
      if (procType === 3) {
        hy = 0.002;
      } else if (procType === 5) {
        hx = majorR + minorR;
        hz = majorR + minorR;
        hy = minorR;
      }

      // Column vectors of worldMat are cols 0..2
      const halfX =
        Math.abs(worldMat[0]) * hx + Math.abs(worldMat[4]) * hy + Math.abs(worldMat[8]) * hz;
      const halfY =
        Math.abs(worldMat[1]) * hx + Math.abs(worldMat[5]) * hy + Math.abs(worldMat[9]) * hz;
      const halfZ =
        Math.abs(worldMat[2]) * hx + Math.abs(worldMat[6]) * hy + Math.abs(worldMat[10]) * hz;

      itemList.push({
        primType: procType,
        a: primIdx,
        b: 0,
        c: 0,
        matID: matIdx,
        flags: needsBackface,
        minX: px - halfX,
        minY: py - halfY,
        minZ: pz - halfZ,
        maxX: px + halfX,
        maxY: py + halfY,
        maxZ: pz + halfZ,
        cx: px,
        cy: py,
        cz: pz,
      });
      return;
    }

    let mesh: MeshData | undefined;
    if (obj.meshType === 'custom') {
      if (obj.customMesh) mesh = obj.customMesh;
      else if (obj.meshAssetUrl) mesh = assetMeshCache.get(obj.meshAssetUrl);
    } else {
      mesh = getBuiltinMesh(obj.meshType);
    }
    if (!mesh) return;

    const isx = Math.abs(sx) > 1e-6 ? 1 / sx : 1;
    const isy = Math.abs(sy) > 1e-6 ? 1 / sy : 1;
    const isz = Math.abs(sz) > 1e-6 ? 1 / sz : 1;

    const vOffset = vertList.length / 3;
    const vCount = mesh.vertices.length / 3;
    meshObjectRanges[obj.id] = { matID: matIdx, vStart: vOffset, vCount, mesh };
    const sourceNormals = obj.smoothNormals
      ? getCachedSmoothNormals(mesh, obj.smoothAngle)
      : mesh.normals;

    for (let i = 0; i < vCount; i++) {
      const lx = mesh.vertices[i * 3] * sx;
      const ly = mesh.vertices[i * 3 + 1] * sy;
      const lz = mesh.vertices[i * 3 + 2] * sz;

      vertList.push(
        rot[0] * lx + rot[1] * ly + rot[2] * lz + px,
        rot[3] * lx + rot[4] * ly + rot[5] * lz + py,
        rot[6] * lx + rot[7] * ly + rot[8] * lz + pz
      );

      const lnx = sourceNormals[i * 3] * isx;
      const lny = sourceNormals[i * 3 + 1] * isy;
      const lnz = sourceNormals[i * 3 + 2] * isz;
      const wnx = rot[0] * lnx + rot[1] * lny + rot[2] * lnz;
      const wny = rot[3] * lnx + rot[4] * lny + rot[5] * lnz;
      const wnz = rot[6] * lnx + rot[7] * lny + rot[8] * lnz;
      const nLen = Math.hypot(wnx, wny, wnz) || 1;
      normList.push(wnx / nLen, wny / nLen, wnz / nLen);

      uvList.push(mesh.uvs[i * 2], mesh.uvs[i * 2 + 1]);

      const ltx = mesh.tangents[i * 4] * sx;
      const lty = mesh.tangents[i * 4 + 1] * sy;
      const ltz = mesh.tangents[i * 4 + 2] * sz;
      const wtx = rot[0] * ltx + rot[1] * lty + rot[2] * ltz;
      const wty = rot[3] * ltx + rot[4] * lty + rot[5] * ltz;
      const wtz = rot[6] * ltx + rot[7] * lty + rot[8] * ltz;
      const tLen = Math.hypot(wtx, wty, wtz) || 1;
      tanList.push(wtx / tLen, wty / tLen, wtz / tLen, mesh.tangents[i * 4 + 3]);
    }

    for (let i = 0; i < mesh.indices.length; i += 3) {
      const v0 = mesh.indices[i] + vOffset;
      const v1 = mesh.indices[i + 1] + vOffset;
      const v2 = mesh.indices[i + 2] + vOffset;
      const x0 = vertList[v0 * 3], y0 = vertList[v0 * 3 + 1], z0 = vertList[v0 * 3 + 2];
      const x1 = vertList[v1 * 3], y1 = vertList[v1 * 3 + 1], z1 = vertList[v1 * 3 + 2];
      const x2 = vertList[v2 * 3], y2 = vertList[v2 * 3 + 1], z2 = vertList[v2 * 3 + 2];

      itemList.push({
        primType: 0,
        a: v0,
        b: v1,
        c: v2,
        matID: matIdx,
        flags: needsBackface,
        minX: Math.min(x0, x1, x2),
        minY: Math.min(y0, y1, y2),
        minZ: Math.min(z0, z1, z2),
        maxX: Math.max(x0, x1, x2),
        maxY: Math.max(y0, y1, y2),
        maxZ: Math.max(z0, z1, z2),
        cx: (x0 + x1 + x2) / 3,
        cy: (y0 + y1 + y2) / 3,
        cz: (z0 + z1 + z2) / 3,
      });
      meshTriangleCount++;
    }
  });

  const buildTimeMs = performance.now() - buildStart;
  const bvhStart = performance.now();

  const rawNodes: BVHBuildResult['rawNodes'] = [];
  const itemCount = itemList.length;

  // Precompute per-item centroids & bounds for 8-bin SAH
  const triCentroids = new Float32Array(itemCount * 3);
  const triBoundsMin = new Float32Array(itemCount * 3);
  const triBoundsMax = new Float32Array(itemCount * 3);

  for (let i = 0; i < itemCount; i++) {
    const it = itemList[i];
    triCentroids[i * 3] = it.cx;
    triCentroids[i * 3 + 1] = it.cy;
    triCentroids[i * 3 + 2] = it.cz;

    triBoundsMin[i * 3] = it.minX;
    triBoundsMin[i * 3 + 1] = it.minY;
    triBoundsMin[i * 3 + 2] = it.minZ;

    triBoundsMax[i * 3] = it.maxX;
    triBoundsMax[i * 3 + 1] = it.maxY;
    triBoundsMax[i * 3 + 2] = it.maxZ;
  }

  function swapTris(a: number, b: number) {
    if (a === b) return;
    const tmp = itemList[a];
    itemList[a] = itemList[b];
    itemList[b] = tmp;

    for (let k = 0; k < 3; k++) {
      const tc = triCentroids[a * 3 + k];
      triCentroids[a * 3 + k] = triCentroids[b * 3 + k];
      triCentroids[b * 3 + k] = tc;

      const tmin = triBoundsMin[a * 3 + k];
      triBoundsMin[a * 3 + k] = triBoundsMin[b * 3 + k];
      triBoundsMin[b * 3 + k] = tmin;

      const tmax = triBoundsMax[a * 3 + k];
      triBoundsMax[a * 3 + k] = triBoundsMax[b * 3 + k];
      triBoundsMax[b * 3 + k] = tmax;
    }
  }

  // Reusable bin arrays for SAH evaluation
  const binCount = new Int32Array(SAH_BINS);
  const binMinX = new Float32Array(SAH_BINS);
  const binMinY = new Float32Array(SAH_BINS);
  const binMinZ = new Float32Array(SAH_BINS);
  const binMaxX = new Float32Array(SAH_BINS);
  const binMaxY = new Float32Array(SAH_BINS);
  const binMaxZ = new Float32Array(SAH_BINS);
  const leftArea = new Float32Array(SAH_BINS - 1);
  const leftCount = new Int32Array(SAH_BINS - 1);
  const rightArea = new Float32Array(SAH_BINS - 1);
  const rightCount = new Int32Array(SAH_BINS - 1);

  let maxDepth = 0;
  let leafNodes = 0;
  let leafTriangleSum = 0;

  function splitBVHNode(start: number, count: number, depth = 0): number {
    if (depth > maxDepth) maxDepth = depth;
    const nodeIndex = rawNodes.length;
    const node = {
      minX: Infinity, minY: Infinity, minZ: Infinity,
      maxX: -Infinity, maxY: -Infinity, maxZ: -Infinity,
      leftChild: 0,
      count: 0,
    };
    rawNodes.push(node);

    let cMinX = Infinity, cMinY = Infinity, cMinZ = Infinity;
    let cMaxX = -Infinity, cMaxY = -Infinity, cMaxZ = -Infinity;

    for (let i = 0; i < count; i++) {
      const idx = (start + i) * 3;
      if (triBoundsMin[idx] < node.minX) node.minX = triBoundsMin[idx];
      if (triBoundsMin[idx + 1] < node.minY) node.minY = triBoundsMin[idx + 1];
      if (triBoundsMin[idx + 2] < node.minZ) node.minZ = triBoundsMin[idx + 2];

      if (triBoundsMax[idx] > node.maxX) node.maxX = triBoundsMax[idx];
      if (triBoundsMax[idx + 1] > node.maxY) node.maxY = triBoundsMax[idx + 1];
      if (triBoundsMax[idx + 2] > node.maxZ) node.maxZ = triBoundsMax[idx + 2];

      const cx = triCentroids[idx];
      const cy = triCentroids[idx + 1];
      const cz = triCentroids[idx + 2];
      if (cx < cMinX) cMinX = cx; if (cx > cMaxX) cMaxX = cx;
      if (cy < cMinY) cMinY = cy; if (cy > cMaxY) cMaxY = cy;
      if (cz < cMinZ) cMinZ = cz; if (cz > cMaxZ) cMaxZ = cz;
    }

    node.minX -= 1e-4; node.minY -= 1e-4; node.minZ -= 1e-4;
    node.maxX += 1e-4; node.maxY += 1e-4; node.maxZ += 1e-4;

    const parentArea = Math.max(1e-7, boxArea(node.minX, node.minY, node.minZ, node.maxX, node.maxY, node.maxZ));

    if (count <= minTrianglesPerNode || depth >= 28) {
      node.leftChild = start;
      node.count = count;
      leafNodes++;
      leafTriangleSum += count;
      return count;
    }

    // 8-bin SAH sweep across all 3 axes
    let bestAxis = -1;
    let bestSplitPos = 0;
    let bestCost = count; // Leaf cost = count * 1.0

    const cMins = [cMinX, cMinY, cMinZ];
    const cMaxs = [cMaxX, cMaxY, cMaxZ];

    for (let axis = 0; axis < 3; axis++) {
      const extent = cMaxs[axis] - cMins[axis];
      if (extent < 1e-6) continue;

      for (let b = 0; b < SAH_BINS; b++) {
        binCount[b] = 0;
        binMinX[b] = Infinity; binMinY[b] = Infinity; binMinZ[b] = Infinity;
        binMaxX[b] = -Infinity; binMaxY[b] = -Infinity; binMaxZ[b] = -Infinity;
      }

      const scale = SAH_BINS / extent;
      for (let i = 0; i < count; i++) {
        const idx = (start + i) * 3;
        const binIdx = Math.min(SAH_BINS - 1, Math.floor((triCentroids[idx + axis] - cMins[axis]) * scale));
        binCount[binIdx]++;
        if (triBoundsMin[idx] < binMinX[binIdx]) binMinX[binIdx] = triBoundsMin[idx];
        if (triBoundsMin[idx + 1] < binMinY[binIdx]) binMinY[binIdx] = triBoundsMin[idx + 1];
        if (triBoundsMin[idx + 2] < binMinZ[binIdx]) binMinZ[binIdx] = triBoundsMin[idx + 2];
        if (triBoundsMax[idx] > binMaxX[binIdx]) binMaxX[binIdx] = triBoundsMax[idx];
        if (triBoundsMax[idx + 1] > binMaxY[binIdx]) binMaxY[binIdx] = triBoundsMax[idx + 1];
        if (triBoundsMax[idx + 2] > binMaxZ[binIdx]) binMaxZ[binIdx] = triBoundsMax[idx + 2];
      }

      // Prefix sweep (left)
      let lMinX = Infinity, lMinY = Infinity, lMinZ = Infinity;
      let lMaxX = -Infinity, lMaxY = -Infinity, lMaxZ = -Infinity;
      let lSum = 0;
      for (let b = 0; b < SAH_BINS - 1; b++) {
        lSum += binCount[b];
        leftCount[b] = lSum;
        if (binCount[b] > 0) {
          if (binMinX[b] < lMinX) lMinX = binMinX[b];
          if (binMinY[b] < lMinY) lMinY = binMinY[b];
          if (binMinZ[b] < lMinZ) lMinZ = binMinZ[b];
          if (binMaxX[b] > lMaxX) lMaxX = binMaxX[b];
          if (binMaxY[b] > lMaxY) lMaxY = binMaxY[b];
          if (binMaxZ[b] > lMaxZ) lMaxZ = binMaxZ[b];
        }
        leftArea[b] = lSum > 0 ? boxArea(lMinX, lMinY, lMinZ, lMaxX, lMaxY, lMaxZ) : 0;
      }

      // Suffix sweep (right)
      let rMinX = Infinity, rMinY = Infinity, rMinZ = Infinity;
      let rMaxX = -Infinity, rMaxY = -Infinity, rMaxZ = -Infinity;
      let rSum = 0;
      for (let b = SAH_BINS - 2; b >= 0; b--) {
        const rb = b + 1;
        rSum += binCount[rb];
        rightCount[b] = rSum;
        if (binCount[rb] > 0) {
          if (binMinX[rb] < rMinX) rMinX = binMinX[rb];
          if (binMinY[rb] < rMinY) rMinY = binMinY[rb];
          if (binMinZ[rb] < rMinZ) rMinZ = binMinZ[rb];
          if (binMaxX[rb] > rMaxX) rMaxX = binMaxX[rb];
          if (binMaxY[rb] > rMaxY) rMaxY = binMaxY[rb];
          if (binMaxZ[rb] > rMaxZ) rMaxZ = binMaxZ[rb];
        }
        rightArea[b] = rSum > 0 ? boxArea(rMinX, rMinY, rMinZ, rMaxX, rMaxY, rMaxZ) : 0;
      }

      for (let b = 0; b < SAH_BINS - 1; b++) {
        if (leftCount[b] === 0 || rightCount[b] === 0) continue;
        const cost = 0.5 + (leftArea[b] * leftCount[b] + rightArea[b] * rightCount[b]) / parentArea;
        if (cost < bestCost) {
          bestCost = cost;
          bestAxis = axis;
          bestSplitPos = cMins[axis] + ((b + 1) / SAH_BINS) * extent;
        }
      }
    }

    if (bestAxis === -1) {
      node.leftChild = start;
      node.count = count;
      leafNodes++;
      leafTriangleSum += count;
      return count;
    }

    let mid = start;
    for (let i = 0; i < count; i++) {
      if (triCentroids[(start + i) * 3 + bestAxis] < bestSplitPos) {
        swapTris(mid, start + i);
        mid++;
      }
    }

    if (mid === start || mid === start + count) {
      node.leftChild = start;
      node.count = count;
      leafNodes++;
      leafTriangleSum += count;
      return count;
    }

    const leftIdx = rawNodes.length;
    node.leftChild = leftIdx;
    const costL = splitBVHNode(start, mid - start, depth + 1);

    const rightIdx = rawNodes.length;
    const costR = splitBVHNode(mid, count - (mid - start), depth + 1);

    node.count = -rightIdx;
    const lNode = rawNodes[leftIdx];
    const rNode = rawNodes[rightIdx];
    const areaL = boxArea(lNode.minX, lNode.minY, lNode.minZ, lNode.maxX, lNode.maxY, lNode.maxZ);
    const areaR = boxArea(rNode.minX, rNode.minY, rNode.minZ, rNode.maxX, rNode.maxY, rNode.maxZ);
    return 0.5 + (areaL * costL + areaR * costR) / parentArea;
  }

  let sahCost = 0;
  if (itemCount > 0) {
    sahCost = splitBVHNode(0, itemCount);
  } else {
    rawNodes.push({
      minX: 0, minY: 0, minZ: 0,
      maxX: 0, maxY: 0, maxZ: 0,
      leftChild: 0, count: 0,
    });
  }

  const bvhTimeMs = performance.now() - bvhStart;

  // Build emissive light list & radiant-flux-weighted CDF AFTER BVH reordering so leaf indices match final itemList!
  const emissiveEntries: { itemIdx: number; area: number; flux: number }[] = [];
  let totalLightArea = 0;
  let totalLightFlux = 0;
  for (let i = 0; i < itemCount; i++) {
    const it = itemList[i];
    const obj = visibleObjects[it.matID];
    const eff = obj ? resolveEffectiveMaterial(obj) : null;
    if (obj && eff && eff.emissionIntensity > 0.001) {
      let area = 0;
      if (it.primType === 0) {
        const i0 = it.a * 3, i1 = it.b * 3, i2 = it.c * 3;
        const e1x = vertList[i1] - vertList[i0], e1y = vertList[i1 + 1] - vertList[i0 + 1], e1z = vertList[i1 + 2] - vertList[i0 + 2];
        const e2x = vertList[i2] - vertList[i0], e2y = vertList[i2 + 1] - vertList[i0 + 1], e2z = vertList[i2 + 2] - vertList[i0 + 2];
        const cx = e1y * e2z - e1z * e2y;
        const cy = e1z * e2x - e1x * e2z;
        const cz = e1x * e2y - e1y * e2x;
        area = 0.5 * Math.hypot(cx, cy, cz);
      } else {
        area = rawPrimitives[it.a]?.area ?? 0;
      }
      if (area > 1e-7) {
        const emCol = hexToLinearRGB(eff.emissionColor || obj.albedo);
        const lum = Math.max(0.001, 0.2126 * emCol[0] + 0.7152 * emCol[1] + 0.0722 * emCol[2]);
        const exitance = lum * eff.emissionIntensity * (eff.focusPower + 1.0);
        const flux = area * exitance;
        emissiveEntries.push({ itemIdx: i, area, flux });
        totalLightArea += area;
        totalLightFlux += flux;
      }
    }
  }

  const lightCount = emissiveEntries.length;
  const lights = new Float32Array(Math.max(1, lightCount) * 4);
  let accumFlux = 0;
  for (let i = 0; i < lightCount; i++) {
    const entry = emissiveEntries[i];
    accumFlux += entry.flux;
    const prob = totalLightFlux > 0 ? entry.flux / totalLightFlux : entry.area / Math.max(1e-7, totalLightArea);
    const cdf = totalLightFlux > 0 ? accumFlux / totalLightFlux : 1.0;
    const pdfArea = prob / Math.max(1e-7, entry.area);
    lights[i * 4 + 0] = entry.itemIdx;
    lights[i * 4 + 1] = entry.area;
    lights[i * 4 + 2] = cdf;
    lights[i * 4 + 3] = pdfArea;
  }

  const vCount = Math.max(1, vertList.length / 3);
  const vertices = new Float32Array(vCount * 4);
  const normals = new Float32Array(vCount * 4);
  const uvs = new Float32Array(vCount * 4);
  const tangents = new Float32Array(vCount * 4);
  const rawVertices = new Float32Array(vertList);

  for (let i = 0; i < vertList.length / 3; i++) {
    vertices[i * 4 + 0] = vertList[i * 3 + 0];
    vertices[i * 4 + 1] = vertList[i * 3 + 1];
    vertices[i * 4 + 2] = vertList[i * 3 + 2];

    normals[i * 4 + 0] = normList[i * 3 + 0];
    normals[i * 4 + 1] = normList[i * 3 + 1];
    normals[i * 4 + 2] = normList[i * 3 + 2];

    uvs[i * 4 + 0] = uvList[i * 2 + 0];
    uvs[i * 4 + 1] = uvList[i * 2 + 1];

    tangents[i * 4 + 0] = tanList[i * 4 + 0];
    tangents[i * 4 + 1] = tanList[i * 4 + 1];
    tangents[i * 4 + 2] = tanList[i * 4 + 2];
    tangents[i * 4 + 3] = tanList[i * 4 + 3];
  }

  const triangles = new Int32Array(Math.max(1, itemCount) * 4);
  const rawTriangles = new Int32Array(Math.max(1, itemCount) * 4);
  for (let i = 0; i < itemCount; i++) {
    const it = itemList[i];
    const isTransBit = visibleObjects[it.matID]?.transmissive ? 1 : 0;
    triangles[i * 4 + 0] = it.a;
    triangles[i * 4 + 1] = it.b;
    triangles[i * 4 + 2] = it.c;
    triangles[i * 4 + 3] =
      (it.matID & 0xffff) |
      ((it.flags & 0x1) << 16) |
      ((it.primType & 0x7) << 17) |
      (isTransBit << 20);

    rawTriangles[i * 4 + 0] = it.a;
    rawTriangles[i * 4 + 1] = it.b;
    rawTriangles[i * 4 + 2] = it.c;
    rawTriangles[i * 4 + 3] = triangles[i * 4 + 3];
  }

  // Pack 9 RGBA32F texels (36 floats) per procedural primitive
  const primitives = new Float32Array(Math.max(1, rawPrimitives.length) * 36);
  for (let i = 0; i < rawPrimitives.length; i++) {
    const p = rawPrimitives[i];
    const base = i * 36;
    primitives.set(p.worldMat, base + 0);
    primitives.set(p.invMat, base + 16);
    primitives[base + 32] = p.majorR;
    primitives[base + 33] = p.minorR;
    primitives[base + 34] = p.area;
    primitives[base + 35] = p.primType;
  }

  const nodeFloats = new Float32Array(rawNodes.length * 8);
  for (let i = 0; i < rawNodes.length; i++) {
    const n = rawNodes[i];
    const base = i * 8;
    nodeFloats[base + 0] = n.minX;
    nodeFloats[base + 1] = n.minY;
    nodeFloats[base + 2] = n.minZ;
    nodeFloats[base + 3] = n.leftChild;

    nodeFloats[base + 4] = n.maxX;
    nodeFloats[base + 5] = n.maxY;
    nodeFloats[base + 6] = n.maxZ;
    nodeFloats[base + 7] = n.count;
  }

  const itemBounds = new Float32Array(Math.max(1, itemCount) * 6);
  const objectItemIndices: number[][] = Array.from({ length: visibleObjects.length }, () => []);
  for (let i = 0; i < itemCount; i++) {
    const it = itemList[i];
    const bBase = i * 6;
    itemBounds[bBase + 0] = it.minX;
    itemBounds[bBase + 1] = it.minY;
    itemBounds[bBase + 2] = it.minZ;
    itemBounds[bBase + 3] = it.maxX;
    itemBounds[bBase + 4] = it.maxY;
    itemBounds[bBase + 5] = it.maxZ;
    if (objectItemIndices[it.matID]) {
      objectItemIndices[it.matID].push(i);
    }
  }

  const nodeParents = new Int32Array(rawNodes.length);
  nodeParents.fill(-1);
  const itemLeafNode = new Int32Array(Math.max(1, itemCount));
  itemLeafNode.fill(-1);
  for (let ni = 0; ni < rawNodes.length; ni++) {
    const n = rawNodes[ni];
    if (n.count < 0) {
      nodeParents[n.leftChild] = ni;
      nodeParents[-n.count] = ni;
    } else if (n.count > 0) {
      for (let k = 0; k < n.count; k++) {
        itemLeafNode[n.leftChild + k] = ni;
      }
    }
  }

  return {
    vertices,
    normals,
    uvs,
    tangents,
    triangles,
    primitives,
    materials: packMaterialBuffer(objects),
    nodes: nodeFloats,
    lights,
    lightCount,
    totalLightArea,
    totalLightFlux,
    rawVertices,
    rawTriangles,
    rawPrimitives,
    rawNodes,
    itemBounds,
    nodeParents,
    itemLeafNode,
    objectItemIndices,
    meshObjectRanges,
    objectIndexByMaterial,
    vertexCount: vertList.length / 3,
    triangleCount: meshTriangleCount,
    primitiveCount: rawPrimitives.length,
    nodeCount: rawNodes.length,
    maxDepth,
    avgLeafTriangles: leafNodes > 0 ? leafTriangleSum / leafNodes : 0,
    sahCost,
    buildTimeMs,
    bvhTimeMs,
  };
}

export function updateObjectTransformInBVH(
  bvh: BVHBuildResult,
  objects: SceneObject[],
  targetObjectId: string
): { kind: 'primitive' | 'mesh'; lightsUpdated: boolean } | null {
  const matID = bvh.objectIndexByMaterial.indexOf(targetObjectId);
  if (matID < 0) return null;

  const obj = objects.find((o) => o.id === targetObjectId);
  if (!obj || !obj.visible) return null;

  const itemIndices = bvh.objectItemIndices[matID];
  if (!itemIndices || itemIndices.length === 0) return null;

  const rot = eulerToMatrix(obj.rotation[0], obj.rotation[1], obj.rotation[2]);
  const [px, py, pz] = obj.position;
  const [sx, sy, sz] = obj.scale;
  const procType = PROCEDURAL_PRIM_TYPES[obj.meshType];
  let kind: 'primitive' | 'mesh';

  if (procType !== undefined) {
    kind = 'primitive';
    const itemIdx = itemIndices[0];
    const primIdx = bvh.rawTriangles[itemIdx * 4 + 0];
    const prim = bvh.rawPrimitives[primIdx];
    if (!prim || prim.primType !== procType) return null;

    const minorR =
      procType === 5
        ? Math.max(0.04, Math.min(0.45, obj.toroidTubeRatio ?? 0.15))
        : 0.5;
    const majorR = procType === 5 ? 0.5 - minorR : 0.5;
    const { worldMat, invMat } = buildPrimitiveMatrices(rot, px, py, pz, sx, sy, sz);
    const area = estimatePrimitiveArea(procType, sx, sy, sz, majorR, minorR);

    prim.worldMat = worldMat;
    prim.invMat = invMat;
    prim.majorR = majorR;
    prim.minorR = minorR;
    prim.area = area;

    const pBase = primIdx * 36;
    bvh.primitives.set(worldMat, pBase + 0);
    bvh.primitives.set(invMat, pBase + 16);
    bvh.primitives[pBase + 32] = majorR;
    bvh.primitives[pBase + 33] = minorR;
    bvh.primitives[pBase + 34] = area;

    let hx = 0.5, hy = 0.5, hz = 0.5;
    if (procType === 3) {
      hy = 0.002;
    } else if (procType === 5) {
      hx = majorR + minorR;
      hz = majorR + minorR;
      hy = minorR;
    }

    const halfX =
      Math.abs(worldMat[0]) * hx + Math.abs(worldMat[4]) * hy + Math.abs(worldMat[8]) * hz;
    const halfY =
      Math.abs(worldMat[1]) * hx + Math.abs(worldMat[5]) * hy + Math.abs(worldMat[9]) * hz;
    const halfZ =
      Math.abs(worldMat[2]) * hx + Math.abs(worldMat[6]) * hy + Math.abs(worldMat[10]) * hz;

    const bBase = itemIdx * 6;
    bvh.itemBounds[bBase + 0] = px - halfX;
    bvh.itemBounds[bBase + 1] = py - halfY;
    bvh.itemBounds[bBase + 2] = pz - halfZ;
    bvh.itemBounds[bBase + 3] = px + halfX;
    bvh.itemBounds[bBase + 4] = py + halfY;
    bvh.itemBounds[bBase + 5] = pz + halfZ;
  } else {
    kind = 'mesh';
    const range = bvh.meshObjectRanges[targetObjectId];
    if (!range) return null;

    const { vStart, vCount, mesh } = range;
    const isx = Math.abs(sx) > 1e-6 ? 1 / sx : 1;
    const isy = Math.abs(sy) > 1e-6 ? 1 / sy : 1;
    const isz = Math.abs(sz) > 1e-6 ? 1 / sz : 1;
    const sourceNormals = obj.smoothNormals
      ? getCachedSmoothNormals(mesh, obj.smoothAngle)
      : mesh.normals;

    for (let i = 0; i < vCount; i++) {
      const vi = vStart + i;
      const lx = mesh.vertices[i * 3] * sx;
      const ly = mesh.vertices[i * 3 + 1] * sy;
      const lz = mesh.vertices[i * 3 + 2] * sz;

      const wx = rot[0] * lx + rot[1] * ly + rot[2] * lz + px;
      const wy = rot[3] * lx + rot[4] * ly + rot[5] * lz + py;
      const wz = rot[6] * lx + rot[7] * ly + rot[8] * lz + pz;

      bvh.rawVertices[vi * 3 + 0] = wx;
      bvh.rawVertices[vi * 3 + 1] = wy;
      bvh.rawVertices[vi * 3 + 2] = wz;
      bvh.vertices[vi * 4 + 0] = wx;
      bvh.vertices[vi * 4 + 1] = wy;
      bvh.vertices[vi * 4 + 2] = wz;

      const lnx = sourceNormals[i * 3] * isx;
      const lny = sourceNormals[i * 3 + 1] * isy;
      const lnz = sourceNormals[i * 3 + 2] * isz;
      const wnx = rot[0] * lnx + rot[1] * lny + rot[2] * lnz;
      const wny = rot[3] * lnx + rot[4] * lny + rot[5] * lnz;
      const wnz = rot[6] * lnx + rot[7] * lny + rot[8] * lnz;
      const nLen = Math.hypot(wnx, wny, wnz) || 1;
      bvh.normals[vi * 4 + 0] = wnx / nLen;
      bvh.normals[vi * 4 + 1] = wny / nLen;
      bvh.normals[vi * 4 + 2] = wnz / nLen;

      const ltx = mesh.tangents[i * 4] * sx;
      const lty = mesh.tangents[i * 4 + 1] * sy;
      const ltz = mesh.tangents[i * 4 + 2] * sz;
      const wtx = rot[0] * ltx + rot[1] * lty + rot[2] * ltz;
      const wty = rot[3] * ltx + rot[4] * lty + rot[5] * ltz;
      const wtz = rot[6] * ltx + rot[7] * lty + rot[8] * ltz;
      const tLen = Math.hypot(wtx, wty, wtz) || 1;
      bvh.tangents[vi * 4 + 0] = wtx / tLen;
      bvh.tangents[vi * 4 + 1] = wty / tLen;
      bvh.tangents[vi * 4 + 2] = wtz / tLen;
    }

    const rv = bvh.rawVertices;
    const rt = bvh.rawTriangles;
    for (let k = 0; k < itemIndices.length; k++) {
      const itemIdx = itemIndices[k];
      const i0 = rt[itemIdx * 4 + 0] * 3;
      const i1 = rt[itemIdx * 4 + 1] * 3;
      const i2 = rt[itemIdx * 4 + 2] * 3;

      const x0 = rv[i0], y0 = rv[i0 + 1], z0 = rv[i0 + 2];
      const x1 = rv[i1], y1 = rv[i1 + 1], z1 = rv[i1 + 2];
      const x2 = rv[i2], y2 = rv[i2 + 1], z2 = rv[i2 + 2];

      const bBase = itemIdx * 6;
      bvh.itemBounds[bBase + 0] = Math.min(x0, x1, x2);
      bvh.itemBounds[bBase + 1] = Math.min(y0, y1, y2);
      bvh.itemBounds[bBase + 2] = Math.min(z0, z1, z2);
      bvh.itemBounds[bBase + 3] = Math.max(x0, x1, x2);
      bvh.itemBounds[bBase + 4] = Math.max(y0, y1, y2);
      bvh.itemBounds[bBase + 5] = Math.max(z0, z1, z2);
    }
  }

  // Refit touched leaf nodes and walk ancestor internal nodes bottom-up in descending index order
  const touchedLeaves = new Set<number>();
  const dirtyAncestors = new Set<number>();

  for (let k = 0; k < itemIndices.length; k++) {
    const leafIdx = bvh.itemLeafNode[itemIndices[k]];
    if (leafIdx >= 0) touchedLeaves.add(leafIdx);
  }

  touchedLeaves.forEach((leafIdx) => {
    const node = bvh.rawNodes[leafIdx];
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < node.count; i++) {
      const bBase = (node.leftChild + i) * 6;
      if (bvh.itemBounds[bBase + 0] < minX) minX = bvh.itemBounds[bBase + 0];
      if (bvh.itemBounds[bBase + 1] < minY) minY = bvh.itemBounds[bBase + 1];
      if (bvh.itemBounds[bBase + 2] < minZ) minZ = bvh.itemBounds[bBase + 2];
      if (bvh.itemBounds[bBase + 3] > maxX) maxX = bvh.itemBounds[bBase + 3];
      if (bvh.itemBounds[bBase + 4] > maxY) maxY = bvh.itemBounds[bBase + 4];
      if (bvh.itemBounds[bBase + 5] > maxZ) maxZ = bvh.itemBounds[bBase + 5];
    }
    node.minX = minX - 1e-4;
    node.minY = minY - 1e-4;
    node.minZ = minZ - 1e-4;
    node.maxX = maxX + 1e-4;
    node.maxY = maxY + 1e-4;
    node.maxZ = maxZ + 1e-4;

    const nBase = leafIdx * 8;
    bvh.nodes[nBase + 0] = node.minX;
    bvh.nodes[nBase + 1] = node.minY;
    bvh.nodes[nBase + 2] = node.minZ;
    bvh.nodes[nBase + 4] = node.maxX;
    bvh.nodes[nBase + 5] = node.maxY;
    bvh.nodes[nBase + 6] = node.maxZ;

    let p = bvh.nodeParents[leafIdx];
    while (p >= 0 && !dirtyAncestors.has(p)) {
      dirtyAncestors.add(p);
      p = bvh.nodeParents[p];
    }
  });

  if (dirtyAncestors.size > 0) {
    const sortedAncestors = Array.from(dirtyAncestors).sort((a, b) => b - a);
    for (let i = 0; i < sortedAncestors.length; i++) {
      const ni = sortedAncestors[i];
      const node = bvh.rawNodes[ni];
      if (node.count >= 0) continue;
      const l = bvh.rawNodes[node.leftChild];
      const r = bvh.rawNodes[-node.count];
      node.minX = Math.min(l.minX, r.minX);
      node.minY = Math.min(l.minY, r.minY);
      node.minZ = Math.min(l.minZ, r.minZ);
      node.maxX = Math.max(l.maxX, r.maxX);
      node.maxY = Math.max(l.maxY, r.maxY);
      node.maxZ = Math.max(l.maxZ, r.maxZ);

      const nBase = ni * 8;
      bvh.nodes[nBase + 0] = node.minX;
      bvh.nodes[nBase + 1] = node.minY;
      bvh.nodes[nBase + 2] = node.minZ;
      bvh.nodes[nBase + 4] = node.maxX;
      bvh.nodes[nBase + 5] = node.maxY;
      bvh.nodes[nBase + 6] = node.maxZ;
    }
  }

  bvh.materials = packMaterialBuffer(objects);

  const eff = resolveEffectiveMaterial(obj);
  let lightsUpdated = false;
  if (eff.emissionIntensity > 0.001) {
    const lightsInfo = rebuildLightsFromBVH(bvh, objects);
    bvh.lights = lightsInfo.lights;
    bvh.lightCount = lightsInfo.lightCount;
    bvh.totalLightArea = lightsInfo.totalLightArea;
    bvh.totalLightFlux = lightsInfo.totalLightFlux;
    lightsUpdated = true;
  }

  return { kind, lightsUpdated };
}

export function rebuildLightsFromBVH(
  bvh: BVHBuildResult,
  objects: SceneObject[]
): { lights: Float32Array; lightCount: number; totalLightArea: number; totalLightFlux: number } {
  const visibleObjects = objects.filter((o) => o.visible);
  const itemCount = bvh.triangleCount + bvh.primitiveCount;
  const emissiveEntries: { itemIdx: number; area: number; flux: number }[] = [];
  let totalLightArea = 0;
  let totalLightFlux = 0;

  for (let i = 0; i < itemCount; i++) {
    const a = bvh.rawTriangles[i * 4 + 0];
    const b = bvh.rawTriangles[i * 4 + 1];
    const c = bvh.rawTriangles[i * 4 + 2];
    const packed = bvh.rawTriangles[i * 4 + 3];
    const matID = packed & 0xffff;
    const primType = (packed >> 17) & 0x7;
    const obj = visibleObjects[matID];
    const eff = obj ? resolveEffectiveMaterial(obj) : null;
    if (obj && eff && eff.emissionIntensity > 0.001) {
      let area = 0;
      if (primType === 0) {
        const i0 = a * 3, i1 = b * 3, i2 = c * 3;
        const e1x = bvh.rawVertices[i1] - bvh.rawVertices[i0];
        const e1y = bvh.rawVertices[i1 + 1] - bvh.rawVertices[i0 + 1];
        const e1z = bvh.rawVertices[i1 + 2] - bvh.rawVertices[i0 + 2];
        const e2x = bvh.rawVertices[i2] - bvh.rawVertices[i0];
        const e2y = bvh.rawVertices[i2 + 1] - bvh.rawVertices[i0 + 1];
        const e2z = bvh.rawVertices[i2 + 2] - bvh.rawVertices[i0 + 2];
        const cx = e1y * e2z - e1z * e2y;
        const cy = e1z * e2x - e1x * e2z;
        const cz = e1x * e2y - e1y * e2x;
        area = 0.5 * Math.hypot(cx, cy, cz);
      } else {
        area = bvh.rawPrimitives[a]?.area ?? 0;
      }
      if (area > 1e-7) {
        const emCol = hexToLinearRGB(eff.emissionColor || obj.albedo);
        const lum = Math.max(0.001, 0.2126 * emCol[0] + 0.7152 * emCol[1] + 0.0722 * emCol[2]);
        const flux = area * lum * eff.emissionIntensity * (eff.focusPower + 1.0);
        emissiveEntries.push({ itemIdx: i, area, flux });
        totalLightArea += area;
        totalLightFlux += flux;
      }
    }
  }

  const lightCount = emissiveEntries.length;
  const lights = new Float32Array(Math.max(1, lightCount) * 4);
  let accumFlux = 0;
  for (let i = 0; i < lightCount; i++) {
    const entry = emissiveEntries[i];
    accumFlux += entry.flux;
    const prob = totalLightFlux > 0 ? entry.flux / totalLightFlux : entry.area / Math.max(1e-7, totalLightArea);
    const cdf = totalLightFlux > 0 ? accumFlux / totalLightFlux : 1.0;
    const pdfArea = prob / Math.max(1e-7, entry.area);
    lights[i * 4 + 0] = entry.itemIdx;
    lights[i * 4 + 1] = entry.area;
    lights[i * 4 + 2] = cdf;
    lights[i * 4 + 3] = pdfArea;
  }

  return { lights, lightCount, totalLightArea, totalLightFlux };
}

export interface CPURayHit {
  distance: number;
  materialID: number;
  objectId: string | null;
}

function intersectProceduralCPU(
  prim: RawPrimitive,
  ox: number, oy: number, oz: number,
  dx: number, dy: number, dz: number
): number {
  const m = prim.invMat;
  const loX = m[0] * ox + m[4] * oy + m[8] * oz + m[12];
  const loY = m[1] * ox + m[5] * oy + m[9] * oz + m[13];
  const loZ = m[2] * ox + m[6] * oy + m[10] * oz + m[14];

  const ldX = m[0] * dx + m[4] * dy + m[8] * dz;
  const ldY = m[1] * dx + m[5] * dy + m[9] * dz;
  const ldZ = m[2] * dx + m[6] * dy + m[10] * dz;

  const dirLen = Math.hypot(ldX, ldY, ldZ);
  if (dirLen < 1e-8) return 1e20;
  const ux = ldX / dirLen, uy = ldY / dirLen, uz = ldZ / dirLen;

  switch (prim.primType) {
    case 1: {
      // Sphere (r = 0.5)
      const b = loX * ux + loY * uy + loZ * uz;
      const c = loX * loX + loY * loY + loZ * loZ - 0.25;
      const disc = b * b - c;
      if (disc < 0) return 1e20;
      const s = Math.sqrt(disc);
      const t0 = -b - s;
      const t1 = -b + s;
      const tLocal = t0 > 1e-4 ? t0 : t1 > 1e-4 ? t1 : -1;
      return tLocal > 0 ? tLocal / dirLen : 1e20;
    }
    case 2: {
      // Box [-0.5, 0.5]^3
      const ix = Math.abs(ux) > 1e-8 ? 1 / ux : 1e12;
      const iy = Math.abs(uy) > 1e-8 ? 1 / uy : 1e12;
      const iz = Math.abs(uz) > 1e-8 ? 1 / uz : 1e12;
      const t0x = (-0.5 - loX) * ix, t1x = (0.5 - loX) * ix;
      const t0y = (-0.5 - loY) * iy, t1y = (0.5 - loY) * iy;
      const t0z = (-0.5 - loZ) * iz, t1z = (0.5 - loZ) * iz;
      const tNear = Math.max(Math.min(t0x, t1x), Math.min(t0y, t1y), Math.min(t0z, t1z));
      const tFar = Math.min(Math.max(t0x, t1x), Math.max(t0y, t1y), Math.max(t0z, t1z));
      if (tNear > tFar || tFar <= 1e-4) return 1e20;
      const tLocal = tNear > 1e-4 ? tNear : tFar;
      return tLocal / dirLen;
    }
    case 3: {
      // Plane (y = 0, |x| <= 0.5, |z| <= 0.5)
      if (Math.abs(uy) < 1e-7) return 1e20;
      const tLocal = -loY / uy;
      if (tLocal <= 1e-4) return 1e20;
      const hx = loX + tLocal * ux;
      const hz = loZ + tLocal * uz;
      if (Math.abs(hx) > 0.5 || Math.abs(hz) > 0.5) return 1e20;
      return tLocal / dirLen;
    }
    case 4: {
      // Cylinder (r = 0.5, y in [-0.5, 0.5])
      let best = 1e20;
      const a = ux * ux + uz * uz;
      if (a > 1e-8) {
        const b = loX * ux + loZ * uz;
        const c = loX * loX + loZ * loZ - 0.25;
        const disc = b * b - a * c;
        if (disc >= 0) {
          const s = Math.sqrt(disc);
          for (const t of [(-b - s) / a, (-b + s) / a]) {
            if (t > 1e-4 && t < best) {
              const y = loY + t * uy;
              if (Math.abs(y) <= 0.5) best = t;
            }
          }
        }
      }
      if (Math.abs(uy) > 1e-7) {
        for (const capY of [0.5, -0.5]) {
          const t = (capY - loY) / uy;
          if (t > 1e-4 && t < best) {
            const hx = loX + t * ux;
            const hz = loZ + t * uz;
            if (hx * hx + hz * hz <= 0.25) best = t;
          }
        }
      }
      return best < 1e19 ? best / dirLen : 1e20;
    }
    case 5: {
      // Toroid: SDF sphere-tracing inside tight AABB
      const R = prim.majorR;
      const r = prim.minorR;
      const bXZ = R + r + 0.002;
      const bY = r + 0.002;
      const ix = Math.abs(ux) > 1e-8 ? 1 / ux : 1e12;
      const iy = Math.abs(uy) > 1e-8 ? 1 / uy : 1e12;
      const iz = Math.abs(uz) > 1e-8 ? 1 / uz : 1e12;
      const t0x = (-bXZ - loX) * ix, t1x = (bXZ - loX) * ix;
      const t0y = (-bY - loY) * iy, t1y = (bY - loY) * iy;
      const t0z = (-bXZ - loZ) * iz, t1z = (bXZ - loZ) * iz;
      const tNear = Math.max(Math.min(t0x, t1x), Math.min(t0y, t1y), Math.min(t0z, t1z));
      const tFar = Math.min(Math.max(t0x, t1x), Math.max(t0y, t1y), Math.max(t0z, t1z));
      if (tNear > tFar || tFar <= 1e-4) return 1e20;
      let t = Math.max(1e-4, tNear);
      for (let step = 0; step < 64; step++) {
        const px = loX + t * ux;
        const py = loY + t * uy;
        const pz = loZ + t * uz;
        const qx = Math.hypot(px, pz) - R;
        const dist = Math.hypot(qx, py) - r;
        if (Math.abs(dist) < 1e-4) return t / dirLen;
        t += Math.max(1e-4, Math.abs(dist));
        if (t > tFar + 0.001) break;
      }
      return 1e20;
    }
    default:
      return 1e20;
  }
}

export function castRayCPU(
  bvh: BVHBuildResult,
  origin: [number, number, number],
  dir: [number, number, number]
): CPURayHit {
  let bestDist = 1e20;
  let bestMat = -1;

  if ((bvh.triangleCount === 0 && bvh.primitiveCount === 0) || bvh.rawNodes.length === 0) {
    return { distance: bestDist, materialID: -1, objectId: null };
  }

  const [ox, oy, oz] = origin;
  const [dx, dy, dz] = dir;
  const invX = 1.0 / (dx + 1e-9);
  const invY = 1.0 / (dy + 1e-9);
  const invZ = 1.0 / (dz + 1e-9);

  function intersectAABB(n: BVHBuildResult['rawNodes'][number]): number {
    const t0x = (n.minX - ox) * invX;
    const t1x = (n.maxX - ox) * invX;
    const t0y = (n.minY - oy) * invY;
    const t1y = (n.maxY - oy) * invY;
    const t0z = (n.minZ - oz) * invZ;
    const t1z = (n.maxZ - oz) * invZ;

    const tMin = Math.max(Math.min(t0x, t1x), Math.min(t0y, t1y), Math.min(t0z, t1z));
    const tMax = Math.min(Math.max(t0x, t1x), Math.max(t0y, t1y), Math.max(t0z, t1z));
    return tMax >= tMin && tMax > 0 ? tMin : 1e20;
  }

  const stack: number[] = [0];
  const v = bvh.rawVertices;
  const tris = bvh.rawTriangles;

  while (stack.length > 0) {
    const nodeIdx = stack.pop()!;
    const node = bvh.rawNodes[nodeIdx];
    if (intersectAABB(node) >= bestDist) continue;

    if (node.count > 0) {
      for (let i = 0; i < node.count; i++) {
        const triBase = (node.leftChild + i) * 4;
        const packed = tris[triBase + 3];
        const primType = (packed >> 17) & 0x7;
        const matID = packed & 0xffff;

        if (primType > 0) {
          const prim = bvh.rawPrimitives[tris[triBase]];
          if (!prim) continue;
          const t = intersectProceduralCPU(prim, ox, oy, oz, dx, dy, dz);
          if (t > 1e-4 && t < bestDist) {
            bestDist = t;
            bestMat = matID;
          }
          continue;
        }

        const i0 = tris[triBase] * 3;
        const i1 = tris[triBase + 1] * 3;
        const i2 = tris[triBase + 2] * 3;

        const v0x = v[i0], v0y = v[i0 + 1], v0z = v[i0 + 2];
        const e1x = v[i1] - v0x, e1y = v[i1 + 1] - v0y, e1z = v[i1 + 2] - v0z;
        const e2x = v[i2] - v0x, e2y = v[i2 + 1] - v0y, e2z = v[i2 + 2] - v0z;

        const hx = dy * e2z - dz * e2y;
        const hy = dz * e2x - dx * e2z;
        const hz = dx * e2y - dy * e2x;
        const a = e1x * hx + e1y * hy + e1z * hz;
        if (a > -1e-7 && a < 1e-7) continue;

        const f = 1.0 / a;
        const sx = ox - v0x, sy = oy - v0y, sz = oz - v0z;
        const u_ = f * (sx * hx + sy * hy + sz * hz);
        if (u_ < 0 || u_ > 1) continue;

        const qx = sy * e1z - sz * e1y;
        const qy = sz * e1x - sx * e1z;
        const qz = sx * e1y - sy * e1x;
        const v_ = f * (dx * qx + dy * qy + dz * qz);
        if (v_ < 0 || u_ + v_ > 1) continue;

        const t = f * (e2x * qx + e2y * qy + e2z * qz);
        if (t > 1e-4 && t < bestDist) {
          bestDist = t;
          bestMat = matID;
        }
      }
    } else {
      const leftIdx = node.leftChild;
      const rightIdx = -node.count;
      const dL = intersectAABB(bvh.rawNodes[leftIdx]);
      const dR = intersectAABB(bvh.rawNodes[rightIdx]);
      if (dL > dR) {
        if (dL < bestDist) stack.push(leftIdx);
        if (dR < bestDist) stack.push(rightIdx);
      } else {
        if (dR < bestDist) stack.push(rightIdx);
        if (dL < bestDist) stack.push(leftIdx);
      }
    }
  }

  return {
    distance: bestDist,
    materialID: bestMat,
    objectId: bestMat >= 0 ? (bvh.objectIndexByMaterial[bestMat] ?? null) : null,
  };
}
