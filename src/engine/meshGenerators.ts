import { MeshData } from './types';

function computeTangents(
  vertices: Float32Array,
  normals: Float32Array,
  uvs: Float32Array,
  indices: Uint32Array
): Float32Array {
  const vCount = vertices.length / 3;
  const tan1 = new Float32Array(vCount * 3);
  const tan2 = new Float32Array(vCount * 3);
  const tangents = new Float32Array(vCount * 4);

  for (let i = 0; i < indices.length; i += 3) {
    const i1 = indices[i];
    const i2 = indices[i + 1];
    const i3 = indices[i + 2];

    const x1 = vertices[i2 * 3] - vertices[i1 * 3];
    const y1 = vertices[i2 * 3 + 1] - vertices[i1 * 3 + 1];
    const z1 = vertices[i2 * 3 + 2] - vertices[i1 * 3 + 2];

    const x2 = vertices[i3 * 3] - vertices[i1 * 3];
    const y2 = vertices[i3 * 3 + 1] - vertices[i1 * 3 + 1];
    const z2 = vertices[i3 * 3 + 2] - vertices[i1 * 3 + 2];

    const s1 = uvs[i2 * 2] - uvs[i1 * 2];
    const t1 = uvs[i2 * 2 + 1] - uvs[i1 * 2 + 1];

    const s2 = uvs[i3 * 2] - uvs[i1 * 2];
    const t2 = uvs[i3 * 2 + 1] - uvs[i1 * 2 + 1];

    const denom = s1 * t2 - s2 * t1;
    const r = Math.abs(denom) > 1e-8 ? 1.0 / denom : 0.0;

    const sx = (t2 * x1 - t1 * x2) * r;
    const sy = (t2 * y1 - t1 * y2) * r;
    const sz = (t2 * z1 - t1 * z2) * r;

    const tx = (s1 * x2 - s2 * x1) * r;
    const ty = (s1 * y2 - s2 * y1) * r;
    const tz = (s1 * z2 - s2 * z1) * r;

    for (const idx of [i1, i2, i3]) {
      tan1[idx * 3] += sx;
      tan1[idx * 3 + 1] += sy;
      tan1[idx * 3 + 2] += sz;

      tan2[idx * 3] += tx;
      tan2[idx * 3 + 1] += ty;
      tan2[idx * 3 + 2] += tz;
    }
  }

  for (let i = 0; i < vCount; i++) {
    const nx = normals[i * 3];
    const ny = normals[i * 3 + 1];
    const nz = normals[i * 3 + 2];

    let tx = tan1[i * 3];
    let ty = tan1[i * 3 + 1];
    let tz = tan1[i * 3 + 2];

    // Gram-Schmidt orthogonalize
    const dotNT = nx * tx + ny * ty + nz * tz;
    tx -= nx * dotNT;
    ty -= ny * dotNT;
    tz -= nz * dotNT;

    let len = Math.hypot(tx, ty, tz);
    if (len < 1e-6) {
      // Fallback tangent
      if (Math.abs(nx) < 0.9) {
        tx = 0; ty = -nz; tz = ny;
      } else {
        tx = -nz; ty = 0; tz = nx;
      }
      len = Math.hypot(tx, ty, tz) || 1;
    }

    tx /= len;
    ty /= len;
    tz /= len;

    const cx = ny * tz - nz * ty;
    const cy = nz * tx - nx * tz;
    const cz = nx * ty - ny * tx;

    const w =
      cx * tan2[i * 3] + cy * tan2[i * 3 + 1] + cz * tan2[i * 3 + 2] < 0.0
        ? -1.0
        : 1.0;

    tangents[i * 4] = tx;
    tangents[i * 4 + 1] = ty;
    tangents[i * 4 + 2] = tz;
    tangents[i * 4 + 3] = w;
  }

  return tangents;
}

export function createBoxMesh(): MeshData {
  // Unit cube centered at origin [-0.5, 0.5]^3 with outward-facing CCW/left-handed normals
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  const faces: {
    normal: [number, number, number];
    corners: [number, number, number][];
  }[] = [
    // Front (+Z)
    {
      normal: [0, 0, 1],
      corners: [
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
      ],
    },
    // Back (-Z)
    {
      normal: [0, 0, -1],
      corners: [
        [0.5, -0.5, -0.5],
        [-0.5, -0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [0.5, 0.5, -0.5],
      ],
    },
    // Right (+X)
    {
      normal: [1, 0, 0],
      corners: [
        [0.5, -0.5, 0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [0.5, 0.5, 0.5],
      ],
    },
    // Left (-X)
    {
      normal: [-1, 0, 0],
      corners: [
        [-0.5, -0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [-0.5, 0.5, 0.5],
        [-0.5, 0.5, -0.5],
      ],
    },
    // Top (+Y)
    {
      normal: [0, 1, 0],
      corners: [
        [-0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
      ],
    },
    // Bottom (-Y)
    {
      normal: [0, -1, 0],
      corners: [
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, -0.5, 0.5],
        [-0.5, -0.5, 0.5],
      ],
    },
  ];

  const faceUVs: [number, number][] = [
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1],
  ];

  faces.forEach((face, fIdx) => {
    const base = fIdx * 4;
    for (let i = 0; i < 4; i++) {
      positions.push(...face.corners[i]);
      normals.push(...face.normal);
      uvs.push(...faceUVs[i]);
    }
    indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
  });

  const vArr = new Float32Array(positions);
  const nArr = new Float32Array(normals);
  const uvArr = new Float32Array(uvs);
  const iArr = new Uint32Array(indices);
  return {
    name: 'Box',
    vertices: vArr,
    normals: nArr,
    uvs: uvArr,
    tangents: computeTangents(vArr, nArr, uvArr, iArr),
    indices: iArr,
  };
}

export function createPlaneMesh(): MeshData {
  // Double-sided or front-facing (+Y) 1x1 plane on XZ plane
  const vArr = new Float32Array([
    -0.5, 0, -0.5,
     0.5, 0, -0.5,
     0.5, 0,  0.5,
    -0.5, 0,  0.5,
  ]);
  const nArr = new Float32Array([
    0, 1, 0,
    0, 1, 0,
    0, 1, 0,
    0, 1, 0,
  ]);
  const uvArr = new Float32Array([
    0, 0,
    1, 0,
    1, 1,
    0, 1,
  ]);
  const iArr = new Uint32Array([0, 2, 1, 0, 3, 2]);
  return {
    name: 'Plane',
    vertices: vArr,
    normals: nArr,
    uvs: uvArr,
    tangents: computeTangents(vArr, nArr, uvArr, iArr),
    indices: iArr,
  };
}

export function createSphereMesh(latSeg = 24, lonSeg = 36): MeshData {
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let lat = 0; lat <= latSeg; lat++) {
    const theta = (lat * Math.PI) / latSeg;
    const sinTheta = Math.sin(theta);
    const cosTheta = Math.cos(theta);

    for (let lon = 0; lon <= lonSeg; lon++) {
      const phi = (lon * 2 * Math.PI) / lonSeg;
      const sinPhi = Math.sin(phi);
      const cosPhi = Math.cos(phi);

      const x = cosPhi * sinTheta;
      const y = cosTheta;
      const z = sinPhi * sinTheta;

      positions.push(x * 0.5, y * 0.5, z * 0.5);
      normals.push(x, y, z);
      uvs.push(lon / lonSeg, 1 - lat / latSeg);
    }
  }

  for (let lat = 0; lat < latSeg; lat++) {
    for (let lon = 0; lon < lonSeg; lon++) {
      const first = lat * (lonSeg + 1) + lon;
      const second = first + lonSeg + 1;
      indices.push(first, second, first + 1);
      indices.push(second, second + 1, first + 1);
    }
  }

  const vArr = new Float32Array(positions);
  const nArr = new Float32Array(normals);
  const uvArr = new Float32Array(uvs);
  const iArr = new Uint32Array(indices);
  return {
    name: 'Sphere',
    vertices: vArr,
    normals: nArr,
    uvs: uvArr,
    tangents: computeTangents(vArr, nArr, uvArr, iArr),
    indices: iArr,
  };
}

export function createPrismMesh(): MeshData {
  // Equilateral triangular optical prism (matching prism.fbx)
  const h = 0.5;
  const r = 0.58;
  const a0: [number, number, number] = [0, -h, r];
  const a1: [number, number, number] = [r * Math.sin((2 * Math.PI) / 3), -h, r * Math.cos((2 * Math.PI) / 3)];
  const a2: [number, number, number] = [r * Math.sin((4 * Math.PI) / 3), -h, r * Math.cos((4 * Math.PI) / 3)];

  const b0: [number, number, number] = [a0[0], h, a0[2]];
  const b1: [number, number, number] = [a1[0], h, a1[2]];
  const b2: [number, number, number] = [a2[0], h, a2[2]];

  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  const pushTri = (
    p0: [number, number, number],
    p1: [number, number, number],
    p2: [number, number, number],
    uv0: [number, number],
    uv1: [number, number],
    uv2: [number, number]
  ) => {
    const ux = p1[0] - p0[0], uy = p1[1] - p0[1], uz = p1[2] - p0[2];
    const vx = p2[0] - p0[0], vy = p2[1] - p0[1], vz = p2[2] - p0[2];
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len; ny /= len; nz /= len;

    const base = positions.length / 3;
    positions.push(...p0, ...p1, ...p2);
    normals.push(nx, ny, nz, nx, ny, nz, nx, ny, nz);
    uvs.push(...uv0, ...uv1, ...uv2);
    indices.push(base, base + 1, base + 2);
  };

  // Ensure outward normals (centroid is at 0,0,0)
  const addOutwardTri = (
    p0: [number, number, number],
    p1: [number, number, number],
    p2: [number, number, number],
    uv0: [number, number] = [0, 0],
    uv1: [number, number] = [1, 0],
    uv2: [number, number] = [0.5, 1]
  ) => {
    const cx = (p0[0] + p1[0] + p2[0]) / 3;
    const cy = (p0[1] + p1[1] + p2[1]) / 3;
    const cz = (p0[2] + p1[2] + p2[2]) / 3;
    const ux = p1[0] - p0[0], uy = p1[1] - p0[1], uz = p1[2] - p0[2];
    const vx = p2[0] - p0[0], vy = p2[1] - p0[1], vz = p2[2] - p0[2];
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    if (nx * cx + ny * cy + nz * cz < 0) {
      pushTri(p0, p2, p1, uv0, uv2, uv1);
    } else {
      pushTri(p0, p1, p2, uv0, uv1, uv2);
    }
  };

  // Bottom & Top caps
  addOutwardTri(a0, a1, a2);
  addOutwardTri(b0, b1, b2);

  // 3 Side quads (2 tris each)
  const sides: [[number, number, number], [number, number, number], [number, number, number], [number, number, number]][] = [
    [a0, a1, b1, b0],
    [a1, a2, b2, b1],
    [a2, a0, b0, b2],
  ];
  for (const [p0, p1, p2, p3] of sides) {
    addOutwardTri(p0, p1, p2, [0, 0], [1, 0], [1, 1]);
    addOutwardTri(p0, p2, p3, [0, 0], [1, 1], [0, 1]);
  }

  const vArr = new Float32Array(positions);
  const nArr = new Float32Array(normals);
  const uvArr = new Float32Array(uvs);
  const iArr = new Uint32Array(indices);
  return {
    name: 'Prism',
    vertices: vArr,
    normals: nArr,
    uvs: uvArr,
    tangents: computeTangents(vArr, nArr, uvArr, iArr),
    indices: iArr,
  };
}

export function createCylinderMesh(segments = 32): MeshData {
  const positions: number[] = [];
  const normals: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  const r = 0.5;
  const halfH = 0.5;

  // Side ring
  for (let i = 0; i <= segments; i++) {
    const u = i / segments;
    const theta = u * Math.PI * 2;
    const nx = Math.cos(theta);
    const nz = Math.sin(theta);

    positions.push(nx * r, -halfH, nz * r);
    normals.push(nx, 0, nz);
    uvs.push(u, 0);

    positions.push(nx * r, halfH, nz * r);
    normals.push(nx, 0, nz);
    uvs.push(u, 1);
  }

  for (let i = 0; i < segments; i++) {
    const b0 = i * 2;
    const t0 = b0 + 1;
    const b1 = b0 + 2;
    const t1 = b0 + 3;
    indices.push(b0, b1, t1, b0, t1, t0);
  }

  // Top cap
  const topCenterIdx = positions.length / 3;
  positions.push(0, halfH, 0);
  normals.push(0, 1, 0);
  uvs.push(0.5, 0.5);
  for (let i = 0; i <= segments; i++) {
    const theta = (i / segments) * Math.PI * 2;
    const x = Math.cos(theta);
    const z = Math.sin(theta);
    positions.push(x * r, halfH, z * r);
    normals.push(0, 1, 0);
    uvs.push(0.5 + x * 0.5, 0.5 + z * 0.5);
  }
  for (let i = 0; i < segments; i++) {
    indices.push(topCenterIdx, topCenterIdx + 1 + i + 1, topCenterIdx + 1 + i);
  }

  // Bottom cap
  const botCenterIdx = positions.length / 3;
  positions.push(0, -halfH, 0);
  normals.push(0, -1, 0);
  uvs.push(0.5, 0.5);
  for (let i = 0; i <= segments; i++) {
    const theta = (i / segments) * Math.PI * 2;
    const x = Math.cos(theta);
    const z = Math.sin(theta);
    positions.push(x * r, -halfH, z * r);
    normals.push(0, -1, 0);
    uvs.push(0.5 + x * 0.5, 0.5 + z * 0.5);
  }
  for (let i = 0; i < segments; i++) {
    indices.push(botCenterIdx, botCenterIdx + 1 + i, botCenterIdx + 1 + i + 1);
  }

  const vArr = new Float32Array(positions);
  const nArr = new Float32Array(normals);
  const uvArr = new Float32Array(uvs);
  const iArr = new Uint32Array(indices);
  return {
    name: 'Cylinder',
    vertices: vArr,
    normals: nArr,
    uvs: uvArr,
    tangents: computeTangents(vArr, nArr, uvArr, iArr),
    indices: iArr,
  };
}

const smoothNormalCache = new WeakMap<MeshData, Map<number, Float32Array>>();

export function computeSmoothNormals(mesh: MeshData, angleThresholdDeg = 60): Float32Array {
  const clampedDeg = Math.max(0, Math.min(180, Math.round(angleThresholdDeg)));
  let meshCache = smoothNormalCache.get(mesh);
  if (!meshCache) {
    meshCache = new Map<number, Float32Array>();
    smoothNormalCache.set(mesh, meshCache);
  }
  const cached = meshCache.get(clampedDeg);
  if (cached) return cached;

  const { vertices, normals, indices } = mesh;
  const vCount = vertices.length / 3;
  const triCount = indices.length / 3;

  if (clampedDeg <= 0 || triCount === 0) {
    const copy = new Float32Array(normals);
    meshCache.set(clampedDeg, copy);
    return copy;
  }

  const cosThreshold = Math.cos((clampedDeg * Math.PI) / 180);

  // Per-triangle normalized face normal & per-corner interior angles
  const triNormals = new Float32Array(triCount * 3);
  const cornerAngles = new Float32Array(triCount * 3);
  // Accumulate reference face normal per vertex index (handles shared or split vertices)
  const refNormals = new Float32Array(vCount * 3);

  interface CornerRef {
    triIdx: number;
    cornerIdx: number;
  }
  const posBuckets = new Map<string, CornerRef[]>();

  const posKey = (vi: number): string => {
    const x = Math.round(vertices[vi * 3] * 1e4);
    const y = Math.round(vertices[vi * 3 + 1] * 1e4);
    const z = Math.round(vertices[vi * 3 + 2] * 1e4);
    return `${x}_${y}_${z}`;
  };

  for (let t = 0; t < triCount; t++) {
    const i0 = indices[t * 3];
    const i1 = indices[t * 3 + 1];
    const i2 = indices[t * 3 + 2];

    const x0 = vertices[i0 * 3], y0 = vertices[i0 * 3 + 1], z0 = vertices[i0 * 3 + 2];
    const x1 = vertices[i1 * 3], y1 = vertices[i1 * 3 + 1], z1 = vertices[i1 * 3 + 2];
    const x2 = vertices[i2 * 3], y2 = vertices[i2 * 3 + 1], z2 = vertices[i2 * 3 + 2];

    const e01x = x1 - x0, e01y = y1 - y0, e01z = z1 - z0;
    const e02x = x2 - x0, e02y = y2 - y0, e02z = z2 - z0;
    const e12x = x2 - x1, e12y = y2 - y1, e12z = z2 - z1;

    // Cross product (magnitude = 2 * area)
    let nx = e01y * e02z - e01z * e02y;
    let ny = e01z * e02x - e01x * e02z;
    let nz = e01x * e02y - e01y * e02x;
    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-10) {
      nx /= len; ny /= len; nz /= len;
    } else {
      nx = normals[i0 * 3]; ny = normals[i0 * 3 + 1]; nz = normals[i0 * 3 + 2];
    }

    // Orient face normal consistently with authored vertex normals
    const authDot =
      nx * (normals[i0 * 3] + normals[i1 * 3] + normals[i2 * 3]) +
      ny * (normals[i0 * 3 + 1] + normals[i1 * 3 + 1] + normals[i2 * 3 + 1]) +
      nz * (normals[i0 * 3 + 2] + normals[i1 * 3 + 2] + normals[i2 * 3 + 2]);
    if (authDot < 0) {
      nx = -nx; ny = -ny; nz = -nz;
    }

    triNormals[t * 3] = nx;
    triNormals[t * 3 + 1] = ny;
    triNormals[t * 3 + 2] = nz;

    // Corner interior angles for diagonal-independent smooth shading on triangulated quads
    const l01 = Math.hypot(e01x, e01y, e01z) || 1;
    const l02 = Math.hypot(e02x, e02y, e02z) || 1;
    const l12 = Math.hypot(e12x, e12y, e12z) || 1;

    const dot0 = Math.max(-1, Math.min(1, (e01x * e02x + e01y * e02y + e01z * e02z) / (l01 * l02)));
    const dot1 = Math.max(-1, Math.min(1, ((-e01x) * e12x + (-e01y) * e12y + (-e01z) * e12z) / (l01 * l12)));
    const dot2 = Math.max(-1, Math.min(1, ((-e02x) * (-e12x) + (-e02y) * (-e12y) + (-e02z) * (-e12z)) / (l02 * l12)));

    const a0 = Math.acos(dot0);
    const a1 = Math.acos(dot1);
    const a2 = Math.acos(dot2);

    cornerAngles[t * 3] = a0;
    cornerAngles[t * 3 + 1] = a1;
    cornerAngles[t * 3 + 2] = a2;

    const triVerts = [i0, i1, i2];
    const triAngs = [a0, a1, a2];
    for (let c = 0; c < 3; c++) {
      const vi = triVerts[c];
      const w = triAngs[c];
      refNormals[vi * 3] += nx * w;
      refNormals[vi * 3 + 1] += ny * w;
      refNormals[vi * 3 + 2] += nz * w;

      const key = posKey(vi);
      let bucket = posBuckets.get(key);
      if (!bucket) {
        bucket = [];
        posBuckets.set(key, bucket);
      }
      bucket.push({ triIdx: t, cornerIdx: c });
    }
  }

  const outNormals = new Float32Array(normals.length);

  for (let vi = 0; vi < vCount; vi++) {
    let rnx = refNormals[vi * 3];
    let rny = refNormals[vi * 3 + 1];
    let rnz = refNormals[vi * 3 + 2];
    const rLen = Math.hypot(rnx, rny, rnz);
    if (rLen > 1e-8) {
      rnx /= rLen; rny /= rLen; rnz /= rLen;
    } else {
      rnx = normals[vi * 3]; rny = normals[vi * 3 + 1]; rnz = normals[vi * 3 + 2];
    }

    const bucket = posBuckets.get(posKey(vi));
    if (!bucket || bucket.length === 0) {
      outNormals[vi * 3] = normals[vi * 3];
      outNormals[vi * 3 + 1] = normals[vi * 3 + 1];
      outNormals[vi * 3 + 2] = normals[vi * 3 + 2];
      continue;
    }

    let sx = 0, sy = 0, sz = 0;
    for (let k = 0; k < bucket.length; k++) {
      const { triIdx, cornerIdx } = bucket[k];
      const fnx = triNormals[triIdx * 3];
      const fny = triNormals[triIdx * 3 + 1];
      const fnz = triNormals[triIdx * 3 + 2];
      const dot = fnx * rnx + fny * rny + fnz * rnz;
      if (dot >= cosThreshold - 1e-5) {
        const w = cornerAngles[triIdx * 3 + cornerIdx];
        sx += fnx * w;
        sy += fny * w;
        sz += fnz * w;
      }
    }

    const sLen = Math.hypot(sx, sy, sz);
    if (sLen > 1e-8) {
      outNormals[vi * 3] = sx / sLen;
      outNormals[vi * 3 + 1] = sy / sLen;
      outNormals[vi * 3 + 2] = sz / sLen;
    } else {
      outNormals[vi * 3] = rnx;
      outNormals[vi * 3 + 1] = rny;
      outNormals[vi * 3 + 2] = rnz;
    }
  }

  meshCache.set(clampedDeg, outNormals);
  return outNormals;
}

export { computeTangents };
