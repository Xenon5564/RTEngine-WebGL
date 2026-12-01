import { MeshData } from './types';
import { computeTangents } from './meshGenerators';

export function parseOBJ(objText: string, name = 'OBJ Mesh', normalizeScale = true): MeshData {
  const rawPos: number[] = [];
  const rawUV: number[] = [];
  const rawNorm: number[] = [];

  const outPos: number[] = [];
  const outUV: number[] = [];
  const outNorm: number[] = [];
  const outIndices: number[] = [];

  const vertexCache = new Map<string, number>();

  const lines = objText.split(/\r?\n/);
  for (let l = 0; l < lines.length; l++) {
    const line = lines[l].trim();
    if (!line || line.startsWith('#')) continue;

    const parts = line.split(/\s+/);
    const cmd = parts[0];

    if (cmd === 'v' && parts.length >= 4) {
      rawPos.push(parseFloat(parts[1]), parseFloat(parts[2]), parseFloat(parts[3]));
    } else if (cmd === 'vt' && parts.length >= 3) {
      rawUV.push(parseFloat(parts[1]), parseFloat(parts[2]));
    } else if (cmd === 'vn' && parts.length >= 4) {
      rawNorm.push(parseFloat(parts[1]), parseFloat(parts[2]), parseFloat(parts[3]));
    } else if (cmd === 'f' && parts.length >= 4) {
      const faceVerts: number[] = [];
      for (let i = 1; i < parts.length; i++) {
        const token = parts[i];
        const [vStr, vtStr, vnStr] = token.split('/');
        let vIdx = parseInt(vStr, 10);
        if (vIdx < 0) vIdx = rawPos.length / 3 + vIdx;
        else vIdx -= 1;

        let vtIdx = -1;
        if (vtStr && vtStr.length > 0) {
          vtIdx = parseInt(vtStr, 10);
          if (vtIdx < 0) vtIdx = rawUV.length / 2 + vtIdx;
          else vtIdx -= 1;
        }

        let vnIdx = -1;
        if (vnStr && vnStr.length > 0) {
          vnIdx = parseInt(vnStr, 10);
          if (vnIdx < 0) vnIdx = rawNorm.length / 3 + vnIdx;
          else vnIdx -= 1;
        }

        const cacheKey = `${vIdx}/${vtIdx}/${vnIdx}`;
        let cached = vertexCache.get(cacheKey);
        if (cached === undefined) {
          const px = rawPos[vIdx * 3] ?? 0;
          const py = rawPos[vIdx * 3 + 1] ?? 0;
          const pz = rawPos[vIdx * 3 + 2] ?? 0;

          const u = vtIdx >= 0 ? (rawUV[vtIdx * 2] ?? 0) : 0;
          const v = vtIdx >= 0 ? (rawUV[vtIdx * 2 + 1] ?? 0) : 0;

          let nx = 0;
          let ny = 1;
          let nz = 0;
          let hasNorm = false;
          if (vnIdx >= 0) {
            nx = rawNorm[vnIdx * 3] ?? 0;
            ny = rawNorm[vnIdx * 3 + 1] ?? 1;
            nz = rawNorm[vnIdx * 3 + 2] ?? 0;
            hasNorm = true;
          }

          cached = outPos.length / 3;
          outPos.push(px, py, pz);
          outUV.push(u, v);
          outNorm.push(hasNorm ? nx : 0, hasNorm ? ny : 0, hasNorm ? nz : 0);
          vertexCache.set(cacheKey, cached);
        }
        faceVerts.push(cached);
      }

      // Fan triangulate convex polygons (triangles & quads)
      for (let i = 1; i < faceVerts.length - 1; i++) {
        outIndices.push(faceVerts[0], faceVerts[i], faceVerts[i + 1]);
      }
    }
  }

  const vArr = new Float32Array(outPos);
  const uvArr = new Float32Array(outUV);
  const nArr = new Float32Array(outNorm);
  const iArr = new Uint32Array(outIndices);

  // Center & normalize scale if requested (fits nicely in [-1, 1] unit bounds)
  if (normalizeScale && vArr.length > 0) {
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < vArr.length; i += 3) {
      const x = vArr[i], y = vArr[i + 1], z = vArr[i + 2];
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    const cz = (minZ + maxZ) * 0.5;
    const maxExtent = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-5);
    const invScale = 2.0 / maxExtent;
    for (let i = 0; i < vArr.length; i += 3) {
      vArr[i] = (vArr[i] - cx) * invScale;
      vArr[i + 1] = (vArr[i + 1] - cy) * invScale;
      vArr[i + 2] = (vArr[i + 2] - cz) * invScale;
    }
  }

  // Compute smooth normals if missing in OBJ
  if (rawNorm.length === 0) {
    for (let i = 0; i < iArr.length; i += 3) {
      const i0 = iArr[i], i1 = iArr[i + 1], i2 = iArr[i + 2];
      const ux = vArr[i1 * 3] - vArr[i0 * 3];
      const uy = vArr[i1 * 3 + 1] - vArr[i0 * 3 + 1];
      const uz = vArr[i1 * 3 + 2] - vArr[i0 * 3 + 2];
      const vx = vArr[i2 * 3] - vArr[i0 * 3];
      const vy = vArr[i2 * 3 + 1] - vArr[i0 * 3 + 1];
      const vz = vArr[i2 * 3 + 2] - vArr[i0 * 3 + 2];
      const nx = uy * vz - uz * vy;
      const ny = uz * vx - ux * vz;
      const nz = ux * vy - uy * vx;
      for (const idx of [i0, i1, i2]) {
        nArr[idx * 3] += nx;
        nArr[idx * 3 + 1] += ny;
        nArr[idx * 3 + 2] += nz;
      }
    }
    for (let i = 0; i < nArr.length; i += 3) {
      const len = Math.hypot(nArr[i], nArr[i + 1], nArr[i + 2]) || 1;
      nArr[i] /= len;
      nArr[i + 1] /= len;
      nArr[i + 2] /= len;
    }
  }

  return {
    name,
    vertices: vArr,
    normals: nArr,
    uvs: uvArr,
    tangents: computeTangents(vArr, nArr, uvArr, iArr),
    indices: iArr,
  };
}
