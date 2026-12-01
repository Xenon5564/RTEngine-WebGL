export interface DecodedHDRI {
  width: number;
  height: number;
  halfRGBA: Uint16Array; // RGBA16F equirectangular texture for universal gl.LINEAR filtering
  cdfWidth: number;
  cdfHeight: number; // +1 extra row at bottom for marginal CDF
  cdfData: Float32Array; // RGBA32F importance-sampling table
}

const floatView = new Float32Array(1);
const int32View = new Int32Array(floatView.buffer);

export function floatToHalf(val: number): number {
  const clamped = Number.isFinite(val) ? Math.max(-65000, Math.min(65000, val)) : 0;
  floatView[0] = clamped;
  const x = int32View[0];
  let bits = (x >> 16) & 0x8000;
  let m = (x >> 12) & 0x07ff;
  const e = (x >> 23) & 0xff;
  if (e < 103) return bits;
  if (e > 142) {
    bits |= 0x7bff;
    return bits;
  }
  if (e < 113) {
    m |= 0x0800;
    bits |= (m >> (114 - e)) + ((m >> (113 - e)) & 1);
    return bits;
  }
  bits |= ((e - 112) << 10) | (m >> 1);
  bits += m & 1;
  return bits;
}

function rgbeToLinear(r: number, g: number, b: number, e: number): [number, number, number] {
  if (e === 0) return [0, 0, 0];
  const f = Math.pow(2.0, e - 128 - 8);
  return [
    Math.min(65000, (r + 0.5) * f),
    Math.min(65000, (g + 0.5) * f),
    Math.min(65000, (b + 0.5) * f),
  ];
}

function parseRadianceHDR(buffer: ArrayBuffer): { width: number; height: number; rgb: Float32Array } {
  const bytes = new Uint8Array(buffer);
  let pos = 0;

  const readLine = (): string => {
    const start = pos;
    while (pos < bytes.length && bytes[pos] !== 10) {
      pos++;
    }
    const line = new TextDecoder('ascii').decode(bytes.subarray(start, pos)).replace(/\r$/, '');
    if (pos < bytes.length && bytes[pos] === 10) pos++;
    return line;
  };

  const magic = readLine();
  if (!magic.startsWith('#?RADIANCE') && !magic.startsWith('#?RGBE')) {
    throw new Error('Invalid Radiance .hdr signature');
  }

  let format = '';
  while (pos < bytes.length) {
    const line = readLine();
    if (line.trim() === '') break;
    if (line.startsWith('FORMAT=')) {
      format = line.slice(7).trim();
    }
  }
  if (format && format !== '32-bit_rle_rgbe' && format !== '32-bit_rle_xyze') {
    throw new Error(`Unsupported .hdr format: ${format}`);
  }

  const resLine = readLine().trim();
  const match = resLine.match(/^([+-][XY])\s+(\d+)\s+([+-][XY])\s+(\d+)$/);
  if (!match) {
    throw new Error(`Invalid .hdr resolution header: ${resLine}`);
  }

  const axis1 = match[1];
  const dim1 = parseInt(match[2], 10);
  const axis2 = match[3];
  const dim2 = parseInt(match[4], 10);

  const width = axis2.endsWith('X') ? dim2 : dim1;
  const height = axis1.endsWith('Y') ? dim1 : dim2;
  const flipY = axis1 === '+Y';

  if (width <= 0 || height <= 0 || width > 16384 || height > 8192) {
    throw new Error(`Invalid .hdr dimensions: ${width}x${height}`);
  }

  const rgb = new Float32Array(width * height * 3);
  const scanline = new Uint8Array(width * 4);

  for (let y = 0; y < height; y++) {
    const dstY = flipY ? height - 1 - y : y;
    if (pos + 4 > bytes.length) break;

    const b0 = bytes[pos];
    const b1 = bytes[pos + 1];
    const b2 = bytes[pos + 2];
    const b3 = bytes[pos + 3];

    if (b0 !== 2 || b1 !== 2 || ((b2 << 8) | b3) !== width) {
      // Uncompressed / old-style RGBE scanline
      for (let x = 0; x < width; x++) {
        if (pos + 4 > bytes.length) break;
        const [lr, lg, lb] = rgbeToLinear(bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]);
        pos += 4;
        const outIdx = (dstY * width + x) * 3;
        rgb[outIdx] = lr;
        rgb[outIdx + 1] = lg;
        rgb[outIdx + 2] = lb;
      }
      continue;
    }

    pos += 4;
    // New-style adaptive RLE separated into 4 channel planes
    for (let ch = 0; ch < 4; ch++) {
      let ptr = ch * width;
      const end = ptr + width;
      while (ptr < end && pos < bytes.length) {
        const countByte = bytes[pos++];
        if (countByte > 128) {
          const runLen = countByte - 128;
          const val = bytes[pos++];
          const limit = Math.min(end, ptr + runLen);
          while (ptr < limit) scanline[ptr++] = val;
        } else {
          const runLen = countByte;
          const limit = Math.min(end, ptr + runLen);
          while (ptr < limit && pos < bytes.length) scanline[ptr++] = bytes[pos++];
        }
      }
    }

    for (let x = 0; x < width; x++) {
      const [lr, lg, lb] = rgbeToLinear(
        scanline[x],
        scanline[width + x],
        scanline[2 * width + x],
        scanline[3 * width + x]
      );
      const outIdx = (dstY * width + x) * 3;
      rgb[outIdx] = lr;
      rgb[outIdx + 1] = lg;
      rgb[outIdx + 2] = lb;
    }
  }

  return { width, height, rgb };
}

function downsampleEquirectIfNeeded(
  width: number,
  height: number,
  rgb: Float32Array,
  maxWidth = 2048,
  maxHeight = 1024
): { width: number; height: number; rgb: Float32Array } {
  if (width <= maxWidth && height <= maxHeight) {
    return { width, height, rgb };
  }
  const scale = Math.min(maxWidth / width, maxHeight / height);
  const dstW = Math.max(16, Math.round(width * scale));
  const dstH = Math.max(8, Math.round(height * scale));
  const dst = new Float32Array(dstW * dstH * 3);

  for (let y = 0; y < dstH; y++) {
    const sy = Math.min(height - 1, Math.floor(((y + 0.5) / dstH) * height));
    for (let x = 0; x < dstW; x++) {
      const sx = Math.min(width - 1, Math.floor(((x + 0.5) / dstW) * width));
      const si = (sy * width + sx) * 3;
      const di = (y * dstW + x) * 3;
      dst[di] = rgb[si];
      dst[di + 1] = rgb[si + 1];
      dst[di + 2] = rgb[si + 2];
    }
  }
  return { width: dstW, height: dstH, rgb: dst };
}

function buildImportanceCDF(width: number, height: number, rgb: Float32Array): {
  cdfWidth: number;
  cdfHeight: number;
  cdfData: Float32Array;
} {
  const cdfW = 256;
  const cdfH = 128;
  // Extra row (cdfH) holds the marginal row CDF in .r across columns 0..cdfH-1
  const cdfData = new Float32Array(cdfW * (cdfH + 1) * 4);
  const rowWeights = new Float32Array(cdfH);
  const cellWeights = new Float32Array(cdfW * cdfH);

  let totalWeight = 0;
  for (let y = 0; y < cdfH; y++) {
    const v = (y + 0.5) / cdfH;
    const sinTheta = Math.max(1e-4, Math.sin(v * Math.PI));
    const sy0 = Math.floor((y / cdfH) * height);
    const sy1 = Math.max(sy0 + 1, Math.floor(((y + 1) / cdfH) * height));
    let rowSum = 0;

    for (let x = 0; x < cdfW; x++) {
      const sx0 = Math.floor((x / cdfW) * width);
      const sx1 = Math.max(sx0 + 1, Math.floor(((x + 1) / cdfW) * width));
      let cellLum = 0;
      let count = 0;
      for (let sy = sy0; sy < sy1; sy++) {
        for (let sx = sx0; sx < sx1; sx++) {
          const idx = (sy * width + sx) * 3;
          const lum = 0.2126 * rgb[idx] + 0.7152 * rgb[idx + 1] + 0.0722 * rgb[idx + 2];
          cellLum += Math.min(250.0, lum);
          count++;
        }
      }
      const avgLum = count > 0 ? cellLum / count : 0;
      const w = Math.max(1e-5, avgLum * sinTheta);
      cellWeights[y * cdfW + x] = w;
      rowSum += w;
    }

    rowWeights[y] = rowSum;
    totalWeight += rowSum;
  }

  const safeTotal = Math.max(1e-6, totalWeight);
  let marginalAccum = 0;
  for (let y = 0; y < cdfH; y++) {
    const rowSum = Math.max(1e-6, rowWeights[y]);
    let condAccum = 0;
    for (let x = 0; x < cdfW; x++) {
      const w = cellWeights[y * cdfW + x];
      condAccum += w / rowSum;
      const outIdx = (y * cdfW + x) * 4;
      cdfData[outIdx + 0] = x === cdfW - 1 ? 1.0 : Math.min(1.0, condAccum);
      cdfData[outIdx + 1] = w / safeTotal;
      cdfData[outIdx + 2] = rowSum / safeTotal;
      cdfData[outIdx + 3] = 1.0;
    }

    marginalAccum += rowSum / safeTotal;
    const margIdx = (cdfH * cdfW + y) * 4;
    cdfData[margIdx + 0] = y === cdfH - 1 ? 1.0 : Math.min(1.0, marginalAccum);
    cdfData[margIdx + 1] = totalWeight;
    cdfData[margIdx + 2] = 0;
    cdfData[margIdx + 3] = 1.0;
  }

  return { cdfWidth: cdfW, cdfHeight: cdfH + 1, cdfData };
}

export async function decodeHDRIFile(file: File): Promise<DecodedHDRI> {
  const lower = file.name.toLowerCase();
  let width = 0;
  let height = 0;
  let rgb: Float32Array;

  if (lower.endsWith('.hdr') || lower.endsWith('.rgbe')) {
    const buf = await file.arrayBuffer();
    const parsed = parseRadianceHDR(buf);
    width = parsed.width;
    height = parsed.height;
    rgb = parsed.rgb;
  } else {
    const url = URL.createObjectURL(file);
    try {
      const img = await new Promise<HTMLImageElement>((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = () => reject(new Error('Failed to decode equirectangular image file.'));
        el.src = url;
      });
      const scale = Math.min(1, 2048 / Math.max(1, img.naturalWidth), 1024 / Math.max(1, img.naturalHeight));
      width = Math.max(16, Math.round(img.naturalWidth * scale));
      height = Math.max(8, Math.round(img.naturalHeight * scale));
      const canvas = document.createElement('canvas');
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext('2d');
      if (!ctx) throw new Error('2D canvas unavailable for image decode');
      ctx.drawImage(img, 0, 0, width, height);
      const imgData = ctx.getImageData(0, 0, width, height).data;
      rgb = new Float32Array(width * height * 3);
      for (let i = 0; i < width * height; i++) {
        rgb[i * 3 + 0] = Math.pow(imgData[i * 4 + 0] / 255, 2.2);
        rgb[i * 3 + 1] = Math.pow(imgData[i * 4 + 1] / 255, 2.2);
        rgb[i * 3 + 2] = Math.pow(imgData[i * 4 + 2] / 255, 2.2);
      }
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  const down = downsampleEquirectIfNeeded(width, height, rgb);
  width = down.width;
  height = down.height;
  rgb = down.rgb;

  const halfRGBA = new Uint16Array(width * height * 4);
  const oneHalf = floatToHalf(1.0);
  for (let i = 0; i < width * height; i++) {
    halfRGBA[i * 4 + 0] = floatToHalf(rgb[i * 3 + 0]);
    halfRGBA[i * 4 + 1] = floatToHalf(rgb[i * 3 + 1]);
    halfRGBA[i * 4 + 2] = floatToHalf(rgb[i * 3 + 2]);
    halfRGBA[i * 4 + 3] = oneHalf;
  }

  const cdf = buildImportanceCDF(width, height, rgb);
  return {
    width,
    height,
    halfRGBA,
    cdfWidth: cdf.cdfWidth,
    cdfHeight: cdf.cdfHeight,
    cdfData: cdf.cdfData,
  };
}
