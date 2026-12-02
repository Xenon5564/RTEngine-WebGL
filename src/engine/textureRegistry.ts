export const TEXTURE_ARRAY_SIZE = 1024;
export const MAX_TEXTURE_LAYERS = 16;

export interface DecodedSurfaceTexture {
  rgba: Uint8Array;
  previewUrl: string;
}

export async function decodeImageToTextureLayer(
  source: File | Blob | string,
  size = TEXTURE_ARRAY_SIZE
): Promise<DecodedSurfaceTexture> {
  const isBinary = typeof source !== 'string';
  const url = isBinary ? URL.createObjectURL(source) : source;
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      if (!isBinary) el.crossOrigin = 'anonymous';
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error('Failed to load texture image.'));
      el.src = url;
    });

    const canvas = document.createElement('canvas');
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('2D canvas unavailable for texture decode.');
    // Flip vertically so row 0 corresponds to the bottom of the image (v = 0 in Blender / OBJ UVs)
    ctx.translate(0, size);
    ctx.scale(1, -1);
    ctx.drawImage(img, 0, 0, size, size);
    const data = ctx.getImageData(0, 0, size, size).data;

    // Small 64x64 upright preview thumbnail for inspector UI
    const thumb = document.createElement('canvas');
    thumb.width = 64;
    thumb.height = 64;
    const tCtx = thumb.getContext('2d');
    tCtx?.drawImage(img, 0, 0, 64, 64);

    return {
      rgba: new Uint8Array(data.buffer.slice(0)),
      previewUrl: thumb.toDataURL('image/png'),
    };
  } finally {
    if (isBinary) URL.revokeObjectURL(url);
  }
}

/**
 * Converts bottom-up GPU texture-array RGBA pixels into a standard upright
 * lossless 1024x1024 PNG byte buffer for .RTMAT embedding.
 */
export async function encodeTextureLayerToPng(
  rgba: Uint8Array,
  size = TEXTURE_ARRAY_SIZE
): Promise<Uint8Array> {
  const expectedLength = size * size * 4;
  if (rgba.byteLength !== expectedLength) {
    throw new Error(
      `Expected ${size}x${size} RGBA texture (${expectedLength} bytes), received ${rgba.byteLength}.`
    );
  }

  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('2D canvas unavailable for PNG encoding.');

  // Flip vertically back to top-down standard PNG coordinate convention
  const upright = new Uint8ClampedArray(expectedLength);
  const rowBytes = size * 4;
  for (let y = 0; y < size; y++) {
    const srcStart = (size - 1 - y) * rowBytes;
    const dstStart = y * rowBytes;
    upright.set(rgba.subarray(srcStart, srcStart + rowBytes), dstStart);
  }

  ctx.putImageData(new ImageData(upright, size, size), 0, 0);

  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob(
      (result) => {
        if (result) resolve(result);
        else reject(new Error('Failed to encode lossless PNG texture.'));
      },
      'image/png'
    );
  });

  return new Uint8Array(await blob.arrayBuffer());
}

export async function createPreviewThumbnailFromPng(pngBytes: Uint8Array): Promise<string> {
  const copy = new Uint8Array(pngBytes.byteLength);
  copy.set(pngBytes);
  const blob = new Blob([copy.buffer], { type: 'image/png' });
  const url = URL.createObjectURL(blob);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error('Invalid embedded PNG image.'));
      el.src = url;
    });
    const thumb = document.createElement('canvas');
    thumb.width = 64;
    thumb.height = 64;
    const ctx = thumb.getContext('2d');
    ctx?.drawImage(img, 0, 0, 64, 64);
    return thumb.toDataURL('image/png');
  } finally {
    URL.revokeObjectURL(url);
  }
}

export function rgbaToPreviewDataUrl(
  rgba: Uint8Array,
  size = TEXTURE_ARRAY_SIZE,
  thumbSize = 64
): string {
  const src = document.createElement('canvas');
  src.width = size;
  src.height = size;
  const sCtx = src.getContext('2d');
  if (!sCtx) return '';

  const upright = new Uint8ClampedArray(size * size * 4);
  const rowBytes = size * 4;
  for (let y = 0; y < size; y++) {
    const srcStart = (size - 1 - y) * rowBytes;
    const dstStart = y * rowBytes;
    upright.set(rgba.subarray(srcStart, srcStart + rowBytes), dstStart);
  }
  sCtx.putImageData(new ImageData(upright, size, size), 0, 0);

  const thumb = document.createElement('canvas');
  thumb.width = thumbSize;
  thumb.height = thumbSize;
  const tCtx = thumb.getContext('2d');
  tCtx?.drawImage(src, 0, 0, thumbSize, thumbSize);
  return thumb.toDataURL('image/png');
}

export function computeTextureHash(bytes: Uint8Array): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  const step = bytes.length > 65536 ? 4 : 1;
  for (let i = 0; i < bytes.length; i += step) {
    const b = bytes[i];
    h1 ^= b;
    h1 = Math.imul(h1, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ (b + (i & 0xff)), 0x85ebca6b) >>> 0;
  }
  return `${bytes.length.toString(16)}-${h1.toString(16).padStart(8, '0')}-${h2
    .toString(16)
    .padStart(8, '0')}`;
}
