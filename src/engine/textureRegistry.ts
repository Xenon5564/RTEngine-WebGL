export const TEXTURE_ARRAY_SIZE = 512;
export const MAX_TEXTURE_LAYERS = 16;

export interface DecodedSurfaceTexture {
  rgba: Uint8Array;
  previewUrl: string;
}

export async function decodeImageToTextureLayer(
  source: File | string,
  size = TEXTURE_ARRAY_SIZE
): Promise<DecodedSurfaceTexture> {
  const isFile = typeof source !== 'string';
  const url = isFile ? URL.createObjectURL(source) : source;
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      if (!isFile) el.crossOrigin = 'anonymous';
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

    // Small 64x64 preview thumbnail for inspector UI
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
    if (isFile) URL.revokeObjectURL(url);
  }
}
