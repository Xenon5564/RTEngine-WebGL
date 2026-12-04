import { deriveMaterialEnableFlags } from './materialUtils';
import { ProceduralTexType, SceneObject, TextureChannel } from './types';

export const RTMAT_MAGIC = new Uint8Array([0x52, 0x54, 0x4d, 0x41, 0x54, 0x00, 0x01, 0x00]); // "RTMAT\0\x01\0"
export const RTMAT_VERSION = 1;
export const RTMAT_HEADER_SIZE = 20;

export const RTMAT_FLAG_CRC32 = 1 << 0;
export const RTMAT_FLAG_PNG_TOP_DOWN = 1 << 1;

const CHUNK_META = 'META';
const CHUNK_CRC3 = 'CRC3';

const CHANNEL_TO_CHUNK: Record<TextureChannel, string> = {
  albedo: 'TX_A',
  normal: 'TX_N',
  roughness: 'TX_R',
  metallic: 'TX_M',
};

const CHUNK_TO_CHANNEL: Record<string, TextureChannel> = {
  TX_A: 'albedo',
  TX_N: 'normal',
  TX_R: 'roughness',
  TX_M: 'metallic',
};

const PNG_SIGNATURE = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

export interface RtmatTextureManifestEntry {
  name: string;
  size: number;
}

export interface RtmatMetaDocument {
  schemaVersion: 1;
  format: 'RTMAT';
  name: string;
  createdAt: string;
  swatch?: string;
  textureSize: number;
  material: Partial<SceneObject>;
  textures: Partial<Record<TextureChannel, RtmatTextureManifestEntry>>;
}

export interface RtmatEncodeTextureInput {
  name: string;
  pngBytes: Uint8Array;
}

export interface RtmatEncodeInput {
  name: string;
  swatch?: string;
  textureSize?: number;
  material: Partial<SceneObject>;
  textures?: Partial<Record<TextureChannel, RtmatEncodeTextureInput>>;
}

export interface RtmatDecodedTexture {
  channel: TextureChannel;
  name: string;
  pngBytes: Uint8Array;
}

export interface RtmatDecodedFile {
  version: number;
  name: string;
  createdAt: string;
  swatch: string;
  textureSize: number;
  materialPatch: Partial<SceneObject>;
  textures: Partial<Record<TextureChannel, RtmatDecodedTexture>>;
}

const VALID_PROCEDURAL_TYPES = new Set<ProceduralTexType>([
  'none',
  'checker',
  'marble',
  'wood',
  'noise',
  'scratches',
  'grass',
  'gravel',
  'fabric',
]);

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

export function computeCrc32(bytes: Uint8Array, end = bytes.byteLength): number {
  let crc = 0xffffffff;
  const limit = Math.min(end, bytes.byteLength);
  for (let i = 0; i < limit; i++) {
    crc = CRC32_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function isValidHexColor(value: unknown): value is string {
  return typeof value === 'string' && /^#[0-9a-fA-F]{6}$/.test(value);
}

function clampNum(value: unknown, fallback: number, min: number, max: number): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) return fallback;
  return Math.max(min, Math.min(max, value));
}

function hasPngSignature(bytes: Uint8Array): boolean {
  if (bytes.byteLength < PNG_SIGNATURE.byteLength) return false;
  for (let i = 0; i < PNG_SIGNATURE.byteLength; i++) {
    if (bytes[i] !== PNG_SIGNATURE[i]) return false;
  }
  return true;
}

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  const num = parseInt(clean, 16);
  return [(num >> 16) & 255, (num >> 8) & 255, num & 255];
}

function scaleHex(hex: string, factor: number): string {
  const [r, g, b] = hexToRgb(hex);
  const clampByte = (v: number) => Math.max(0, Math.min(255, Math.round(v)));
  const toHex = (v: number) => clampByte(v).toString(16).padStart(2, '0');
  return `#${toHex(r * factor)}${toHex(g * factor)}${toHex(b * factor)}`;
}

function mixHex(a: string, b: string, t: number): string {
  const [ar, ag, ab] = hexToRgb(a);
  const [br, bg, bb] = hexToRgb(b);
  const toHex = (v: number) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0');
  return `#${toHex(ar + (br - ar) * t)}${toHex(ag + (bg - ag) * t)}${toHex(ab + (bb - ab) * t)}`;
}

export function generateMaterialSwatch(patch: Partial<SceneObject>): string {
  const albedo = isValidHexColor(patch.albedo) ? patch.albedo : '#d8d8dc';
  const emits = (patch.enableEmission ?? (patch.emissionIntensity ?? 0) > 0.001) && (patch.emissionIntensity ?? 0) > 0.001;
  if (emits) {
    const emit = isValidHexColor(patch.emissionColor) ? patch.emissionColor : '#ffffff';
    return `radial-gradient(circle at 45% 40%, #ffffff, ${emit} 55%, ${scaleHex(emit, 0.4)})`;
  }
  const hasIrid = (patch.enableIridescence ?? (patch.iridescence ?? 0) > 0.001) && (patch.iridescence ?? 0) > 0.15;
  if (hasIrid) {
    return `linear-gradient(135deg, ${albedo} 0%, #38bdf8 36%, #c084fc 68%, #f59e0b 100%)`;
  }
  if (patch.transmissive) {
    const light = mixHex(albedo, '#ffffff', 0.65);
    const edge = scaleHex(albedo, 0.55);
    return `radial-gradient(circle at 30% 28%, #ffffff 0%, ${light} 48%, ${edge} 100%)`;
  }
  const hasSSS = (patch.enableSubsurface ?? (patch.subsurface ?? 0) > 0.001) && (patch.subsurface ?? 0) > 0.1;
  if (hasSSS) {
    const sssColor = isValidHexColor(patch.subsurfaceColor) ? patch.subsurfaceColor : '#ff7744';
    return `radial-gradient(circle at 34% 30%, ${mixHex(albedo, '#ffffff', 0.4)}, ${albedo} 55%, ${sssColor})`;
  }
  const hasMetallic = (patch.enableMetallic ?? (patch.metallic ?? 0) > 0.001) && (patch.metallic ?? 0) > 0.3;
  if (hasMetallic) {
    return `linear-gradient(125deg, ${scaleHex(albedo, 0.42)} 0%, ${mixHex(albedo, '#ffffff', 0.55)} 45%, ${albedo} 70%, ${scaleHex(albedo, 0.35)} 100%)`;
  }
  return `radial-gradient(circle at 32% 30%, ${mixHex(albedo, '#ffffff', 0.35)}, ${albedo} 62%, ${scaleHex(albedo, 0.42)})`;
}

/**
 * Extracts only portable material attributes from a SceneObject, stripping
 * scene-instance transforms, mesh geometry, visibility, and runtime GPU slot IDs.
 */
export function extractMaterialPatchFromObject(obj: SceneObject): Partial<SceneObject> {
  const raw: Partial<SceneObject> = {
    enableMetallic: obj.enableMetallic,
    enableClearcoat: obj.enableClearcoat,
    enableSubsurface: obj.enableSubsurface,
    enableIridescence: obj.enableIridescence,
    enableSheen: obj.enableSheen,
    enableAnisotropy: obj.enableAnisotropy,
    enableTranslucency: obj.enableTranslucency,
    enableRetroreflection: obj.enableRetroreflection,
    enableFlakes: obj.enableFlakes,
    enableEmission: obj.enableEmission,
    enableProceduralTex: obj.enableProceduralTex,
    enableSurfaceMaps: obj.enableSurfaceMaps,

    albedo: obj.albedo,
    roughness: obj.roughness,
    metallic: obj.metallic,

    clearcoat: obj.clearcoat,
    coatRoughness: obj.coatRoughness,

    emissionColor: obj.emissionColor,
    emissionIntensity: obj.emissionIntensity,
    focusPower: obj.focusPower,

    transmissive: obj.transmissive,
    IOR: obj.IOR,
    dispersion: obj.dispersion,

    subsurface: obj.subsurface,
    subsurfaceColor: obj.subsurfaceColor,
    subsurfaceRadius: obj.subsurfaceRadius,
    subsurfaceAnisotropy: obj.subsurfaceAnisotropy,

    iridescence: obj.iridescence,
    iridescenceThickness: obj.iridescenceThickness,
    iridescenceIOR: obj.iridescenceIOR,

    sheen: obj.sheen,
    sheenColor: obj.sheenColor,
    sheenRoughness: obj.sheenRoughness,

    anisotropy: obj.anisotropy,
    anisotropyRotation: obj.anisotropyRotation,

    translucency: obj.translucency,
    retroreflection: obj.retroreflection,

    flakeAmount: obj.flakeAmount,
    flakeScale: obj.flakeScale,
    flakeColor: obj.flakeColor,
    flakeIrregularity: obj.flakeIrregularity,
    flakeNormalStrength: obj.flakeNormalStrength,

    tiling: [obj.tiling[0], obj.tiling[1]],

    proceduralTexType: obj.proceduralTexType,
    proceduralScale: obj.proceduralScale,
    proceduralSeed: obj.proceduralSeed,
    proceduralColor2: obj.proceduralColor2,
    proceduralBump: obj.proceduralBump,
    proceduralRoughnessMod: obj.proceduralRoughnessMod,
    proceduralDensity: obj.proceduralDensity ?? 0.55,
    proceduralDetailSize: obj.proceduralDetailSize ?? 0.5,
    proceduralIrregularity: obj.proceduralIrregularity ?? 0.6,
  };

  return sanitizeMaterialPatch(raw);
}

/**
 * Clamps and validates all material fields into safe RayTraceEngine ranges.
 */
export function sanitizeMaterialPatch(raw: Partial<SceneObject>): Partial<SceneObject> {
  const rawTiling = Array.isArray(raw.tiling) ? raw.tiling : [1, 1];
  const tiling: [number, number] = [
    clampNum(rawTiling[0], 1, 0.1, 12),
    clampNum(rawTiling[1], 1, 0.1, 12),
  ];

  const procType: ProceduralTexType =
    typeof raw.proceduralTexType === 'string' &&
    VALID_PROCEDURAL_TYPES.has(raw.proceduralTexType as ProceduralTexType)
      ? (raw.proceduralTexType as ProceduralTexType)
      : 'none';

  const normalized: Partial<SceneObject> = {
    albedo: isValidHexColor(raw.albedo) ? raw.albedo : '#e5e5e5',
    roughness: clampNum(raw.roughness, 0.35, 0, 1),
    metallic: clampNum(raw.metallic, 0, 0, 1),

    clearcoat: clampNum(raw.clearcoat, 0, 0, 1),
    coatRoughness: clampNum(raw.coatRoughness, 0.05, 0, 1),

    emissionColor: isValidHexColor(raw.emissionColor) ? raw.emissionColor : '#ffffff',
    emissionIntensity: clampNum(raw.emissionIntensity, 0, 0, 500),
    focusPower: clampNum(raw.focusPower, 0, 0, 100),

    transmissive: Boolean(raw.transmissive),
    IOR: clampNum(raw.IOR, 1.5, 1.0, 4.0),
    dispersion: clampNum(raw.dispersion, 0, 0, 2.0),

    subsurface: clampNum(raw.subsurface, 0, 0, 1),
    subsurfaceColor: isValidHexColor(raw.subsurfaceColor) ? raw.subsurfaceColor : '#ff7744',
    subsurfaceRadius: clampNum(raw.subsurfaceRadius, 0.5, 0.01, 5.0),
    subsurfaceAnisotropy: clampNum(raw.subsurfaceAnisotropy, 0.2, -0.8, 0.8),

    iridescence: clampNum(raw.iridescence, 0, 0, 1),
    iridescenceThickness: clampNum(raw.iridescenceThickness, 450, 50, 1500),
    iridescenceIOR: clampNum(raw.iridescenceIOR, 1.38, 1.0, 3.0),

    sheen: clampNum(raw.sheen, 0, 0, 1),
    sheenColor: isValidHexColor(raw.sheenColor) ? raw.sheenColor : '#ffffff',
    sheenRoughness: clampNum(raw.sheenRoughness, 0.35, 0.05, 1),

    anisotropy: clampNum(raw.anisotropy, 0, 0, 0.98),
    anisotropyRotation: clampNum(raw.anisotropyRotation, 0, 0, 1),

    translucency: clampNum(raw.translucency, 0, 0, 1),
    retroreflection: clampNum(raw.retroreflection, 0, 0, 1),

    flakeAmount: clampNum(raw.flakeAmount, 0, 0, 1),
    flakeScale: clampNum(raw.flakeScale, 90, 5, 1000),
    flakeColor: isValidHexColor(raw.flakeColor) ? raw.flakeColor : '#e2e8f0',
    flakeIrregularity: clampNum(raw.flakeIrregularity, 0.85, 0, 1),
    flakeNormalStrength: clampNum(raw.flakeNormalStrength, 1.0, 0, 2.0),

    tiling,

    proceduralTexType: procType,
    proceduralScale: clampNum(raw.proceduralScale, 4, 0.2, 50),
    proceduralSeed: clampNum(raw.proceduralSeed, 0, 0, 100),
    proceduralColor2: isValidHexColor(raw.proceduralColor2) ? raw.proceduralColor2 : '#262626',
    proceduralBump: clampNum(raw.proceduralBump, 0, 0, 2),
    proceduralRoughnessMod: clampNum(raw.proceduralRoughnessMod, 0, -0.5, 0.5),
    proceduralDensity: clampNum(raw.proceduralDensity, 0.55, 0, 1),
    proceduralDetailSize: clampNum(raw.proceduralDetailSize, 0.5, 0, 1),
    proceduralIrregularity: clampNum(raw.proceduralIrregularity, 0.6, 0, 1),

    albedoMapId: -1,
    normalMapId: -1,
    roughnessMapId: -1,
    metallicMapId: -1,
  };

  if (typeof raw.enableMetallic === 'boolean') normalized.enableMetallic = raw.enableMetallic;
  if (typeof raw.enableClearcoat === 'boolean') normalized.enableClearcoat = raw.enableClearcoat;
  if (typeof raw.enableSubsurface === 'boolean') normalized.enableSubsurface = raw.enableSubsurface;
  if (typeof raw.enableIridescence === 'boolean') normalized.enableIridescence = raw.enableIridescence;
  if (typeof raw.enableSheen === 'boolean') normalized.enableSheen = raw.enableSheen;
  if (typeof raw.enableAnisotropy === 'boolean') normalized.enableAnisotropy = raw.enableAnisotropy;
  if (typeof raw.enableTranslucency === 'boolean') normalized.enableTranslucency = raw.enableTranslucency;
  if (typeof raw.enableRetroreflection === 'boolean') normalized.enableRetroreflection = raw.enableRetroreflection;
  if (typeof raw.enableFlakes === 'boolean') normalized.enableFlakes = raw.enableFlakes;
  if (typeof raw.enableEmission === 'boolean') normalized.enableEmission = raw.enableEmission;
  if (typeof raw.enableProceduralTex === 'boolean') normalized.enableProceduralTex = raw.enableProceduralTex;
  if (typeof raw.enableSurfaceMaps === 'boolean') normalized.enableSurfaceMaps = raw.enableSurfaceMaps;

  return {
    ...normalized,
    ...deriveMaterialEnableFlags(normalized),
  };
}

export function sanitizeRtmatFilename(name: string): string {
  const cleaned = name
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, '_')
    .replace(/^_+|_+$/g, '');
  return cleaned || 'custom_material';
}

export function encodeRtmatBinary(input: RtmatEncodeInput): Uint8Array {
  const cleanName = input.name.trim() || 'Custom Material';
  const cleanPatch = sanitizeMaterialPatch(input.material);
  const swatch = input.swatch || generateMaterialSwatch(cleanPatch);
  const textureSize = input.textureSize ?? 1024;

  const textureManifest: Partial<Record<TextureChannel, RtmatTextureManifestEntry>> = {};
  const textureChunks: { tag: string; payload: Uint8Array }[] = [];

  const channels: TextureChannel[] = ['albedo', 'normal', 'roughness', 'metallic'];
  for (const ch of channels) {
    const tex = input.textures?.[ch];
    if (!tex || tex.pngBytes.byteLength === 0) continue;
    if (!hasPngSignature(tex.pngBytes)) {
      throw new Error(`Embedded ${ch} texture is not a valid PNG payload.`);
    }
    textureManifest[ch] = {
      name: tex.name.trim() || `${cleanName} ${ch}`,
      size: textureSize,
    };
    textureChunks.push({
      tag: CHANNEL_TO_CHUNK[ch],
      payload: tex.pngBytes,
    });
  }

  const metaDoc: RtmatMetaDocument = {
    schemaVersion: 1,
    format: 'RTMAT',
    name: cleanName,
    createdAt: new Date().toISOString(),
    swatch,
    textureSize,
    material: cleanPatch,
    textures: textureManifest,
  };

  const encoder = new TextEncoder();
  const metaBytes = encoder.encode(JSON.stringify(metaDoc));

  const dataChunks: { tag: string; payload: Uint8Array }[] = [
    { tag: CHUNK_META, payload: metaBytes },
    ...textureChunks,
  ];
  const totalChunksWithCrc = dataChunks.length + 1;

  let bodyByteLength = 0;
  for (const ch of dataChunks) {
    bodyByteLength += 8 + ch.payload.byteLength;
  }
  const crcChunkSize = 8 + 4;
  const totalSize = RTMAT_HEADER_SIZE + bodyByteLength + crcChunkSize;

  const out = new Uint8Array(totalSize);
  const view = new DataView(out.buffer);

  out.set(RTMAT_MAGIC, 0);
  view.setUint32(8, RTMAT_VERSION, true);
  view.setUint32(12, RTMAT_FLAG_CRC32 | RTMAT_FLAG_PNG_TOP_DOWN, true);
  view.setUint32(16, totalChunksWithCrc, true);

  let offset = RTMAT_HEADER_SIZE;
  for (const ch of dataChunks) {
    for (let i = 0; i < 4; i++) {
      out[offset + i] = ch.tag.charCodeAt(i);
    }
    view.setUint32(offset + 4, ch.payload.byteLength, true);
    out.set(ch.payload, offset + 8);
    offset += 8 + ch.payload.byteLength;
  }

  const crcValue = computeCrc32(out, offset);
  for (let i = 0; i < 4; i++) {
    out[offset + i] = CHUNK_CRC3.charCodeAt(i);
  }
  view.setUint32(offset + 4, 4, true);
  view.setUint32(offset + 8, crcValue, true);

  return out;
}

export function parseRtmatBinary(bytes: Uint8Array): RtmatDecodedFile {
  if (bytes.byteLength < RTMAT_HEADER_SIZE) {
    throw new Error('Invalid .RTMAT file: file is too small or truncated.');
  }

  for (let i = 0; i < RTMAT_MAGIC.byteLength; i++) {
    if (bytes[i] !== RTMAT_MAGIC[i]) {
      throw new Error('Invalid .RTMAT file: unrecognized header signature.');
    }
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = view.getUint32(8, true);
  if (version !== RTMAT_VERSION) {
    throw new Error(`Unsupported .RTMAT format version (${version}).`);
  }

  const flags = view.getUint32(12, true);
  const chunkCount = view.getUint32(16, true);
  if (chunkCount < 1 || chunkCount > 64) {
    throw new Error('Invalid .RTMAT file: unexpected chunk count.');
  }

  let offset = RTMAT_HEADER_SIZE;
  const parsedChunks: { tag: string; payload: Uint8Array; startOffset: number }[] = [];
  let crcVerified = false;

  for (let c = 0; c < chunkCount; c++) {
    if (offset + 8 > bytes.byteLength) {
      throw new Error('Corrupt .RTMAT file: truncated chunk header.');
    }
    const tag = String.fromCharCode(
      bytes[offset],
      bytes[offset + 1],
      bytes[offset + 2],
      bytes[offset + 3]
    );
    const byteLength = view.getUint32(offset + 4, true);
    const payloadStart = offset + 8;
    const payloadEnd = payloadStart + byteLength;
    if (payloadEnd > bytes.byteLength) {
      throw new Error(`Corrupt .RTMAT file: chunk "${tag}" extends beyond end of file.`);
    }

    const payload = bytes.slice(payloadStart, payloadEnd);
    if (tag === CHUNK_CRC3) {
      if (byteLength !== 4) {
        throw new Error('Corrupt .RTMAT file: invalid CRC3 chunk length.');
      }
      const expectedCrc = view.getUint32(payloadStart, true);
      const actualCrc = computeCrc32(bytes, offset);
      if (expectedCrc !== actualCrc) {
        throw new Error('Corrupt .RTMAT file: checksum verification failed.');
      }
      crcVerified = true;
    } else {
      parsedChunks.push({ tag, payload, startOffset: offset });
    }

    offset = payloadEnd;
  }

  if ((flags & RTMAT_FLAG_CRC32) !== 0 && !crcVerified) {
    throw new Error('Corrupt .RTMAT file: missing required integrity checksum.');
  }

  let metaDoc: RtmatMetaDocument | null = null;
  const rawTextures = new Map<TextureChannel, Uint8Array>();
  const decoder = new TextDecoder('utf-8', { fatal: true });

  for (const { tag, payload } of parsedChunks) {
    if (tag === CHUNK_META) {
      let parsed: unknown;
      try {
        parsed = JSON.parse(decoder.decode(payload));
      } catch {
        throw new Error('Corrupt .RTMAT file: META chunk contains invalid JSON.');
      }
      if (!parsed || typeof parsed !== 'object' || !('material' in parsed)) {
        throw new Error('Invalid .RTMAT file: META chunk is missing material properties.');
      }
      metaDoc = parsed as RtmatMetaDocument;
    } else if (tag in CHUNK_TO_CHANNEL) {
      const channel = CHUNK_TO_CHANNEL[tag];
      if (!hasPngSignature(payload)) {
        throw new Error(`Invalid .RTMAT file: ${channel} texture chunk is not a valid PNG.`);
      }
      rawTextures.set(channel, payload);
    }
  }

  if (!metaDoc || typeof metaDoc.material !== 'object' || metaDoc.material === null) {
    throw new Error('Invalid .RTMAT file: missing META chunk.');
  }

  const sanitizedPatch = sanitizeMaterialPatch(metaDoc.material);
  if (rawTextures.size > 0 && metaDoc.material.enableSurfaceMaps === undefined) {
    sanitizedPatch.enableSurfaceMaps = true;
  }

  const textures: Partial<Record<TextureChannel, RtmatDecodedTexture>> = {};
  const cleanName =
    typeof metaDoc.name === 'string' && metaDoc.name.trim() ? metaDoc.name.trim() : 'Custom Material';

  rawTextures.forEach((pngBytes, channel) => {
    const manifestName = metaDoc?.textures?.[channel]?.name;
    textures[channel] = {
      channel,
      name:
        typeof manifestName === 'string' && manifestName.trim()
          ? manifestName.trim()
          : `${cleanName} (${channel})`,
      pngBytes,
    };
  });

  const swatch =
    typeof metaDoc.swatch === 'string' && metaDoc.swatch.trim()
      ? metaDoc.swatch.trim()
      : generateMaterialSwatch(sanitizedPatch);

  return {
    version,
    name: cleanName,
    createdAt:
      typeof metaDoc.createdAt === 'string' ? metaDoc.createdAt : new Date().toISOString(),
    swatch,
    textureSize:
      typeof metaDoc.textureSize === 'number' && metaDoc.textureSize > 0
        ? metaDoc.textureSize
        : 1024,
    materialPatch: sanitizedPatch,
    textures,
  };
}
