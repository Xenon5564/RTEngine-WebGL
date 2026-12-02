import { MaterialPreset } from './materialPresets';
import { createPreviewThumbnailFromPng } from './textureRegistry';
import { TextureChannel } from './types';

export interface CustomTextureAsset {
  name: string;
  pngBytes: Uint8Array;
  previewUrl: string;
  hash: string;
}

export interface CustomMaterialPreset extends MaterialPreset {
  category: 'Custom';
  createdAt: string;
  textures: Partial<Record<TextureChannel, CustomTextureAsset>>;
}

const DB_NAME = 'rtengine-v2-custom-materials';
const DB_VERSION = 1;
const STORE_NAME = 'presets';

interface StoredTextureRecord {
  name: string;
  pngBytes: ArrayBuffer;
  previewUrl: string;
  hash: string;
}

interface StoredPresetRecord {
  id: string;
  name: string;
  swatch: string;
  createdAt: string;
  patch: MaterialPreset['patch'];
  textures: Partial<Record<TextureChannel, StoredTextureRecord>>;
}

function openPresetDatabase(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') {
    return Promise.resolve(null);
  }
  return new Promise((resolve) => {
    try {
      const request = indexedDB.open(DB_NAME, DB_VERSION);
      request.onupgradeneeded = () => {
        const db = request.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME, { keyPath: 'id' });
        }
      };
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

function toExactArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return copy.buffer;
}

export async function loadCustomMaterialPresets(): Promise<CustomMaterialPreset[]> {
  const db = await openPresetDatabase();
  if (!db) return [];

  try {
    const records = await new Promise<StoredPresetRecord[]>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const store = tx.objectStore(STORE_NAME);
      const req = store.getAll();
      req.onsuccess = () => resolve((req.result as StoredPresetRecord[]) ?? []);
      req.onerror = () => reject(req.error);
    });

    const hydrated: CustomMaterialPreset[] = [];
    for (const rec of records) {
      if (!rec || !rec.id || !rec.patch) continue;
      const textures: Partial<Record<TextureChannel, CustomTextureAsset>> = {};
      const entries = Object.entries(rec.textures ?? {}) as [
        TextureChannel,
        StoredTextureRecord | undefined,
      ][];
      for (const [channel, tex] of entries) {
        if (!tex || !tex.pngBytes) continue;
        const pngBytes = new Uint8Array(tex.pngBytes);
        let previewUrl = tex.previewUrl;
        if (!previewUrl) {
          try {
            previewUrl = await createPreviewThumbnailFromPng(pngBytes);
          } catch {
            previewUrl = '';
          }
        }
        textures[channel] = {
          name: tex.name,
          pngBytes,
          previewUrl,
          hash: tex.hash,
        };
      }
      hydrated.push({
        id: rec.id,
        name: rec.name || 'Custom Material',
        category: 'Custom',
        swatch: rec.swatch || '#d8d8dc',
        createdAt: rec.createdAt || new Date().toISOString(),
        patch: rec.patch,
        textures,
      });
    }

    hydrated.sort((a, b) => b.createdAt.localeCompare(a.createdAt));
    return hydrated;
  } catch (err) {
    console.warn('Could not load custom .RTMAT presets from IndexedDB:', err);
    return [];
  } finally {
    db.close();
  }
}

export async function saveCustomMaterialPreset(preset: CustomMaterialPreset): Promise<void> {
  const db = await openPresetDatabase();
  if (!db) return;

  try {
    const storedTextures: Partial<Record<TextureChannel, StoredTextureRecord>> = {};
    const entries = Object.entries(preset.textures) as [
      TextureChannel,
      CustomTextureAsset | undefined,
    ][];
    for (const [channel, asset] of entries) {
      if (!asset) continue;
      storedTextures[channel] = {
        name: asset.name,
        pngBytes: toExactArrayBuffer(asset.pngBytes),
        previewUrl: asset.previewUrl,
        hash: asset.hash,
      };
    }

    const record: StoredPresetRecord = {
      id: preset.id,
      name: preset.name,
      swatch: preset.swatch,
      createdAt: preset.createdAt,
      patch: preset.patch,
      textures: storedTextures,
    };

    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const store = tx.objectStore(STORE_NAME);
      store.put(record);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch (err) {
    console.warn('Could not persist custom .RTMAT preset to IndexedDB:', err);
  } finally {
    db.close();
  }
}

export async function deleteCustomMaterialPreset(id: string): Promise<void> {
  const db = await openPresetDatabase();
  if (!db) return;

  try {
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const store = tx.objectStore(STORE_NAME);
      store.delete(id);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch (err) {
    console.warn('Could not delete custom .RTMAT preset from IndexedDB:', err);
  } finally {
    db.close();
  }
}
