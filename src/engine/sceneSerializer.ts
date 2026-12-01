import { makeSceneObject, ScenePreset } from './scenes';
import { CameraState, RenderSettings, SceneObject } from './types';

export interface SerializedSceneDocument {
  version: 1;
  id?: string;
  name: string;
  savedAt: string;
  camera: CameraState;
  settings: Partial<RenderSettings>;
  objects: SceneObject[];
}

const STORAGE_KEY = 'rtengine-v2-saved-scenes';

export function serializeSceneDocument(
  name: string,
  objects: SceneObject[],
  camera: CameraState,
  settings: RenderSettings
): SerializedSceneDocument {
  const cleanObjects = objects.map((obj) => {
    const copy: SceneObject = {
      ...obj,
      position: [...obj.position] as [number, number, number],
      rotation: [...obj.rotation] as [number, number, number],
      scale: [...obj.scale] as [number, number, number],
      tiling: [...obj.tiling] as [number, number],
    };
    // Omit heavy inline typed arrays from JSON unless small or asset-backed
    if (copy.meshAssetUrl) {
      delete copy.customMesh;
    } else if (copy.customMesh) {
      copy.customMesh = {
        name: copy.customMesh.name,
        vertices: Array.from(copy.customMesh.vertices) as unknown as Float32Array,
        normals: Array.from(copy.customMesh.normals) as unknown as Float32Array,
        uvs: Array.from(copy.customMesh.uvs) as unknown as Float32Array,
        tangents: Array.from(copy.customMesh.tangents) as unknown as Float32Array,
        indices: Array.from(copy.customMesh.indices) as unknown as Uint32Array,
      };
    }
    return copy;
  });

  return {
    version: 1,
    name: name.trim() || 'Untitled Scene',
    savedAt: new Date().toISOString(),
    camera: {
      position: [...camera.position] as [number, number, number],
      yaw: camera.yaw,
      pitch: camera.pitch,
    },
    settings: { ...settings },
    objects: cleanObjects,
  };
}

export function parseSceneDocument(
  rawText: string,
  defaultSettings: RenderSettings
): {
  name: string;
  camera: CameraState;
  settings: RenderSettings;
  objects: SceneObject[];
} {
  const parsed = JSON.parse(rawText) as Partial<SerializedSceneDocument>;
  if (!parsed || !Array.isArray(parsed.objects)) {
    throw new Error('Invalid scene JSON: missing objects array.');
  }

  const objects: SceneObject[] = parsed.objects.map((raw, idx) => {
    const restoredCustomMesh = raw.customMesh
      ? {
          name: raw.customMesh.name || raw.name || `Mesh ${idx + 1}`,
          vertices: new Float32Array(raw.customMesh.vertices as unknown as number[]),
          normals: new Float32Array(raw.customMesh.normals as unknown as number[]),
          uvs: new Float32Array(raw.customMesh.uvs as unknown as number[]),
          tangents: new Float32Array(raw.customMesh.tangents as unknown as number[]),
          indices: new Uint32Array(raw.customMesh.indices as unknown as number[]),
        }
      : undefined;

    return makeSceneObject({
      ...raw,
      id: raw.id || `obj-${Date.now()}-${idx}`,
      name: raw.name || `Object ${idx + 1}`,
      meshType: raw.meshType || 'box',
      customMesh: restoredCustomMesh,
    });
  });

  const cam = parsed.camera;
  const camera: CameraState = {
    position:
      cam && Array.isArray(cam.position) && cam.position.length === 3
        ? [Number(cam.position[0]) || 0, Number(cam.position[1]) || 2, Number(cam.position[2]) || -6]
        : [0, 2.5, -6],
    yaw: typeof cam?.yaw === 'number' ? cam.yaw : 0,
    pitch: typeof cam?.pitch === 'number' ? cam.pitch : 10,
  };

  const rawSettings: RenderSettings = {
    ...defaultSettings,
    ...(parsed.settings ?? {}),
    viewType: 0,
  };
  const settings: RenderSettings =
    rawSettings.environmentPreset === 'custom'
      ? { ...rawSettings, environmentPreset: 'studio', customHdriName: null }
      : rawSettings;

  return {
    name: typeof parsed.name === 'string' && parsed.name.trim() ? parsed.name.trim() : 'Imported Scene',
    camera,
    settings,
    objects,
  };
}

export function loadSavedSnapshots(): ScenePreset[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const list = JSON.parse(raw) as SerializedSceneDocument[];
    if (!Array.isArray(list)) return [];
    return list
      .filter((doc) => doc && Array.isArray(doc.objects))
      .map((doc, idx) => ({
        id: doc.id || `user-snapshot-${idx}`,
        name: doc.name || `Saved Scene ${idx + 1}`,
        subtitle: `Saved · ${doc.objects.length} objects`,
        camera: doc.camera,
        settings: doc.settings,
        objects: doc.objects.map((o, oIdx) =>
          makeSceneObject({
            ...o,
            id: o.id || `snap-obj-${idx}-${oIdx}`,
            customMesh: o.customMesh
              ? {
                  name: o.customMesh.name || o.name,
                  vertices: new Float32Array(o.customMesh.vertices as unknown as number[]),
                  normals: new Float32Array(o.customMesh.normals as unknown as number[]),
                  uvs: new Float32Array(o.customMesh.uvs as unknown as number[]),
                  tangents: new Float32Array(o.customMesh.tangents as unknown as number[]),
                  indices: new Uint32Array(o.customMesh.indices as unknown as number[]),
                }
              : undefined,
          })
        ),
      }));
  } catch {
    return [];
  }
}

export function persistSavedSnapshots(snapshots: ScenePreset[]): void {
  try {
    const docs = snapshots.map((s) => ({
      version: 1 as const,
      id: s.id,
      name: s.name,
      savedAt: new Date().toISOString(),
      camera: s.camera,
      settings: s.settings,
      objects: s.objects.map((obj) => {
        const copy = { ...obj };
        if (copy.meshAssetUrl) {
          delete copy.customMesh;
        } else if (copy.customMesh) {
          copy.customMesh = {
            name: copy.customMesh.name,
            vertices: Array.from(copy.customMesh.vertices) as unknown as Float32Array,
            normals: Array.from(copy.customMesh.normals) as unknown as Float32Array,
            uvs: Array.from(copy.customMesh.uvs) as unknown as Float32Array,
            tangents: Array.from(copy.customMesh.tangents) as unknown as Float32Array,
            indices: Array.from(copy.customMesh.indices) as unknown as Uint32Array,
          };
        }
        return copy;
      }),
    }));
    localStorage.setItem(STORAGE_KEY, JSON.stringify(docs));
  } catch (err) {
    console.warn('Could not persist scene snapshot to localStorage:', err);
  }
}
