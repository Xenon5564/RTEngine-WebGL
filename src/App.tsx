import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Download,
  PanelLeftClose,
  PanelLeftOpen,
  PanelRightClose,
  PanelRightOpen,
} from 'lucide-react';
import {
  BuiltinMeshType,
  BVHBuildResult,
  CameraState,
  GizmoMode,
  MeshData,
  RenderSettings,
  RenderStats,
  SceneObject,
  TextureChannel,
  UploadedTextureEntry,
  ViewType,
} from './engine/types';
import { makeSceneObject, SCENE_PRESETS, ScenePreset } from './engine/scenes';
import {
  buildSceneBVH,
  castRayCPU,
  packMaterialBuffer,
  rebuildLightsFromBVH,
  updateObjectTransformInBVH,
} from './engine/bvhBuilder';
import { parseOBJ } from './engine/objLoader';
import { computeCameraBasis, PathTracerBackend } from './engine/pathTracerBackend';
import { createPathTracerBackend } from './engine/pathTracerFactory';
import { DecodedHDRI, decodeHDRIFile } from './engine/hdriLoader';
import {
  computeTextureHash,
  createPreviewThumbnailFromPng,
  decodeImageToTextureLayer,
  encodeTextureLayerToPng,
  MAX_TEXTURE_LAYERS,
  rgbaToPreviewDataUrl,
  TEXTURE_ARRAY_SIZE,
} from './engine/textureRegistry';
import { generateFlakeNormalMapRgba } from './engine/flakeNormalGenerator';
import {
  encodeRtmatBinary,
  extractMaterialPatchFromObject,
  parseRtmatBinary,
  RtmatEncodeTextureInput,
  sanitizeRtmatFilename,
} from './engine/rtmatFormat';
import {
  CustomMaterialPreset,
  CustomTextureAsset,
  deleteCustomMaterialPreset,
  loadCustomMaterialPresets,
  saveCustomMaterialPreset,
} from './engine/customPresetStore';
import {
  loadSavedSnapshots,
  parseSceneDocument,
  persistSavedSnapshots,
  serializeSceneDocument,
} from './engine/sceneSerializer';
import { isMaterialFeatureEnabled, resolveEffectiveMaterial } from './engine/materialUtils';
import { MAX_RENDER_DIM, resolveTargetResolution } from './engine/resolutionUtils';
import { createEmptyVramStats, estimateEffectiveRaysPerSecond } from './engine/profilerUtils';
import { SceneInspectorPanel } from './components/SceneInspectorPanel';
import { RtmatFeedback } from './components/MaterialPresetLibrary';
import { RenderSettingsPanel } from './components/RenderSettingsPanel';
import { ProfilerOverlay } from './components/ProfilerOverlay';
import { ViewportGizmo } from './components/ViewportGizmo';

const INITIAL_PRESET = SCENE_PRESETS[0];

const EMPTY_SCENE_CAMERA: CameraState = {
  position: [0, 1.8, -5.0],
  yaw: 0,
  pitch: 6,
};

const DEFAULT_SETTINGS: RenderSettings = {
  preferredBackend: 'auto',
  resolutionPreset: '854x480',
  customResolution: [1920, 1080],
  bounces: 12,
  raysPerPixel: 1,
  noiseFloor: 0.05,
  environmentMapIntensity: 0.15,
  environmentPreset: 'dark',
  ambientIOR: 1.0,
  hdriRotation: 0,
  customHdriName: null,
  sunElevation: 28,
  sunAzimuth: 145,
  skyTurbidity: 2.8,
  sunIntensity: 1.4,
  glassCausticsEnabled: true,
  causticIntensity: 1.35,
  enableNEE: true,
  enableReSTIR: true,
  enableDenoiser: true,
  denoiserStrength: 0.9,
  temporalReprojection: true,
  interactivePreviewScale: 0.75,
  exposure: 0.0,
  toneMapper: 'aces',
  bloomEnabled: true,
  bloomIntensity: 0.25,
  bloomThreshold: 1.15,
  contrast: 1.04,
  saturation: 1.05,
  temperature: 0.0,
  vignette: 0.18,
  chromaticAberration: 0.0,
  lensDistortion: 0.0,
  fogEnabled: false,
  fogDensity: 0.035,
  fogRadius: 16,
  fogHeightFalloff: 0.12,
  fogColor: '#d8e4f2',
  fogAnisotropy: 0.55,
  autoFocus: false,
  focusDistance: 9.0,
  apertureSize: 0.0,
  apertureBlades: 0,
  apertureRotation: 0,
  fieldOfView: 52,
  viewType: 0,
  showProfiler: true,
  ...INITIAL_PRESET.settings,
};

const INITIAL_UPLOADED_TEXTURES: Record<TextureChannel, UploadedTextureEntry[]> = {
  albedo: [
    {
      id: 0,
      channel: 'albedo',
      name: 'Tile Checker (Default)',
      previewUrl: '/assets/images.jpeg',
    },
  ],
  normal: [
    {
      id: 0,
      channel: 'normal',
      name: 'Tile Ripple (Default)',
      previewUrl: '/assets/NormalMap.png',
    },
  ],
  roughness: [],
  metallic: [],
};

export function App() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const viewportRef = useRef<HTMLDivElement>(null);
  const engineRef = useRef<PathTracerBackend | null>(null);
  const bvhRef = useRef<BVHBuildResult | null>(null);
  const assetCacheRef = useRef<Map<string, MeshData>>(new Map());
  const frameHistoryRef = useRef<number[]>([]);
  const customHdriRef = useRef<DecodedHDRI | null>(null);
  const uploadedTexturePixelsRef = useRef<Map<string, Uint8Array>>(new Map());
  const textureHashToLayerRef = useRef<Map<string, number>>(new Map());
  const textureLayerLastUsedRef = useRef<Map<string, number>>(new Map());
  const textureUseCounterRef = useRef(0);
  const isCameraMovingRef = useRef(false);
  const sahRefitDirtyRef = useRef(false);
  const bvhBuildSeqRef = useRef(0);
  const motionTimeoutRef = useRef<number | null>(null);

  const [activeSceneId, setActiveSceneId] = useState<string>(INITIAL_PRESET.id);
  const [customSceneName, setCustomSceneName] = useState<string | null>(null);
  const [savedSnapshots, setSavedSnapshots] = useState<ScenePreset[]>(() => loadSavedSnapshots());
  const [customPresets, setCustomPresets] = useState<CustomMaterialPreset[]>([]);
  const [rtmatBusy, setRtmatBusy] = useState(false);
  const [rtmatFeedback, setRtmatFeedback] = useState<RtmatFeedback | null>(null);
  const [uploadedTextures, setUploadedTextures] = useState<
    Record<TextureChannel, UploadedTextureEntry[]>
  >(INITIAL_UPLOADED_TEXTURES);
  const uploadedTexturesRef = useRef(uploadedTextures);
  uploadedTexturesRef.current = uploadedTextures;
  const [hdriLoading, setHdriLoading] = useState(false);
  const [hdriError, setHdriError] = useState<string | null>(null);
  const [objects, setObjects] = useState<SceneObject[]>(() =>
    structuredClone(INITIAL_PRESET.objects)
  );
  const [selectedObjectId, setSelectedObjectId] = useState<string | null>(
    INITIAL_PRESET.objects[INITIAL_PRESET.objects.length - 1]?.id ?? null
  );
  const [gizmoMode, setGizmoMode] = useState<GizmoMode>('translate');
  const [viewportSize, setViewportSize] = useState<[number, number]>([854, 480]);
  const [settings, setSettings] = useState<RenderSettings>(DEFAULT_SETTINGS);
  const [camera, setCamera] = useState<CameraState>(INITIAL_PRESET.camera);
  const [isPaused, setIsPaused] = useState(false);
  const [showLeftPanel, setShowLeftPanel] = useState(true);
  const [showRightPanel, setShowRightPanel] = useState(true);
  const [maxTextureSize, setMaxTextureSize] = useState<number>(MAX_RENDER_DIM);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [backendNotice, setBackendNotice] = useState<string | null>(null);
  const [backendRestoreSeq, setBackendRestoreSeq] = useState(0);
  const [contextLost, setContextLost] = useState(false);

  const [stats, setStats] = useState<RenderStats>({
    backend: 'webgl2',
    denoiserLabel: 'A-Trous',
    globalSampleCount: 0,
    currentRenderTime: 0,
    fps: 0,
    vertexCount: 0,
    triangleCount: 0,
    primitiveCount: 0,
    nodeCount: 0,
    buildTimeMs: 0,
    bvhTimeMs: 0,
    maxDepth: 0,
    avgLeafTriangles: 0,
    sahCost: 0,
    lightCount: 0,
    totalLightArea: 0,
    traceMs: 0,
    denoiseMs: 0,
    displayMs: 0,
    totalFrameMs: 0,
    isGpuTimer: false,
    raysPerSecond: 0,
    frameHistory: [],
    resolution: [854, 480],
    vram: createEmptyVramStats(),
  });

  const cameraRef = useRef(camera);
  cameraRef.current = camera;
  const settingsRef = useRef(settings);
  settingsRef.current = settings;
  const isPausedRef = useRef(isPaused);
  isPausedRef.current = isPaused;
  const objectsRef = useRef(objects);
  objectsRef.current = objects;
  const selectedObjectIdRef = useRef(selectedObjectId);
  selectedObjectIdRef.current = selectedObjectId;
  const keysPressedRef = useRef<Set<string>>(new Set());
  const dragStateRef = useRef<{
    active: boolean;
    startX: number;
    startY: number;
    lastX: number;
    lastY: number;
    moved: boolean;
  }>({ active: false, startX: 0, startY: 0, lastX: 0, lastY: 0, moved: false });

  const rebuildBVH = useCallback(async (sceneObjs: SceneObject[]) => {
    const buildSeq = ++bvhBuildSeqRef.current;
    sahRefitDirtyRef.current = false;
    for (const obj of sceneObjs) {
      if (obj.meshType === 'custom' && obj.meshAssetUrl && !assetCacheRef.current.has(obj.meshAssetUrl)) {
        try {
          const resp = await fetch(obj.meshAssetUrl);
          if (resp.ok) {
            const text = await resp.text();
            const parsed = parseOBJ(text, obj.name, true);
            assetCacheRef.current.set(obj.meshAssetUrl, parsed);
          }
        } catch (err) {
          console.error('Failed to load mesh asset:', obj.meshAssetUrl, err);
        }
      }
    }

    if (buildSeq !== bvhBuildSeqRef.current) {
      return;
    }

    const result = buildSceneBVH(sceneObjs, assetCacheRef.current, 4);
    if (buildSeq !== bvhBuildSeqRef.current) {
      return;
    }

    bvhRef.current = result;

    if (engineRef.current) {
      engineRef.current.uploadScene(result);
    }

    setStats((prev) => ({
      ...prev,
      vertexCount: result.vertexCount,
      triangleCount: result.triangleCount,
      primitiveCount: result.primitiveCount,
      nodeCount: result.nodeCount,
      maxDepth: result.maxDepth,
      avgLeafTriangles: result.avgLeafTriangles,
      sahCost: result.sahCost,
      lightCount: result.lightCount,
      totalLightArea: result.totalLightArea,
      buildTimeMs: result.buildTimeMs,
      bvhTimeMs: result.bvhTimeMs,
      vram: engineRef.current ? engineRef.current.getVramStats() : prev.vram,
    }));
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    let cancelled = false;
    setBackendError(null);
    setContextLost(false);

    const onContextLost = (e: Event) => {
      e.preventDefault();
      if (!cancelled) {
        setContextLost(true);
      }
    };
    const onContextRestored = () => {
      if (!cancelled) {
        setContextLost(false);
        setBackendRestoreSeq((n) => n + 1);
      }
    };

    canvas.addEventListener('webglcontextlost', onContextLost);
    canvas.addEventListener('webglcontextrestored', onContextRestored);

    const initTimer = window.setTimeout(async () => {
      if (cancelled) return;
      try {
        const res = await createPathTracerBackend(
          canvas,
          settings.preferredBackend,
          (lostMessage) => {
            if (!cancelled) {
              engineRef.current = null;
              setBackendError(`WebGPU device lost: ${lostMessage}`);
            }
          }
        );
        if (cancelled) {
          res.backend.dispose();
          return;
        }
        engineRef.current = res.backend;
        setBackendError(null);
        setBackendNotice(res.fallbackReason);
        setMaxTextureSize(res.backend.getMaxTextureSize());
        setStats((prev) => ({
          ...prev,
          backend: res.backend.backendType,
          denoiserLabel: res.backend.denoiserLabel,
          globalSampleCount: 0,
          vram: res.backend.getVramStats(),
        }));
        if (customHdriRef.current) {
          res.backend.uploadCustomHDRI(customHdriRef.current);
        }
        uploadedTexturePixelsRef.current.forEach((rgba, key) => {
          const [ch, idxStr] = key.split(':');
          res.backend.uploadSurfaceTextureLayer(ch as TextureChannel, Number(idxStr), rgba);
        });
        syncResolution();
        rebuildBVH(objectsRef.current);
      } catch (err) {
        if (!cancelled) {
          setBackendNotice(null);
          setBackendError(
            err instanceof Error ? err.message : 'Failed to initialize path tracer backend.'
          );
        }
      }
    }, 0);

    return () => {
      cancelled = true;
      window.clearTimeout(initTimer);
      canvas.removeEventListener('webglcontextlost', onContextLost);
      canvas.removeEventListener('webglcontextrestored', onContextRestored);
      if (motionTimeoutRef.current !== null) {
        window.clearTimeout(motionTimeoutRef.current);
        motionTimeoutRef.current = null;
      }
      engineRef.current?.dispose();
      engineRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [settings.preferredBackend, backendRestoreSeq]);

  useEffect(() => {
    let active = true;
    loadCustomMaterialPresets().then((loaded) => {
      if (active && loaded.length > 0) {
        setCustomPresets(loaded);
      }
    });
    return () => {
      active = false;
    };
  }, []);

  const triggerMotionPreview = useCallback(() => {
    const engine = engineRef.current;
    if (!engine) return;
    if (!isCameraMovingRef.current) {
      isCameraMovingRef.current = true;
      const scale = settingsRef.current.interactivePreviewScale;
      if (scale < 1) {
        engine.setPreviewScale(scale);
      }
    }
    if (motionTimeoutRef.current !== null) {
      window.clearTimeout(motionTimeoutRef.current);
    }
    motionTimeoutRef.current = window.setTimeout(() => {
      isCameraMovingRef.current = false;
      motionTimeoutRef.current = null;
      const eng = engineRef.current;
      if (sahRefitDirtyRef.current) {
        sahRefitDirtyRef.current = false;
        if (eng) eng.setPreviewScale(1);
        rebuildBVH(objectsRef.current);
      } else if (eng) {
        eng.setPreviewScale(1);
        eng.clearAccumulator();
      }
    }, 140);
  }, [rebuildBVH]);

  const syncResolution = useCallback(() => {
    const engine = engineRef.current;
    if (!engine) return;
    const rect = viewportRef.current?.getBoundingClientRect();
    const vpSize: [number, number] | null =
      rect && rect.width > 0 && rect.height > 0 ? [rect.width, rect.height] : null;
    const [w, h] = resolveTargetResolution(
      settingsRef.current.resolutionPreset,
      settingsRef.current.customResolution,
      vpSize,
      engine.getMaxTextureSize()
    );
    engine.resize(w, h);
    setStats((prev) => ({ ...prev, resolution: [w, h], vram: engine.getVramStats() }));
  }, []);

  useEffect(() => {
    syncResolution();
    window.addEventListener('resize', syncResolution);
    return () => window.removeEventListener('resize', syncResolution);
  }, [
    settings.resolutionPreset,
    settings.customResolution,
    showLeftPanel,
    showRightPanel,
    syncResolution,
  ]);

  useEffect(() => {
    const el = viewportRef.current;
    if (!el) return;
    const updateSize = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setViewportSize([rect.width, rect.height]);
      }
    };
    updateSize();
    const ro = new ResizeObserver(updateSize);
    ro.observe(el);
    return () => ro.disconnect();
  }, [showLeftPanel, showRightPanel]);

  useEffect(() => {
    let rafId = 0;
    let swTimerId: number | null = null;
    let disposed = false;
    let lastTime = performance.now();
    let fpsFrames = 0;
    let fpsLast = performance.now();
    let currentFps = 0;

    const scheduleNext = (isSw: boolean) => {
      if (disposed) return;
      if (isSw) {
        swTimerId = window.setTimeout(() => {
          if (!disposed) rafId = requestAnimationFrame(tick);
        }, 160);
      } else {
        rafId = requestAnimationFrame(tick);
      }
    };

    const tick = (now: number) => {
      if (disposed) return;
      const dt = Math.min(0.1, (now - lastTime) / 1000);
      lastTime = now;

      const engine = engineRef.current;
      const isHidden = typeof document !== 'undefined' && document.hidden;
      if (engine && bvhRef.current && !contextLost && !backendError && !isHidden) {
        const keys = keysPressedRef.current;
        let moveX = 0, moveY = 0, moveZ = 0;
        const speed = (keys.has('ShiftLeft') || keys.has('ShiftRight') ? 10.0 : 4.5) * dt;
        const basis = computeCameraBasis(cameraRef.current);

        if (keys.has('KeyW')) {
          moveX += basis.forward[0]; moveY += basis.forward[1]; moveZ += basis.forward[2];
        }
        if (keys.has('KeyS')) {
          moveX -= basis.forward[0]; moveY -= basis.forward[1]; moveZ -= basis.forward[2];
        }
        if (keys.has('KeyD')) {
          moveX += basis.right[0]; moveY += basis.right[1]; moveZ += basis.right[2];
        }
        if (keys.has('KeyA')) {
          moveX -= basis.right[0]; moveY -= basis.right[1]; moveZ -= basis.right[2];
        }
        if (keys.has('Space') || keys.has('KeyE')) {
          moveX += basis.up[0]; moveY += basis.up[1]; moveZ += basis.up[2];
        }
        if (keys.has('ControlLeft') || keys.has('KeyQ') || keys.has('KeyC')) {
          moveX -= basis.up[0]; moveY -= basis.up[1]; moveZ -= basis.up[2];
        }

        if (moveX !== 0 || moveY !== 0 || moveZ !== 0) {
          const nextPos: [number, number, number] = [
            cameraRef.current.position[0] + moveX * speed,
            cameraRef.current.position[1] + moveY * speed,
            cameraRef.current.position[2] + moveZ * speed,
          ];
          const nextCam = { ...cameraRef.current, position: nextPos };
          cameraRef.current = nextCam;
          setCamera(nextCam);
          triggerMotionPreview();
          engine.clearAccumulator();
        }

        if (settingsRef.current.autoFocus && engine.globalSampleCount === 0) {
          const hit = castRayCPU(bvhRef.current, cameraRef.current.position, basis.forward);
          const nextFocus = hit.distance < 100 ? Number(hit.distance.toFixed(2)) : 25.0;
          if (Math.abs(nextFocus - settingsRef.current.focusDistance) > 0.05) {
            const nextSettings = { ...settingsRef.current, focusDistance: nextFocus };
            settingsRef.current = nextSettings;
            setSettings(nextSettings);
          }
        }

        engine.renderStep(
          cameraRef.current,
          settingsRef.current,
          !isPausedRef.current,
          isCameraMovingRef.current
        );

        fpsFrames++;
        if (now - fpsLast >= 200) {
          const elapsed = now - fpsLast;
          const framesInWindow = Math.max(1, fpsFrames);
          const avgFrameMs = elapsed / framesInWindow;
          currentFps = Math.round((framesInWindow * 1000) / elapsed);
          fpsFrames = 0;
          fpsLast = now;

          const timings = engine.getPassTimings();
          const [resW, resH] = engine.getResolution();
          const raysPerSecond = estimateEffectiveRaysPerSecond({
            width: resW,
            height: resH,
            raysPerPixel: settingsRef.current.raysPerPixel,
            bounces: settingsRef.current.bounces,
            enableNEE: settingsRef.current.enableNEE,
            isPaused: isPausedRef.current,
            avgFrameMs,
          });

          const hist = frameHistoryRef.current;
          hist.push(timings.totalFrameMs > 0 ? timings.totalFrameMs : avgFrameMs);
          if (hist.length > 60) hist.shift();

          setStats((prev) => ({
            ...prev,
            globalSampleCount: engine.globalSampleCount,
            currentRenderTime: engine.getCurrentRenderTime(),
            fps: currentFps,
            traceMs: timings.traceMs,
            denoiseMs: timings.denoiseMs,
            displayMs: timings.displayMs,
            totalFrameMs: timings.totalFrameMs,
            isGpuTimer: timings.isGpuTimer,
            raysPerSecond,
            frameHistory: [...hist],
            resolution: [resW, resH],
            vram: engine.getVramStats(),
          }));
        }
      }

      scheduleNext(Boolean(engine?.isSoftwareGl));
    };

    rafId = requestAnimationFrame(tick);
    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      if (swTimerId !== null) window.clearTimeout(swTimerId);
    };
  }, [contextLost, backendError]);

  const handleSelectScene = (sceneId: string) => {
    const preset =
      SCENE_PRESETS.find((p) => p.id === sceneId) ??
      savedSnapshots.find((s) => s.id === sceneId);
    if (!preset) return;
    const nextObjects = structuredClone(preset.objects);
    objectsRef.current = nextObjects;
    setActiveSceneId(preset.id);
    setCustomSceneName(null);
    setObjects(nextObjects);
    setSelectedObjectId(nextObjects[nextObjects.length - 1]?.id ?? null);
    setCamera(preset.camera);
    setSettings((prev) => ({
      ...DEFAULT_SETTINGS,
      ...preset.settings,
      preferredBackend: prev.preferredBackend,
      customHdriName: prev.customHdriName,
      resolutionPreset: prev.resolutionPreset,
      customResolution: prev.customResolution,
      showProfiler: prev.showProfiler,
      viewType: 0,
    }));
    rebuildBVH(nextObjects);
  };

  const handleCreateEmptyScene = () => {
    setActiveSceneId('empty-scene');
    setCustomSceneName('Empty Scene');
    objectsRef.current = [];
    setObjects([]);
    setSelectedObjectId(null);
    setCamera(EMPTY_SCENE_CAMERA);
    setSettings((prev) => ({
      ...DEFAULT_SETTINGS,
      preferredBackend: prev.preferredBackend,
      environmentPreset: 'studio',
      environmentMapIntensity: 1.0,
      customHdriName: prev.customHdriName,
      resolutionPreset: prev.resolutionPreset,
      customResolution: prev.customResolution,
      showProfiler: prev.showProfiler,
      viewType: 0,
    }));
    rebuildBVH([]);
  };

  const handleUpdateMaterial = (id: string, patch: Partial<SceneObject>) => {
    const prev = objectsRef.current;
    const target = prev.find((obj) => obj.id === id);
    if (!target) return;

    const updated = { ...target, ...patch };
    const effPrev = resolveEffectiveMaterial(target);
    const effNext = resolveEffectiveMaterial(updated);
    const next = prev.map((obj) => (obj.id === id ? updated : obj));
    objectsRef.current = next;
    setObjects(next);

    const needsBvhRebuild =
      effNext.transmissive !== effPrev.transmissive ||
      (effNext.subsurface > 0.001) !== (effPrev.subsurface > 0.001) ||
      (effNext.translucency > 0.001) !== (effPrev.translucency > 0.001);

    if (needsBvhRebuild) {
      rebuildBVH(next);
    } else if (engineRef.current) {
      engineRef.current.updateMaterials(packMaterialBuffer(next));
      const emissionTouched =
        effNext.emissionIntensity !== effPrev.emissionIntensity ||
        (effNext.emissionIntensity > 0.001 &&
          (effNext.emissionColor !== effPrev.emissionColor ||
            effNext.focusPower !== effPrev.focusPower));
      if (emissionTouched && bvhRef.current) {
        const lightsInfo = rebuildLightsFromBVH(bvhRef.current, next);
        engineRef.current.updateLights(lightsInfo);
        setStats((s) => ({
          ...s,
          lightCount: lightsInfo.lightCount,
          totalLightArea: lightsInfo.totalLightArea,
        }));
      }
    }
  };

  const allocateWritableTextureLayer = useCallback((channel: TextureChannel): number => {
    const existingIds = new Set(uploadedTexturesRef.current[channel].map((e) => e.id));
    for (let id = 1; id < MAX_TEXTURE_LAYERS; id++) {
      if (!existingIds.has(id)) {
        return id;
      }
    }

    const activeIds = new Set<number>();
    for (const obj of objectsRef.current) {
      const mapId =
        channel === 'albedo'
          ? obj.albedoMapId
          : channel === 'normal'
            ? obj.normalMapId
            : channel === 'roughness'
              ? obj.roughnessMapId
              : obj.metallicMapId;
      if (mapId > 0) activeIds.add(mapId);
    }

    let bestUnused = -1;
    let bestUnusedAge = Infinity;
    let oldestAny = 1;
    let oldestAnyAge = Infinity;
    for (let id = 1; id < MAX_TEXTURE_LAYERS; id++) {
      const age = textureLayerLastUsedRef.current.get(`${channel}:${id}`) ?? 0;
      if (!activeIds.has(id) && age < bestUnusedAge) {
        bestUnusedAge = age;
        bestUnused = id;
      }
      if (age < oldestAnyAge) {
        oldestAnyAge = age;
        oldestAny = id;
      }
    }
    return bestUnused >= 1 ? bestUnused : oldestAny;
  }, []);

  const registerTextureLayerInState = useCallback(
    (
      channel: TextureChannel,
      layerId: number,
      name: string,
      rgba: Uint8Array,
      previewUrl: string,
      hash?: string
    ) => {
      uploadedTexturePixelsRef.current.set(`${channel}:${layerId}`, rgba);
      textureLayerLastUsedRef.current.set(`${channel}:${layerId}`, ++textureUseCounterRef.current);
      if (hash) {
        for (const [key, val] of textureHashToLayerRef.current.entries()) {
          if (key.startsWith(`${channel}:`) && val === layerId) {
            textureHashToLayerRef.current.delete(key);
          }
        }
        textureHashToLayerRef.current.set(`${channel}:${hash}`, layerId);
      }

      engineRef.current?.uploadSurfaceTextureLayer(channel, layerId, rgba);

      const entry: UploadedTextureEntry = {
        id: layerId,
        channel,
        name,
        previewUrl,
      };
      const prevList = uploadedTexturesRef.current[channel];
      const hasExisting = prevList.some((item) => item.id === layerId);
      const updatedList = hasExisting
        ? prevList.map((item) => (item.id === layerId ? entry : item))
        : [...prevList, entry];
      const nextState = { ...uploadedTexturesRef.current, [channel]: updatedList };
      uploadedTexturesRef.current = nextState;
      setUploadedTextures(nextState);
    },
    []
  );

  const ensureCustomTextureLayer = useCallback(
    async (channel: TextureChannel, asset: CustomTextureAsset): Promise<number> => {
      const hashKey = `${channel}:${asset.hash}`;
      const existingLayer = textureHashToLayerRef.current.get(hashKey);
      if (
        existingLayer !== undefined &&
        uploadedTexturePixelsRef.current.has(`${channel}:${existingLayer}`)
      ) {
        textureLayerLastUsedRef.current.set(
          `${channel}:${existingLayer}`,
          ++textureUseCounterRef.current
        );
        return existingLayer;
      }

      const copy = new Uint8Array(asset.pngBytes.byteLength);
      copy.set(asset.pngBytes);
      const blob = new Blob([copy.buffer], { type: 'image/png' });
      const decoded = await decodeImageToTextureLayer(blob);
      const layerId = allocateWritableTextureLayer(channel);
      registerTextureLayerInState(
        channel,
        layerId,
        asset.name,
        decoded.rgba,
        asset.previewUrl || decoded.previewUrl,
        asset.hash
      );
      return layerId;
    },
    [allocateWritableTextureLayer, registerTextureLayerInState]
  );

  const getChannelLayerPixels = useCallback(
    async (channel: TextureChannel, layerId: number): Promise<Uint8Array | null> => {
      const key = `${channel}:${layerId}`;
      const cached = uploadedTexturePixelsRef.current.get(key);
      if (cached) return cached;

      if (layerId === 0) {
        const defaultEntry = INITIAL_UPLOADED_TEXTURES[channel].find((e) => e.id === 0);
        if (defaultEntry?.previewUrl) {
          const decoded = await decodeImageToTextureLayer(defaultEntry.previewUrl);
          uploadedTexturePixelsRef.current.set(key, decoded.rgba);
          return decoded.rgba;
        }
      }
      return null;
    },
    []
  );

  const handleUploadSurfaceTexture = async (
    objectId: string,
    channel: TextureChannel,
    file: File
  ) => {
    try {
      const decoded = await decodeImageToTextureLayer(file);
      const cleanName = file.name.replace(/\.[^.]+$/, '') || 'Custom Texture';
      const hash = computeTextureHash(decoded.rgba);
      const existingLayer = textureHashToLayerRef.current.get(`${channel}:${hash}`);
      const nextId =
        existingLayer !== undefined &&
        uploadedTexturePixelsRef.current.has(`${channel}:${existingLayer}`)
          ? existingLayer
          : allocateWritableTextureLayer(channel);

      registerTextureLayerInState(
        channel,
        nextId,
        cleanName,
        decoded.rgba,
        decoded.previewUrl,
        hash
      );

      const targetObj = objectsRef.current.find((o) => o.id === objectId);
      const shouldResetDefaultTint =
        channel === 'albedo' &&
        targetObj &&
        targetObj.albedoMapId < 0 &&
        (targetObj.albedo === '#e8a848' || targetObj.albedo === '#e5e5e5' || targetObj.albedo === '#d8d8dc');
      const patch: Partial<SceneObject> =
        channel === 'albedo'
          ? {
              enableSurfaceMaps: true,
              albedoMapId: nextId,
              ...(shouldResetDefaultTint ? { albedo: '#ffffff' } : {}),
            }
          : channel === 'normal'
            ? { enableSurfaceMaps: true, normalMapId: nextId }
            : channel === 'roughness'
              ? {
                  enableSurfaceMaps: true,
                  roughnessMapId: nextId,
                  roughness: targetObj && targetObj.roughness < 0.05 ? 1.0 : targetObj?.roughness,
                }
              : { enableSurfaceMaps: true, metallicMapId: nextId };
      handleUpdateMaterial(objectId, patch);
    } catch (err) {
      console.error('Failed to decode surface texture:', err);
    }
  };

  const handleGenerateFlakeNormalMap = async (objectId: string) => {
    const targetObj = objectsRef.current.find((o) => o.id === objectId);
    if (!targetObj) return null;

    const rgba = generateFlakeNormalMapRgba(
      {
        flakeAmount: targetObj.flakeAmount,
        flakeScale: targetObj.flakeScale,
        flakeIrregularity: targetObj.flakeIrregularity ?? 0.85,
        flakeNormalStrength: targetObj.flakeNormalStrength ?? 1.0,
      },
      TEXTURE_ARRAY_SIZE
    );
    const hash = computeTextureHash(rgba);
    const existingLayer = textureHashToLayerRef.current.get(`normal:${hash}`);
    const nextId =
      existingLayer !== undefined &&
      uploadedTexturePixelsRef.current.has(`normal:${existingLayer}`)
        ? existingLayer
        : allocateWritableTextureLayer('normal');

    const previewUrl = rgbaToPreviewDataUrl(rgba, TEXTURE_ARRAY_SIZE);
    const cleanLabel = `${targetObj.name} Flake Normals`.trim();
    registerTextureLayerInState('normal', nextId, cleanLabel, rgba, previewUrl, hash);

    const pngBytes = await encodeTextureLayerToPng(rgba, TEXTURE_ARRAY_SIZE);
    const filename = `${sanitizeRtmatFilename(targetObj.name || 'flakes')}_flake_normal.png`;
    return {
      layerId: nextId,
      previewUrl,
      pngBytes,
      filename,
    };
  };

  const handleUploadHDRI = async (file: File) => {
    setHdriLoading(true);
    setHdriError(null);
    try {
      const decoded = await decodeHDRIFile(file);
      customHdriRef.current = decoded;
      engineRef.current?.uploadCustomHDRI(decoded);
      setSettings((prev) => ({
        ...prev,
        environmentPreset: 'custom',
        customHdriName: file.name,
      }));
    } catch (err) {
      setHdriError(err instanceof Error ? err.message : 'Failed to decode HDRI file.');
    } finally {
      setHdriLoading(false);
    }
  };

  const handleClearHDRI = () => {
    customHdriRef.current = null;
    setHdriError(null);
    engineRef.current?.clearCustomHDRI();
    setSettings((prev) => ({
      ...prev,
      customHdriName: null,
      environmentPreset: prev.environmentPreset === 'custom' ? 'studio' : prev.environmentPreset,
    }));
  };

  const handleUpdateTransform = (id: string, patch: Partial<SceneObject>) => {
    triggerMotionPreview();
    const prev = objectsRef.current;
    const next = prev.map((obj) => (obj.id === id ? { ...obj, ...patch } : obj));
    objectsRef.current = next;
    setObjects(next);

    const bvh = bvhRef.current;
    const engine = engineRef.current;
    const refit = bvh ? updateObjectTransformInBVH(bvh, next, id) : null;

    if (refit && engine && bvh) {
      sahRefitDirtyRef.current = true;
      const lightsInfo = refit.lightsUpdated
        ? {
            lights: bvh.lights,
            lightCount: bvh.lightCount,
            totalLightArea: bvh.totalLightArea,
            totalLightFlux: bvh.totalLightFlux,
          }
        : undefined;
      if (refit.kind === 'primitive') {
        engine.updatePrimitiveTransform(bvh.primitives, bvh.nodes, bvh.materials, lightsInfo);
      } else {
        engine.updateMeshTransform(
          bvh.vertices,
          bvh.normals,
          bvh.tangents,
          bvh.nodes,
          bvh.materials,
          lightsInfo
        );
      }
      if (lightsInfo) {
        setStats((s) => ({
          ...s,
          lightCount: lightsInfo.lightCount,
          totalLightArea: lightsInfo.totalLightArea,
        }));
      }
    } else {
      rebuildBVH(next);
    }
  };

  const handleApplyMaterialPreset = (id: string, patch: Partial<SceneObject>) => {
    const prev = objectsRef.current;
    const target = prev.find((obj) => obj.id === id);
    if (!target) return;

    const updated = { ...target, ...patch };
    const effPrev = resolveEffectiveMaterial(target);
    const effNext = resolveEffectiveMaterial(updated);
    const next = prev.map((obj) => (obj.id === id ? updated : obj));
    objectsRef.current = next;
    setObjects(next);

    const needsBvhRebuild =
      effNext.transmissive !== effPrev.transmissive ||
      (effNext.subsurface > 0.001) !== (effPrev.subsurface > 0.001) ||
      (effNext.translucency > 0.001) !== (effPrev.translucency > 0.001) ||
      (effNext.emissionIntensity > 0.001) !== (effPrev.emissionIntensity > 0.001);

    if (needsBvhRebuild) {
      rebuildBVH(next);
    } else if (engineRef.current) {
      engineRef.current.updateMaterials(packMaterialBuffer(next));
      if (
        bvhRef.current &&
        (effNext.emissionIntensity !== effPrev.emissionIntensity ||
          effNext.emissionColor !== effPrev.emissionColor ||
          effNext.focusPower !== effPrev.focusPower)
      ) {
        const lightsInfo = rebuildLightsFromBVH(bvhRef.current, next);
        engineRef.current.updateLights(lightsInfo);
        setStats((s) => ({
          ...s,
          lightCount: lightsInfo.lightCount,
          totalLightArea: lightsInfo.totalLightArea,
        }));
      }
    }
  };

  const handleApplyCustomPreset = async (id: string, preset: CustomMaterialPreset) => {
    setRtmatBusy(true);
    try {
      const resolvedMapIds: Partial<SceneObject> = {
        albedoMapId: -1,
        normalMapId: -1,
        roughnessMapId: -1,
        metallicMapId: -1,
      };
      const channels: TextureChannel[] = ['albedo', 'normal', 'roughness', 'metallic'];
      let embeddedCount = 0;

      for (const ch of channels) {
        const asset = preset.textures[ch];
        if (!asset) continue;
        const layerId = await ensureCustomTextureLayer(ch, asset);
        embeddedCount += 1;
        if (ch === 'albedo') resolvedMapIds.albedoMapId = layerId;
        if (ch === 'normal') resolvedMapIds.normalMapId = layerId;
        if (ch === 'roughness') resolvedMapIds.roughnessMapId = layerId;
        if (ch === 'metallic') resolvedMapIds.metallicMapId = layerId;
      }

      handleApplyMaterialPreset(id, {
        ...preset.patch,
        ...resolvedMapIds,
        enableSurfaceMaps:
          embeddedCount > 0 ? (preset.patch.enableSurfaceMaps ?? true) : false,
      });
    } catch (err) {
      setRtmatFeedback({
        kind: 'error',
        message:
          err instanceof Error
            ? err.message
            : 'Failed to load embedded textures from custom preset.',
      });
    } finally {
      setRtmatBusy(false);
    }
  };

  const handleExportRtmat = async (objectId: string) => {
    const obj = objectsRef.current.find((o) => o.id === objectId);
    if (!obj) return;

    setRtmatBusy(true);
    setRtmatFeedback(null);
    try {
      const materialPatch = extractMaterialPatchFromObject(obj);
      const surfaceMapsEnabled = isMaterialFeatureEnabled(obj, 'surfaceMaps');
      const textures: Partial<Record<TextureChannel, RtmatEncodeTextureInput>> = {};

      if (surfaceMapsEnabled) {
        const slotMap: [TextureChannel, number][] = [
          ['albedo', obj.albedoMapId],
          ['normal', obj.normalMapId],
          ['roughness', obj.roughnessMapId],
          ['metallic', obj.metallicMapId],
        ];
        for (const [channel, mapId] of slotMap) {
          if (mapId < 0) continue;
          const rgba = await getChannelLayerPixels(channel, mapId);
          if (!rgba) continue;
          const pngBytes = await encodeTextureLayerToPng(rgba);
          const entry = uploadedTexturesRef.current[channel].find((e) => e.id === mapId);
          textures[channel] = {
            name: entry?.name || `${obj.name} ${channel}`,
            pngBytes,
          };
        }
      }

      const binary = encodeRtmatBinary({
        name: obj.name,
        material: materialPatch,
        textures,
      });
      const exactBuffer = new Uint8Array(binary.byteLength);
      exactBuffer.set(binary);
      const blob = new Blob([exactBuffer.buffer], { type: 'application/octet-stream' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      const filename = `${sanitizeRtmatFilename(obj.name)}.rtmat`;
      link.download = filename;
      link.click();
      URL.revokeObjectURL(url);

      const texCount = Object.keys(textures).length;
      setRtmatFeedback({
        kind: 'success',
        message:
          texCount > 0
            ? `Exported "${filename}" with ${texCount} lossless 1024×1024 PNG map${texCount > 1 ? 's' : ''}.`
            : `Exported "${filename}".`,
      });
    } catch (err) {
      setRtmatFeedback({
        kind: 'error',
        message: err instanceof Error ? err.message : 'Failed to export .RTMAT material.',
      });
    } finally {
      setRtmatBusy(false);
    }
  };

  const handleImportRtmat = async (file: File): Promise<boolean> => {
    setRtmatBusy(true);
    setRtmatFeedback(null);
    try {
      const buffer = await file.arrayBuffer();
      const decoded = parseRtmatBinary(new Uint8Array(buffer));

      const textures: Partial<Record<TextureChannel, CustomTextureAsset>> = {};
      const channels: TextureChannel[] = ['albedo', 'normal', 'roughness', 'metallic'];
      for (const ch of channels) {
        const tex = decoded.textures[ch];
        if (!tex) continue;
        const previewUrl = await createPreviewThumbnailFromPng(tex.pngBytes);
        textures[ch] = {
          name: tex.name,
          pngBytes: tex.pngBytes,
          previewUrl,
          hash: computeTextureHash(tex.pngBytes),
        };
      }

      const fallbackFileName = file.name.replace(/\.rtmat$/i, '').trim();
      const displayName = decoded.name || fallbackFileName || 'Custom Material';

      const preset: CustomMaterialPreset = {
        id: `rtmat-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        name: displayName,
        category: 'Custom',
        swatch: decoded.swatch,
        createdAt: decoded.createdAt,
        patch: decoded.materialPatch,
        textures,
      };

      await saveCustomMaterialPreset(preset);
      setCustomPresets((prev) => [preset, ...prev]);

      const targetId = selectedObjectIdRef.current;
      const hasSelectedObj =
        targetId !== null && objectsRef.current.some((o) => o.id === targetId);
      if (hasSelectedObj && targetId) {
        await handleApplyCustomPreset(targetId, preset);
        setRtmatFeedback({
          kind: 'success',
          message: `Imported "${preset.name}" into Custom and applied to selected object.`,
        });
      } else {
        setRtmatFeedback({
          kind: 'success',
          message: `Imported "${preset.name}" into Custom presets.`,
        });
      }
      return true;
    } catch (err) {
      setRtmatFeedback({
        kind: 'error',
        message: err instanceof Error ? err.message : 'Failed to import .RTMAT file.',
      });
      return false;
    } finally {
      setRtmatBusy(false);
    }
  };

  const handleDeleteCustomPreset = (presetId: string) => {
    setCustomPresets((prev) => prev.filter((p) => p.id !== presetId));
    deleteCustomMaterialPreset(presetId);
  };

  const handleAddObject = (meshType: BuiltinMeshType, customMesh?: MeshData) => {
    const basis = computeCameraBasis(camera);
    const spawnPos: [number, number, number] = [
      Number((camera.position[0] + basis.forward[0] * 3.5).toFixed(2)),
      Number(Math.max(0.75, camera.position[1] + basis.forward[1] * 3.5).toFixed(2)),
      Number((camera.position[2] + basis.forward[2] * 3.5).toFixed(2)),
    ];
    const newObj = makeSceneObject({
      id: `obj-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      name: customMesh ? customMesh.name : `New ${meshType.charAt(0).toUpperCase() + meshType.slice(1)}`,
      meshType,
      customMesh,
      position: spawnPos,
      smoothNormals: meshType === 'custom',
      smoothAngle: 75,
      albedo: meshType === 'custom' ? '#d8d8dc' : '#e8a848',
      roughness: meshType === 'custom' ? 0.55 : 0.25,
      clearcoat: meshType === 'custom' ? 0.0 : 0.2,
      transmissive: meshType === 'prism',
      IOR: 1.52,
      dispersion: meshType === 'prism' ? 0.12 : 0.0,
    });
    const next = [...objectsRef.current, newObj];
    objectsRef.current = next;
    setObjects(next);
    setSelectedObjectId(newObj.id);
    rebuildBVH(next);
  };

  const handleDuplicateObject = useCallback((id: string) => {
    const prev = objectsRef.current;
    const source = prev.find((o) => o.id === id);
    if (!source) return;
    const cloned: SceneObject = {
      ...structuredClone(source),
      id: `obj-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      name: `${source.name} Copy`,
      position: [
        Number((source.position[0] + 0.85).toFixed(3)),
        source.position[1],
        source.position[2],
      ],
    };
    const next = [...prev, cloned];
    objectsRef.current = next;
    setObjects(next);
    setSelectedObjectId(cloned.id);
    rebuildBVH(next);
  }, [rebuildBVH]);

  const handleDeleteObject = useCallback((id: string) => {
    const next = objectsRef.current.filter((o) => o.id !== id);
    objectsRef.current = next;
    setObjects(next);
    setSelectedObjectId((curr) => (curr === id ? null : curr));
    rebuildBVH(next);
  }, [rebuildBVH]);

  const handleFrameSelected = useCallback(() => {
    const selId = selectedObjectIdRef.current;
    const target = objectsRef.current.find((o) => o.id === selId);
    if (!target) return;
    const basis = computeCameraBasis(cameraRef.current);
    const maxScale = Math.max(target.scale[0], target.scale[1], target.scale[2], 1.0);
    const dist = Math.max(2.6, Math.min(18, maxScale * 2.6));
    const nextCam: CameraState = {
      ...cameraRef.current,
      position: [
        Number((target.position[0] - basis.forward[0] * dist).toFixed(3)),
        Number((target.position[1] - basis.forward[1] * dist).toFixed(3)),
        Number((target.position[2] - basis.forward[2] * dist).toFixed(3)),
      ],
    };
    cameraRef.current = nextCam;
    setCamera(nextCam);
    engineRef.current?.clearAccumulator();
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;

      if (e.code === 'Digit1') setSettings((s) => ({ ...s, viewType: 0 as ViewType }));
      else if (e.code === 'Digit2') setSettings((s) => ({ ...s, viewType: 1 as ViewType }));
      else if (e.code === 'Digit3') setSettings((s) => ({ ...s, viewType: 2 as ViewType }));
      else if (e.code === 'Digit4') setSettings((s) => ({ ...s, viewType: 3 as ViewType }));
      else if (e.code === 'Digit5') setSettings((s) => ({ ...s, viewType: 4 as ViewType }));
      else if (e.code === 'KeyP') setSettings((s) => ({ ...s, showProfiler: !s.showProfiler }));
      else if (e.code === 'KeyV') setGizmoMode('select');
      else if (e.code === 'KeyG') setGizmoMode('translate');
      else if (e.code === 'KeyR') setGizmoMode('rotate');
      else if (e.code === 'KeyX') setGizmoMode('scale');
      else if (e.code === 'KeyF') handleFrameSelected();
      else if ((e.code === 'Delete' || e.code === 'Backspace') && selectedObjectIdRef.current) {
        e.preventDefault();
        handleDeleteObject(selectedObjectIdRef.current);
      } else {
        if (e.code === 'Space') {
          e.preventDefault();
        }
        keysPressedRef.current.add(e.code);
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      keysPressedRef.current.delete(e.code);
    };

    const onBlur = () => {
      keysPressedRef.current.clear();
    };

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', onBlur);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onBlur);
    };
  }, [handleDeleteObject, handleFrameSelected]);

  const handleUpdateSettings = (patch: Partial<RenderSettings>, resetAccum = true) => {
    setSettings((prev) => ({ ...prev, ...patch }));
    if (resetAccum) {
      engineRef.current?.clearAccumulator();
    }
  };

  const handleResetCamera = () => {
    if (activeSceneId === 'empty-scene') {
      setCamera(EMPTY_SCENE_CAMERA);
      engineRef.current?.clearAccumulator();
      return;
    }
    const preset =
      SCENE_PRESETS.find((p) => p.id === activeSceneId) ??
      savedSnapshots.find((s) => s.id === activeSceneId) ??
      INITIAL_PRESET;
    setCamera(preset.camera);
    engineRef.current?.clearAccumulator();
  };

  const activePresetName =
    customSceneName ??
    SCENE_PRESETS.find((p) => p.id === activeSceneId)?.name ??
    savedSnapshots.find((s) => s.id === activeSceneId)?.name ??
    'Custom Scene';

  const handleExportScene = () => {
    const doc = serializeSceneDocument(activePresetName, objects, camera, settings);
    const json = JSON.stringify(doc, null, 2);
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    const safeName = activePresetName.toLowerCase().replace(/[^a-z0-9]+/g, '_');
    a.href = url;
    a.download = `${safeName}.rtscene.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportScene = async (file: File) => {
    try {
      const text = await file.text();
      const doc = parseSceneDocument(text, DEFAULT_SETTINGS);
      setActiveSceneId('imported-json');
      setCustomSceneName(doc.name);
      setObjects(doc.objects);
      setSelectedObjectId(doc.objects[doc.objects.length - 1]?.id ?? null);
      setCamera(doc.camera);
      setSettings((prev) => ({
        ...doc.settings,
        preferredBackend: prev.preferredBackend,
        resolutionPreset: prev.resolutionPreset,
        customResolution: prev.customResolution,
        showProfiler: prev.showProfiler,
        viewType: 0,
      }));
      rebuildBVH(doc.objects);
    } catch (err) {
      console.error('Failed to import scene JSON:', err);
    }
  };

  const handleSaveSnapshot = (name: string) => {
    const snapId = `snap-${Date.now()}`;
    const nextSnap: ScenePreset = {
      id: snapId,
      name,
      subtitle: `Saved · ${objects.length} objects`,
      camera: {
        position: [...camera.position] as [number, number, number],
        yaw: camera.yaw,
        pitch: camera.pitch,
      },
      settings: { ...settings },
      objects: structuredClone(objects),
    };
    const nextList = [nextSnap, ...savedSnapshots];
    setSavedSnapshots(nextList);
    persistSavedSnapshots(nextList);
    setActiveSceneId(snapId);
    setCustomSceneName(null);
  };

  const handleDeleteSnapshot = (id: string) => {
    const nextList = savedSnapshots.filter((s) => s.id !== id);
    setSavedSnapshots(nextList);
    persistSavedSnapshots(nextList);
    if (activeSceneId === id) {
      setActiveSceneId('custom');
      setCustomSceneName('Custom Scene');
    }
  };

  const pickObjectAtUV = useCallback((u: number, v: number) => {
    if (!bvhRef.current) return;
    if (u < 0 || u > 1 || v < 0 || v > 1) return;

    const [resW, resH] = engineRef.current?.getResolution() ?? [854, 480];
    const sx = u * 2.0 - 1.0;
    const sy = v * 2.0 - 1.0;

    const aspect = resW / Math.max(1, resH);
    const planeH = 2.0 * Math.tan(((settingsRef.current.fieldOfView * Math.PI) / 180) * 0.5);
    const planeW = planeH * aspect;

    const basis = computeCameraBasis(cameraRef.current);
    const dirX = basis.forward[0] + sx * (planeW * 0.5) * basis.right[0] + sy * (planeH * 0.5) * basis.up[0];
    const dirY = basis.forward[1] + sx * (planeW * 0.5) * basis.right[1] + sy * (planeH * 0.5) * basis.up[1];
    const dirZ = basis.forward[2] + sx * (planeW * 0.5) * basis.right[2] + sy * (planeH * 0.5) * basis.up[2];
    const len = Math.hypot(dirX, dirY, dirZ) || 1;

    const hit = castRayCPU(bvhRef.current, cameraRef.current.position, [
      dirX / len,
      dirY / len,
      dirZ / len,
    ]);
    setSelectedObjectId(hit.objectId ?? null);
  }, []);

  const onPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.button !== 0) return;
    e.preventDefault();
    if (typeof window !== 'undefined') {
      window.getSelection()?.removeAllRanges();
    }
    if (document.activeElement instanceof HTMLElement && document.activeElement !== document.body) {
      document.activeElement.blur();
    }
    e.currentTarget.setPointerCapture(e.pointerId);
    dragStateRef.current = {
      active: true,
      startX: e.clientX,
      startY: e.clientY,
      lastX: e.clientX,
      lastY: e.clientY,
      moved: false,
    };
  };

  const onPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const d = dragStateRef.current;
    if (!d.active) return;

    const dx = e.clientX - d.lastX;
    const dy = e.clientY - d.lastY;
    d.lastX = e.clientX;
    d.lastY = e.clientY;

    if (Math.hypot(e.clientX - d.startX, e.clientY - d.startY) > 3) {
      d.moved = true;
    }

    if (dx !== 0 || dy !== 0) {
      const sens = 0.22 * (settingsRef.current.fieldOfView / 60);
      setCamera((prev) => {
        const nextYaw = prev.yaw + dx * sens;
        const nextPitch = Math.max(-89, Math.min(89, prev.pitch + dy * sens));
        const next = { ...prev, yaw: nextYaw, pitch: nextPitch };
        cameraRef.current = next;
        return next;
      });
      triggerMotionPreview();
      engineRef.current?.clearAccumulator();
    }
  };

  const onPointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const d = dragStateRef.current;
    if (!d.active) return;
    d.active = false;
    if (e.currentTarget.hasPointerCapture?.(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }

    if (e.type === 'pointerup' && !d.moved && canvasRef.current && bvhRef.current) {
      const rect = canvasRef.current.getBoundingClientRect();
      const [resW, resH] = engineRef.current?.getResolution() ?? [854, 480];
      const canvasAspect = resW / Math.max(1, resH);
      const rectAspect = rect.width / Math.max(1, rect.height);
      let contentW = rect.width;
      let contentH = rect.height;
      let offsetX = 0;
      let offsetY = 0;
      if (rectAspect > canvasAspect) {
        contentW = rect.height * canvasAspect;
        offsetX = (rect.width - contentW) * 0.5;
      } else {
        contentH = rect.width / canvasAspect;
        offsetY = (rect.height - contentH) * 0.5;
      }

      const u = (e.clientX - rect.left - offsetX) / Math.max(1, contentW);
      const v = 1.0 - (e.clientY - rect.top - offsetY) / Math.max(1, contentH);
      pickObjectAtUV(u, v);
    }
  };

  const onWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    const delta = e.deltaY * 0.03;
    setSettings((prev) => {
      const nextFov = Math.max(15, Math.min(110, Math.round(prev.fieldOfView + delta)));
      return { ...prev, fieldOfView: nextFov };
    });
    triggerMotionPreview();
    engineRef.current?.clearAccumulator();
  };

  const selectedObject = objects.find((o) => o.id === selectedObjectId) ?? null;

  return (
    <div className="h-screen w-screen flex flex-col bg-zinc-950 text-zinc-100 overflow-hidden">
      {/* Clean 3-Zone Top Bar */}
      <header className="h-11 shrink-0 bg-zinc-950 border-b border-zinc-800/80 px-4 flex items-center justify-between gap-8">
        <div className="flex items-center gap-3 shrink-0">
          <button
            onClick={() => setShowLeftPanel((v) => !v)}
            className="p-1.5 rounded hover:bg-zinc-800 text-zinc-400 hover:text-zinc-100"
            title="Toggle Scene Inspector"
          >
            {showLeftPanel ? (
              <PanelLeftClose className="w-4 h-4" />
            ) : (
              <PanelLeftOpen className="w-4 h-4" />
            )}
          </button>
          <span className="text-sm font-bold tracking-tight text-zinc-100 whitespace-nowrap shrink-0">
            RTEngine v2
          </span>
        </div>

        {/* Unboxed inline telemetry metadata */}
        <div className="flex items-center gap-2.5 text-xs text-zinc-400 font-mono whitespace-nowrap">
          <span>{activePresetName}</span>
          <span aria-hidden="true">·</span>
          <span className="text-amber-400">{stats.globalSampleCount} SPP</span>
          <span aria-hidden="true">·</span>
          <span>{stats.currentRenderTime.toFixed(1)}s</span>
          <span aria-hidden="true">·</span>
          <span>{stats.fps} FPS</span>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            onClick={() => engineRef.current?.exportPNG(activePresetName)}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded text-xs font-medium bg-amber-500/20 border border-amber-500/50 text-amber-200 hover:bg-amber-500/30 transition-colors whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" />
            Save PNG
          </button>
          <button
            onClick={() => setShowRightPanel((v) => !v)}
            className="p-1.5 rounded hover:bg-zinc-800 text-zinc-400 hover:text-zinc-100"
            title="Toggle Render Settings"
          >
            {showRightPanel ? (
              <PanelRightClose className="w-4 h-4" />
            ) : (
              <PanelRightOpen className="w-4 h-4" />
            )}
          </button>
        </div>
      </header>

      {/* Main Workspace */}
      <div className="flex-1 flex min-h-0 overflow-hidden">
        {showLeftPanel && (
          <SceneInspectorPanel
            activeSceneId={activeSceneId}
            savedSnapshots={savedSnapshots}
            uploadedTextures={uploadedTextures}
            customPresets={customPresets}
            onSelectScene={handleSelectScene}
            onCreateEmptyScene={handleCreateEmptyScene}
            onSaveSnapshot={handleSaveSnapshot}
            onDeleteSnapshot={handleDeleteSnapshot}
            onExportScene={handleExportScene}
            onImportScene={handleImportScene}
            objects={objects}
            selectedObjectId={selectedObjectId}
            onSelectObject={setSelectedObjectId}
            onUpdateMaterial={handleUpdateMaterial}
            onUpdateTransform={handleUpdateTransform}
            onApplyMaterialPreset={handleApplyMaterialPreset}
            onApplyCustomPreset={handleApplyCustomPreset}
            onExportRtmat={handleExportRtmat}
            onImportRtmat={handleImportRtmat}
            onDeleteCustomPreset={handleDeleteCustomPreset}
            rtmatBusy={rtmatBusy}
            rtmatFeedback={rtmatFeedback}
            onDismissRtmatFeedback={() => setRtmatFeedback(null)}
            onUploadSurfaceTexture={handleUploadSurfaceTexture}
            onGenerateFlakeNormalMap={handleGenerateFlakeNormalMap}
            onAddObject={handleAddObject}
            onDuplicateObject={handleDuplicateObject}
            onDeleteObject={handleDeleteObject}
          />
        )}

        {/* Center Viewport */}
        <main
          ref={viewportRef}
          onDragStart={(e) => e.preventDefault()}
          className="flex-1 relative bg-black flex items-center justify-center overflow-hidden select-none [-webkit-user-drag:none]"
        >
          {backendError ? (
            <div className="max-w-md p-5 rounded-lg bg-zinc-900 border border-red-500/40 text-center space-y-2">
              <div className="text-sm font-semibold text-red-400">
                Path Tracer Backend Unavailable
              </div>
              <p className="text-xs text-zinc-400">{backendError}</p>
            </div>
          ) : (
            <canvas
              key={`${settings.preferredBackend}:${backendRestoreSeq}`}
              ref={canvasRef}
              draggable={false}
              onMouseDown={(e) => e.preventDefault()}
              onDragStart={(e) => e.preventDefault()}
              onPointerDown={onPointerDown}
              onPointerMove={onPointerMove}
              onPointerUp={onPointerUp}
              onPointerCancel={onPointerUp}
              onWheel={onWheel}
              className="w-full h-full object-contain cursor-crosshair touch-none select-none [-webkit-user-drag:none]"
            />
          )}

          {!backendError && contextLost && (
            <div className="absolute inset-0 flex items-center justify-center bg-black/80 z-30">
              <div className="max-w-md p-5 rounded-lg bg-zinc-900 border border-amber-500/40 text-center space-y-2">
                <div className="text-sm font-semibold text-amber-300">GPU Context Lost</div>
                <p className="text-xs text-zinc-400">
                  Attempting to restore GPU rendering context...
                </p>
              </div>
            </div>
          )}

          {!backendError && !contextLost && (
            <ViewportGizmo
              camera={camera}
              fieldOfView={settings.fieldOfView}
              resolution={stats.resolution}
              viewportSize={viewportSize}
              selectedObject={selectedObject}
              gizmoMode={gizmoMode}
              onChangeMode={setGizmoMode}
              onUpdateTransform={handleUpdateTransform}
              onFrameSelected={handleFrameSelected}
              onDuplicateSelected={() => selectedObject && handleDuplicateObject(selectedObject.id)}
            />
          )}

          {settings.showProfiler && !backendError && (
            <ProfilerOverlay
              stats={stats}
              enableNEE={settings.enableNEE}
              enableReSTIR={settings.enableReSTIR}
              enableDenoiser={settings.enableDenoiser}
              fogEnabled={settings.fogEnabled}
              onClose={() => handleUpdateSettings({ showProfiler: false }, false)}
            />
          )}

          {/* Subtle Viewport Controls Hint */}
          <div className="pointer-events-none absolute bottom-3 left-1/2 -translate-x-1/2 px-3 py-1 rounded bg-zinc-950/85 border border-white/10 text-[11px] text-zinc-400 font-mono whitespace-nowrap">
            Drag look · Click select · G Move · R Rotate · X Scale · F Frame · WASD fly · 1–5 Views · P Profiler
          </div>
        </main>

        {showRightPanel && (
          <RenderSettingsPanel
            settings={settings}
            stats={stats}
            isPaused={isPaused}
            selectedObject={selectedObject}
            customPresets={customPresets}
            maxTextureSize={maxTextureSize}
            backendNotice={backendNotice}
            hdriLoading={hdriLoading}
            hdriError={hdriError}
            onApplyMaterialPreset={handleApplyMaterialPreset}
            onApplyCustomPreset={handleApplyCustomPreset}
            onExportRtmat={handleExportRtmat}
            onImportRtmat={handleImportRtmat}
            onDeleteCustomPreset={handleDeleteCustomPreset}
            rtmatBusy={rtmatBusy}
            rtmatFeedback={rtmatFeedback}
            onDismissRtmatFeedback={() => setRtmatFeedback(null)}
            onTogglePause={() => setIsPaused((p) => !p)}
            onResetAccumulator={() => engineRef.current?.clearAccumulator()}
            onResetCamera={handleResetCamera}
            onUpdateSettings={handleUpdateSettings}
            onUploadHDRI={handleUploadHDRI}
            onClearHDRI={handleClearHDRI}
          />
        )}
      </div>
    </div>
  );
}

export default App;
