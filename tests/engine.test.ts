import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildFeatureTogglePatch,
  isMaterialFeatureEnabled,
  resolveEffectiveMaterial,
} from '../src/engine/materialUtils';
import { MATERIAL_PRESETS } from '../src/engine/materialPresets';
import { makeSceneObject, SCENE_PRESETS } from '../src/engine/scenes';
import {
  buildSceneBVH,
  castRayCPU,
  getCachedSmoothNormals,
  packMaterialBuffer,
  updateObjectTransformInBVH,
} from '../src/engine/bvhBuilder';
import { createSphereMesh } from '../src/engine/meshGenerators';
import {
  computeRenderDispatchPlan,
  computeScaledDimensions,
  computeSubRectUvBounds,
  shouldEnableRestir,
} from '../src/engine/stabilityUtils';
import {
  clampCustomResolution,
  RESOLUTION_PRESET_OPTIONS,
  resolveTargetResolution,
} from '../src/engine/resolutionUtils';
import {
  assembleVramStats,
  computeAvailableVramBytes,
  createEmptyVramStats,
  estimateEffectiveRaysPerSecond,
  formatBytes,
  smoothPassTimings,
} from '../src/engine/profilerUtils';
import {
  encodeRtmatBinary,
  extractMaterialPatchFromObject,
  parseRtmatBinary,
  RTMAT_HEADER_SIZE,
  RTMAT_MAGIC,
  sanitizeMaterialPatch,
  sanitizeRtmatFilename,
} from '../src/engine/rtmatFormat';
import { computeTextureHash, TEXTURE_ARRAY_SIZE } from '../src/engine/textureRegistry';
import { generateFlakeNormalMapRgba } from '../src/engine/flakeNormalGenerator';
import { computeCameraBasis } from '../src/engine/pathTracerBackend';
import {
  BLOOM_BLUR_WGSL,
  BLOOM_EXTRACT_WGSL,
  buildTracerComputeWGSL,
  DISPLAY_WGSL,
  NISHITA_BAKE_WGSL,
  RESTIR_SPATIAL_WGSL,
  RESTIR_TEMPORAL_WGSL,
  SVGF_ATROUS_WGSL,
  SVGF_PREPARE_WGSL,
} from '../src/engine/webgpuShaders';

test('material feature boolean switches disable shading values without losing slider memory', () => {
  const obj = makeSceneObject({
    id: 'mat-test',
    name: 'Test Sphere',
    meshType: 'sphere',
    metallic: 0.92,
    clearcoat: 0.65,
    subsurface: 0.8,
    iridescence: 0.7,
    sheen: 0.55,
    anisotropy: 0.6,
    flakeAmount: 0.45,
    translucency: 0.4,
    retroreflection: 0.5,
    emissionIntensity: 12,
    proceduralTexType: 'marble',
    albedoMapId: 0,
  });

  assert.equal(isMaterialFeatureEnabled(obj, 'metallic'), true);
  assert.equal(isMaterialFeatureEnabled(obj, 'clearcoat'), true);
  assert.equal(isMaterialFeatureEnabled(obj, 'procedural'), true);

  const disabledObj = {
    ...obj,
    ...buildFeatureTogglePatch(obj, 'metallic', false),
    ...buildFeatureTogglePatch(obj, 'clearcoat', false),
    ...buildFeatureTogglePatch(obj, 'subsurface', false),
    ...buildFeatureTogglePatch(obj, 'iridescence', false),
    ...buildFeatureTogglePatch(obj, 'sheen', false),
    ...buildFeatureTogglePatch(obj, 'anisotropy', false),
    ...buildFeatureTogglePatch(obj, 'flakes', false),
    ...buildFeatureTogglePatch(obj, 'translucency', false),
    ...buildFeatureTogglePatch(obj, 'retroreflection', false),
    ...buildFeatureTogglePatch(obj, 'emission', false),
    ...buildFeatureTogglePatch(obj, 'procedural', false),
    ...buildFeatureTogglePatch(obj, 'surfaceMaps', false),
  };

  // Stored slider values remain intact
  assert.equal(disabledObj.metallic, 0.92);
  assert.equal(disabledObj.clearcoat, 0.65);
  assert.equal(disabledObj.subsurface, 0.8);
  assert.equal(disabledObj.emissionIntensity, 12);

  // Effective shading values are zeroed / deactivated
  const eff = resolveEffectiveMaterial(disabledObj);
  assert.equal(eff.metallic, 0);
  assert.equal(eff.clearcoat, 0);
  assert.equal(eff.subsurface, 0);
  assert.equal(eff.iridescence, 0);
  assert.equal(eff.sheen, 0);
  assert.equal(eff.anisotropy, 0);
  assert.equal(eff.flakeAmount, 0);
  assert.equal(eff.translucency, 0);
  assert.equal(eff.retroreflection, 0);
  assert.equal(eff.emissionIntensity, 0);
  assert.equal(eff.proceduralTexType, 'none');
  assert.equal(eff.albedoMapId, -1);

  const packed = packMaterialBuffer([disabledObj]);
  assert.equal(packed[3], 0); // emissionIntensity
  assert.equal(packed[5], 0); // metallic
  assert.equal(packed[9], 0); // clearcoat
  assert.equal(packed[14], -1); // albedoMapId

  // Re-enabling restores remembered slider values
  const reenabledObj = {
    ...disabledObj,
    ...buildFeatureTogglePatch(disabledObj, 'metallic', true),
    ...buildFeatureTogglePatch(disabledObj, 'emission', true),
  };
  const effRestored = resolveEffectiveMaterial(reenabledObj);
  assert.equal(effRestored.metallic, 0.92);
  assert.equal(effRestored.emissionIntensity, 12);
});

test('buildFeatureTogglePatch assigns sensible non-zero default when enabling a fresh zeroed feature', () => {
  const fresh = makeSceneObject({
    id: 'fresh',
    name: 'Fresh',
    meshType: 'box',
  });
  assert.equal(isMaterialFeatureEnabled(fresh, 'metallic'), false);
  const patched = { ...fresh, ...buildFeatureTogglePatch(fresh, 'metallic', true) };
  assert.equal(isMaterialFeatureEnabled(patched, 'metallic'), true);
  assert.ok(resolveEffectiveMaterial(patched).metallic > 0.5);
});

test('resolution presets cover FHD, 2K, 4K, viewport, and clamped custom resolutions', () => {
  const ids = RESOLUTION_PRESET_OPTIONS.map((o) => o.id);
  assert.ok(ids.includes('1920x1080'));
  assert.ok(ids.includes('2560x1440'));
  assert.ok(ids.includes('3840x2160'));
  assert.ok(ids.includes('custom'));

  assert.deepEqual(resolveTargetResolution('1920x1080', [800, 600], null, 4096), [1920, 1080]);
  assert.deepEqual(resolveTargetResolution('2560x1440', [800, 600], null, 4096), [2560, 1440]);
  assert.deepEqual(resolveTargetResolution('3840x2160', [800, 600], null, 4096), [3840, 2160]);
  assert.deepEqual(resolveTargetResolution('custom', [2000, 1125], null, 4096), [2000, 1125]);
  assert.deepEqual(clampCustomResolution(16, 99999, 2048), [64, 2048]);
  assert.deepEqual(clampCustomResolution(Number.NaN, 720, 4096), [1920, 720]);
  assert.deepEqual(resolveTargetResolution('viewport', [1000, 500], [1024, 600], 4096), [1024, 600]);
});

test('profiler pass timings smooth active passes, zero inactive passes, and compute MRays/s', () => {
  const smoothed = smoothPassTimings(
    { traceMs: 10, denoiseMs: 4, displayMs: 2, totalFrameMs: 16, isGpuTimer: true },
    { traceMs: 20, denoiseMs: 0, displayMs: 4, totalFrameMs: 24, isGpuTimer: true },
    0.5
  );
  assert.equal(smoothed.traceMs, 15);
  assert.equal(smoothed.denoiseMs, 0);
  assert.equal(smoothed.displayMs, 3);
  assert.equal(smoothed.totalFrameMs, 18);

  const quantizedActive = smoothPassTimings(
    { traceMs: 1.2, denoiseMs: 0.4, displayMs: 0.1, totalFrameMs: 1.7, isGpuTimer: false },
    { traceMs: 1.0, denoiseMs: 0.0, displayMs: 0.0, totalFrameMs: 1.0, isGpuTimer: false },
    0.5,
    { trace: true, denoise: true, display: false }
  );
  assert.equal(quantizedActive.traceMs, 1.1);
  assert.equal(quantizedActive.denoiseMs, 0.2);
  assert.equal(quantizedActive.displayMs, 0);
  assert.ok(Math.abs(quantizedActive.totalFrameMs - 1.3) < 1e-6);

  const pausedRays = estimateEffectiveRaysPerSecond({
    width: 1920,
    height: 1080,
    raysPerPixel: 1,
    bounces: 8,
    enableNEE: true,
    isPaused: true,
    avgFrameMs: 16.6,
  });
  assert.equal(pausedRays, 0);

  const activeRays = estimateEffectiveRaysPerSecond({
    width: 1000,
    height: 1000,
    raysPerPixel: 1,
    bounces: 4,
    enableNEE: false,
    isPaused: false,
    avgFrameMs: 1000,
  });
  assert.equal(activeRays, 4_000_000);
});

test('material preset catalog covers all required categories and varieties', () => {
  const categories = new Set(MATERIAL_PRESETS.map((p) => p.category));
  for (const required of ['Metal', 'Plastic', 'Glass', 'Stone', 'SSS', 'Natural', 'ClothFX', 'Light'] as const) {
    assert.ok(categories.has(required), `Missing category ${required}`);
  }

  const names = new Set(MATERIAL_PRESETS.map((p) => p.name));
  for (const expectedName of [
    'Bismuth Crystal',
    'Polished Gold',
    'Brushed Gold',
    'Polished Silver',
    'Brushed Silver',
    'Polished Copper',
    'Brushed Copper',
    'Polished Iron',
    'Brushed Iron',
    'Clear Acrylic',
    'Polished Plastic',
    'Opaque Plastic',
    'Rough Plastic',
    'Crown Glass',
    'Carrara Marble',
    'Candle Wax',
    'Earth Ground',
    'Foliage Leaf',
    'Walnut Wood',
    'Clear Water',
    'Daylight 5600K',
  ]) {
    assert.ok(names.has(expectedName), `Missing material preset "${expectedName}"`);
  }
});

test('all scene presets have unique IDs, valid framing, and build valid SAH BVHs without errors', () => {
  assert.ok(SCENE_PRESETS.length >= 9);
  const presetIds = new Set<string>();
  for (const preset of SCENE_PRESETS) {
    assert.equal(presetIds.has(preset.id), false, `Duplicate preset id ${preset.id}`);
    presetIds.add(preset.id);
    assert.ok(preset.objects.length > 0, `Preset ${preset.id} has no objects`);
    if (preset.settings.focusDistance !== undefined) {
      assert.ok(
        Number.isFinite(preset.settings.focusDistance) && preset.settings.focusDistance > 0,
        `Preset ${preset.id} has invalid focusDistance`
      );
    }

    const objIds = new Set<string>();
    for (const obj of preset.objects) {
      assert.equal(objIds.has(obj.id), false, `Preset ${preset.id} has duplicate object id ${obj.id}`);
      objIds.add(obj.id);
    }

    const meshless = preset.objects.filter((o) => o.meshType !== 'custom');
    const bvh = buildSceneBVH(meshless);
    assert.ok(bvh.nodeCount >= 1, `Preset ${preset.id} failed BVH build`);
    assert.equal(bvh.materials.length, Math.max(1, meshless.filter((o) => o.visible).length) * 64);
    for (let i = 0; i < bvh.nodes.length; i++) {
      assert.ok(Number.isFinite(bvh.nodes[i]), `Preset ${preset.id} has non-finite BVH node float at ${i}`);
    }
    for (let i = 0; i < bvh.lights.length; i++) {
      assert.ok(Number.isFinite(bvh.lights[i]), `Preset ${preset.id} has non-finite light float at ${i}`);
    }
    for (let n = 0; n < bvh.nodeCount; n++) {
      const leftOrStart = bvh.nodes[n * 8 + 3];
      const countOrNegRight = bvh.nodes[n * 8 + 7];
      assert.ok(Number.isInteger(leftOrStart) && Math.abs(leftOrStart) <= 16777216);
      assert.ok(Number.isInteger(countOrNegRight) && Math.abs(countOrNegRight) <= 16777216);
    }
  }
});

test('packMaterialBuffer encodes conditional feature bitflags in texel 1 w', () => {
  const plain = makeSceneObject({ id: 'plain', name: 'Plain', meshType: 'sphere' });
  assert.equal(packMaterialBuffer([plain])[7], 0);

  const glass = makeSceneObject({ id: 'glass', name: 'Glass', meshType: 'sphere', transmissive: true });
  assert.equal(packMaterialBuffer([glass])[7], 1);

  const full = makeSceneObject({
    id: 'full',
    name: 'Full',
    meshType: 'sphere',
    transmissive: true,
    subsurface: 0.5,
    iridescence: 0.4,
    sheen: 0.3,
    anisotropy: 0.25,
    flakeAmount: 0.2,
    proceduralTexType: 'marble',
    proceduralSeed: 37,
  });
  const packedFull = packMaterialBuffer([full]);
  assert.equal(packedFull[7], 1 | 2 | 4 | 8 | 16 | 32 | 64);
  assert.equal(packedFull[61], 37);
});

test('updateObjectTransformInBVH refits primitive and mesh bounds accurately without full rebuild', () => {
  const sphere = makeSceneObject({
    id: 's1',
    name: 'Sphere',
    meshType: 'sphere',
    position: [0, 0, 0],
    scale: [1, 1, 1],
  });
  const prism = makeSceneObject({
    id: 'p1',
    name: 'Prism',
    meshType: 'prism',
    position: [3, 0, 0],
    scale: [1, 1, 1],
  });
  const objs = [sphere, prism];
  const bvh = buildSceneBVH(objs);

  const movedObjs = objs.map((o) =>
    o.id === 's1'
      ? { ...o, position: [-4, 2, 0] as [number, number, number] }
      : o.id === 'p1'
        ? { ...o, position: [5, -1, 0] as [number, number, number] }
        : o
  );

  const resPrim = updateObjectTransformInBVH(bvh, movedObjs, 's1');
  assert.deepEqual(resPrim, { kind: 'primitive', lightsUpdated: false });

  const resMesh = updateObjectTransformInBVH(bvh, movedObjs, 'p1');
  assert.deepEqual(resMesh, { kind: 'mesh', lightsUpdated: false });

  // Old sphere spot misses, new sphere spot hits
  const oldHit = castRayCPU(bvh, [0, 0, -4], [0, 0, 1]);
  assert.equal(oldHit.objectId, null);

  const newSphereHit = castRayCPU(bvh, [-4, 2, -4], [0, 0, 1]);
  assert.equal(newSphereHit.objectId, 's1');

  const newPrismHit = castRayCPU(bvh, [5, -1, -4], [0, 0, 1]);
  assert.equal(newPrismHit.objectId, 'p1');

  // Root node encompasses both moved bounds
  assert.ok(bvh.rawNodes[0].minX <= -4.49);
  assert.ok(bvh.rawNodes[0].maxX >= 5.49);
});

test('buildSceneBVH handles an empty scene cleanly with safe GPU buffers and ray misses', () => {
  const bvh = buildSceneBVH([]);
  assert.equal(bvh.triangleCount, 0);
  assert.equal(bvh.primitiveCount, 0);
  assert.equal(bvh.lightCount, 0);
  assert.equal(bvh.rawNodes.length, 1);
  assert.equal(bvh.rawNodes[0].count, 0);
  assert.ok(bvh.materials.length >= 64);
  const hit = castRayCPU(bvh, [0, 1.8, -5], [0, 0, 1]);
  assert.equal(hit.objectId, null);
  assert.equal(hit.distance, 1e20);
});

test('packMaterialBuffer preserves independent X and Y UV tiling coordinates', () => {
  const obj = makeSceneObject({
    id: 'tiled',
    name: 'Tiled Box',
    meshType: 'box',
    tiling: [3.4, 0.7],
  });
  const packed = packMaterialBuffer([obj]);
  assert.ok(Math.abs(packed[12] - 3.4) < 1e-5);
  assert.ok(Math.abs(packed[13] - 0.7) < 1e-5);
});

test('TEXTURE_ARRAY_SIZE is upgraded to 1024x1024 for lossless .RTMAT engine textures', () => {
  assert.equal(TEXTURE_ARRAY_SIZE, 1024);
});

test('.RTMAT binary container round-trips material properties and embedded PNG chunks without ZIP', () => {
  const fakePng = (tagByte: number) =>
    new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, tagByte, 0x01, 0x02, 0x03]);

  const sourceObj = makeSceneObject({
    id: 'obj-gold',
    name: 'Brushed Gold Plate',
    meshType: 'box',
    position: [12, 3, -5],
    rotation: [45, 90, 15],
    scale: [3, 2, 1],
    albedo: '#f4c24e',
    roughness: 0.24,
    metallic: 0.98,
    clearcoat: 0.35,
    coatRoughness: 0.08,
    anisotropy: 0.82,
    anisotropyRotation: 0.25,
    IOR: 1.62,
    tiling: [2.5, 4.0],
    albedoMapId: 3,
    normalMapId: 2,
    roughnessMapId: 1,
    metallicMapId: -1,
    enableSurfaceMaps: true,
    proceduralTexType: 'noise',
    proceduralScale: 6.5,
    proceduralSeed: 42,
    proceduralBump: 0.4,
  });

  const cleanMaterial = extractMaterialPatchFromObject(sourceObj);
  assert.equal((cleanMaterial as Record<string, unknown>).position, undefined);
  assert.equal((cleanMaterial as Record<string, unknown>).meshType, undefined);
  assert.equal(cleanMaterial.albedoMapId, -1);

  const binary = encodeRtmatBinary({
    name: sourceObj.name,
    material: cleanMaterial,
    textures: {
      albedo: { name: 'Gold Albedo', pngBytes: fakePng(10) },
      normal: { name: 'Gold Normal', pngBytes: fakePng(20) },
      roughness: { name: 'Gold Roughness', pngBytes: fakePng(30) },
    },
  });

  // Starts with custom RTMAT magic header, not ZIP ('PK')
  assert.deepEqual(binary.slice(0, RTMAT_MAGIC.byteLength), RTMAT_MAGIC);
  assert.ok(binary.byteLength > RTMAT_HEADER_SIZE);

  const decoded = parseRtmatBinary(binary);
  assert.equal(decoded.name, 'Brushed Gold Plate');
  assert.equal(decoded.textureSize, 1024);
  assert.equal(decoded.materialPatch.albedo, '#f4c24e');
  assert.equal(decoded.materialPatch.roughness, 0.24);
  assert.equal(decoded.materialPatch.metallic, 0.98);
  assert.equal(decoded.materialPatch.anisotropy, 0.82);
  assert.deepEqual(decoded.materialPatch.tiling, [2.5, 4.0]);
  assert.equal(decoded.materialPatch.proceduralTexType, 'noise');
  assert.equal(decoded.materialPatch.proceduralSeed, 42);
  assert.equal(decoded.materialPatch.enableSurfaceMaps, true);

  assert.deepEqual(decoded.textures.albedo?.pngBytes, fakePng(10));
  assert.deepEqual(decoded.textures.normal?.pngBytes, fakePng(20));
  assert.deepEqual(decoded.textures.roughness?.pngBytes, fakePng(30));
  assert.equal(decoded.textures.metallic, undefined);
  assert.equal(decoded.textures.albedo?.name, 'Gold Albedo');
  assert.equal(
    computeTextureHash(decoded.textures.albedo!.pngBytes),
    computeTextureHash(fakePng(10))
  );
});

test('.RTMAT parser rejects corrupted checksums, invalid headers, non-PNG chunks, and sanitizes bounds', () => {
  const valid = encodeRtmatBinary({
    name: 'Emerald Wax',
    material: { albedo: '#22aa66', roughness: 0.3, subsurface: 0.7 },
  });

  // Bit-flip inside META payload should fail CRC32 check
  const tampered = new Uint8Array(valid);
  tampered[RTMAT_HEADER_SIZE + 12] ^= 0xff;
  assert.throws(() => parseRtmatBinary(tampered), /checksum/i);

  // Wrong magic bytes
  assert.throws(() => parseRtmatBinary(new Uint8Array(32)), /signature/i);

  // Non-PNG texture bytes rejected on encode and parse
  assert.throws(
    () =>
      encodeRtmatBinary({
        name: 'Bad Tex',
        material: { albedo: '#ffffff' },
        textures: { albedo: { name: 'Bad', pngBytes: new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]) } },
      }),
    /valid PNG/i
  );

  // Sanitization clamps extreme/malformed fields safely
  const sanitized = sanitizeMaterialPatch({
    albedo: 'not-a-hex' as string,
    roughness: 99,
    IOR: 0.2,
    tiling: [-5, 500],
    proceduralTexType: 'unknown' as never,
    proceduralSeed: 999,
  });
  assert.equal(sanitized.albedo, '#e5e5e5');
  assert.equal(sanitized.roughness, 1);
  assert.equal(sanitized.IOR, 1);
  assert.deepEqual(sanitized.tiling, [0.1, 12]);
  assert.equal(sanitized.proceduralTexType, 'none');
  assert.equal(sanitized.proceduralSeed, 100);

  assert.equal(sanitizeRtmatFilename('  Brushed Gold #1! '), 'brushed_gold_1');

  const fineFlake = makeSceneObject({
    id: 'fine-flake',
    name: 'Fine Flake',
    meshType: 'sphere',
    flakeAmount: 0.75,
    flakeScale: 500,
    flakeColor: '#ff8822',
    flakeIrregularity: 0.35,
    flakeNormalStrength: 1.6,
  });
  const packedFine = packMaterialBuffer([fineFlake]);
  assert.equal(packedFine[33], 0.75);
  assert.equal(packedFine[34], 500);
  assert.ok(packedFine[56] > packedFine[58]); // linear red > linear blue for #ff8822
  assert.ok(Math.abs(packedFine[59] - 0.35) < 1e-5);
  assert.ok(Math.abs(packedFine[60] - 1.6) < 1e-5);

  const sanitizedFlake = sanitizeMaterialPatch({
    flakeAmount: 0.75,
    flakeScale: 500,
    flakeColor: '#ff8822',
    flakeIrregularity: -0.5,
    flakeNormalStrength: 3.5,
  });
  assert.equal(sanitizedFlake.flakeScale, 500);
  assert.equal(sanitizedFlake.flakeColor, '#ff8822');
  assert.equal(sanitizedFlake.flakeIrregularity, 0);
  assert.equal(sanitizedFlake.flakeNormalStrength, 2);
});

test('generateFlakeNormalMapRgba produces flat normals at strength 0 and valid seamless perturbed normals when active', () => {
  const flat = generateFlakeNormalMapRgba(
    { flakeAmount: 0.8, flakeScale: 120, flakeIrregularity: 0.85, flakeNormalStrength: 0 },
    64
  );
  assert.equal(flat.length, 64 * 64 * 4);
  for (let i = 0; i < 64 * 64; i++) {
    assert.equal(flat[i * 4 + 0], 128);
    assert.equal(flat[i * 4 + 1], 128);
    assert.equal(flat[i * 4 + 2], 255);
    assert.equal(flat[i * 4 + 3], 255);
  }

  const regularMap = generateFlakeNormalMapRgba(
    { flakeAmount: 0.7, flakeScale: 80, flakeIrregularity: 0, flakeNormalStrength: 1.2 },
    64
  );
  const irregularMap = generateFlakeNormalMapRgba(
    { flakeAmount: 0.7, flakeScale: 80, flakeIrregularity: 1, flakeNormalStrength: 1.2 },
    64
  );

  let regularPerturbed = 0;
  let irregularPerturbed = 0;
  let diffPixels = 0;
  for (let i = 0; i < 64 * 64; i++) {
    const p = i * 4;
    if (regularMap[p] !== 128 || regularMap[p + 1] !== 128) regularPerturbed++;
    if (irregularMap[p] !== 128 || irregularMap[p + 1] !== 128) irregularPerturbed++;
    if (regularMap[p] !== irregularMap[p] || regularMap[p + 1] !== irregularMap[p + 1]) diffPixels++;
    assert.ok(irregularMap[p + 2] >= 128); // +Z tangent normal hemisphere
  }
  assert.ok(regularPerturbed > 100);
  assert.ok(irregularPerturbed > 100);
  assert.ok(diffPixels > 200);
});

test('computeCameraBasis produces an orthonormal right-handed camera basis across orientations', () => {
  const zero = computeCameraBasis({ position: [0, 0, 0], yaw: 0, pitch: 0 });
  assert.ok(Math.abs(zero.forward[2] - 1) < 1e-6);
  assert.ok(Math.abs(zero.right[0] - 1) < 1e-6);
  assert.ok(Math.abs(zero.up[1] - 1) < 1e-6);

  const angles: [number, number][] = [
    [0, 0],
    [45, 25],
    [-120, -40],
    [180, 75],
    [270, -85],
  ];
  const dot = (a: [number, number, number], b: [number, number, number]) =>
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const len = (a: [number, number, number]) => Math.hypot(a[0], a[1], a[2]);

  for (const [yaw, pitch] of angles) {
    const basis = computeCameraBasis({ position: [1, 2, 3], yaw, pitch });
    assert.ok(Math.abs(len(basis.forward) - 1) < 1e-5);
    assert.ok(Math.abs(len(basis.right) - 1) < 1e-5);
    assert.ok(Math.abs(len(basis.up) - 1) < 1e-5);
    assert.ok(Math.abs(dot(basis.forward, basis.right)) < 1e-5);
    assert.ok(Math.abs(dot(basis.forward, basis.up)) < 1e-5);
    assert.ok(Math.abs(dot(basis.right, basis.up)) < 1e-5);
  }
});

test('WebGPU WGSL shaders stay within WebGPU resource limits and contain no GLSL leftovers', () => {
  const tracerWGSL = buildTracerComputeWGSL(12);
  const shaders: { name: string; code: string; isRender?: boolean }[] = [
    { name: 'NISHITA_BAKE_WGSL', code: NISHITA_BAKE_WGSL },
    { name: 'TRACER_COMPUTE_WGSL', code: tracerWGSL },
    { name: 'RESTIR_TEMPORAL_WGSL', code: RESTIR_TEMPORAL_WGSL },
    { name: 'RESTIR_SPATIAL_WGSL', code: RESTIR_SPATIAL_WGSL },
    { name: 'SVGF_PREPARE_WGSL', code: SVGF_PREPARE_WGSL },
    { name: 'SVGF_ATROUS_WGSL', code: SVGF_ATROUS_WGSL },
    { name: 'BLOOM_EXTRACT_WGSL', code: BLOOM_EXTRACT_WGSL },
    { name: 'BLOOM_BLUR_WGSL', code: BLOOM_BLUR_WGSL },
    { name: 'DISPLAY_WGSL', code: DISPLAY_WGSL, isRender: true },
  ];

  const wgslReservedWords = new Set([
    'NULL', 'Self', 'abstract', 'active', 'alignas', 'alignof', 'as', 'asm', 'asm_fragment',
    'async', 'attribute', 'auto', 'await', 'become', 'binding_array', 'cast', 'catch', 'class',
    'co_await', 'co_return', 'co_yield', 'coherent', 'column_major', 'common', 'compile',
    'compile_fragment', 'concept', 'const_cast', 'consteval', 'constexpr', 'constinit', 'crate',
    'debugger', 'decltype', 'delete', 'demote', 'demote_to_helper', 'do', 'dynamic_cast', 'enum',
    'explicit', 'export', 'extends', 'extern', 'external', 'fallthrough', 'filter', 'final',
    'finally', 'friend', 'from', 'fxgroup', 'get', 'goto', 'groupshared', 'highp', 'impl',
    'implements', 'import', 'inline', 'instanceof', 'interface', 'layout', 'lowp', 'macro',
    'macro_rules', 'match', 'mediump', 'meta', 'mod', 'module', 'move', 'mut', 'mutable',
    'namespace', 'new', 'nil', 'noexcept', 'noinline', 'nointerpolation', 'noperspective', 'null',
    'nullptr', 'of', 'operator', 'package', 'packoffset', 'partition', 'pass', 'patch',
    'pixelfragment', 'precise', 'precision', 'premerge', 'priv', 'protected', 'pub', 'public',
    'readonly', 'ref', 'regardless', 'register', 'reinterpret_cast', 'require', 'requires',
    'resource', 'restrict', 'self', 'set', 'shared', 'sizeof', 'smooth', 'snorm', 'static',
    'static_assert', 'static_cast', 'std', 'subroutine', 'super', 'target', 'template', 'this',
    'thread_local', 'throw', 'trait', 'try', 'type', 'typedef', 'typeid', 'typename', 'typeof',
    'union', 'unless', 'unorm', 'unsafe', 'unsized', 'use', 'using', 'varying', 'virtual',
    'volatile', 'wgsl', 'where', 'with', 'writeonly', 'yield',
  ]);

  for (const shader of shaders) {
    assert.ok(shader.code.length > 100, `${shader.name} unexpectedly empty`);
    assert.equal(/\b(texelFetch|gl_FragCoord|gl_Position|sampler2D|textureSize)\b/.test(shader.code), false, `${shader.name} contains GLSL identifier`);
    assert.equal(/\bconst\s+\w+\s*:\s*array</.test(shader.code), false, `${shader.name} declares const array (avoid dynamic indexing issues)`);
    assert.equal(/\blet\s+\w+\s*=\s*array</.test(shader.code), false, `${shader.name} declares let array`);

    const stripped = shader.code.replace(/\/\/.*$/gm, '');
    const tokens = stripped.match(/\b[A-Za-z_][A-Za-z0-9_]*\b/g) ?? [];
    for (const tok of tokens) {
      assert.equal(
        wgslReservedWords.has(tok),
        false,
        `${shader.name} uses WGSL reserved word "${tok}"`
      );
    }

    if (shader.isRender) {
      assert.match(shader.code, /@vertex\s+fn\s+vsMain/);
      assert.match(shader.code, /@fragment\s+fn\s+fsMain/);
    } else {
      assert.match(shader.code, /@compute\s+@workgroup_size/);
    }

    const storageBufMatches = shader.code.match(/var<storage,\s*read(?:_write)?>/g) ?? [];
    assert.ok(
      storageBufMatches.length <= 8,
      `${shader.name} exceeds 8 storage buffers (${storageBufMatches.length})`
    );

    const storageTexMatches = shader.code.match(/texture_storage_2d</g) ?? [];
    assert.ok(
      storageTexMatches.length <= 4,
      `${shader.name} exceeds 4 storage textures (${storageTexMatches.length})`
    );
  }

  assert.match(SVGF_PREPARE_WGSL, /dof:\s*vec4<f32>/);
  assert.match(SVGF_ATROUS_WGSL, /dof:\s*vec4<f32>/);
});

test('SVGF demodulation and A-Trous filtering monotonically reduce noise on dark-coat flakes, copper, and DoF patches', () => {
  // Mirrors the WGSL SVGF prepare + A-Trous math to verify strength monotonicity & energy stability
  const luminance = (c: [number, number, number]) =>
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));
  const smoothstep = (e0: number, e1: number, x: number) => {
    const t = clamp((x - e0) / (e1 - e0), 0, 1);
    return t * t * (3 - 2 * t);
  };
  const atrousKernel = (d: number) => (d === 0 ? 0.375 : d === 1 ? 0.25 : 0.0625);

  const runSvgfPatch = (
    hdrGrid: [number, number, number][],
    albedoGrid: [number, number, number][],
    roughGrid: number[],
    normalGrid: [number, number, number][],
    depthGrid: number[],
    varGrid: number[],
    N: number,
    strength: number,
    aperture: number,
    focusDist: number
  ) => {
    const w = 16;
    const h = 16;
    const idx = (x: number, y: number) => clamp(y, 0, h - 1) * w + clamp(x, 0, w - 1);

    const denomAt = (i: number): [number, number, number] => {
      const d = depthGrid[i];
      if (d >= 900) return [1, 1, 1];
      const coc = aperture > 1e-4 ? (aperture * Math.abs(d - focusDist)) / Math.max(0.25, d) : 0;
      const dofBlend = smoothstep(0.004, 0.03, coc);
      const a = albedoGrid[i];
      return [
        Math.max(a[0], 0.12) * (1 - dofBlend) + dofBlend,
        Math.max(a[1], 0.12) * (1 - dofBlend) + dofBlend,
        Math.max(a[2], 0.12) * (1 - dofBlend) + dofBlend,
      ];
    };

    let buf = hdrGrid.map((c, i) => {
      const den = denomAt(i);
      const avgDenomLum = Math.max(0.12, luminance(den));
      const v = Math.min(varGrid[i] / N / (avgDenomLum * avgDenomLum), 16);
      return {
        rgb: [c[0] / den[0], c[1] / den[1], c[2] / den[2]] as [number, number, number],
        v: Math.max(v, 1e-5),
      };
    });

    const steps = [1, 2, 4];
    for (let s = 0; s < steps.length; s++) {
      const step = steps[s];
      const isLast = s === steps.length - 1;
      const next: typeof buf = new Array(w * h);

      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const i = y * w + x;
          const center = buf[i];
          const d0 = depthGrid[i];
          const n0 = normalGrid[i];
          const r0 = clamp(roughGrid[i], 0.02, 1);
          const a0 = albedoGrid[i];
          const coc = aperture > 1e-4 && d0 < 900 ? (aperture * Math.abs(d0 - focusDist)) / Math.max(0.25, d0) : 0;
          const dofBlend = smoothstep(0.004, 0.03, coc);
          const gVar = Math.max(1e-5, center.v);
          const phiC = Math.max(0.04, (strength * (0.12 + 1.35 * Math.sqrt(gVar))) / Math.pow(step, 0.55));
          const nPhiBase = 0.05 + (0.18 - 0.05) * smoothstep(0.05, 0.65, r0);
          const nPhi = nPhiBase * (1 - dofBlend) + 0.85 * dofBlend;
          const dPhi = (0.25 * (1 - dofBlend) + 0.9 * dofBlend) * Math.max(1, d0);
          const aPhi = 0.22 * (1 - dofBlend) + 2.5 * dofBlend;

          let sr = 0, sg = 0, sb = 0, sv = 0, sw = 0;
          for (let dy = -2; dy <= 2; dy++) {
            for (let dx = -2; dx <= 2; dx++) {
              const j = idx(x + dx * step, y + dy * step);
              const tap = buf[j];
              const cd0 = center.rgb[0] - tap.rgb[0];
              const cd1 = center.rgb[1] - tap.rgb[1];
              const cd2 = center.rgb[2] - tap.rgb[2];
              const wC = Math.exp(-(cd0 * cd0 + cd1 * cd1 + cd2 * cd2) / 3 / (phiC * phiC + 1e-5));
              const nd0 = n0[0] - normalGrid[j][0];
              const nd1 = n0[1] - normalGrid[j][1];
              const nd2 = n0[2] - normalGrid[j][2];
              const wN = Math.exp(-(nd0 * nd0 + nd1 * nd1 + nd2 * nd2) / nPhi);
              const dd = Math.abs(d0 - depthGrid[j]);
              const wD = Math.exp(-(dd * dd) / (dPhi * dPhi + 1e-5));
              const rd = Math.abs(r0 - clamp(roughGrid[j], 0.02, 1));
              const wR = Math.exp(-(rd * rd) / 0.12);
              const ad0 = a0[0] - albedoGrid[j][0];
              const ad1 = a0[1] - albedoGrid[j][1];
              const ad2 = a0[2] - albedoGrid[j][2];
              const wA = Math.exp(-(ad0 * ad0 + ad1 * ad1 + ad2 * ad2) / aPhi);
              const kW = atrousKernel(Math.abs(dx)) * atrousKernel(Math.abs(dy));
              const wt = kW * wC * wN * wD * wR * wA;
              sr += tap.rgb[0] * wt;
              sg += tap.rgb[1] * wt;
              sb += tap.rgb[2] * wt;
              sv += tap.v * wt * wt;
              sw += wt;
            }
          }
          const invW = 1 / Math.max(sw, 1e-5);
          const fr = sr * invW;
          const fg = sg * invW;
          const fb = sb * invW;
          if (isLast) {
            const den = denomAt(i);
            next[i] = { rgb: [fr * den[0], fg * den[1], fb * den[2]], v: 1 };
          } else {
            next[i] = { rgb: [fr, fg, fb], v: sv * invW * invW };
          }
        }
      }
      buf = next;
    }

    // Measure interior pixel RMS deviation from ground-truth mean [0.6, 0.55, 0.5]
    let sse = 0;
    let count = 0;
    for (let y = 2; y < h - 2; y++) {
      for (let x = 2; x < w - 2; x++) {
        const c = buf[y * w + x].rgb;
        const dr = c[0] - 0.6;
        const dg = c[1] - 0.55;
        const db = c[2] - 0.5;
        sse += dr * dr + dg * dg + db * db;
        count++;
      }
    }
    return Math.sqrt(sse / count);
  };

  // Deterministic pseudo-random noise for 16x16 patch
  let s = 1337;
  const rnd = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };

  const hdrGrid: [number, number, number][] = [];
  const albedoFlakeGuide: [number, number, number][] = [];
  const roughGrid: number[] = [];
  const normalGrid: [number, number, number][] = [];
  const depthGrid: number[] = [];
  const varGrid: number[] = [];

  for (let i = 0; i < 256; i++) {
    const n = (rnd() - 0.5) * 0.6;
    hdrGrid.push([Math.max(0.05, 0.6 + n), Math.max(0.05, 0.55 + n * 0.9), Math.max(0.05, 0.5 + n * 0.8)]);
    // Macro guide albedo for clearcoat dark-base metallic flake (no 1-SPP salt-and-pepper)
    albedoFlakeGuide.push([0.68, 0.64, 0.56]);
    roughGrid.push(0.2);
    normalGrid.push([0, 0, -1]);
    depthGrid.push(8.0);
    varGrid.push(0.18);
  }

  const rmseRaw = runSvgfPatch(hdrGrid, albedoFlakeGuide, roughGrid, normalGrid, depthGrid, varGrid, 8, 0.0, 0.085, 4.5);
  const rmseLow = runSvgfPatch(hdrGrid, albedoFlakeGuide, roughGrid, normalGrid, depthGrid, varGrid, 8, 0.4, 0.085, 4.5);
  const rmseMid = runSvgfPatch(hdrGrid, albedoFlakeGuide, roughGrid, normalGrid, depthGrid, varGrid, 8, 1.0, 0.085, 4.5);
  const rmseHigh = runSvgfPatch(hdrGrid, albedoFlakeGuide, roughGrid, normalGrid, depthGrid, varGrid, 8, 2.0, 0.085, 4.5);

  assert.ok(rmseLow < rmseRaw, `Expected SVGF 0.4 (${rmseLow}) < raw (${rmseRaw})`);
  assert.ok(rmseMid < rmseLow, `Expected SVGF 1.0 (${rmseMid}) < SVGF 0.4 (${rmseLow})`);
  assert.ok(rmseHigh <= rmseMid + 1e-4, `Expected SVGF 2.0 (${rmseHigh}) <= SVGF 1.0 (${rmseMid})`);
});

test('scratches, grass, gravel, and fabric procedural textures pack cleanly into Texel 15 and round-trip via .RTMAT', () => {
  const decodeSizeIrreg = (packedVal: number) => {
    const v = Math.max(0, packedVal);
    const qSizeInt = Math.floor(v);
    const procSize = Math.max(0, Math.min(1, qSizeInt * 0.001));
    const procIrreg = Math.max(0, Math.min(1, (v - qSizeInt - 0.002) / 0.994));
    return { procSize, procIrreg };
  };

  const cases: Array<{
    type: 'scratches' | 'grass' | 'gravel' | 'fabric';
    expectedId: number;
    density: number;
    size: number;
    irreg: number;
  }> = [
    { type: 'scratches', expectedId: 5, density: 0.82, size: 0.34, irreg: 0.71 },
    { type: 'grass', expectedId: 6, density: 0.91, size: 0.65, irreg: 0.0 },
    { type: 'gravel', expectedId: 7, density: 0.47, size: 1.0, irreg: 1.0 },
    { type: 'fabric', expectedId: 8, density: 0.63, size: 0.12, irreg: 0.28 },
  ];

  const tracerWGSL = buildTracerComputeWGSL(12);

  for (const c of cases) {
    const obj = makeSceneObject({
      id: `proc-${c.type}`,
      name: `Proc ${c.type}`,
      meshType: 'sphere',
      proceduralTexType: c.type,
      proceduralScale: 6.2,
      proceduralSeed: 24,
      proceduralDensity: c.density,
      proceduralDetailSize: c.size,
      proceduralIrregularity: c.irreg,
      proceduralBump: 0.85,
      proceduralRoughnessMod: 0.18,
    });

    const packed = packMaterialBuffer([obj]);
    assert.equal(packed.length, 64);
    assert.equal(packed[36], c.expectedId);
    assert.ok(Math.abs(packed[61] - 24) < 1e-5);
    assert.ok(Math.abs(packed[62] - c.density) < 1e-5);
    const decodedPacked = decodeSizeIrreg(packed[63]);
    assert.ok(Math.abs(decodedPacked.procSize - c.size) < 0.002, `${c.type} size mismatch`);
    assert.ok(Math.abs(decodedPacked.procIrreg - c.irreg) < 0.002, `${c.type} irreg mismatch`);

    const rtmatBytes = encodeRtmatBinary({
      name: obj.name,
      material: extractMaterialPatchFromObject(obj),
    });
    const decodedRtmat = parseRtmatBinary(rtmatBytes);
    assert.equal(decodedRtmat.materialPatch.proceduralTexType, c.type);
    assert.ok(Math.abs((decodedRtmat.materialPatch.proceduralDensity ?? 0) - c.density) < 1e-5);
    assert.ok(Math.abs((decodedRtmat.materialPatch.proceduralDetailSize ?? 0) - c.size) < 1e-5);
    assert.ok(Math.abs((decodedRtmat.materialPatch.proceduralIrregularity ?? 0) - c.irreg) < 1e-5);

    assert.ok(
      tracerWGSL.includes(`pType == ${c.expectedId}`),
      `WGSL missing pType == ${c.expectedId} for ${c.type}`
    );
  }

  // Clamp check for out-of-range micro-control inputs
  const clamped = sanitizeMaterialPatch({
    proceduralTexType: 'gravel',
    proceduralDensity: 4.5,
    proceduralDetailSize: -1.2,
    proceduralIrregularity: 2.0,
  });
  assert.equal(clamped.proceduralTexType, 'gravel');
  assert.equal(clamped.proceduralDensity, 1);
  assert.equal(clamped.proceduralDetailSize, 0);
  assert.equal(clamped.proceduralIrregularity, 1);

  const presetNames = new Set(MATERIAL_PRESETS.map((p) => p.name));
  for (const name of ['Scratched Steel', 'Meadow Grass', 'River Gravel', 'Woven Linen']) {
    assert.ok(presetNames.has(name), `Missing preset ${name}`);
  }
});

test('ReSTIR VRAM cap allows FHD and disables heavy per-pixel buffers at 2K/4K or tight binding limits', () => {
  const limit320MB = 320 * 1024 * 1024;
  const limit128MB = 128 * 1024 * 1024;

  assert.equal(shouldEnableRestir(854, 480, limit128MB), true);
  assert.equal(shouldEnableRestir(1920, 1080, limit320MB), true);
  assert.equal(shouldEnableRestir(1920, 1080, limit128MB), false);
  assert.equal(shouldEnableRestir(2560, 1440, limit320MB), false);
  assert.equal(shouldEnableRestir(3840, 2160, limit320MB), false);
});

test('Zero-reallocation preview scaling preserves allocated targets and clamps sub-rect UVs inside active texel centers', () => {
  const full = computeScaledDimensions(1920, 1080, 1.0, 4096);
  const half = computeScaledDimensions(1920, 1080, 0.5, 4096);

  assert.equal(full.allocWidth, 1920);
  assert.equal(full.allocHeight, 1080);
  assert.equal(half.allocWidth, full.allocWidth);
  assert.equal(half.allocHeight, full.allocHeight);
  assert.equal(half.width, 960);
  assert.equal(half.height, 540);
  assert.equal(half.allocBloomWidth, full.allocBloomWidth);
  assert.equal(half.allocBloomHeight, full.allocBloomHeight);
  assert.equal(half.bloomWidth, 480);
  assert.equal(half.bloomHeight, 270);

  const uvBounds = computeSubRectUvBounds(half.bloomWidth, half.bloomHeight, half.allocBloomWidth, half.allocBloomHeight);
  assert.ok(Math.abs(uvBounds.scaleX - 0.5) < 1e-6);
  assert.ok(Math.abs(uvBounds.scaleY - 0.5) < 1e-6);
  assert.ok(uvBounds.maxU < uvBounds.scaleX);
  assert.ok(uvBounds.maxV < uvBounds.scaleY);
});

test('Render dispatch planner prevents GPU command queue flooding and splits high-load RPP into safe chunks', () => {
  // Heavy FHD+ frame allows max 1 in-flight submit and skips additional ticks until retired
  const heavyFree = computeRenderDispatchPlan({
    requestedRays: 8,
    activePixels: 1920 * 1080,
    isCameraMoving: false,
    traceNewSample: true,
    avgRayMs: 25,
    inFlightSubmits: 0,
  });
  assert.equal(heavyFree.skipFrame, false);
  assert.equal(heavyFree.maxInFlightSubmits, 1);
  assert.ok(heavyFree.raysThisTurn <= 6 && heavyFree.raysThisTurn >= 1);
  assert.equal(heavyFree.raysPerSubmit, 1);

  const heavyBackedUp = computeRenderDispatchPlan({
    requestedRays: 8,
    activePixels: 1920 * 1080,
    isCameraMoving: false,
    traceNewSample: true,
    avgRayMs: 25,
    inFlightSubmits: 1,
  });
  assert.equal(heavyBackedUp.skipFrame, true);

  // Camera motion always caps trace to 1 ray per turn
  const moving = computeRenderDispatchPlan({
    requestedRays: 8,
    activePixels: 1920 * 1080,
    isCameraMoving: true,
    traceNewSample: true,
    avgRayMs: 0,
    inFlightSubmits: 0,
  });
  assert.equal(moving.skipFrame, false);
  assert.equal(moving.raysThisTurn, 1);

  // 4K cold start caps initial turn cleanly without timing out
  const fourK = computeRenderDispatchPlan({
    requestedRays: 8,
    activePixels: 3840 * 2160,
    isCameraMoving: false,
    traceNewSample: true,
    avgRayMs: 0,
    inFlightSubmits: 0,
  });
  assert.equal(fourK.raysThisTurn, 1);
  assert.equal(fourK.raysPerSubmit, 1);
});

test('Smooth normals cache avoids recomputing vertex normals across repeated mesh transforms', () => {
  const sphereMesh = createSphereMesh(12, 18);
  const n1 = getCachedSmoothNormals(sphereMesh, 65);
  const n2 = getCachedSmoothNormals(sphereMesh, 65);
  const n3 = getCachedSmoothNormals(sphereMesh, 30);

  assert.equal(n1, n2);
  assert.notEqual(n1, n3);

  const customObj = makeSceneObject({
    id: 'cached-mesh',
    name: 'Cached Mesh',
    meshType: 'custom',
    customMesh: sphereMesh,
    smoothNormals: true,
    smoothAngle: 65,
    position: [0, 1, 0],
  });
  const bvh = buildSceneBVH([customObj], new Map(), 2);
  const refit = updateObjectTransformInBVH(bvh, [{ ...customObj, position: [1, 2, 0] }], customObj.id);
  assert.ok(refit);
  assert.equal(refit.kind, 'mesh');
});

test('WebGPU shaders avoid textureDimensions on active sub-rect targets and guard BVH stack bounds', () => {
  const tracerWGSL = buildTracerComputeWGSL(12);
  assert.equal(/textureDimensions\(prevAccum/.test(tracerWGSL), false);
  assert.equal(/textureDimensions\(prevAccum/.test(RESTIR_SPATIAL_WGSL), false);
  assert.match(tracerWGSL, /array<i32,\s*40>/);
  assert.match(tracerWGSL, /stackPtr\s*<\s*39/);
  assert.match(BLOOM_BLUR_WGSL, /uvBounds:\s*vec4<f32>/);
  assert.match(DISPLAY_WGSL, /bloomUv:\s*vec4<f32>/);
});

test('VRAM utilities format binary units, resolve WebGPU/WebGL2 limits honestly, and sum breakdown bytes', () => {
  assert.equal(formatBytes(0), '0 B');
  assert.equal(formatBytes(-50), '0 B');
  assert.equal(formatBytes(512), '512 B');
  assert.equal(formatBytes(64 * 1024), '64 KB');
  assert.equal(formatBytes(48.5 * 1024 * 1024), '48.5 MB');
  assert.equal(formatBytes(256 * 1024 * 1024), '256 MB');
  assert.equal(formatBytes(2 * 1024 * 1024 * 1024), '2.00 GB');

  const webgpuLimit = computeAvailableVramBytes({
    backendType: 'webgpu',
    adapterMaxBufferSize: 2 * 1024 * 1024 * 1024,
    deviceMemoryGb: 8,
  });
  assert.equal(webgpuLimit.availableBytes, 2 * 1024 * 1024 * 1024);
  assert.equal(webgpuLimit.limitLabel, 'Adapter Limit');

  const webglEstimate = computeAvailableVramBytes({
    backendType: 'webgl2',
    deviceMemoryGb: 8,
  });
  assert.equal(webglEstimate.availableBytes, 4 * 1024 * 1024 * 1024);
  assert.equal(webglEstimate.limitLabel, 'System Estimate');

  const unavailable = computeAvailableVramBytes({
    backendType: 'webgl2',
  });
  assert.equal(unavailable.availableBytes, 0);
  assert.equal(unavailable.limitLabel, 'Unavailable');

  const assembled = assembleVramStats(
    {
      renderTargetsBytes: 120 * 1024 * 1024,
      restirBytes: 180 * 1024 * 1024,
      sceneGeometryBytes: 4 * 1024 * 1024,
      texturesEnvBytes: 256 * 1024 * 1024,
    },
    webgpuLimit
  );
  assert.equal(assembled.usedBytes, 560 * 1024 * 1024);
  assert.equal(assembled.availableBytes, 2 * 1024 * 1024 * 1024);

  const empty = createEmptyVramStats();
  assert.equal(empty.usedBytes, 0);
  assert.equal(empty.availableBytes, 0);
});

