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
  packMaterialBuffer,
  updateObjectTransformInBVH,
} from '../src/engine/bvhBuilder';
import {
  clampCustomResolution,
  RESOLUTION_PRESET_OPTIONS,
  resolveTargetResolution,
} from '../src/engine/resolutionUtils';
import {
  estimateEffectiveRaysPerSecond,
  smoothPassTimings,
} from '../src/engine/profilerUtils';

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

test('all 9 scene presets build valid SAH BVHs without errors', () => {
  assert.ok(SCENE_PRESETS.length >= 9);
  for (const preset of SCENE_PRESETS) {
    assert.ok(preset.objects.length > 0, `Preset ${preset.id} has no objects`);
    const meshless = preset.objects.filter((o) => o.meshType !== 'custom');
    const bvh = buildSceneBVH(meshless);
    assert.ok(bvh.nodeCount >= 1, `Preset ${preset.id} failed BVH build`);
    assert.equal(bvh.materials.length, Math.max(1, meshless.filter((o) => o.visible).length) * 56);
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
  });
  assert.equal(packMaterialBuffer([full])[7], 1 | 2 | 4 | 8 | 16 | 32 | 64);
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
  assert.ok(bvh.materials.length >= 56);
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
