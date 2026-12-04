import { ProceduralTexType, SceneObject } from './types';

export type MaterialFeatureKey =
  | 'metallic'
  | 'clearcoat'
  | 'transmission'
  | 'subsurface'
  | 'iridescence'
  | 'sheen'
  | 'anisotropy'
  | 'flakes'
  | 'translucency'
  | 'retroreflection'
  | 'emission'
  | 'procedural'
  | 'surfaceMaps';

export interface EffectiveMaterialParams {
  metallic: number;
  clearcoat: number;
  coatRoughness: number;
  transmissive: boolean;
  IOR: number;
  dispersion: number;
  subsurface: number;
  subsurfaceColor: string;
  subsurfaceRadius: number;
  subsurfaceAnisotropy: number;
  iridescence: number;
  iridescenceThickness: number;
  iridescenceIOR: number;
  sheen: number;
  sheenColor: string;
  sheenRoughness: number;
  anisotropy: number;
  anisotropyRotation: number;
  flakeAmount: number;
  flakeScale: number;
  flakeColor: string;
  flakeIrregularity: number;
  flakeNormalStrength: number;
  translucency: number;
  retroreflection: number;
  emissionIntensity: number;
  emissionColor: string;
  focusPower: number;
  proceduralTexType: ProceduralTexType;
  proceduralScale: number;
  proceduralSeed: number;
  proceduralColor2: string;
  proceduralBump: number;
  proceduralRoughnessMod: number;
  proceduralDensity: number;
  proceduralDetailSize: number;
  proceduralIrregularity: number;
  albedoMapId: number;
  normalMapId: number;
  roughnessMapId: number;
  metallicMapId: number;
  tiling: [number, number];
}

export function isMaterialFeatureEnabled(obj: SceneObject, key: MaterialFeatureKey): boolean {
  switch (key) {
    case 'metallic':
      return obj.enableMetallic ?? obj.metallic > 0.001;
    case 'clearcoat':
      return obj.enableClearcoat ?? obj.clearcoat > 0.001;
    case 'transmission':
      return Boolean(obj.transmissive);
    case 'subsurface':
      return obj.enableSubsurface ?? obj.subsurface > 0.001;
    case 'iridescence':
      return obj.enableIridescence ?? obj.iridescence > 0.001;
    case 'sheen':
      return obj.enableSheen ?? obj.sheen > 0.001;
    case 'anisotropy':
      return obj.enableAnisotropy ?? obj.anisotropy > 0.001;
    case 'flakes':
      return obj.enableFlakes ?? obj.flakeAmount > 0.001;
    case 'translucency':
      return obj.enableTranslucency ?? obj.translucency > 0.001;
    case 'retroreflection':
      return obj.enableRetroreflection ?? obj.retroreflection > 0.001;
    case 'emission':
      return obj.enableEmission ?? obj.emissionIntensity > 0.001;
    case 'procedural':
      return obj.enableProceduralTex ?? obj.proceduralTexType !== 'none';
    case 'surfaceMaps':
      return (
        obj.enableSurfaceMaps ??
        (obj.albedoMapId >= 0 ||
          obj.normalMapId >= 0 ||
          obj.roughnessMapId >= 0 ||
          obj.metallicMapId >= 0)
      );
  }
}

export function resolveEffectiveMaterial(obj: SceneObject): EffectiveMaterialParams {
  const hasMetallic = isMaterialFeatureEnabled(obj, 'metallic');
  const hasCoat = isMaterialFeatureEnabled(obj, 'clearcoat');
  const hasTrans = isMaterialFeatureEnabled(obj, 'transmission');
  const hasSSS = isMaterialFeatureEnabled(obj, 'subsurface');
  const hasIrid = isMaterialFeatureEnabled(obj, 'iridescence');
  const hasSheen = isMaterialFeatureEnabled(obj, 'sheen');
  const hasAniso = isMaterialFeatureEnabled(obj, 'anisotropy');
  const hasFlakes = isMaterialFeatureEnabled(obj, 'flakes');
  const hasTranslucency = isMaterialFeatureEnabled(obj, 'translucency');
  const hasRetro = isMaterialFeatureEnabled(obj, 'retroreflection');
  const hasEmission = isMaterialFeatureEnabled(obj, 'emission');
  const hasProc = isMaterialFeatureEnabled(obj, 'procedural');
  const hasMaps = isMaterialFeatureEnabled(obj, 'surfaceMaps');

  return {
    metallic: hasMetallic ? obj.metallic : 0.0,
    clearcoat: hasCoat ? obj.clearcoat : 0.0,
    coatRoughness: obj.coatRoughness,
    transmissive: hasTrans,
    IOR: Math.max(1.0, obj.IOR),
    dispersion: hasTrans ? obj.dispersion : 0.0,
    subsurface: hasSSS ? obj.subsurface : 0.0,
    subsurfaceColor: obj.subsurfaceColor,
    subsurfaceRadius: obj.subsurfaceRadius,
    subsurfaceAnisotropy: obj.subsurfaceAnisotropy,
    iridescence: hasIrid ? obj.iridescence : 0.0,
    iridescenceThickness: obj.iridescenceThickness,
    iridescenceIOR: obj.iridescenceIOR,
    sheen: hasSheen ? obj.sheen : 0.0,
    sheenColor: obj.sheenColor,
    sheenRoughness: obj.sheenRoughness,
    anisotropy: hasAniso ? obj.anisotropy : 0.0,
    anisotropyRotation: hasAniso ? obj.anisotropyRotation : 0.0,
    flakeAmount: hasFlakes ? obj.flakeAmount : 0.0,
    flakeScale: obj.flakeScale,
    flakeColor: obj.flakeColor || '#e2e8f0',
    flakeIrregularity: obj.flakeIrregularity ?? 0.85,
    flakeNormalStrength: obj.flakeNormalStrength ?? 1.0,
    translucency: hasTranslucency ? obj.translucency : 0.0,
    retroreflection: hasRetro ? obj.retroreflection : 0.0,
    emissionIntensity: hasEmission ? obj.emissionIntensity : 0.0,
    emissionColor: obj.emissionColor,
    focusPower: hasEmission ? obj.focusPower : 0.0,
    proceduralTexType: hasProc ? (obj.proceduralTexType === 'none' ? 'checker' : obj.proceduralTexType) : 'none',
    proceduralScale: obj.proceduralScale,
    proceduralSeed: hasProc ? (obj.proceduralSeed ?? 0) : 0.0,
    proceduralColor2: obj.proceduralColor2,
    proceduralBump: hasProc ? obj.proceduralBump : 0.0,
    proceduralRoughnessMod: hasProc ? obj.proceduralRoughnessMod : 0.0,
    proceduralDensity: hasProc ? (obj.proceduralDensity ?? 0.55) : 0.55,
    proceduralDetailSize: hasProc ? (obj.proceduralDetailSize ?? 0.5) : 0.5,
    proceduralIrregularity: hasProc ? (obj.proceduralIrregularity ?? 0.6) : 0.6,
    albedoMapId: hasMaps ? obj.albedoMapId : -1,
    normalMapId: hasMaps ? obj.normalMapId : -1,
    roughnessMapId: hasMaps ? (obj.roughnessMapId ?? -1) : -1,
    metallicMapId: hasMaps ? (obj.metallicMapId ?? -1) : -1,
    tiling: obj.tiling,
  };
}

export function buildFeatureTogglePatch(
  obj: SceneObject,
  key: MaterialFeatureKey,
  enabled: boolean
): Partial<SceneObject> {
  switch (key) {
    case 'metallic':
      return {
        enableMetallic: enabled,
        ...(enabled && obj.metallic <= 0.001 ? { metallic: 1.0 } : {}),
      };
    case 'clearcoat':
      return {
        enableClearcoat: enabled,
        ...(enabled && obj.clearcoat <= 0.001 ? { clearcoat: 0.7 } : {}),
      };
    case 'transmission':
      return {
        transmissive: enabled,
      };
    case 'subsurface':
      return {
        enableSubsurface: enabled,
        ...(enabled && obj.subsurface <= 0.001 ? { subsurface: 0.75 } : {}),
      };
    case 'iridescence':
      return {
        enableIridescence: enabled,
        ...(enabled && obj.iridescence <= 0.001 ? { iridescence: 0.8 } : {}),
      };
    case 'sheen':
      return {
        enableSheen: enabled,
        ...(enabled && obj.sheen <= 0.001 ? { sheen: 0.85 } : {}),
      };
    case 'anisotropy':
      return {
        enableAnisotropy: enabled,
        ...(enabled && obj.anisotropy <= 0.001 ? { anisotropy: 0.75 } : {}),
      };
    case 'flakes':
      return {
        enableFlakes: enabled,
        ...(enabled && obj.flakeAmount <= 0.001 ? { flakeAmount: 0.55 } : {}),
      };
    case 'translucency':
      return {
        enableTranslucency: enabled,
        ...(enabled && obj.translucency <= 0.001 ? { translucency: 0.6 } : {}),
      };
    case 'retroreflection':
      return {
        enableRetroreflection: enabled,
        ...(enabled && obj.retroreflection <= 0.001 ? { retroreflection: 0.85 } : {}),
      };
    case 'emission':
      return {
        enableEmission: enabled,
        ...(enabled && obj.emissionIntensity <= 0.001 ? { emissionIntensity: 8.0 } : {}),
      };
    case 'procedural':
      return {
        enableProceduralTex: enabled,
        ...(enabled && obj.proceduralTexType === 'none' ? { proceduralTexType: 'marble' } : {}),
      };
    case 'surfaceMaps':
      return {
        enableSurfaceMaps: enabled,
      };
  }
}

export function deriveMaterialEnableFlags(partial: Partial<SceneObject>): Partial<SceneObject> {
  return {
    enableMetallic: partial.enableMetallic ?? ((partial.metallic ?? 0) > 0.001),
    enableClearcoat: partial.enableClearcoat ?? ((partial.clearcoat ?? 0) > 0.001),
    enableSubsurface: partial.enableSubsurface ?? ((partial.subsurface ?? 0) > 0.001),
    enableIridescence: partial.enableIridescence ?? ((partial.iridescence ?? 0) > 0.001),
    enableSheen: partial.enableSheen ?? ((partial.sheen ?? 0) > 0.001),
    enableAnisotropy: partial.enableAnisotropy ?? ((partial.anisotropy ?? 0) > 0.001),
    enableTranslucency: partial.enableTranslucency ?? ((partial.translucency ?? 0) > 0.001),
    enableRetroreflection: partial.enableRetroreflection ?? ((partial.retroreflection ?? 0) > 0.001),
    enableFlakes: partial.enableFlakes ?? ((partial.flakeAmount ?? 0) > 0.001),
    enableEmission: partial.enableEmission ?? ((partial.emissionIntensity ?? 0) > 0.001),
    enableProceduralTex:
      partial.enableProceduralTex ??
      ((partial.proceduralTexType ?? 'none') !== 'none'),
    enableSurfaceMaps:
      partial.enableSurfaceMaps ??
      ((partial.albedoMapId ?? -1) >= 0 ||
        (partial.normalMapId ?? -1) >= 0 ||
        (partial.roughnessMapId ?? -1) >= 0 ||
        (partial.metallicMapId ?? -1) >= 0),
  };
}
