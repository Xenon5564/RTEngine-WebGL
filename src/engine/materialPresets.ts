import { deriveMaterialEnableFlags } from './materialUtils';
import { SceneObject } from './types';

export type MaterialCategory =
  | 'Custom'
  | 'Metal'
  | 'Plastic'
  | 'Glass'
  | 'Stone'
  | 'SSS'
  | 'Natural'
  | 'ClothFX'
  | 'Light';

export interface MaterialPreset {
  id: string;
  name: string;
  category: MaterialCategory;
  swatch: string;
  patch: Partial<SceneObject>;
}

const BASE_RESET: Partial<SceneObject> = {
  metallic: 0.0,
  clearcoat: 0.0,
  coatRoughness: 0.05,
  transmissive: false,
  IOR: 1.5,
  dispersion: 0.0,
  subsurface: 0.0,
  subsurfaceColor: '#ff7744',
  subsurfaceRadius: 0.5,
  subsurfaceAnisotropy: 0.2,
  iridescence: 0.0,
  iridescenceThickness: 450,
  iridescenceIOR: 1.38,
  sheen: 0.0,
  sheenColor: '#ffffff',
  sheenRoughness: 0.35,
  anisotropy: 0.0,
  anisotropyRotation: 0.0,
  translucency: 0.0,
  retroreflection: 0.0,
  flakeAmount: 0.0,
  flakeScale: 65,
  emissionColor: '#ffffff',
  emissionIntensity: 0.0,
  focusPower: 0.0,
  proceduralTexType: 'none',
  proceduralSeed: 0.0,
  proceduralBump: 0.0,
  proceduralRoughnessMod: 0.0,
  proceduralDensity: 0.55,
  proceduralDetailSize: 0.5,
  proceduralIrregularity: 0.6,
  albedoMapId: -1,
  normalMapId: -1,
  roughnessMapId: -1,
  metallicMapId: -1,
};

function makePreset(
  id: string,
  name: string,
  category: MaterialCategory,
  swatch: string,
  overrides: Partial<SceneObject>
): MaterialPreset {
  const merged = { ...BASE_RESET, ...overrides };
  return {
    id,
    name,
    category,
    swatch,
    patch: {
      ...merged,
      ...deriveMaterialEnableFlags(merged),
    },
  };
}

export const MATERIAL_PRESETS: MaterialPreset[] = [
  // --- METALS (Polished, Brushed, Bismuth, Flake) ---
  makePreset(
    'bismuth-crystal',
    'Bismuth Crystal',
    'Metal',
    'linear-gradient(135deg, #22d3ee 0%, #a855f7 38%, #f59e0b 72%, #ec4899 100%)',
    {
      albedo: '#c8d0dc',
      roughness: 0.12,
      metallic: 0.96,
      clearcoat: 0.3,
      coatRoughness: 0.04,
      iridescence: 1.0,
      iridescenceThickness: 530,
      iridescenceIOR: 1.54,
    }
  ),
  makePreset(
    'polished-gold',
    'Polished Gold',
    'Metal',
    'radial-gradient(circle at 32% 30%, #fff7cc, #f5b942 58%, #8f5b0c)',
    {
      albedo: '#ffd262',
      roughness: 0.07,
      metallic: 1.0,
    }
  ),
  makePreset(
    'brushed-gold',
    'Brushed Gold',
    'Metal',
    'linear-gradient(90deg, #92600a 0%, #fde68a 35%, #b47812 60%, #fef08a 82%, #784b06 100%)',
    {
      albedo: '#f4c24e',
      roughness: 0.26,
      metallic: 1.0,
      anisotropy: 0.84,
      anisotropyRotation: 0.0,
    }
  ),
  makePreset(
    'polished-silver',
    'Polished Silver',
    'Metal',
    'radial-gradient(circle at 32% 30%, #ffffff, #e4e4e7 55%, #71717a)',
    {
      albedo: '#f6f7fb',
      roughness: 0.06,
      metallic: 1.0,
    }
  ),
  makePreset(
    'brushed-silver',
    'Brushed Silver',
    'Metal',
    'linear-gradient(90deg, #71717a 0%, #fafafa 32%, #a1a1aa 58%, #ffffff 80%, #52525b 100%)',
    {
      albedo: '#e5e7ee',
      roughness: 0.22,
      metallic: 1.0,
      anisotropy: 0.85,
      anisotropyRotation: 0.0,
    }
  ),
  makePreset(
    'polished-copper',
    'Polished Copper',
    'Metal',
    'radial-gradient(circle at 32% 30%, #ffedd5, #e07a47 60%, #7c2d12)',
    {
      albedo: '#f29569',
      roughness: 0.08,
      metallic: 1.0,
    }
  ),
  makePreset(
    'brushed-copper',
    'Brushed Copper',
    'Metal',
    'linear-gradient(90deg, #7c2d12 0%, #fed7aa 34%, #c25e2c 60%, #ffedd5 82%, #6b2410 100%)',
    {
      albedo: '#e88b5a',
      roughness: 0.24,
      metallic: 1.0,
      anisotropy: 0.82,
      anisotropyRotation: 0.0,
    }
  ),
  makePreset(
    'polished-iron',
    'Polished Iron',
    'Metal',
    'radial-gradient(circle at 32% 30%, #e2e8f0, #94a3b8 58%, #334155)',
    {
      albedo: '#b8bcc4',
      roughness: 0.11,
      metallic: 1.0,
    }
  ),
  makePreset(
    'brushed-iron',
    'Brushed Iron',
    'Metal',
    'linear-gradient(90deg, #334155 0%, #cbd5e1 30%, #64748b 56%, #e2e8f0 78%, #1e293b 100%)',
    {
      albedo: '#a3a8b2',
      roughness: 0.32,
      metallic: 1.0,
      anisotropy: 0.86,
      anisotropyRotation: 0.0,
    }
  ),
  makePreset(
    'brushed-steel',
    'Brushed Steel',
    'Metal',
    'linear-gradient(90deg, #52525b 0%, #e4e4e7 32%, #71717a 58%, #f4f4f5 78%, #3f3f46 100%)',
    {
      albedo: '#d4d7dd',
      roughness: 0.28,
      metallic: 1.0,
      anisotropy: 0.9,
      anisotropyRotation: 0.0,
    }
  ),
  makePreset(
    'flake-car-paint',
    'Flake Lacquer',
    'Metal',
    'radial-gradient(circle at 30% 30%, #93c5fd 0%, #1d4ed8 45%, #0f172a 85%)',
    {
      albedo: '#1e40af',
      roughness: 0.22,
      metallic: 0.25,
      clearcoat: 1.0,
      coatRoughness: 0.02,
      flakeAmount: 0.72,
      flakeScale: 130,
      flakeColor: '#93c5fd',
      flakeIrregularity: 0.85,
      flakeNormalStrength: 1.0,
    }
  ),

  // --- PLASTICS (Polished, Opaque, Rough, Transparent, Translucent) ---
  makePreset(
    'polished-plastic',
    'Polished Plastic',
    'Plastic',
    'radial-gradient(circle at 30% 28%, #fecaca 0%, #ef4444 48%, #7f1d1d 90%)',
    {
      albedo: '#e63946',
      roughness: 0.08,
      IOR: 1.49,
      clearcoat: 0.75,
      coatRoughness: 0.02,
    }
  ),
  makePreset(
    'opaque-plastic',
    'Opaque Plastic',
    'Plastic',
    'radial-gradient(circle at 35% 32%, #93c5fd, #2563eb 68%, #1e3a8a)',
    {
      albedo: '#2563eb',
      roughness: 0.34,
      IOR: 1.49,
    }
  ),
  makePreset(
    'rough-plastic',
    'Rough Plastic',
    'Plastic',
    'radial-gradient(circle at 35% 35%, #6ee7b7, #10b981 68%, #065f46)',
    {
      albedo: '#10b981',
      roughness: 0.68,
      IOR: 1.48,
    }
  ),
  makePreset(
    'transparent-acrylic',
    'Clear Acrylic',
    'Plastic',
    'radial-gradient(circle at 30% 30%, #ffffff 10%, #e0f2fe 58%, #94a3b8 100%)',
    {
      albedo: '#f8fafc',
      roughness: 0.02,
      transmissive: true,
      IOR: 1.49,
      dispersion: 0.02,
    }
  ),
  makePreset(
    'tinted-polycarbonate',
    'Tinted Plastic',
    'Plastic',
    'radial-gradient(circle at 30% 30%, #e0f2fe, #38bdf8 55%, #0369a1)',
    {
      albedo: '#38bdf8',
      roughness: 0.08,
      transmissive: true,
      IOR: 1.58,
      dispersion: 0.03,
    }
  ),
  makePreset(
    'translucent-poly',
    'Milky Polymer',
    'Plastic',
    'radial-gradient(circle at 35% 35%, #ffffff, #cbd5e1 70%, #64748b)',
    {
      albedo: '#e2e8f0',
      roughness: 0.42,
      IOR: 1.49,
      subsurface: 0.48,
      subsurfaceColor: '#cbd5e1',
      subsurfaceRadius: 0.28,
      subsurfaceAnisotropy: 0.2,
    }
  ),

  // --- GLASS ---
  makePreset(
    'crown-glass',
    'Crown Glass',
    'Glass',
    'radial-gradient(circle at 30% 30%, #ffffff, #bae6fd 55%, #38bdf8)',
    {
      albedo: '#fafdff',
      roughness: 0.01,
      transmissive: true,
      IOR: 1.52,
      dispersion: 0.1,
    }
  ),
  makePreset(
    'flint-dispersion',
    'Flint Crystal',
    'Glass',
    'conic-gradient(from 120deg, #e0f2fe, #f472b6, #fde047, #67e8f9, #e0f2fe)',
    {
      albedo: '#ffffff',
      roughness: 0.005,
      transmissive: true,
      IOR: 1.72,
      dispersion: 0.22,
    }
  ),
  makePreset(
    'frosted-glass',
    'Frosted Glass',
    'Glass',
    'radial-gradient(circle at 35% 35%, #ffffff, #cbd5e1 60%, #64748b)',
    {
      albedo: '#f0f7ff',
      roughness: 0.24,
      clearcoat: 0.25,
      coatRoughness: 0.08,
      transmissive: true,
      IOR: 1.51,
      dispersion: 0.02,
    }
  ),
  makePreset(
    'frosted-amber',
    'Frosted Amber',
    'Glass',
    'radial-gradient(circle at 35% 35%, #fef08a, #f59e0b 65%, #b45309)',
    {
      albedo: '#ffb636',
      roughness: 0.16,
      clearcoat: 0.5,
      coatRoughness: 0.04,
      transmissive: true,
      IOR: 1.54,
      dispersion: 0.04,
    }
  ),
  makePreset(
    'emerald-glass',
    'Emerald Glass',
    'Glass',
    'radial-gradient(circle at 30% 30%, #d1fae5, #34d399 55%, #065f46)',
    {
      albedo: '#34d399',
      roughness: 0.015,
      transmissive: true,
      IOR: 1.53,
      dispersion: 0.05,
    }
  ),
  makePreset(
    'cobalt-glass',
    'Cobalt Glass',
    'Glass',
    'radial-gradient(circle at 30% 30%, #dbeafe, #3b82f6 55%, #1e3a8a)',
    {
      albedo: '#3b82f6',
      roughness: 0.015,
      transmissive: true,
      IOR: 1.54,
      dispersion: 0.06,
    }
  ),
  makePreset(
    'smoked-glass',
    'Smoked Glass',
    'Glass',
    'radial-gradient(circle at 30% 30%, #94a3b8, #475569 55%, #0f172a)',
    {
      albedo: '#475569',
      roughness: 0.02,
      transmissive: true,
      IOR: 1.52,
      dispersion: 0.01,
    }
  ),
  makePreset(
    'soap-film',
    'Soap Film',
    'Glass',
    'linear-gradient(135deg, #67e8f9 0%, #f472b6 50%, #fde047 100%)',
    {
      albedo: '#f8fafc',
      roughness: 0.02,
      clearcoat: 0.2,
      coatRoughness: 0.02,
      transmissive: true,
      IOR: 1.33,
      dispersion: 0.02,
      iridescence: 1.0,
      iridescenceThickness: 420,
      iridescenceIOR: 1.35,
    }
  ),

  // --- STONE ---
  makePreset(
    'carrara-marble',
    'Carrara Marble',
    'Stone',
    'linear-gradient(135deg, #f5f2eb 15%, #cbd5e1 48%, #f8fafc 64%, #475569 100%)',
    {
      albedo: '#f0ece4',
      roughness: 0.18,
      clearcoat: 0.6,
      coatRoughness: 0.06,
      IOR: 1.55,
      proceduralTexType: 'marble',
      proceduralScale: 2.2,
      proceduralColor2: '#3c4352',
      proceduralBump: 0.12,
      proceduralRoughnessMod: 0.18,
    }
  ),
  makePreset(
    'speckled-granite',
    'Speckled Granite',
    'Stone',
    'radial-gradient(circle at 35% 35%, #d4d4d8, #71717a 55%, #27272a)',
    {
      albedo: '#71717a',
      roughness: 0.5,
      IOR: 1.54,
      flakeAmount: 0.30,
      flakeScale: 175,
      flakeColor: '#e4e4e7',
      flakeIrregularity: 0.9,
      flakeNormalStrength: 0.85,
      proceduralTexType: 'noise',
      proceduralScale: 8.0,
      proceduralColor2: '#27272a',
      proceduralBump: 0.25,
      proceduralRoughnessMod: 0.22,
    }
  ),
  makePreset(
    'dark-slate',
    'Dark Slate',
    'Stone',
    'radial-gradient(circle at 35% 35%, #64748b, #334155 62%, #0f172a)',
    {
      albedo: '#334155',
      roughness: 0.72,
      IOR: 1.52,
      proceduralTexType: 'noise',
      proceduralScale: 4.0,
      proceduralColor2: '#1e293b',
      proceduralBump: 0.35,
      proceduralRoughnessMod: 0.16,
    }
  ),
  makePreset(
    'sandstone',
    'Sandstone',
    'Stone',
    'radial-gradient(circle at 35% 35%, #fed7aa, #d49d6a 62%, #7c4a25)',
    {
      albedo: '#d49d6a',
      roughness: 0.78,
      IOR: 1.5,
      proceduralTexType: 'noise',
      proceduralScale: 3.6,
      proceduralColor2: '#8a5832',
      proceduralBump: 0.45,
      proceduralRoughnessMod: 0.22,
    }
  ),
  makePreset(
    'volcanic-basalt',
    'Volcanic Basalt',
    'Stone',
    'radial-gradient(circle at 35% 35%, #52525b, #27272a 65%, #09090b)',
    {
      albedo: '#27272a',
      roughness: 0.85,
      IOR: 1.52,
      proceduralTexType: 'noise',
      proceduralScale: 6.2,
      proceduralColor2: '#141417',
      proceduralBump: 0.55,
      proceduralRoughnessMod: 0.15,
    }
  ),
  makePreset(
    'obsidian',
    'Obsidian',
    'Stone',
    'radial-gradient(circle at 30% 28%, #64748b, #18181b 52%, #050507)',
    {
      albedo: '#16181f',
      roughness: 0.04,
      IOR: 1.5,
      clearcoat: 0.85,
      coatRoughness: 0.02,
    }
  ),
  makePreset(
    'studio-clay',
    'Studio Clay',
    'Stone',
    'radial-gradient(circle at 35% 35%, #f4f4f5, #a1a1aa 75%, #52525b)',
    {
      albedo: '#d4d4d8',
      roughness: 0.85,
      IOR: 1.45,
    }
  ),

  // --- SUBSURFACE SCATTERING (SSS) ---
  makePreset(
    'candle-wax',
    'Candle Wax',
    'SSS',
    'radial-gradient(circle at 35% 35%, #fff0d4, #e59866 70%, #b85d38)',
    {
      albedo: '#f6dec0',
      roughness: 0.38,
      clearcoat: 0.15,
      coatRoughness: 0.25,
      IOR: 1.44,
      subsurface: 0.85,
      subsurfaceColor: '#ff7733',
      subsurfaceRadius: 0.65,
      subsurfaceAnisotropy: 0.25,
    }
  ),
  makePreset(
    'imperial-jade',
    'Imperial Jade',
    'SSS',
    'radial-gradient(circle at 35% 35%, #8ef5b4, #229954 70%, #0e522b)',
    {
      albedo: '#38b873',
      roughness: 0.18,
      clearcoat: 0.65,
      coatRoughness: 0.05,
      IOR: 1.66,
      subsurface: 0.78,
      subsurfaceColor: '#36e38a',
      subsurfaceRadius: 0.45,
      subsurfaceAnisotropy: 0.1,
    }
  ),
  makePreset(
    'milk-cream',
    'Whole Milk',
    'SSS',
    'radial-gradient(circle at 35% 35%, #ffffff, #fef3c7 68%, #d6c5a3)',
    {
      albedo: '#fbf8f1',
      roughness: 0.12,
      IOR: 1.35,
      subsurface: 0.92,
      subsurfaceColor: '#ffe9cc',
      subsurfaceRadius: 1.15,
      subsurfaceAnisotropy: 0.45,
    }
  ),
  makePreset(
    'alabaster',
    'Alabaster',
    'SSS',
    'radial-gradient(circle at 35% 35%, #fff7ed, #e7d8c5 68%, #a88f73)',
    {
      albedo: '#f3ede2',
      roughness: 0.32,
      clearcoat: 0.25,
      coatRoughness: 0.12,
      IOR: 1.52,
      subsurface: 0.65,
      subsurfaceColor: '#ffb380',
      subsurfaceRadius: 0.45,
      subsurfaceAnisotropy: 0.15,
    }
  ),
  makePreset(
    'skin-silicone',
    'Soft Silicone',
    'SSS',
    'radial-gradient(circle at 35% 35%, #fed7aa, #e89b7c 68%, #a8422b)',
    {
      albedo: '#eab89e',
      roughness: 0.42,
      IOR: 1.41,
      subsurface: 0.82,
      subsurfaceColor: '#e84830',
      subsurfaceRadius: 0.42,
      subsurfaceAnisotropy: 0.3,
    }
  ),
  makePreset(
    'amber-resin',
    'Amber Resin',
    'SSS',
    'radial-gradient(circle at 35% 35%, #fde047, #ea580c 68%, #7c2d12)',
    {
      albedo: '#e89628',
      roughness: 0.14,
      clearcoat: 0.6,
      coatRoughness: 0.04,
      IOR: 1.54,
      subsurface: 0.88,
      subsurfaceColor: '#ff5500',
      subsurfaceRadius: 0.8,
      subsurfaceAnisotropy: 0.35,
    }
  ),

  // --- NATURAL (Ground, Leaves, Wood, Water) ---
  makePreset(
    'rich-ground',
    'Earth Ground',
    'Natural',
    'radial-gradient(circle at 35% 35%, #8c6239, #5c4028 65%, #2b1a0e)',
    {
      albedo: '#5c4028',
      roughness: 0.92,
      IOR: 1.48,
      proceduralTexType: 'noise',
      proceduralScale: 5.5,
      proceduralColor2: '#2e1e12',
      proceduralBump: 0.65,
      proceduralRoughnessMod: 0.15,
    }
  ),
  makePreset(
    'meadow-grass',
    'Meadow Grass',
    'Natural',
    'radial-gradient(circle at 35% 35%, #84cc16, #3f6212 65%, #3b2818)',
    {
      albedo: '#3b2918',
      roughness: 0.78,
      IOR: 1.42,
      sheen: 0.28,
      sheenColor: '#a3e635',
      sheenRoughness: 0.45,
      proceduralTexType: 'grass',
      proceduralScale: 4.5,
      proceduralSeed: 12,
      proceduralColor2: '#4d8a22',
      proceduralBump: 0.85,
      proceduralRoughnessMod: -0.22,
      proceduralDensity: 0.78,
      proceduralDetailSize: 0.55,
      proceduralIrregularity: 0.68,
    }
  ),
  makePreset(
    'river-gravel',
    'River Gravel',
    'Stone',
    'radial-gradient(circle at 35% 35%, #a8a29e, #57534e 65%, #292524)',
    {
      albedo: '#332f2b',
      roughness: 0.82,
      IOR: 1.54,
      proceduralTexType: 'gravel',
      proceduralScale: 4.0,
      proceduralSeed: 7,
      proceduralColor2: '#a69e92',
      proceduralBump: 1.15,
      proceduralRoughnessMod: -0.26,
      proceduralDensity: 0.72,
      proceduralDetailSize: 0.52,
      proceduralIrregularity: 0.65,
    }
  ),
  makePreset(
    'foliage-leaf',
    'Foliage Leaf',
    'Natural',
    'radial-gradient(circle at 35% 35%, #bef264, #4d7c0f 65%, #1a2e05)',
    {
      albedo: '#3f7d28',
      roughness: 0.36,
      IOR: 1.42,
      sheen: 0.25,
      sheenColor: '#a3e635',
      sheenRoughness: 0.4,
      translucency: 0.58,
      subsurface: 0.35,
      subsurfaceColor: '#84cc16',
      subsurfaceRadius: 0.25,
    }
  ),
  makePreset(
    'autumn-leaf',
    'Autumn Leaf',
    'Natural',
    'radial-gradient(circle at 35% 35%, #fcd34d, #d96b1f 65%, #7c2d12)',
    {
      albedo: '#d96b1f',
      roughness: 0.44,
      IOR: 1.42,
      translucency: 0.62,
      subsurface: 0.35,
      subsurfaceColor: '#f59e0b',
      subsurfaceRadius: 0.25,
    }
  ),
  makePreset(
    'walnut-wood',
    'Walnut Wood',
    'Natural',
    'linear-gradient(120deg, #8a542d 0%, #4d2914 42%, #9a6036 65%, #3d2010 100%)',
    {
      albedo: '#8a542d',
      roughness: 0.38,
      clearcoat: 0.35,
      coatRoughness: 0.12,
      IOR: 1.5,
      proceduralTexType: 'wood',
      proceduralScale: 2.8,
      proceduralColor2: '#3d2010',
      proceduralBump: 0.28,
      proceduralRoughnessMod: 0.24,
    }
  ),
  makePreset(
    'raw-oak',
    'Raw Oak Wood',
    'Natural',
    'linear-gradient(120deg, #deb887 0%, #9c6b3b 45%, #e6c697 70%, #7a5228 100%)',
    {
      albedo: '#c79b63',
      roughness: 0.68,
      IOR: 1.48,
      proceduralTexType: 'wood',
      proceduralScale: 3.2,
      proceduralColor2: '#7a5228',
      proceduralBump: 0.42,
      proceduralRoughnessMod: 0.22,
    }
  ),
  makePreset(
    'clear-water',
    'Clear Water',
    'Natural',
    'radial-gradient(circle at 30% 30%, #ffffff, #a5f3fc 52%, #0891b2)',
    {
      albedo: '#f0fbff',
      roughness: 0.01,
      transmissive: true,
      IOR: 1.333,
      dispersion: 0.015,
    }
  ),
  makePreset(
    'ocean-water',
    'Lagoon Water',
    'Natural',
    'radial-gradient(circle at 30% 30%, #99f6e4, #14b8a6 55%, #115e59)',
    {
      albedo: '#38b2ac',
      roughness: 0.02,
      transmissive: true,
      IOR: 1.333,
      dispersion: 0.015,
    }
  ),

  // --- CLOTH & FX ---
  makePreset(
    'royal-velvet',
    'Royal Velvet',
    'ClothFX',
    'radial-gradient(circle at 45% 45%, #7f1d1d 25%, #dc2626 70%, #fca5a5 100%)',
    {
      albedo: '#6d1222',
      roughness: 0.9,
      IOR: 1.35,
      sheen: 1.0,
      sheenColor: '#ff9ea8',
      sheenRoughness: 0.28,
    }
  ),
  makePreset(
    'woven-linen',
    'Woven Linen',
    'ClothFX',
    'repeating-linear-gradient(0deg, #d6ccb8 0px, #d6ccb8 3px, #8c7e6a 3px, #8c7e6a 6px)',
    {
      albedo: '#cfc3ae',
      roughness: 0.86,
      IOR: 1.38,
      sheen: 0.45,
      sheenColor: '#f5efe4',
      sheenRoughness: 0.5,
      proceduralTexType: 'fabric',
      proceduralScale: 10.0,
      proceduralSeed: 3,
      proceduralColor2: '#7a6c59',
      proceduralBump: 0.9,
      proceduralRoughnessMod: 0.12,
      proceduralDensity: 0.65,
      proceduralDetailSize: 0.56,
      proceduralIrregularity: 0.32,
    }
  ),
  makePreset(
    'scratched-steel',
    'Scratched Steel',
    'Metal',
    'linear-gradient(135deg, #9ca3af 0%, #4b5563 48%, #d1d5db 75%, #374151 100%)',
    {
      albedo: '#8a919c',
      roughness: 0.24,
      metallic: 0.95,
      IOR: 1.5,
      proceduralTexType: 'scratches',
      proceduralScale: 3.5,
      proceduralSeed: 19,
      proceduralColor2: '#d5dbe4',
      proceduralBump: 0.65,
      proceduralRoughnessMod: 0.28,
      proceduralDensity: 0.62,
      proceduralDetailSize: 0.48,
      proceduralIrregularity: 0.58,
    }
  ),
  makePreset(
    'shoji-paper',
    'Shoji Paper',
    'ClothFX',
    'radial-gradient(circle at 50% 45%, #fffbeb, #f3e8d2 68%, #b8a88a)',
    {
      albedo: '#f5ead6',
      roughness: 0.88,
      IOR: 1.38,
      translucency: 0.72,
    }
  ),
  makePreset(
    'retroreflective',
    'Retroreflector',
    'ClothFX',
    'radial-gradient(circle at 50% 50%, #fff7ed 0%, #fb923c 45%, #c2410c 85%)',
    {
      albedo: '#ff6b1a',
      roughness: 0.18,
      clearcoat: 0.65,
      coatRoughness: 0.04,
      retroreflection: 0.95,
    }
  ),
  makePreset(
    'oil-slick',
    'Oil-Slick Carbon',
    'ClothFX',
    'linear-gradient(135deg, #1e1b4b 0%, #06b6d4 40%, #d946ef 75%, #f59e0b 100%)',
    {
      albedo: '#1c1e26',
      roughness: 0.12,
      metallic: 0.85,
      clearcoat: 0.9,
      coatRoughness: 0.04,
      iridescence: 1.0,
      iridescenceThickness: 540,
      iridescenceIOR: 1.48,
    }
  ),

  // --- SOFTBOX & STUDIO LIGHTS ---
  makePreset(
    'warm-emitter',
    'Warm Softbox',
    'Light',
    'radial-gradient(circle at 50% 50%, #ffffff, #fde68a 60%, #f59e0b)',
    {
      albedo: '#ffffff',
      roughness: 1.0,
      emissionColor: '#fff0d4',
      emissionIntensity: 10.0,
      focusPower: 0.0,
    }
  ),
  makePreset(
    'daylight-softbox',
    'Daylight 5600K',
    'Light',
    'radial-gradient(circle at 50% 50%, #ffffff, #e0f2fe 65%, #7dd3fc)',
    {
      albedo: '#ffffff',
      roughness: 1.0,
      emissionColor: '#f5faff',
      emissionIntensity: 11.0,
      focusPower: 0.0,
    }
  ),
  makePreset(
    'cool-rim-softbox',
    'Cool Rim 7500K',
    'Light',
    'radial-gradient(circle at 50% 50%, #eff6ff, #93c5fd 65%, #2563eb)',
    {
      albedo: '#ffffff',
      roughness: 1.0,
      emissionColor: '#9cc4ff',
      emissionIntensity: 9.0,
      focusPower: 1.5,
    }
  ),
  makePreset(
    'tungsten-bulb',
    'Tungsten 2600K',
    'Light',
    'radial-gradient(circle at 50% 50%, #fffbeb, #fb923c 65%, #b45309)',
    {
      albedo: '#ffffff',
      roughness: 1.0,
      emissionColor: '#ffb35c',
      emissionIntensity: 14.0,
      focusPower: 0.0,
    }
  ),
  makePreset(
    'magenta-neon',
    'Magenta Neon',
    'Light',
    'radial-gradient(circle at 50% 50%, #fdf2f8, #f472b6 58%, #be185d)',
    {
      albedo: '#ffffff',
      roughness: 1.0,
      emissionColor: '#ff38b8',
      emissionIntensity: 18.0,
      focusPower: 0.0,
    }
  ),
  makePreset(
    'cyan-gel',
    'Cyan Studio Gel',
    'Light',
    'radial-gradient(circle at 50% 50%, #ecfeff, #22d3ee 60%, #0e7490)',
    {
      albedo: '#ffffff',
      roughness: 1.0,
      emissionColor: '#22e6ff',
      emissionIntensity: 16.0,
      focusPower: 1.0,
    }
  ),
  makePreset(
    'laser-spot',
    'Collimated Spot',
    'Light',
    'radial-gradient(circle at 50% 50%, #ffffff 30%, #fef08a 58%, #3f3f46 95%)',
    {
      albedo: '#ffffff',
      roughness: 1.0,
      emissionColor: '#ffffff',
      emissionIntensity: 65.0,
      focusPower: 42.0,
    }
  ),
];
