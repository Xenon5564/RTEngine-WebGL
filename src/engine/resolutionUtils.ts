import { ResolutionPreset } from './types';

export interface ResolutionPresetOption {
  id: ResolutionPreset;
  label: string;
  shortLabel: string;
  dimensions: [number, number] | null;
}

export const RESOLUTION_PRESET_OPTIONS: ResolutionPresetOption[] = [
  { id: '640x360', label: '640 × 360 (Fast)', shortLabel: '360p', dimensions: [640, 360] },
  { id: '854x480', label: '854 × 480 (Balanced)', shortLabel: '480p', dimensions: [854, 480] },
  { id: '1280x720', label: '1280 × 720 (HD)', shortLabel: '720p HD', dimensions: [1280, 720] },
  { id: '1920x1080', label: '1920 × 1080 (FHD)', shortLabel: 'FHD', dimensions: [1920, 1080] },
  { id: '2560x1440', label: '2560 × 1440 (2K QHD)', shortLabel: '2K', dimensions: [2560, 1440] },
  { id: '3840x2160', label: '3840 × 2160 (4K UHD)', shortLabel: '4K', dimensions: [3840, 2160] },
  { id: 'viewport', label: 'Fit Viewport (Auto)', shortLabel: 'Viewport', dimensions: null },
  { id: 'custom', label: 'Custom Resolution', shortLabel: 'Custom', dimensions: null },
];

export const MIN_RENDER_DIM = 64;
export const MAX_RENDER_DIM = 4096;

export function clampCustomResolution(
  width: number,
  height: number,
  maxDim = MAX_RENDER_DIM
): [number, number] {
  const safeMax = Math.max(MIN_RENDER_DIM, Math.min(MAX_RENDER_DIM, Math.floor(maxDim)));
  const w = Number.isFinite(width) ? Math.floor(width) : 1920;
  const h = Number.isFinite(height) ? Math.floor(height) : 1080;
  return [
    Math.max(MIN_RENDER_DIM, Math.min(safeMax, w)),
    Math.max(MIN_RENDER_DIM, Math.min(safeMax, h)),
  ];
}

export function resolveTargetResolution(
  preset: ResolutionPreset,
  customResolution: [number, number],
  viewportSize?: [number, number] | null,
  maxTextureSize = MAX_RENDER_DIM
): [number, number] {
  const maxAllowed = Math.max(MIN_RENDER_DIM, Math.min(MAX_RENDER_DIM, Math.floor(maxTextureSize)));

  if (preset === 'viewport') {
    if (viewportSize && viewportSize[0] > 0 && viewportSize[1] > 0) {
      return [
        Math.max(320, Math.min(maxAllowed, Math.floor(viewportSize[0]))),
        Math.max(200, Math.min(maxAllowed, Math.floor(viewportSize[1]))),
      ];
    }
    return [854, 480];
  }

  if (preset === 'custom') {
    return clampCustomResolution(customResolution[0], customResolution[1], maxAllowed);
  }

  const found = RESOLUTION_PRESET_OPTIONS.find((opt) => opt.id === preset);
  if (found?.dimensions) {
    return clampCustomResolution(found.dimensions[0], found.dimensions[1], maxAllowed);
  }

  return [854, 480];
}
