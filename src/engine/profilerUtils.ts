import type { GraphicsBackendType, VramBreakdown, VramStats } from './types';

export interface PassTimingSample {
  traceMs: number;
  denoiseMs: number;
  displayMs: number;
  totalFrameMs: number;
  isGpuTimer: boolean;
}

export interface ActivePassFlags {
  trace?: boolean;
  denoise?: boolean;
  display?: boolean;
}

export function smoothPassTimings(
  prev: PassTimingSample,
  next: PassTimingSample,
  alpha = 0.35,
  activePasses?: ActivePassFlags
): PassTimingSample {
  const blend = (a: number, b: number, active: boolean): number => {
    if (!active) return 0;
    if (a <= 0 || prev.isGpuTimer !== next.isGpuTimer) return b;
    return a + (b - a) * alpha;
  };

  const traceActive = activePasses?.trace ?? next.traceMs > 0;
  const denoiseActive = activePasses?.denoise ?? next.denoiseMs > 0;
  const displayActive = activePasses?.display ?? next.displayMs > 0;

  const traceMs = blend(prev.traceMs, next.traceMs, traceActive);
  const denoiseMs = blend(prev.denoiseMs, next.denoiseMs, denoiseActive);
  const displayMs = blend(prev.displayMs, next.displayMs, displayActive);

  return {
    traceMs,
    denoiseMs,
    displayMs,
    totalFrameMs: traceMs + denoiseMs + displayMs,
    isGpuTimer: next.isGpuTimer,
  };
}

export function estimateEffectiveRaysPerSecond(params: {
  width: number;
  height: number;
  raysPerPixel: number;
  bounces: number;
  enableNEE: boolean;
  isPaused: boolean;
  avgFrameMs: number;
}): number {
  if (params.isPaused || params.avgFrameMs <= 0) return 0;
  const avgBouncesEst = Math.min(params.bounces, 4.5);
  const raysPerFrame =
    params.width *
    params.height *
    params.raysPerPixel *
    avgBouncesEst *
    (params.enableNEE ? 1.5 : 1.0);
  const frameSec = Math.max(1e-4, params.avgFrameMs / 1000);
  return raysPerFrame / frameSec;
}

const KIB = 1024;
const MIB = 1024 * 1024;
const GIB = 1024 * 1024 * 1024;

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  if (bytes < KIB) return `${Math.round(bytes)} B`;
  if (bytes < MIB) return `${Math.round(bytes / KIB)} KB`;
  if (bytes < GIB) {
    const mb = bytes / MIB;
    return `${mb >= 100 ? Math.round(mb) : mb.toFixed(1)} MB`;
  }
  return `${(bytes / GIB).toFixed(2)} GB`;
}

export function getBrowserDeviceMemoryGb(): number | undefined {
  if (typeof navigator === 'undefined') return undefined;
  const mem = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  return typeof mem === 'number' && Number.isFinite(mem) && mem > 0 ? mem : undefined;
}

export function computeAvailableVramBytes(params: {
  backendType: GraphicsBackendType;
  adapterMaxBufferSize?: number;
  deviceMemoryGb?: number;
}): { availableBytes: number; limitLabel: string; isEstimatedLimit: boolean } {
  const { backendType, adapterMaxBufferSize, deviceMemoryGb } = params;

  if (
    backendType === 'webgpu' &&
    typeof adapterMaxBufferSize === 'number' &&
    Number.isFinite(adapterMaxBufferSize) &&
    adapterMaxBufferSize > 0
  ) {
    return {
      availableBytes: Math.round(adapterMaxBufferSize),
      limitLabel: 'Adapter Limit',
      isEstimatedLimit: true,
    };
  }

  if (typeof deviceMemoryGb === 'number' && Number.isFinite(deviceMemoryGb) && deviceMemoryGb > 0) {
    return {
      availableBytes: Math.round(deviceMemoryGb * 0.5 * GIB),
      limitLabel: 'System Estimate',
      isEstimatedLimit: true,
    };
  }

  return {
    availableBytes: 0,
    limitLabel: 'Unavailable',
    isEstimatedLimit: true,
  };
}

export function assembleVramStats(
  breakdown: VramBreakdown,
  limitInfo: { availableBytes: number; limitLabel: string; isEstimatedLimit: boolean }
): VramStats {
  const usedBytes = Math.max(
    0,
    Math.round(
      breakdown.renderTargetsBytes +
        breakdown.restirBytes +
        breakdown.sceneGeometryBytes +
        breakdown.texturesEnvBytes
    )
  );
  return {
    usedBytes,
    availableBytes: Math.max(0, Math.round(limitInfo.availableBytes)),
    limitLabel: limitInfo.limitLabel,
    isEstimatedLimit: limitInfo.isEstimatedLimit,
    breakdown,
  };
}

export function createEmptyVramStats(): VramStats {
  return {
    usedBytes: 0,
    availableBytes: 0,
    limitLabel: 'Unavailable',
    isEstimatedLimit: true,
    breakdown: {
      renderTargetsBytes: 0,
      restirBytes: 0,
      sceneGeometryBytes: 0,
      texturesEnvBytes: 0,
    },
  };
}
