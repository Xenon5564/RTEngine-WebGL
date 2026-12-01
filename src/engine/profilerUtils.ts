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
