export const RESTIR_MAX_PIXELS = 2_304_000;
export const RESTIR_GBUF_BYTES_PER_PIXEL = 112;
export const RESTIR_RESERVOIR_BYTES_PER_PIXEL = 64;
export const RESTIR_MAX_GBUF_BYTES = 260 * 1024 * 1024;
export const RESTIR_MAX_RESERVOIR_BYTES = 160 * 1024 * 1024;

export const MAX_ADAPTER_BUFFER_LIMIT_BYTES = 320 * 1024 * 1024;

export interface ScaledRenderDimensions {
  allocWidth: number;
  allocHeight: number;
  width: number;
  height: number;
  allocBloomWidth: number;
  allocBloomHeight: number;
  bloomWidth: number;
  bloomHeight: number;
}

export interface SubRectUvBounds {
  scaleX: number;
  scaleY: number;
  minU: number;
  minV: number;
  maxU: number;
  maxV: number;
  stepX: number;
  stepY: number;
}

export interface RenderDispatchInput {
  requestedRays: number;
  activePixels: number;
  isCameraMoving: boolean;
  traceNewSample: boolean;
  avgRayMs: number;
  inFlightSubmits: number;
}

export interface RenderDispatchPlan {
  skipFrame: boolean;
  skipTrace: boolean;
  raysThisTurn: number;
  raysPerSubmit: number;
  maxInFlightSubmits: number;
}

export function shouldEnableRestir(
  width: number,
  height: number,
  maxStorageBufferBindingSize: number
): boolean {
  const safeW = Math.max(0, Math.floor(width));
  const safeH = Math.max(0, Math.floor(height));
  const pixels = safeW * safeH;
  if (pixels <= 0 || pixels > RESTIR_MAX_PIXELS) {
    return false;
  }
  const safeBindLimit = Math.max(0, maxStorageBufferBindingSize || 134_217_728);
  const gbufBytes = pixels * RESTIR_GBUF_BYTES_PER_PIXEL;
  const resBytes = pixels * RESTIR_RESERVOIR_BYTES_PER_PIXEL;
  return (
    gbufBytes <= Math.min(safeBindLimit, RESTIR_MAX_GBUF_BYTES) &&
    resBytes <= Math.min(safeBindLimit, RESTIR_MAX_RESERVOIR_BYTES)
  );
}

export function computeScaledDimensions(
  baseWidth: number,
  baseHeight: number,
  scale: number,
  maxTextureSize: number,
  softwareMaxDim = 0
): ScaledRenderDimensions {
  const maxDim = Math.max(64, Math.floor(maxTextureSize || 4096));
  let allocWidth = Math.max(64, Math.min(maxDim, Math.floor(baseWidth)));
  let allocHeight = Math.max(64, Math.min(maxDim, Math.floor(baseHeight)));

  if (softwareMaxDim > 0) {
    const longest = Math.max(allocWidth, allocHeight);
    if (longest > softwareMaxDim) {
      const ratio = softwareMaxDim / longest;
      allocWidth = Math.max(64, Math.round(allocWidth * ratio));
      allocHeight = Math.max(64, Math.round(allocHeight * ratio));
    }
  }

  const safeScale = Math.max(0.25, Math.min(1, Number.isFinite(scale) ? scale : 1));
  const width = Math.max(64, Math.min(allocWidth, Math.floor(allocWidth * safeScale)));
  const height = Math.max(64, Math.min(allocHeight, Math.floor(allocHeight * safeScale)));

  const allocBloomWidth = Math.max(32, Math.floor(allocWidth / 2));
  const allocBloomHeight = Math.max(32, Math.floor(allocHeight / 2));
  const bloomWidth = Math.max(32, Math.min(allocBloomWidth, Math.floor(width / 2)));
  const bloomHeight = Math.max(32, Math.min(allocBloomHeight, Math.floor(height / 2)));

  return {
    allocWidth,
    allocHeight,
    width,
    height,
    allocBloomWidth,
    allocBloomHeight,
    bloomWidth,
    bloomHeight,
  };
}

export function computeSubRectUvBounds(
  activeWidth: number,
  activeHeight: number,
  allocWidth: number,
  allocHeight: number
): SubRectUvBounds {
  const safeAllocW = Math.max(1, allocWidth);
  const safeAllocH = Math.max(1, allocHeight);
  const safeActiveW = Math.max(1, Math.min(safeAllocW, activeWidth));
  const safeActiveH = Math.max(1, Math.min(safeAllocH, activeHeight));

  const minU = 0.5 / safeAllocW;
  const minV = 0.5 / safeAllocH;
  const maxU = Math.max(minU, (safeActiveW - 0.5) / safeAllocW);
  const maxV = Math.max(minV, (safeActiveH - 0.5) / safeAllocH);

  return {
    scaleX: safeActiveW / safeAllocW,
    scaleY: safeActiveH / safeAllocH,
    minU,
    minV,
    maxU,
    maxV,
    stepX: 1 / safeAllocW,
    stepY: 1 / safeAllocH,
  };
}

export function computeRenderDispatchPlan(input: RenderDispatchInput): RenderDispatchPlan {
  const requested = Math.max(1, Math.min(8, Math.round(input.requestedRays || 1)));
  const activePixels = Math.max(1, Math.floor(input.activePixels || 1));
  const avgRayMs = Number.isFinite(input.avgRayMs) && input.avgRayMs > 0 ? input.avgRayMs : 0;
  const inFlight = Math.max(0, Math.floor(input.inFlightSubmits || 0));

  const heavyFrame = activePixels >= 1_500_000 || avgRayMs > 25 || requested > 2;
  const maxInFlightSubmits = heavyFrame ? 1 : 2;

  if (inFlight >= maxInFlightSubmits) {
    return {
      skipFrame: true,
      skipTrace: true,
      raysThisTurn: 0,
      raysPerSubmit: 1,
      maxInFlightSubmits,
    };
  }

  if (!input.traceNewSample) {
    return {
      skipFrame: false,
      skipTrace: true,
      raysThisTurn: 0,
      raysPerSubmit: 1,
      maxInFlightSubmits,
    };
  }

  let raysThisTurn = requested;
  if (input.isCameraMoving) {
    raysThisTurn = 1;
  } else if (avgRayMs > 0) {
    // Keep total dispatched GPU time well below OS/browser ~2s TDR watchdog
    const timeCap = Math.max(1, Math.floor(150 / avgRayMs));
    raysThisTurn = Math.min(requested, timeCap);
  } else {
    // Conservative cold-start pixel cap before GPU timing feedback warms up
    if (activePixels >= 5_000_000) {
      raysThisTurn = 1;
    } else if (activePixels >= 2_500_000) {
      raysThisTurn = Math.min(requested, 2);
    } else if (activePixels >= 1_500_000) {
      raysThisTurn = Math.min(requested, 4);
    }
  }

  let raysPerSubmit: number;
  if (activePixels >= 1_800_000 || avgRayMs >= 35) {
    raysPerSubmit = 1;
  } else if (activePixels >= 900_000 || raysThisTurn >= 4) {
    raysPerSubmit = 2;
  } else {
    raysPerSubmit = Math.min(4, raysThisTurn);
  }

  return {
    skipFrame: false,
    skipTrace: false,
    raysThisTurn,
    raysPerSubmit: Math.max(1, raysPerSubmit),
    maxInFlightSubmits,
  };
}
