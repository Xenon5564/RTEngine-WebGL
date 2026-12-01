import { CameraState } from './types';

export interface PointerLockFilterInput {
  dx: number;
  dy: number;
  msSinceLock: number;
  remainingSkipEvents: number;
  graceMs?: number;
  outlierThreshold?: number;
  maxStep?: number;
}

export interface PointerLockFilterResult {
  dx: number;
  dy: number;
  accepted: boolean;
  nextRemainingSkipEvents: number;
}

/**
 * Filters browser pointer-lock cursor-warp spikes on lock entry and mid-lock
 * cursor re-centering so synthetic large negative/positive jumps never slam pitch.
 */
export function filterPointerLockDelta(input: PointerLockFilterInput): PointerLockFilterResult {
  const graceMs = input.graceMs ?? 60;
  const outlierThreshold = input.outlierThreshold ?? 150;
  const maxStep = input.maxStep ?? 60;

  if (input.remainingSkipEvents > 0 || input.msSinceLock < graceMs) {
    return {
      dx: 0,
      dy: 0,
      accepted: false,
      nextRemainingSkipEvents: Math.max(0, input.remainingSkipEvents - 1),
    };
  }

  if (
    !Number.isFinite(input.dx) ||
    !Number.isFinite(input.dy) ||
    Math.abs(input.dx) > outlierThreshold ||
    Math.abs(input.dy) > outlierThreshold
  ) {
    return {
      dx: 0,
      dy: 0,
      accepted: false,
      nextRemainingSkipEvents: 0,
    };
  }

  if (input.dx === 0 && input.dy === 0) {
    return {
      dx: 0,
      dy: 0,
      accepted: false,
      nextRemainingSkipEvents: 0,
    };
  }

  return {
    dx: Math.max(-maxStep, Math.min(maxStep, input.dx)),
    dy: Math.max(-maxStep, Math.min(maxStep, input.dy)),
    accepted: true,
    nextRemainingSkipEvents: 0,
  };
}

export function applyCameraLookDelta(
  camera: CameraState,
  dx: number,
  dy: number,
  fieldOfView: number
): CameraState {
  const sens = 0.22 * (fieldOfView / 60);
  const nextYaw = camera.yaw + dx * sens;
  const nextPitch = Math.max(-89, Math.min(89, camera.pitch + dy * sens));
  return {
    ...camera,
    yaw: nextYaw,
    pitch: nextPitch,
  };
}
