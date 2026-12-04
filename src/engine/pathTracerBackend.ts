import { DecodedHDRI } from './hdriLoader';
import {
  BVHBuildResult,
  CameraState,
  GraphicsBackendType,
  RenderSettings,
  TextureChannel,
  VramStats,
} from './types';

export interface PassTimings {
  traceMs: number;
  denoiseMs: number;
  displayMs: number;
  totalFrameMs: number;
  isGpuTimer: boolean;
}

export interface LightsUploadInfo {
  lights: Float32Array;
  lightCount: number;
  totalLightArea: number;
  totalLightFlux: number;
}

export interface PathTracerBackend {
  readonly backendType: GraphicsBackendType;
  readonly denoiserLabel: string;
  readonly isSoftwareGl: boolean;
  globalSampleCount: number;
  frameID: number;

  uploadSurfaceTextureLayer(channel: TextureChannel, layerIndex: number, rgba: Uint8Array): void;
  uploadCustomHDRI(decoded: DecodedHDRI): void;
  clearCustomHDRI(): void;
  uploadScene(bvh: BVHBuildResult): void;
  updateMaterials(materialsData: Float32Array): void;
  updatePrimitiveTransform(
    primitivesData: Float32Array,
    nodesData: Float32Array,
    materialsData: Float32Array,
    lightsInfo?: LightsUploadInfo
  ): void;
  updateMeshTransform(
    verticesData: Float32Array,
    normalsData: Float32Array,
    tangentsData: Float32Array,
    nodesData: Float32Array,
    materialsData: Float32Array,
    lightsInfo?: LightsUploadInfo
  ): void;
  updateLights(lightsInfo: LightsUploadInfo): void;
  setPreviewScale(scale: number): void;
  resize(width: number, height: number, scale?: number): void;
  clearAccumulator(): void;
  getCurrentRenderTime(): number;
  getMaxTextureSize(): number;
  getResolution(): [number, number];
  getPassTimings(): PassTimings;
  getVramStats(): VramStats;
  renderStep(
    camera: CameraState,
    settings: RenderSettings,
    traceNewSample: boolean,
    isCameraMoving?: boolean
  ): void;
  exportPNG(sceneName: string): void;
  dispose(): void;
}

export function computeCameraBasis(cam: CameraState): {
  forward: [number, number, number];
  right: [number, number, number];
  up: [number, number, number];
} {
  const yawRad = (cam.yaw * Math.PI) / 180;
  const pitchRad = (cam.pitch * Math.PI) / 180;

  const cp = Math.cos(pitchRad);
  const sp = Math.sin(pitchRad);
  const cy = Math.cos(yawRad);
  const sy = Math.sin(yawRad);

  const fx = sy * cp;
  const fy = -sp;
  const fz = cy * cp;
  const fLen = Math.hypot(fx, fy, fz) || 1;
  const forward: [number, number, number] = [fx / fLen, fy / fLen, fz / fLen];

  const rx = 1 * fz - 0 * fy;
  const ry = 0 * fx - 0 * fz;
  const rz = 0 * fy - 1 * fx;
  const rLen = Math.hypot(rx, ry, rz) || 1;
  const right: [number, number, number] = [rx / rLen, ry / rLen, rz / rLen];

  const ux = forward[1] * right[2] - forward[2] * right[1];
  const uy = forward[2] * right[0] - forward[0] * right[2];
  const uz = forward[0] * right[1] - forward[1] * right[0];
  const uLen = Math.hypot(ux, uy, uz) || 1;
  const up: [number, number, number] = [ux / uLen, uy / uLen, uz / uLen];

  return { forward, right, up };
}
