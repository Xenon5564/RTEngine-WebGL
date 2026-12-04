import { PathTracerBackend } from './pathTracerBackend';
import { PathTracerGL } from './pathTracerGL';
import { PathTracerWebGPU } from './pathTracerWebGPU';
import { MAX_ADAPTER_BUFFER_LIMIT_BYTES } from './stabilityUtils';
import { PreferredBackendType } from './types';

export interface BackendInitResult {
  backend: PathTracerBackend;
  webgpuAvailable: boolean;
  fallbackReason: string | null;
}

export async function createPathTracerBackend(
  canvas: HTMLCanvasElement,
  preferredBackend: PreferredBackendType,
  onDeviceLost?: (message: string) => void
): Promise<BackendInitResult> {
  const tryWebGPU = async (): Promise<{
    backend?: PathTracerWebGPU;
    reason?: string;
  }> => {
    if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
      return { reason: 'WebGPU is not supported in this browser.' };
    }

    let adapter: GPUAdapter | null = null;
    try {
      adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) {
        adapter = await navigator.gpu.requestAdapter();
      }
    } catch (err) {
      return {
        reason: err instanceof Error ? err.message : 'Failed to request a WebGPU adapter.',
      };
    }

    if (!adapter) {
      return { reason: 'No WebGPU GPU adapter available on this system.' };
    }

    const requiredFeatures: GPUFeatureName[] = [];
    if (adapter.features.has('timestamp-query')) {
      requiredFeatures.push('timestamp-query');
    }

    const requiredLimits: Record<string, number> = {};
    if (adapter.limits.maxStorageBufferBindingSize > 128 * 1024 * 1024) {
      requiredLimits.maxStorageBufferBindingSize = Math.min(
        adapter.limits.maxStorageBufferBindingSize,
        MAX_ADAPTER_BUFFER_LIMIT_BYTES
      );
    }
    if (adapter.limits.maxBufferSize > 256 * 1024 * 1024) {
      requiredLimits.maxBufferSize = Math.min(
        adapter.limits.maxBufferSize,
        MAX_ADAPTER_BUFFER_LIMIT_BYTES
      );
    }

    let device: GPUDevice;
    try {
      device = await adapter.requestDevice({
        requiredFeatures,
        requiredLimits,
      });
    } catch (err) {
      return {
        reason: err instanceof Error ? err.message : 'Failed to initialize WebGPU device.',
      };
    }

    let backendInstance: PathTracerWebGPU | null = null;
    let lostNotified = false;
    const notifyLost = (message: string) => {
      backendInstance?.markDeviceLost();
      if (lostNotified) return;
      lostNotified = true;
      onDeviceLost?.(message);
    };

    device.lost.then((info) => {
      if (info.reason !== 'destroyed') {
        notifyLost(info.message || 'WebGPU device lost');
      } else {
        backendInstance?.markDeviceLost();
      }
    });

    device.addEventListener('uncapturederror', (event) => {
      const err = event.error;
      const msg = err?.message || 'Uncaptured WebGPU error';
      console.error('WebGPU uncaptured error:', err);
      if (
        (typeof GPUOutOfMemoryError !== 'undefined' && err instanceof GPUOutOfMemoryError) ||
        /out of memory|oom|device.*lost|allocation/i.test(msg)
      ) {
        notifyLost(msg);
      }
    });

    try {
      const backend = await PathTracerWebGPU.create(canvas, adapter, device);
      backendInstance = backend;
      return { backend };
    } catch (err) {
      device.destroy();
      return {
        reason: err instanceof Error ? err.message : 'Failed to compile WebGPU path tracer.',
      };
    }
  };

  if (preferredBackend === 'webgl2') {
    const glBackend = new PathTracerGL(canvas);
    return {
      backend: glBackend,
      webgpuAvailable: typeof navigator !== 'undefined' && Boolean(navigator.gpu),
      fallbackReason: null,
    };
  }

  const gpuAttempt = await tryWebGPU();
  if (gpuAttempt.backend) {
    return {
      backend: gpuAttempt.backend,
      webgpuAvailable: true,
      fallbackReason: null,
    };
  }

  if (preferredBackend === 'webgpu') {
    throw new Error(gpuAttempt.reason || 'WebGPU backend requested but unavailable.');
  }

  // Auto mode: fall back transparently to WebGL2
  const glBackend = new PathTracerGL(canvas);
  return {
    backend: glBackend,
    webgpuAvailable: false,
    fallbackReason: gpuAttempt.reason || 'WebGPU adapter unavailable; using WebGL2 fallback.',
  };
}
