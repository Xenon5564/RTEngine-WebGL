import { BVHBuildResult, CameraState, GraphicsBackendType, RenderSettings, TextureChannel, VramStats } from './types';
import {
  BLOOM_BLUR_FRAGMENT_SHADER,
  BLOOM_EXTRACT_FRAGMENT_SHADER,
  buildTracerFragmentShader,
  DENOISE_FRAGMENT_SHADER,
  DISPLAY_FRAGMENT_SHADER,
  FULLSCREEN_VERTEX_SHADER,
  NISHITA_BAKE_FRAGMENT_SHADER,
} from './shaders';
import { hexToLinearRGB } from './bvhBuilder';
import { DecodedHDRI, floatToHalf } from './hdriLoader';
import {
  decodeImageToTextureLayer,
  MAX_TEXTURE_LAYERS,
  TEXTURE_ARRAY_SIZE,
} from './textureRegistry';
import {
  assembleVramStats,
  computeAvailableVramBytes,
  getBrowserDeviceMemoryGb,
  smoothPassTimings,
} from './profilerUtils';
import { computeCameraBasis, PassTimings, PathTracerBackend } from './pathTracerBackend';
import {
  computeRenderDispatchPlan,
  computeScaledDimensions,
  computeSubRectUvBounds,
  ScaledRenderDimensions,
} from './stabilityUtils';

export type { PassTimings };

const TEX_WIDTH = 2048;

function compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) throw new Error('Failed to create shader');
  gl.shaderSource(shader, src);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw new Error(`Shader compile error: ${info}`);
  }
  return shader;
}

function createProgram(gl: WebGL2RenderingContext, vsSrc: string, fsSrc: string): WebGLProgram {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  if (!prog) throw new Error('Failed to create program');
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(prog);
    gl.deleteProgram(prog);
    throw new Error(`Program link error: ${info}`);
  }
  return prog;
}

interface PingPongSet {
  fbo: WebGLFramebuffer;
  accumTex: WebGLTexture;
  momentsTex: WebGLTexture;
  normalTex: WebGLTexture;
  albedoTex: WebGLTexture;
}

interface DenoiseTarget {
  fbo: WebGLFramebuffer;
  tex: WebGLTexture;
}

interface DisjointTimerExt {
  TIME_ELAPSED_EXT: number;
  GPU_DISJOINT_EXT: number;
}

interface PendingFrameQueries {
  frameSeq: number;
  traceQuery: WebGLQuery | null;
  denoiseQuery: WebGLQuery | null;
  displayQuery: WebGLQuery | null;
  traceActive: boolean;
  denoiseActive: boolean;
  displayActive: boolean;
}

export class PathTracerGL implements PathTracerBackend {
  public readonly backendType: GraphicsBackendType = 'webgl2';
  public readonly denoiserLabel = 'A-Trous';
  private gl: WebGL2RenderingContext;
  private canvas: HTMLCanvasElement;
  private tracerProgram: WebGLProgram;
  private nishitaBakeProgram: WebGLProgram;
  private denoiseProgram: WebGLProgram;
  private bloomExtractProgram: WebGLProgram;
  private bloomBlurProgram: WebGLProgram;
  private displayProgram: WebGLProgram;
  private vao: WebGLVertexArrayObject;
  private uniformCache = new Map<WebGLProgram, Map<string, WebGLUniformLocation | null>>();

  private timerExt: DisjointTimerExt | null = null;
  private pendingFrames: PendingFrameQueries[] = [];
  private queryFrameSeq = 0;
  private zeroGpuTimerFrames = 0;
  private staleGpuFrames = 0;
  private disjointGpuFrames = 0;
  private gpuTimerReliable = true;
  private hasSyncProbe = false;
  private nextSyncProbeAt = 0;
  private maxTextureSize = 4096;
  private isDisposed = false;
  public readonly isSoftwareGl: boolean;
  private latestTimings: PassTimings = {
    traceMs: 0,
    denoiseMs: 0,
    displayMs: 0,
    totalFrameMs: 0,
    isGpuTimer: false,
  };

  private baseWidth = 854;
  private baseHeight = 480;
  private previewScale = 1;
  private allocWidth = 854;
  private allocHeight = 480;
  private allocBloomWidth = 427;
  private allocBloomHeight = 240;
  private width = 854;
  private height = 480;
  private bloomWidth = 427;
  private bloomHeight = 240;
  private pingPong: [PingPongSet, PingPongSet] | null = null;
  private denoiseTargets: [DenoiseTarget, DenoiseTarget] | null = null;
  private bloomTargets: [DenoiseTarget, DenoiseTarget] | null = null;
  private readIdx = 0;
  private fenceRing: Array<{ sync: WebGLSync; rays: number; tStart: number }> = [];
  private avgRayMs = 0;

  private verticesTex: WebGLTexture;
  private normalsTex: WebGLTexture;
  private uvsTex: WebGLTexture;
  private tangentsTex: WebGLTexture;
  private trianglesTex: WebGLTexture;
  private primitivesTex: WebGLTexture;
  private materialsTex: WebGLTexture;
  private nodesTex: WebGLTexture;
  private lightsTex: WebGLTexture;

  private sceneTexBytes = new Map<WebGLTexture, number>();

  private totalLightCount = 0;
  private totalLightArea = 0;
  private totalLightFlux = 0;

  private surfaceMapsTex: WebGLTexture;
  private surfaceTexSize = TEXTURE_ARRAY_SIZE;
  private surfaceMapsBytes = 0;
  private envTex: WebGLTexture;
  private envWidth = 1;
  private envHeight = 1;
  private envCdfTex: WebGLTexture;
  private envCdfWidth = 1;
  private envCdfHeight = 1;
  private nishitaSkyTex: WebGLTexture;
  private nishitaSkyFbo: WebGLFramebuffer;
  private nishitaWidth: number;
  private nishitaHeight: number;
  private lastNishitaKey = '';
  private hasCustomHdri = false;
  private blackBloomTex: WebGLTexture;

  private hasPrevFrame = false;
  private prevCamPos: [number, number, number] = [0, 0, 0];
  private prevCamForward: [number, number, number] = [0, 0, 1];
  private prevCamRight: [number, number, number] = [1, 0, 0];
  private prevCamUp: [number, number, number] = [0, 1, 0];
  private prevPlaneSize: [number, number] = [1, 1];

  public globalSampleCount = 0;
  public frameID = 0;
  private lastRestartTime = performance.now();

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', {
      antialias: false,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    });
    if (!gl) {
      throw new Error('WebGL2 is not supported in this browser.');
    }
    const extFloat = gl.getExtension('EXT_color_buffer_float');
    if (!extFloat) {
      throw new Error('EXT_color_buffer_float is required for HDR path tracing.');
    }
    gl.getExtension('OES_texture_float_linear');
    this.timerExt = gl.getExtension('EXT_disjoint_timer_query_webgl2') as DisjointTimerExt | null;
    this.maxTextureSize = (gl.getParameter(gl.MAX_TEXTURE_SIZE) as number) || 4096;
    const dbgRenderer = gl.getExtension('WEBGL_debug_renderer_info');
    const rendererStr = dbgRenderer
      ? String(gl.getParameter(dbgRenderer.UNMASKED_RENDERER_WEBGL) || '')
      : String(gl.getParameter(gl.RENDERER) || '');
    this.isSoftwareGl = /swiftshader|llvmpipe|softpipe|software/i.test(rendererStr);
    this.gl = gl;

    this.tracerProgram = createProgram(
      gl,
      FULLSCREEN_VERTEX_SHADER,
      buildTracerFragmentShader(this.isSoftwareGl ? 4 : 32)
    );
    this.nishitaBakeProgram = createProgram(
      gl,
      FULLSCREEN_VERTEX_SHADER,
      NISHITA_BAKE_FRAGMENT_SHADER
    );
    this.denoiseProgram = createProgram(gl, FULLSCREEN_VERTEX_SHADER, DENOISE_FRAGMENT_SHADER);
    this.bloomExtractProgram = createProgram(
      gl,
      FULLSCREEN_VERTEX_SHADER,
      BLOOM_EXTRACT_FRAGMENT_SHADER
    );
    this.bloomBlurProgram = createProgram(gl, FULLSCREEN_VERTEX_SHADER, BLOOM_BLUR_FRAGMENT_SHADER);
    this.displayProgram = createProgram(gl, FULLSCREEN_VERTEX_SHADER, DISPLAY_FRAGMENT_SHADER);

    const vao = gl.createVertexArray();
    if (!vao) throw new Error('Failed to create VAO');
    this.vao = vao;

    this.verticesTex = this.createDataTexture();
    this.normalsTex = this.createDataTexture();
    this.uvsTex = this.createDataTexture();
    this.tangentsTex = this.createDataTexture();
    this.trianglesTex = this.createDataTexture();
    this.primitivesTex = this.createDataTexture();
    this.materialsTex = this.createDataTexture();
    this.nodesTex = this.createDataTexture();
    this.lightsTex = this.createDataTexture();

    this.surfaceTexSize = this.isSoftwareGl ? 256 : TEXTURE_ARRAY_SIZE;
    this.surfaceMapsTex = this.createSurfaceTextureArray();
    this.envTex = this.createPlaceholderEnvTex();
    this.envCdfTex = this.createPlaceholderCdfTex();
    this.nishitaWidth = this.isSoftwareGl ? 256 : 512;
    this.nishitaHeight = this.isSoftwareGl ? 128 : 256;
    const nishitaTarget = this.createNishitaSkyTarget(this.nishitaWidth, this.nishitaHeight);
    this.nishitaSkyTex = nishitaTarget.tex;
    this.nishitaSkyFbo = nishitaTarget.fbo;
    this.blackBloomTex = this.createSolidTexture([0, 0, 0, 255]);

    this.resize(this.baseWidth, this.baseHeight, 1);
    this.loadImageTextures();
  }

  private getUniform(program: WebGLProgram, name: string): WebGLUniformLocation | null {
    let progMap = this.uniformCache.get(program);
    if (!progMap) {
      progMap = new Map();
      this.uniformCache.set(program, progMap);
    }
    let loc = progMap.get(name);
    if (loc === undefined) {
      loc = this.gl.getUniformLocation(program, name);
      progMap.set(name, loc);
    }
    return loc;
  }

  private createNishitaSkyTarget(width: number, height: number): { fbo: WebGLFramebuffer; tex: WebGLTexture } {
    const gl = this.gl;
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, width, height, 0, gl.RGBA, gl.HALF_FLOAT, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    const fbo = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { fbo, tex };
  }

  private bakeNishitaSky(
    sunDir: [number, number, number],
    skyTurbidity: number,
    sunIntensity: number
  ) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.nishitaSkyFbo);
    gl.viewport(0, 0, this.nishitaWidth, this.nishitaHeight);
    gl.useProgram(this.nishitaBakeProgram);
    gl.uniform3fv(this.getUniform(this.nishitaBakeProgram, 'u_sunDir'), sunDir);
    gl.uniform1f(this.getUniform(this.nishitaBakeProgram, 'u_skyTurbidity'), skyTurbidity);
    gl.uniform1f(this.getUniform(this.nishitaBakeProgram, 'u_sunIntensity'), sunIntensity);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.viewport(0, 0, this.width, this.height);
  }

  private createDataTexture(): WebGLTexture {
    const gl = this.gl;
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  private createSolidTexture(rgba: [number, number, number, number]): WebGLTexture {
    const gl = this.gl;
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(rgba));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    gl.generateMipmap(gl.TEXTURE_2D);
    return tex;
  }

  private createSurfaceTextureArray(): WebGLTexture {
    const gl = this.gl;
    const tex = gl.createTexture()!;
    const size = this.surfaceTexSize;
    const totalLayers = MAX_TEXTURE_LAYERS * 4; // 64 layers (16 per PBR channel)
    const useMipmaps = !this.isSoftwareGl;
    const levels = useMipmaps ? Math.floor(Math.log2(size)) + 1 : 1;
    let totalBytes = 0;
    for (let l = 0; l < levels; l++) {
      const dim = Math.max(1, size >> l);
      totalBytes += dim * dim * totalLayers * 4;
    }
    this.surfaceMapsBytes = totalBytes;
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
    gl.texStorage3D(
      gl.TEXTURE_2D_ARRAY,
      levels,
      gl.RGBA8,
      size,
      size,
      totalLayers
    );
    gl.texParameteri(
      gl.TEXTURE_2D_ARRAY,
      gl.TEXTURE_MIN_FILTER,
      useMipmaps ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR
    );
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.REPEAT);

    // Initialize neutral defaults for layer 0 of each channel
    const white = new Uint8Array(size * size * 4);
    white.fill(255);
    const flatNorm = new Uint8Array(size * size * 4);
    for (let i = 0; i < size * size; i++) {
      flatNorm[i * 4 + 0] = 128;
      flatNorm[i * 4 + 1] = 128;
      flatNorm[i * 4 + 2] = 255;
      flatNorm[i * 4 + 3] = 255;
    }

    gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, 0, size, size, 1, gl.RGBA, gl.UNSIGNED_BYTE, white);
    gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, MAX_TEXTURE_LAYERS, size, size, 1, gl.RGBA, gl.UNSIGNED_BYTE, flatNorm);
    gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, MAX_TEXTURE_LAYERS * 2, size, size, 1, gl.RGBA, gl.UNSIGNED_BYTE, white);
    gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, MAX_TEXTURE_LAYERS * 3, size, size, 1, gl.RGBA, gl.UNSIGNED_BYTE, white);
    if (useMipmaps) {
      gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
    }
    return tex;
  }

  private createPlaceholderEnvTex(): WebGLTexture {
    const gl = this.gl;
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    const px = new Uint16Array([floatToHalf(0.2), floatToHalf(0.2), floatToHalf(0.2), floatToHalf(1.0)]);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, 1, 1, 0, gl.RGBA, gl.HALF_FLOAT, px);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  private createPlaceholderCdfTex(): WebGLTexture {
    const gl = this.gl;
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 1, 1, 0, gl.RGBA, gl.FLOAT, new Float32Array([1, 1, 1, 1]));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  private loadImageTextures() {
    decodeImageToTextureLayer('/assets/images.jpeg', this.surfaceTexSize)
      .then((decoded) => {
        if (!this.isDisposed) this.uploadSurfaceTextureLayer('albedo', 0, decoded.rgba);
      })
      .catch(() => {});
    decodeImageToTextureLayer('/assets/NormalMap.png', this.surfaceTexSize)
      .then((decoded) => {
        if (!this.isDisposed) this.uploadSurfaceTextureLayer('normal', 0, decoded.rgba);
      })
      .catch(() => {});
  }

  public uploadSurfaceTextureLayer(channel: TextureChannel, layerIndex: number, rgba: Uint8Array) {
    if (this.isDisposed) return;
    const size = this.surfaceTexSize;
    let uploadPixels = rgba;
    const expectedSizeBytes = size * size * 4;
    if (rgba.byteLength !== expectedSizeBytes) {
      const srcSide = Math.round(Math.sqrt(rgba.byteLength / 4));
      if (srcSide > 0 && srcSide * srcSide * 4 === rgba.byteLength) {
        const resampled = new Uint8Array(expectedSizeBytes);
        for (let y = 0; y < size; y++) {
          const sy = Math.min(srcSide - 1, Math.floor((y * srcSide) / size));
          for (let x = 0; x < size; x++) {
            const sx = Math.min(srcSide - 1, Math.floor((x * srcSide) / size));
            const srcIdx = (sy * srcSide + sx) * 4;
            const dstIdx = (y * size + x) * 4;
            resampled[dstIdx] = rgba[srcIdx];
            resampled[dstIdx + 1] = rgba[srcIdx + 1];
            resampled[dstIdx + 2] = rgba[srcIdx + 2];
            resampled[dstIdx + 3] = rgba[srcIdx + 3];
          }
        }
        uploadPixels = resampled;
      }
    }

    const channelIdx =
      channel === 'albedo' ? 0 : channel === 'normal' ? 1 : channel === 'roughness' ? 2 : 3;
    const safeLayer = Math.max(0, Math.min(MAX_TEXTURE_LAYERS - 1, layerIndex));
    const zOffset = channelIdx * MAX_TEXTURE_LAYERS + safeLayer;
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.surfaceMapsTex);
    gl.texSubImage3D(
      gl.TEXTURE_2D_ARRAY,
      0,
      0,
      0,
      zOffset,
      size,
      size,
      1,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      uploadPixels
    );
    if (!this.isSoftwareGl) {
      gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
    }
    this.hasPrevFrame = false;
    this.clearAccumulator();
  }

  public uploadCustomHDRI(decoded: DecodedHDRI) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.envTex);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA16F,
      decoded.width,
      decoded.height,
      0,
      gl.RGBA,
      gl.HALF_FLOAT,
      decoded.halfRGBA
    );
    this.envWidth = decoded.width;
    this.envHeight = decoded.height;
    gl.bindTexture(gl.TEXTURE_2D, this.envCdfTex);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA32F,
      decoded.cdfWidth,
      decoded.cdfHeight,
      0,
      gl.RGBA,
      gl.FLOAT,
      decoded.cdfData
    );
    this.envCdfWidth = decoded.cdfWidth;
    this.envCdfHeight = decoded.cdfHeight;
    this.hasCustomHdri = true;
    this.hasPrevFrame = false;
    this.clearAccumulator();
  }

  public clearCustomHDRI() {
    this.hasCustomHdri = false;
    this.hasPrevFrame = false;
    this.clearAccumulator();
  }

  private uploadFloatBuffer(tex: WebGLTexture, data: Float32Array) {
    const gl = this.gl;
    const texelCount = Math.max(1, Math.ceil(data.length / 4));
    const h = Math.ceil(texelCount / TEX_WIDTH);
    const padded = new Float32Array(TEX_WIDTH * h * 4);
    padded.set(data);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, TEX_WIDTH, h, 0, gl.RGBA, gl.FLOAT, padded);
    this.sceneTexBytes.set(tex, TEX_WIDTH * h * 16);
  }

  private uploadIntBuffer(tex: WebGLTexture, data: Int32Array) {
    const gl = this.gl;
    const texelCount = Math.max(1, Math.ceil(data.length / 4));
    const h = Math.ceil(texelCount / TEX_WIDTH);
    const padded = new Int32Array(TEX_WIDTH * h * 4);
    padded.set(data);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32I, TEX_WIDTH, h, 0, gl.RGBA_INTEGER, gl.INT, padded);
    this.sceneTexBytes.set(tex, TEX_WIDTH * h * 16);
  }

  public uploadScene(bvh: BVHBuildResult) {
    this.uploadFloatBuffer(this.verticesTex, bvh.vertices);
    this.uploadFloatBuffer(this.normalsTex, bvh.normals);
    this.uploadFloatBuffer(this.uvsTex, bvh.uvs);
    this.uploadFloatBuffer(this.tangentsTex, bvh.tangents);
    this.uploadIntBuffer(this.trianglesTex, bvh.triangles);
    this.uploadFloatBuffer(this.primitivesTex, bvh.primitives);
    this.uploadFloatBuffer(this.materialsTex, bvh.materials);
    this.uploadFloatBuffer(this.nodesTex, bvh.nodes);
    this.uploadFloatBuffer(this.lightsTex, bvh.lights);
    this.totalLightCount = bvh.lightCount;
    this.totalLightArea = bvh.totalLightArea;
    this.totalLightFlux = bvh.totalLightFlux;
    this.hasPrevFrame = false;
    this.clearAccumulator();
  }

  public updateMaterials(materialsData: Float32Array) {
    this.uploadFloatBuffer(this.materialsTex, materialsData);
    this.hasPrevFrame = false;
    this.clearAccumulator();
  }

  public updatePrimitiveTransform(
    primitivesData: Float32Array,
    nodesData: Float32Array,
    materialsData: Float32Array,
    lightsInfo?: {
      lights: Float32Array;
      lightCount: number;
      totalLightArea: number;
      totalLightFlux: number;
    }
  ) {
    this.uploadFloatBuffer(this.primitivesTex, primitivesData);
    this.uploadFloatBuffer(this.nodesTex, nodesData);
    this.uploadFloatBuffer(this.materialsTex, materialsData);
    if (lightsInfo) {
      this.uploadFloatBuffer(this.lightsTex, lightsInfo.lights);
      this.totalLightCount = lightsInfo.lightCount;
      this.totalLightArea = lightsInfo.totalLightArea;
      this.totalLightFlux = lightsInfo.totalLightFlux;
    }
    this.hasPrevFrame = false;
    this.clearAccumulator();
  }

  public updateMeshTransform(
    verticesData: Float32Array,
    normalsData: Float32Array,
    tangentsData: Float32Array,
    nodesData: Float32Array,
    materialsData: Float32Array,
    lightsInfo?: {
      lights: Float32Array;
      lightCount: number;
      totalLightArea: number;
      totalLightFlux: number;
    }
  ) {
    this.uploadFloatBuffer(this.verticesTex, verticesData);
    this.uploadFloatBuffer(this.normalsTex, normalsData);
    this.uploadFloatBuffer(this.tangentsTex, tangentsData);
    this.uploadFloatBuffer(this.nodesTex, nodesData);
    this.uploadFloatBuffer(this.materialsTex, materialsData);
    if (lightsInfo) {
      this.uploadFloatBuffer(this.lightsTex, lightsInfo.lights);
      this.totalLightCount = lightsInfo.lightCount;
      this.totalLightArea = lightsInfo.totalLightArea;
      this.totalLightFlux = lightsInfo.totalLightFlux;
    }
    this.hasPrevFrame = false;
    this.clearAccumulator();
  }

  public updateLights(lightsInfo: {
    lights: Float32Array;
    lightCount: number;
    totalLightArea: number;
    totalLightFlux: number;
  }) {
    this.uploadFloatBuffer(this.lightsTex, lightsInfo.lights);
    this.totalLightCount = lightsInfo.lightCount;
    this.totalLightArea = lightsInfo.totalLightArea;
    this.totalLightFlux = lightsInfo.totalLightFlux;
    this.hasPrevFrame = false;
    this.clearAccumulator();
  }

  private applyActiveDimensions(dims: ScaledRenderDimensions) {
    this.width = dims.width;
    this.height = dims.height;
    this.bloomWidth = dims.bloomWidth;
    this.bloomHeight = dims.bloomHeight;
    this.hasPrevFrame = false;
    this.clearAccumulator();
  }

  public setPreviewScale(scale: number) {
    if (this.isDisposed) return;
    const clamped = Math.max(0.25, Math.min(1, scale));
    if (Math.abs(clamped - this.previewScale) < 1e-3) return;
    this.previewScale = clamped;
    if (!this.pingPong) return;
    const dims = computeScaledDimensions(
      this.baseWidth,
      this.baseHeight,
      this.previewScale,
      this.maxTextureSize,
      this.isSoftwareGl ? 192 : 0
    );
    if (dims.width === this.width && dims.height === this.height) return;
    this.applyActiveDimensions(dims);
  }

  public resize(width: number, height: number, scale = this.previewScale) {
    if (this.isDisposed) return;
    this.baseWidth = Math.max(64, Math.floor(width));
    this.baseHeight = Math.max(64, Math.floor(height));
    this.previewScale = Math.max(0.25, Math.min(1, scale));
    const dims = computeScaledDimensions(
      this.baseWidth,
      this.baseHeight,
      this.previewScale,
      this.maxTextureSize,
      this.isSoftwareGl ? 192 : 0
    );

    if (
      this.pingPong &&
      dims.allocWidth === this.allocWidth &&
      dims.allocHeight === this.allocHeight
    ) {
      if (dims.width !== this.width || dims.height !== this.height) {
        this.applyActiveDimensions(dims);
      }
      return;
    }

    const w = dims.allocWidth;
    const h = dims.allocHeight;
    this.allocWidth = w;
    this.allocHeight = h;
    this.allocBloomWidth = dims.allocBloomWidth;
    this.allocBloomHeight = dims.allocBloomHeight;
    this.canvas.width = w;
    this.canvas.height = h;
    this.hasPrevFrame = false;

    const gl = this.gl;
    if (this.pingPong) {
      for (const set of this.pingPong) {
        gl.deleteFramebuffer(set.fbo);
        gl.deleteTexture(set.accumTex);
        gl.deleteTexture(set.momentsTex);
        gl.deleteTexture(set.normalTex);
        gl.deleteTexture(set.albedoTex);
      }
    }
    if (this.denoiseTargets) {
      for (const d of this.denoiseTargets) {
        gl.deleteFramebuffer(d.fbo);
        gl.deleteTexture(d.tex);
      }
    }
    if (this.bloomTargets) {
      for (const b of this.bloomTargets) {
        gl.deleteFramebuffer(b.fbo);
        gl.deleteTexture(b.tex);
      }
    }

    const makeRenderTex = (): WebGLTexture => {
      const tex = gl.createTexture()!;
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, w, h, 0, gl.RGBA, gl.FLOAT, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      return tex;
    };

    const bw = dims.allocBloomWidth;
    const bh = dims.allocBloomHeight;

    const makeBloomTarget = (): DenoiseTarget => {
      const fbo = gl.createFramebuffer()!;
      const tex = gl.createTexture()!;
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, bw, bh, 0, gl.RGBA, gl.HALF_FLOAT, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
      return { fbo, tex };
    };

    const makeSet = (): PingPongSet => {
      const fbo = gl.createFramebuffer()!;
      const accumTex = makeRenderTex();
      const momentsTex = makeRenderTex();
      const normalTex = makeRenderTex();
      const albedoTex = makeRenderTex();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, accumTex, 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, momentsTex, 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT2, gl.TEXTURE_2D, normalTex, 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT3, gl.TEXTURE_2D, albedoTex, 0);
      gl.drawBuffers([
        gl.COLOR_ATTACHMENT0,
        gl.COLOR_ATTACHMENT1,
        gl.COLOR_ATTACHMENT2,
        gl.COLOR_ATTACHMENT3,
      ]);
      return { fbo, accumTex, momentsTex, normalTex, albedoTex };
    };

    const makeDenoiseTarget = (): DenoiseTarget => {
      const fbo = gl.createFramebuffer()!;
      const tex = makeRenderTex();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
      return { fbo, tex };
    };

    this.pingPong = [makeSet(), makeSet()];
    this.denoiseTargets = [makeDenoiseTarget(), makeDenoiseTarget()];
    this.bloomTargets = [makeBloomTarget(), makeBloomTarget()];
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.applyActiveDimensions(dims);
  }

  public clearAccumulator() {
    this.globalSampleCount = 0;
    this.lastRestartTime = performance.now();
  }

  public getCurrentRenderTime(): number {
    return (performance.now() - this.lastRestartTime) / 1000;
  }

  public getMaxTextureSize(): number {
    return this.maxTextureSize;
  }

  public getResolution(): [number, number] {
    return [this.baseWidth, this.baseHeight];
  }

  public getPassTimings(): PassTimings {
    return this.latestTimings;
  }

  public getVramStats(): VramStats {
    const limitInfo = computeAvailableVramBytes({
      backendType: this.backendType,
      deviceMemoryGb: getBrowserDeviceMemoryGb(),
    });
    if (this.isDisposed) {
      return assembleVramStats(
        { renderTargetsBytes: 0, restirBytes: 0, sceneGeometryBytes: 0, texturesEnvBytes: 0 },
        limitInfo
      );
    }

    const allocPixels = this.allocWidth * this.allocHeight;
    const allocBloomPixels = this.allocBloomWidth * this.allocBloomHeight;
    const pingPongBytes = this.pingPong ? allocPixels * 16 * 4 * 2 : 0;
    const denoiseBytes = this.denoiseTargets ? allocPixels * 16 * 2 : 0;
    const bloomBytes = this.bloomTargets ? allocBloomPixels * 8 * 2 : 0;
    const swapchainBytes = allocPixels * 4;
    const renderTargetsBytes = pingPongBytes + denoiseBytes + bloomBytes + swapchainBytes + 8;

    let sceneGeometryBytes = 0;
    this.sceneTexBytes.forEach((bytes) => {
      sceneGeometryBytes += bytes;
    });

    const nishitaBytes = this.nishitaWidth * this.nishitaHeight * 8;
    const envBytes = this.envWidth * this.envHeight * 8;
    const envCdfBytes = this.envCdfWidth * this.envCdfHeight * 16;
    const texturesEnvBytes = this.surfaceMapsBytes + nishitaBytes + envBytes + envCdfBytes;

    return assembleVramStats(
      {
        renderTargetsBytes,
        restirBytes: 0,
        sceneGeometryBytes,
        texturesEnvBytes,
      },
      limitInfo
    );
  }

  private deleteFrameQueries(frame: PendingFrameQueries) {
    const gl = this.gl;
    if (frame.traceQuery) gl.deleteQuery(frame.traceQuery);
    if (frame.denoiseQuery) gl.deleteQuery(frame.denoiseQuery);
    if (frame.displayQuery) gl.deleteQuery(frame.displayQuery);
  }

  private markGpuTimerUnreliable() {
    for (const frame of this.pendingFrames) this.deleteFrameQueries(frame);
    this.pendingFrames = [];
    this.gpuTimerReliable = false;
    this.latestTimings.isGpuTimer = false;
  }

  private pollGpuQueries() {
    const gl = this.gl;
    const ext = this.timerExt;
    if (!ext || this.pendingFrames.length === 0) return;

    const disjoint = gl.getParameter(ext.GPU_DISJOINT_EXT);
    if (disjoint) {
      for (const frame of this.pendingFrames) this.deleteFrameQueries(frame);
      this.pendingFrames = [];
      this.disjointGpuFrames++;
      if (this.disjointGpuFrames >= 6) {
        this.markGpuTimerUnreliable();
      }
      return;
    }

    const isReady = (q: WebGLQuery | null) =>
      !q || Boolean(gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE));

    while (this.pendingFrames.length > 0) {
      const oldest = this.pendingFrames[0];
      if (this.queryFrameSeq - oldest.frameSeq > 30) {
        this.deleteFrameQueries(oldest);
        this.pendingFrames.shift();
        this.staleGpuFrames++;
        if (this.staleGpuFrames >= 4) {
          this.markGpuTimerUnreliable();
          return;
        }
        continue;
      }

      if (!isReady(oldest.traceQuery) || !isReady(oldest.denoiseQuery) || !isReady(oldest.displayQuery)) {
        break;
      }

      this.pendingFrames.shift();

      const traceNs = oldest.traceQuery
        ? (gl.getQueryParameter(oldest.traceQuery, gl.QUERY_RESULT) as number)
        : 0;
      const denoiseNs = oldest.denoiseQuery
        ? (gl.getQueryParameter(oldest.denoiseQuery, gl.QUERY_RESULT) as number)
        : 0;
      const displayNs = oldest.displayQuery
        ? (gl.getQueryParameter(oldest.displayQuery, gl.QUERY_RESULT) as number)
        : 0;

      this.deleteFrameQueries(oldest);

      const traceMs = traceNs / 1e6;
      const denoiseMs = denoiseNs / 1e6;
      const displayMs = displayNs / 1e6;
      const sumMs = traceMs + denoiseMs + displayMs;

      if (sumMs <= 0.0001) {
        this.zeroGpuTimerFrames++;
        if (this.zeroGpuTimerFrames >= 4) {
          this.markGpuTimerUnreliable();
          return;
        }
        continue;
      }

      this.zeroGpuTimerFrames = 0;
      this.staleGpuFrames = 0;
      this.disjointGpuFrames = 0;
      this.gpuTimerReliable = true;

      if (sumMs < 60000) {
        this.latestTimings = smoothPassTimings(
          this.latestTimings,
          {
            traceMs: oldest.traceQuery ? traceMs : 0,
            denoiseMs: oldest.denoiseQuery ? denoiseMs : 0,
            displayMs: oldest.displayQuery ? displayMs : 0,
            totalFrameMs: sumMs,
            isGpuTimer: true,
          },
          0.35,
          {
            trace: oldest.traceActive,
            denoise: oldest.denoiseActive,
            display: oldest.displayActive,
          }
        );
      }
    }
  }

  public static getCameraBasis(cam: CameraState): {
    forward: [number, number, number];
    right: [number, number, number];
    up: [number, number, number];
  } {
    return computeCameraBasis(cam);
  }

  private pollFences() {
    const gl = this.gl;
    while (this.fenceRing.length > 0) {
      const oldest = this.fenceRing[0];
      const status = gl.clientWaitSync(oldest.sync, 0, 0);
      if (status === gl.ALREADY_SIGNALED || status === gl.CONDITION_SATISFIED) {
        gl.deleteSync(oldest.sync);
        this.fenceRing.shift();
        const elapsed = Math.max(0.1, performance.now() - oldest.tStart);
        if (oldest.rays > 0) {
          const perRay = elapsed / oldest.rays;
          this.avgRayMs = this.avgRayMs > 0 ? this.avgRayMs * 0.65 + perRay * 0.35 : perRay;
        }
      } else if (status === gl.WAIT_FAILED) {
        gl.deleteSync(oldest.sync);
        this.fenceRing.shift();
      } else {
        break;
      }
    }
  }

  public renderStep(
    camera: CameraState,
    settings: RenderSettings,
    traceNewSample: boolean,
    isCameraMoving = false
  ) {
    if (this.isDisposed || !this.pingPong || !this.denoiseTargets || this.width <= 0 || this.height <= 0) {
      return;
    }
    const gl = this.gl;
    const ext = this.timerExt;

    this.pollGpuQueries();
    this.pollFences();

    const plan = computeRenderDispatchPlan({
      requestedRays: this.isSoftwareGl ? 1 : settings.raysPerPixel,
      activePixels: this.width * this.height,
      isCameraMoving,
      traceNewSample,
      avgRayMs: this.avgRayMs,
      inFlightSubmits: this.fenceRing.length,
    });
    if (plan.skipFrame) {
      gl.flush();
      return;
    }

    const canQuery = Boolean(ext && this.gpuTimerReliable && this.pendingFrames.length < 6);
    const frameSeq = ++this.queryFrameSeq;
    const nowMs = performance.now();
    const gpuTimerActive = Boolean(ext && this.gpuTimerReliable && this.latestTimings.isGpuTimer);
    // Avoid blocking gl.finish() UI freezes at high resolutions (>~700k pixels)
    const allowSyncProbe = this.width * this.height <= 700_000;
    const useSyncProbe =
      allowSyncProbe &&
      !gpuTimerActive &&
      settings.showProfiler &&
      !isCameraMoving &&
      (!this.hasSyncProbe || nowMs >= this.nextSyncProbeAt);

    let traceQuery: WebGLQuery | null = null;
    let denoiseQuery: WebGLQuery | null = null;
    let displayQuery: WebGLQuery | null = null;

    gl.bindVertexArray(this.vao);
    gl.viewport(0, 0, this.width, this.height);

    let traceCpuMs = 0;
    let denoiseCpuMs = 0;
    const denoiseActive = settings.enableDenoiser && settings.viewType === 0;

    const presetIdx =
      settings.environmentPreset === 'studio'
        ? 0
        : settings.environmentPreset === 'sunset'
          ? 1
          : settings.environmentPreset === 'night'
            ? 2
            : settings.environmentPreset === 'nishita'
              ? 4
              : settings.environmentPreset === 'custom'
                ? 5
                : 3;

    const elevRad = (settings.sunElevation * Math.PI) / 180;
    const azRad = (settings.sunAzimuth * Math.PI) / 180;
    const sunDir: [number, number, number] = [
      Math.cos(elevRad) * Math.sin(azRad),
      Math.sin(elevRad),
      Math.cos(elevRad) * Math.cos(azRad),
    ];

    if (useSyncProbe) {
      gl.finish();
    }

    if (traceNewSample) {
      if (presetIdx === 4) {
        const nishitaKey = `${settings.sunElevation}|${settings.sunAzimuth}|${settings.skyTurbidity}|${settings.sunIntensity}`;
        if (nishitaKey !== this.lastNishitaKey) {
          this.bakeNishitaSky(sunDir, settings.skyTurbidity, settings.sunIntensity);
          this.lastNishitaKey = nishitaKey;
        }
      }

      const t0 = useSyncProbe ? performance.now() : 0;
      if (canQuery && ext) {
        traceQuery = gl.createQuery();
        if (traceQuery) gl.beginQuery(ext.TIME_ELAPSED_EXT, traceQuery);
      }

      gl.useProgram(this.tracerProgram);

      const bindTex = (
        unit: number,
        tex: WebGLTexture,
        uniformName: string,
        target: number = gl.TEXTURE_2D
      ) => {
        gl.activeTexture(gl.TEXTURE0 + unit);
        gl.bindTexture(target, tex);
        gl.uniform1i(this.getUniform(this.tracerProgram, uniformName), unit);
      };

      bindTex(4, this.verticesTex, 'u_verticesTex');
      bindTex(5, this.normalsTex, 'u_normalsTex');
      bindTex(6, this.uvsTex, 'u_uvsTex');
      bindTex(7, this.tangentsTex, 'u_tangentsTex');
      bindTex(8, this.trianglesTex, 'u_trianglesTex');
      bindTex(9, this.materialsTex, 'u_materialsTex');
      bindTex(10, this.nodesTex, 'u_nodesTex');
      bindTex(11, this.lightsTex, 'u_lightsTex');
      bindTex(12, this.primitivesTex, 'u_primitivesTex');
      bindTex(13, this.surfaceMapsTex, 'u_surfaceMaps', gl.TEXTURE_2D_ARRAY);
      bindTex(14, presetIdx === 4 ? this.nishitaSkyTex : this.envTex, 'u_envTex');
      bindTex(15, this.envCdfTex, 'u_envCdfTex');

      const aspect = this.width / this.height;
      const planeH = 2.0 * Math.tan(((settings.fieldOfView * Math.PI) / 180) * 0.5);
      const planeW = planeH * aspect;
      const basis = PathTracerGL.getCameraBasis(camera);

      gl.uniform2i(this.getUniform(this.tracerProgram, 'u_resolution'), this.width, this.height);
      gl.uniform2f(this.getUniform(this.tracerProgram, 'u_planeSize'), planeW, planeH);
      gl.uniform3fv(this.getUniform(this.tracerProgram, 'u_camPos'), camera.position);
      gl.uniform3fv(this.getUniform(this.tracerProgram, 'u_camForward'), basis.forward);
      gl.uniform3fv(this.getUniform(this.tracerProgram, 'u_camRight'), basis.right);
      gl.uniform3fv(this.getUniform(this.tracerProgram, 'u_camUp'), basis.up);

      gl.uniform1i(
        this.getUniform(this.tracerProgram, 'u_bounces'),
        this.isSoftwareGl ? Math.min(settings.bounces, 3) : settings.bounces
      );
      gl.uniform1f(this.getUniform(this.tracerProgram, 'u_focusDistance'), settings.focusDistance);
      gl.uniform1f(this.getUniform(this.tracerProgram, 'u_apertureSize'), settings.apertureSize);
      gl.uniform1i(this.getUniform(this.tracerProgram, 'u_apertureBlades'), settings.apertureBlades);
      gl.uniform1f(
        this.getUniform(this.tracerProgram, 'u_apertureRotation'),
        (settings.apertureRotation * Math.PI) / 180
      );
      gl.uniform1f(this.getUniform(this.tracerProgram, 'u_ambientIOR'), settings.ambientIOR);
      gl.uniform1f(this.getUniform(this.tracerProgram, 'u_noiseFloor'), settings.noiseFloor);
      gl.uniform1f(this.getUniform(this.tracerProgram, 'u_envIntensity'), settings.environmentMapIntensity);
      gl.uniform1f(
        this.getUniform(this.tracerProgram, 'u_hdriRotation'),
        (settings.hdriRotation * Math.PI) / 180
      );
      gl.uniform1i(this.getUniform(this.tracerProgram, 'u_hasCustomHdri'), this.hasCustomHdri ? 1 : 0);

      gl.uniform1i(this.getUniform(this.tracerProgram, 'u_envPreset'), presetIdx);

      gl.uniform3fv(this.getUniform(this.tracerProgram, 'u_sunDir'), sunDir);
      gl.uniform1f(this.getUniform(this.tracerProgram, 'u_skyTurbidity'), settings.skyTurbidity);
      gl.uniform1f(this.getUniform(this.tracerProgram, 'u_sunIntensity'), settings.sunIntensity);

      gl.uniform1i(this.getUniform(this.tracerProgram, 'u_enableNEE'), settings.enableNEE ? 1 : 0);
      gl.uniform1i(this.getUniform(this.tracerProgram, 'u_totalLightCount'), this.totalLightCount);
      gl.uniform1f(this.getUniform(this.tracerProgram, 'u_totalLightArea'), this.totalLightArea);
      gl.uniform1f(this.getUniform(this.tracerProgram, 'u_totalLightFlux'), this.totalLightFlux);
      gl.uniform1i(
        this.getUniform(this.tracerProgram, 'u_glassCausticsEnabled'),
        settings.glassCausticsEnabled ? 1 : 0
      );
      gl.uniform1f(this.getUniform(this.tracerProgram, 'u_causticIntensity'), settings.causticIntensity);

      gl.uniform1i(
        this.getUniform(this.tracerProgram, 'u_temporalReproj'),
        settings.temporalReprojection ? 1 : 0
      );
      gl.uniform1i(this.getUniform(this.tracerProgram, 'u_hasPrevFrame'), this.hasPrevFrame ? 1 : 0);
      gl.uniform3fv(this.getUniform(this.tracerProgram, 'u_prevCamPos'), this.prevCamPos);
      gl.uniform3fv(this.getUniform(this.tracerProgram, 'u_prevCamForward'), this.prevCamForward);
      gl.uniform3fv(this.getUniform(this.tracerProgram, 'u_prevCamRight'), this.prevCamRight);
      gl.uniform3fv(this.getUniform(this.tracerProgram, 'u_prevCamUp'), this.prevCamUp);
      gl.uniform2fv(this.getUniform(this.tracerProgram, 'u_prevPlaneSize'), this.prevPlaneSize);

      gl.uniform1i(this.getUniform(this.tracerProgram, 'u_fogEnabled'), settings.fogEnabled ? 1 : 0);
      gl.uniform1f(this.getUniform(this.tracerProgram, 'u_fogDensity'), settings.fogDensity);
      gl.uniform1f(this.getUniform(this.tracerProgram, 'u_fogRadius'), settings.fogRadius);
      gl.uniform1f(this.getUniform(this.tracerProgram, 'u_fogHeightFalloff'), settings.fogHeightFalloff);
      gl.uniform3fv(this.getUniform(this.tracerProgram, 'u_fogColor'), hexToLinearRGB(settings.fogColor));
      gl.uniform1f(this.getUniform(this.tracerProgram, 'u_fogAnisotropy'), settings.fogAnisotropy);

      const effRays = plan.raysThisTurn;
      for (let r = 0; r < effRays; r++) {
        const readSet = this.pingPong[this.readIdx];
        const writeIdx = 1 - this.readIdx;
        const writeSet = this.pingPong[writeIdx];

        gl.bindFramebuffer(gl.FRAMEBUFFER, writeSet.fbo);
        bindTex(0, readSet.accumTex, 'u_prevAccum');
        bindTex(1, readSet.momentsTex, 'u_prevMoments');
        bindTex(2, readSet.normalTex, 'u_prevNormal');
        bindTex(3, readSet.albedoTex, 'u_prevAlbedo');

        gl.uniform1i(this.getUniform(this.tracerProgram, 'u_frameID'), this.frameID);
        gl.uniform1i(
          this.getUniform(this.tracerProgram, 'u_globalSampleCount'),
          this.globalSampleCount
        );
        gl.uniform1i(
          this.getUniform(this.tracerProgram, 'u_isCameraMoving'),
          isCameraMoving && r === 0 ? 1 : 0
        );

        gl.drawArrays(gl.TRIANGLES, 0, 3);

        this.readIdx = writeIdx;
        this.globalSampleCount++;
        this.frameID++;
      }

      if (traceQuery && ext) {
        gl.endQuery(ext.TIME_ELAPSED_EXT);
      }
      if (useSyncProbe) {
        gl.finish();
        traceCpuMs = performance.now() - t0;
      }

      this.prevCamPos = [...camera.position] as [number, number, number];
      this.prevCamForward = [...basis.forward] as [number, number, number];
      this.prevCamRight = [...basis.right] as [number, number, number];
      this.prevCamUp = [...basis.up] as [number, number, number];
      this.prevPlaneSize = [planeW, planeH];
      this.hasPrevFrame = true;
    }

    const currentSet = this.pingPong[this.readIdx];
    let displayInputTex = currentSet.accumTex;

    // Optional Multi-Pass Edge-Aware A-Trous Spatial Denoiser
    if (denoiseActive) {
      const d0 = useSyncProbe ? performance.now() : 0;
      if (canQuery && ext) {
        denoiseQuery = gl.createQuery();
        if (denoiseQuery) gl.beginQuery(ext.TIME_ELAPSED_EXT, denoiseQuery);
      }

      const convergedScale = Math.max(0.5, 0.05 / Math.max(0.01, settings.noiseFloor));
      const spp = this.globalSampleCount;
      const steps = isCameraMoving
        ? [1, 2]
        : spp < Math.round(32 * convergedScale)
          ? [1, 2, 4, 8]
          : spp < Math.round(96 * convergedScale)
            ? [1, 2, 4]
            : spp < Math.round(256 * convergedScale)
              ? [1, 2]
              : [1];
      const effStrength =
        !isCameraMoving && spp >= Math.round(160 * convergedScale)
          ? settings.denoiserStrength * 0.65
          : settings.denoiserStrength;

      gl.useProgram(this.denoiseProgram);
      gl.uniform2i(this.getUniform(this.denoiseProgram, 'u_resolution'), this.width, this.height);
      gl.uniform1f(this.getUniform(this.denoiseProgram, 'u_strength'), effStrength);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, currentSet.normalTex);
      gl.uniform1i(this.getUniform(this.denoiseProgram, 'u_normalDepthTex'), 1);

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, currentSet.albedoTex);
      gl.uniform1i(this.getUniform(this.denoiseProgram, 'u_albedoTex'), 2);

      let inputTex = currentSet.accumTex;
      for (let s = 0; s < steps.length; s++) {
        const target = this.denoiseTargets[s % 2];
        gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, inputTex);
        gl.uniform1i(this.getUniform(this.denoiseProgram, 'u_colorTex'), 0);
        gl.uniform1i(this.getUniform(this.denoiseProgram, 'u_stepSize'), steps[s]);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        inputTex = target.tex;
      }
      displayInputTex = inputTex;

      if (denoiseQuery && ext) {
        gl.endQuery(ext.TIME_ELAPSED_EXT);
      }
      if (useSyncProbe) {
        gl.finish();
        denoiseCpuMs = performance.now() - d0;
      }
    }

    // Optional Half-Res GPU Bloom Extract + Separable Ping-Pong Blur + Display Pass
    const dispStart = useSyncProbe ? performance.now() : 0;
    if (canQuery && ext) {
      displayQuery = gl.createQuery();
      if (displayQuery) gl.beginQuery(ext.TIME_ELAPSED_EXT, displayQuery);
    }

    let bloomTexToBind = this.blackBloomTex;
    const bloomActive =
      settings.bloomEnabled &&
      settings.viewType === 0 &&
      settings.bloomIntensity > 0.001 &&
      this.bloomTargets !== null;

    if (bloomActive && this.bloomTargets) {
      const [b0, b1] = this.bloomTargets;
      const colorBounds = computeSubRectUvBounds(
        this.width,
        this.height,
        this.allocWidth,
        this.allocHeight
      );
      const bloomBounds = computeSubRectUvBounds(
        this.bloomWidth,
        this.bloomHeight,
        this.allocBloomWidth,
        this.allocBloomHeight
      );
      gl.viewport(0, 0, this.bloomWidth, this.bloomHeight);

      gl.bindFramebuffer(gl.FRAMEBUFFER, b0.fbo);
      gl.useProgram(this.bloomExtractProgram);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, displayInputTex);
      gl.uniform1i(this.getUniform(this.bloomExtractProgram, 'u_colorTex'), 0);
      gl.uniform2f(
        this.getUniform(this.bloomExtractProgram, 'u_texelSize'),
        colorBounds.stepX,
        colorBounds.stepY
      );
      gl.uniform1f(
        this.getUniform(this.bloomExtractProgram, 'u_bloomThreshold'),
        settings.bloomThreshold
      );
      gl.uniform2f(
        this.getUniform(this.bloomExtractProgram, 'u_uvScale'),
        colorBounds.scaleX,
        colorBounds.scaleY
      );
      gl.uniform2f(
        this.getUniform(this.bloomExtractProgram, 'u_uvMax'),
        colorBounds.maxU,
        colorBounds.maxV
      );
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      gl.useProgram(this.bloomBlurProgram);
      const stepX = bloomBounds.stepX;
      const stepY = bloomBounds.stepY;
      const blurSteps: [number, number][] = [
        [stepX, 0],
        [0, stepY],
        [stepX * 1.8, 0],
        [0, stepY * 1.8],
      ];
      gl.uniform2f(
        this.getUniform(this.bloomBlurProgram, 'u_uvScale'),
        bloomBounds.scaleX,
        bloomBounds.scaleY
      );
      gl.uniform2f(
        this.getUniform(this.bloomBlurProgram, 'u_uvMax'),
        bloomBounds.maxU,
        bloomBounds.maxV
      );
      let srcTex = b0.tex;
      for (let i = 0; i < blurSteps.length; i++) {
        const dst = i % 2 === 0 ? b1 : b0;
        gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, srcTex);
        gl.uniform1i(this.getUniform(this.bloomBlurProgram, 'u_tex'), 0);
        gl.uniform2f(
          this.getUniform(this.bloomBlurProgram, 'u_texelStep'),
          blurSteps[i][0],
          blurSteps[i][1]
        );
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        srcTex = dst.tex;
      }
      bloomTexToBind = srcTex;
    }

    // Display pass to full canvas backing store (handles smooth sub-rect upscale during motion)
    const dispColorBounds = computeSubRectUvBounds(
      this.width,
      this.height,
      this.allocWidth,
      this.allocHeight
    );
    const dispBloomBounds = bloomActive
      ? computeSubRectUvBounds(
          this.bloomWidth,
          this.bloomHeight,
          this.allocBloomWidth,
          this.allocBloomHeight
        )
      : { scaleX: 1, scaleY: 1, maxU: 1, maxV: 1 };

    gl.viewport(0, 0, this.allocWidth, this.allocHeight);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.useProgram(this.displayProgram);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, displayInputTex);
    gl.uniform1i(this.getUniform(this.displayProgram, 'u_colorTex'), 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, currentSet.momentsTex);
    gl.uniform1i(this.getUniform(this.displayProgram, 'u_momentsTex'), 1);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, currentSet.normalTex);
    gl.uniform1i(this.getUniform(this.displayProgram, 'u_normalTex'), 2);

    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, currentSet.albedoTex);
    gl.uniform1i(this.getUniform(this.displayProgram, 'u_albedoTex'), 3);

    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D, bloomTexToBind);
    gl.uniform1i(this.getUniform(this.displayProgram, 'u_bloomTex'), 4);

    gl.uniform1i(this.getUniform(this.displayProgram, 'u_viewType'), settings.viewType);
    gl.uniform1f(this.getUniform(this.displayProgram, 'u_noiseFloor'), settings.noiseFloor);
    gl.uniform1f(this.getUniform(this.displayProgram, 'u_exposure'), settings.exposure);
    const toneMapperIdx =
      settings.toneMapper === 'agx' ? 1 : settings.toneMapper === 'reinhard' ? 2 : 0;
    gl.uniform1i(this.getUniform(this.displayProgram, 'u_toneMapper'), toneMapperIdx);
    gl.uniform1i(
      this.getUniform(this.displayProgram, 'u_bloomEnabled'),
      settings.bloomEnabled ? 1 : 0
    );
    gl.uniform1f(
      this.getUniform(this.displayProgram, 'u_bloomIntensity'),
      settings.bloomIntensity
    );
    gl.uniform1f(this.getUniform(this.displayProgram, 'u_contrast'), settings.contrast);
    gl.uniform1f(this.getUniform(this.displayProgram, 'u_saturation'), settings.saturation);
    gl.uniform1f(this.getUniform(this.displayProgram, 'u_temperature'), settings.temperature);
    gl.uniform1f(this.getUniform(this.displayProgram, 'u_vignette'), settings.vignette);
    gl.uniform1f(
      this.getUniform(this.displayProgram, 'u_chromaticAberration'),
      settings.chromaticAberration
    );
    gl.uniform1f(
      this.getUniform(this.displayProgram, 'u_lensDistortion'),
      settings.lensDistortion
    );
    gl.uniform2f(
      this.getUniform(this.displayProgram, 'u_colorUvScale'),
      dispColorBounds.scaleX,
      dispColorBounds.scaleY
    );
    gl.uniform2f(
      this.getUniform(this.displayProgram, 'u_colorUvMax'),
      dispColorBounds.maxU,
      dispColorBounds.maxV
    );
    gl.uniform2f(
      this.getUniform(this.displayProgram, 'u_bloomUvScale'),
      dispBloomBounds.scaleX,
      dispBloomBounds.scaleY
    );
    gl.uniform2f(
      this.getUniform(this.displayProgram, 'u_bloomUvMax'),
      dispBloomBounds.maxU,
      dispBloomBounds.maxV
    );

    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);

    if (displayQuery && ext) {
      gl.endQuery(ext.TIME_ELAPSED_EXT);
    }

    if (traceQuery || denoiseQuery || displayQuery) {
      this.pendingFrames.push({
        frameSeq,
        traceQuery,
        denoiseQuery,
        displayQuery,
        traceActive: traceNewSample,
        denoiseActive,
        displayActive: true,
      });
    }

    if (useSyncProbe) {
      gl.finish();
      const dispCpuMs = performance.now() - dispStart;
      this.hasSyncProbe = true;
      this.nextSyncProbeAt = performance.now() + 400;
      this.latestTimings = smoothPassTimings(
        this.latestTimings,
        {
          traceMs: traceCpuMs,
          denoiseMs: denoiseCpuMs,
          displayMs: dispCpuMs,
          totalFrameMs: traceCpuMs + denoiseCpuMs + dispCpuMs,
          isGpuTimer: false,
        },
        0.45,
        {
          trace: traceNewSample,
          denoise: denoiseActive,
          display: true,
        }
      );
    } else if (!gpuTimerActive && this.hasSyncProbe) {
      if (!traceNewSample && this.latestTimings.traceMs > 0) {
        this.latestTimings = {
          ...this.latestTimings,
          traceMs: 0,
          totalFrameMs: this.latestTimings.denoiseMs + this.latestTimings.displayMs,
        };
      }
      if (!denoiseActive && this.latestTimings.denoiseMs > 0) {
        this.latestTimings = {
          ...this.latestTimings,
          denoiseMs: 0,
          totalFrameMs: this.latestTimings.traceMs + this.latestTimings.displayMs,
        };
      }
    }

    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    if (sync) {
      this.fenceRing.push({
        sync,
        rays: !plan.skipTrace ? plan.raysThisTurn : 0,
        tStart: nowMs,
      });
    }
    gl.flush();
  }

  public exportPNG(sceneName: string) {
    const timeStr = this.getCurrentRenderTime().toFixed(2);
    const safeName = sceneName.toLowerCase().replace(/[^a-z0-9]+/g, '_');
    const filename = `${safeName}_${timeStr}s_${this.globalSampleCount}spp.png`;
    this.canvas.toBlob((blob) => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      a.click();
      URL.revokeObjectURL(url);
    }, 'image/png');
  }

  public dispose() {
    if (this.isDisposed) return;
    this.isDisposed = true;
    const gl = this.gl;
    for (const f of this.fenceRing) gl.deleteSync(f.sync);
    this.fenceRing = [];
    for (const frame of this.pendingFrames) this.deleteFrameQueries(frame);
    this.pendingFrames = [];
    if (this.pingPong) {
      for (const set of this.pingPong) {
        gl.deleteFramebuffer(set.fbo);
        gl.deleteTexture(set.accumTex);
        gl.deleteTexture(set.momentsTex);
        gl.deleteTexture(set.normalTex);
        gl.deleteTexture(set.albedoTex);
      }
    }
    if (this.denoiseTargets) {
      for (const d of this.denoiseTargets) {
        gl.deleteFramebuffer(d.fbo);
        gl.deleteTexture(d.tex);
      }
    }
    if (this.bloomTargets) {
      for (const b of this.bloomTargets) {
        gl.deleteFramebuffer(b.fbo);
        gl.deleteTexture(b.tex);
      }
    }
    gl.deleteTexture(this.surfaceMapsTex);
    gl.deleteTexture(this.envTex);
    gl.deleteTexture(this.envCdfTex);
    gl.deleteFramebuffer(this.nishitaSkyFbo);
    gl.deleteTexture(this.nishitaSkyTex);
    gl.deleteTexture(this.blackBloomTex);
    gl.deleteProgram(this.tracerProgram);
    gl.deleteProgram(this.nishitaBakeProgram);
    gl.deleteProgram(this.denoiseProgram);
    gl.deleteProgram(this.bloomExtractProgram);
    gl.deleteProgram(this.bloomBlurProgram);
    gl.deleteProgram(this.displayProgram);
    gl.deleteVertexArray(this.vao);
    this.uniformCache.clear();
  }
}
