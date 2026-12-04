import { DecodedHDRI, floatToHalf } from './hdriLoader';
import { hexToLinearRGB } from './bvhBuilder';
import { computeCameraBasis, LightsUploadInfo, PassTimings, PathTracerBackend } from './pathTracerBackend';
import {
  assembleVramStats,
  computeAvailableVramBytes,
  getBrowserDeviceMemoryGb,
  smoothPassTimings,
} from './profilerUtils';
import {
  computeRenderDispatchPlan,
  computeScaledDimensions,
  computeSubRectUvBounds,
  RESTIR_GBUF_BYTES_PER_PIXEL,
  RESTIR_RESERVOIR_BYTES_PER_PIXEL,
  ScaledRenderDimensions,
  shouldEnableRestir,
} from './stabilityUtils';
import {
  decodeImageToTextureLayer,
  MAX_TEXTURE_LAYERS,
  TEXTURE_ARRAY_SIZE,
} from './textureRegistry';
import {
  BVHBuildResult,
  CameraState,
  GraphicsBackendType,
  RenderSettings,
  TextureChannel,
  VramStats,
} from './types';
import {
  BLOOM_BLUR_WGSL,
  BLOOM_EXTRACT_WGSL,
  buildTracerComputeWGSL,
  DISPLAY_WGSL,
  NISHITA_BAKE_WGSL,
  RESTIR_SPATIAL_WGSL,
  RESTIR_TEMPORAL_WGSL,
  SVGF_ATROUS_WGSL,
  SVGF_PREPARE_WGSL,
} from './webgpuShaders';

const MAX_RAYS_PER_PIXEL = 8;
const MAX_ATROUS_PASSES = 4;
const TIMESTAMP_COUNT = 6;
const TIMESTAMP_RING_SIZE = 3;

interface PingPongTargets {
  accumTex: GPUTexture;
  accumView: GPUTextureView;
  momentsTex: GPUTexture;
  momentsView: GPUTextureView;
  normalTex: GPUTexture;
  normalView: GPUTextureView;
  albedoTex: GPUTexture;
  albedoView: GPUTextureView;
}

interface TextureTarget2D {
  tex: GPUTexture;
  view: GPUTextureView;
}

interface TimestampReadbackSlot {
  buffer: GPUBuffer;
  inFlight: boolean;
}

function makeMinBuffer(device: GPUDevice, byteLength: number, usage: GPUBufferUsageFlags): GPUBuffer {
  const safeSize = Math.max(16, Math.ceil(byteLength / 16) * 16);
  return device.createBuffer({ size: safeSize, usage });
}

export class PathTracerWebGPU implements PathTracerBackend {
  public readonly backendType: GraphicsBackendType = 'webgpu';
  public readonly denoiserLabel = 'SVGF';
  public readonly isSoftwareGl = false;

  private canvas: HTMLCanvasElement;
  private context: GPUCanvasContext;
  private canvasFormat: GPUTextureFormat;
  private device: GPUDevice;
  private maxTextureSize: number;
  private adapterMaxBufferSize: number;
  private isDisposed = false;

  private nishitaPipeline: GPUComputePipeline;
  private nishitaBGL: GPUBindGroupLayout;

  private tracerPipeline: GPUComputePipeline;
  private tracerBGL0: GPUBindGroupLayout;
  private tracerBGL1: GPUBindGroupLayout;
  private tracerBGL2: GPUBindGroupLayout;

  private restirTemporalPipeline: GPUComputePipeline;
  private restirTemporalBGL0: GPUBindGroupLayout;
  private restirBGL1: GPUBindGroupLayout;
  private restirTemporalBGL2: GPUBindGroupLayout;

  private restirSpatialPipeline: GPUComputePipeline;
  private restirSpatialBGL0: GPUBindGroupLayout;

  private svgfPreparePipeline: GPUComputePipeline;
  private svgfPrepareBGL: GPUBindGroupLayout;

  private svgfAtrousPipeline: GPUComputePipeline;
  private svgfAtrousBGL: GPUBindGroupLayout;

  private bloomExtractPipeline: GPUComputePipeline;
  private bloomExtractBGL: GPUBindGroupLayout;

  private bloomBlurPipeline: GPUComputePipeline;
  private bloomBlurBGL: GPUBindGroupLayout;

  private displayPipeline: GPURenderPipeline;
  private displayBGL: GPUBindGroupLayout;

  // Samplers
  private surfaceSampler: GPUSampler;
  private envSampler: GPUSampler;
  private bloomSampler: GPUSampler;

  // Scene Storage Buffers (merged to stay within 8-storage-buffer-per-stage limit)
  private vertNormalsBuffer: GPUBuffer;
  private uvTangentsBuffer: GPUBuffer;
  private trianglesBuffer: GPUBuffer;
  private primitivesBuffer: GPUBuffer;
  private matLightsBuffer: GPUBuffer;
  private nodesBuffer: GPUBuffer;
  private vertexTexelCount = 1;
  private matVec4Count = 16;
  private lastMaterialsData: Float32Array<ArrayBufferLike> = new Float32Array(64);
  private lastLightsData: Float32Array<ArrayBufferLike> = new Float32Array(4);
  private tracerGroup1!: GPUBindGroup;
  private restirGroup1!: GPUBindGroup;

  // Uniform Buffers
  private nishitaUniformBuffer: GPUBuffer;
  private tracerUniformBuffers: GPUBuffer[] = [];
  private svgfPrepareUniformBuffer: GPUBuffer;
  private svgfAtrousUniformBuffers: GPUBuffer[] = [];
  private bloomExtractUniformBuffer: GPUBuffer;
  private bloomBlurUniformBuffers: GPUBuffer[] = [];
  private displayUniformBuffer: GPUBuffer;

  // Textures & Environment
  private surfaceMapsTex: GPUTexture;
  private surfaceMapsView: GPUTextureView;
  private surfaceTexSize = TEXTURE_ARRAY_SIZE;

  private envTex: GPUTexture;
  private envView: GPUTextureView;
  private envWidth = 1;
  private envHeight = 1;
  private envCdfTex: GPUTexture;
  private envCdfView: GPUTextureView;
  private envCdfWidth = 1;
  private envCdfHeight = 1;
  private nishitaSkyTex: GPUTexture;
  private nishitaSkyView: GPUTextureView;
  private nishitaWidth = 512;
  private nishitaHeight = 256;
  private lastNishitaKey = '';
  private hasCustomHdri = false;
  private blackBloomTarget: TextureTarget2D;

  // Render Targets & ReSTIR Per-Pixel Buffers (resolution-dependent)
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
  private pingPong: [PingPongTargets, PingPongTargets] | null = null;
  private denoiseTargets: [TextureTarget2D, TextureTarget2D] | null = null;
  private bloomTargets: [TextureTarget2D, TextureTarget2D] | null = null;
  private restirGBuffer: GPUBuffer;
  private reservoirBuffers: [GPUBuffer, GPUBuffer];
  private canUseRestir = true;
  private readIdx = 0;

  // Cached Bind Groups (cleared on resize/buffer reallocation)
  private tracerGroup0Cache: (GPUBindGroup | null)[][] = [[], []];
  private tracerGroup2Standard: GPUBindGroup | null = null;
  private tracerGroup2Nishita: GPUBindGroup | null = null;
  private restirGroup2Standard: GPUBindGroup | null = null;
  private restirGroup2Nishita: GPUBindGroup | null = null;
  private restirTemporalGroup0Cache = new Map<string, GPUBindGroup>();
  private restirSpatialGroup0Cache = new Map<string, GPUBindGroup>();
  private svgfPrepareGroups: [GPUBindGroup | null, GPUBindGroup | null] = [null, null];
  private svgfAtrousGroups: GPUBindGroup[] = [];
  private bloomExtractGroupCache = new Map<GPUTexture, GPUBindGroup>();
  private bloomBlurGroups: GPUBindGroup[] = [];
  private displayGroupCache = new Map<string, GPUBindGroup>();

  // Scene Light Metadata
  private totalLightCount = 0;
  private totalLightArea = 0;
  private totalLightFlux = 0;

  // Temporal Camera State
  private hasPrevFrame = false;
  private prevCamPos: [number, number, number] = [0, 0, 0];
  private prevCamForward: [number, number, number] = [0, 0, 1];
  private prevCamRight: [number, number, number] = [1, 0, 0];
  private prevCamUp: [number, number, number] = [0, 1, 0];
  private prevPlaneSize: [number, number] = [1, 1];

  public globalSampleCount = 0;
  public frameID = 0;
  private lastRestartTime = performance.now();
  private lastRenderSettings: RenderSettings | null = null;

  // GPU Queue Backpressure & Profiling
  private inFlightSubmits = 0;
  private avgRayMs = 0;
  private hasTimestampQuery: boolean;
  private querySet: GPUQuerySet | null = null;
  private queryResolveBuffer: GPUBuffer | null = null;
  private queryReadbackRing: TimestampReadbackSlot[] = [];
  private zeroTimestampFrames = 0;
  private timestampReliable = true;
  private nextQueueProbeAt = 0;
  private queueProbePending = false;
  private latestTimings: PassTimings = {
    traceMs: 0,
    denoiseMs: 0,
    displayMs: 0,
    totalFrameMs: 0,
    isGpuTimer: false,
  };

  private constructor(
    canvas: HTMLCanvasElement,
    context: GPUCanvasContext,
    canvasFormat: GPUTextureFormat,
    device: GPUDevice,
    pipelines: {
      nishitaPipeline: GPUComputePipeline;
      nishitaBGL: GPUBindGroupLayout;
      tracerPipeline: GPUComputePipeline;
      tracerBGL0: GPUBindGroupLayout;
      tracerBGL1: GPUBindGroupLayout;
      tracerBGL2: GPUBindGroupLayout;
      restirTemporalPipeline: GPUComputePipeline;
      restirTemporalBGL0: GPUBindGroupLayout;
      restirBGL1: GPUBindGroupLayout;
      restirTemporalBGL2: GPUBindGroupLayout;
      restirSpatialPipeline: GPUComputePipeline;
      restirSpatialBGL0: GPUBindGroupLayout;
      svgfPreparePipeline: GPUComputePipeline;
      svgfPrepareBGL: GPUBindGroupLayout;
      svgfAtrousPipeline: GPUComputePipeline;
      svgfAtrousBGL: GPUBindGroupLayout;
      bloomExtractPipeline: GPUComputePipeline;
      bloomExtractBGL: GPUBindGroupLayout;
      bloomBlurPipeline: GPUComputePipeline;
      bloomBlurBGL: GPUBindGroupLayout;
      displayPipeline: GPURenderPipeline;
      displayBGL: GPUBindGroupLayout;
    },
    adapterMaxBufferSize: number
  ) {
    this.canvas = canvas;
    this.context = context;
    this.canvasFormat = canvasFormat;
    this.device = device;
    this.maxTextureSize = Math.min(8192, device.limits.maxTextureDimension2D || 8192);
    this.adapterMaxBufferSize = adapterMaxBufferSize;

    this.nishitaPipeline = pipelines.nishitaPipeline;
    this.nishitaBGL = pipelines.nishitaBGL;
    this.tracerPipeline = pipelines.tracerPipeline;
    this.tracerBGL0 = pipelines.tracerBGL0;
    this.tracerBGL1 = pipelines.tracerBGL1;
    this.tracerBGL2 = pipelines.tracerBGL2;
    this.restirTemporalPipeline = pipelines.restirTemporalPipeline;
    this.restirTemporalBGL0 = pipelines.restirTemporalBGL0;
    this.restirBGL1 = pipelines.restirBGL1;
    this.restirTemporalBGL2 = pipelines.restirTemporalBGL2;
    this.restirSpatialPipeline = pipelines.restirSpatialPipeline;
    this.restirSpatialBGL0 = pipelines.restirSpatialBGL0;
    this.svgfPreparePipeline = pipelines.svgfPreparePipeline;
    this.svgfPrepareBGL = pipelines.svgfPrepareBGL;
    this.svgfAtrousPipeline = pipelines.svgfAtrousPipeline;
    this.svgfAtrousBGL = pipelines.svgfAtrousBGL;
    this.bloomExtractPipeline = pipelines.bloomExtractPipeline;
    this.bloomExtractBGL = pipelines.bloomExtractBGL;
    this.bloomBlurPipeline = pipelines.bloomBlurPipeline;
    this.bloomBlurBGL = pipelines.bloomBlurBGL;
    this.displayPipeline = pipelines.displayPipeline;
    this.displayBGL = pipelines.displayBGL;

    this.surfaceSampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
    });
    this.envSampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'clamp-to-edge',
    });
    this.bloomSampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    // Allocate initial minimal storage buffers
    const storageUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    this.vertNormalsBuffer = makeMinBuffer(device, 32, storageUsage);
    this.uvTangentsBuffer = makeMinBuffer(device, 32, storageUsage);
    this.trianglesBuffer = makeMinBuffer(device, 16, storageUsage);
    this.primitivesBuffer = makeMinBuffer(device, 144, storageUsage);
    this.matLightsBuffer = makeMinBuffer(device, 272, storageUsage);
    this.nodesBuffer = makeMinBuffer(device, 32, storageUsage);
    this.restirGBuffer = makeMinBuffer(device, RESTIR_GBUF_BYTES_PER_PIXEL, storageUsage);
    this.reservoirBuffers = [
      makeMinBuffer(device, RESTIR_RESERVOIR_BYTES_PER_PIXEL, storageUsage),
      makeMinBuffer(device, RESTIR_RESERVOIR_BYTES_PER_PIXEL, storageUsage),
    ];
    this.rebuildSceneBindGroups();

    // Pre-allocate uniform buffers
    const uniUsage = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    this.nishitaUniformBuffer = makeMinBuffer(device, 32, uniUsage);
    for (let r = 0; r < MAX_RAYS_PER_PIXEL; r++) {
      this.tracerUniformBuffers.push(makeMinBuffer(device, 304, uniUsage));
    }
    this.svgfPrepareUniformBuffer = makeMinBuffer(device, 32, uniUsage);
    for (let s = 0; s < MAX_ATROUS_PASSES; s++) {
      this.svgfAtrousUniformBuffers.push(makeMinBuffer(device, 48, uniUsage));
    }
    this.bloomExtractUniformBuffer = makeMinBuffer(device, 32, uniUsage);
    for (let i = 0; i < 4; i++) {
      this.bloomBlurUniformBuffers.push(makeMinBuffer(device, 32, uniUsage));
    }
    this.displayUniformBuffer = makeMinBuffer(device, 80, uniUsage);

    // Initialize surface textures + environment textures
    this.surfaceMapsTex = this.createSurfaceTextureArray();
    this.surfaceMapsView = this.surfaceMapsTex.createView({
      dimension: '2d-array',
      arrayLayerCount: MAX_TEXTURE_LAYERS * 4,
    });

    const envInit = this.createPlaceholderEnvTex();
    this.envTex = envInit.tex;
    this.envView = envInit.view;

    const cdfInit = this.createPlaceholderCdfTex();
    this.envCdfTex = cdfInit.tex;
    this.envCdfView = cdfInit.view;

    this.nishitaSkyTex = device.createTexture({
      size: [this.nishitaWidth, this.nishitaHeight, 1],
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });
    this.nishitaSkyView = this.nishitaSkyTex.createView();

    const blackTex = device.createTexture({
      size: [1, 1, 1],
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture(
      { texture: blackTex },
      new Uint16Array([0, 0, 0, floatToHalf(1.0)]),
      { bytesPerRow: 8, rowsPerImage: 1 },
      { width: 1, height: 1, depthOrArrayLayers: 1 }
    );
    this.blackBloomTarget = { tex: blackTex, view: blackTex.createView() };

    this.rebuildEnvBindGroups();

    // Timestamp queries if supported by device
    this.hasTimestampQuery = device.features.has('timestamp-query');
    if (this.hasTimestampQuery) {
      this.querySet = device.createQuerySet({
        type: 'timestamp',
        count: TIMESTAMP_COUNT,
      });
      this.queryResolveBuffer = device.createBuffer({
        size: TIMESTAMP_COUNT * 8,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      for (let i = 0; i < TIMESTAMP_RING_SIZE; i++) {
        this.queryReadbackRing.push({
          buffer: device.createBuffer({
            size: TIMESTAMP_COUNT * 8,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
          }),
          inFlight: false,
        });
      }
    }

    this.resize(this.baseWidth, this.baseHeight, 1);
    this.loadImageTextures();
  }

  public static async create(
    canvas: HTMLCanvasElement,
    adapter: GPUAdapter,
    device: GPUDevice
  ): Promise<PathTracerWebGPU> {
    const preferredFormat = navigator.gpu.getPreferredCanvasFormat();
    const maxBounces = 32;

    const createShaderChecked = async (label: string, code: string): Promise<GPUShaderModule> => {
      const mod = device.createShaderModule({ label, code });
      const info = await mod.getCompilationInfo();
      const errors = info.messages.filter((m) => m.type === 'error');
      if (errors.length > 0) {
        const msg = errors.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join('; ');
        throw new Error(`WGSL compile error (${label}): ${msg}`);
      }
      return mod;
    };

    const [
      nishitaMod,
      tracerMod,
      restirTemporalMod,
      restirSpatialMod,
      svgfPrepareMod,
      svgfAtrousMod,
      bloomExtractMod,
      bloomBlurMod,
      displayMod,
    ] = await Promise.all([
      createShaderChecked('nishita-bake', NISHITA_BAKE_WGSL),
      createShaderChecked('path-tracer', buildTracerComputeWGSL(maxBounces)),
      createShaderChecked('restir-temporal', RESTIR_TEMPORAL_WGSL),
      createShaderChecked('restir-spatial', RESTIR_SPATIAL_WGSL),
      createShaderChecked('svgf-prepare', SVGF_PREPARE_WGSL),
      createShaderChecked('svgf-atrous', SVGF_ATROUS_WGSL),
      createShaderChecked('bloom-extract', BLOOM_EXTRACT_WGSL),
      createShaderChecked('bloom-blur', BLOOM_BLUR_WGSL),
      createShaderChecked('display', DISPLAY_WGSL),
    ]);

    // 1. Nishita Bake Pipeline
    const nishitaBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba16float' },
        },
      ],
    });
    const nishitaPipeline = await device.createComputePipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [nishitaBGL] }),
      compute: { module: nishitaMod, entryPoint: 'main' },
    });

    // 2. Path Tracer Compute Pipeline (6 read-only + 1 read_write G-buffer, 4 write-only textures)
    const tracerBGL0 = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        {
          binding: 5,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba32float' },
        },
        {
          binding: 6,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba32float' },
        },
        {
          binding: 7,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba32float' },
        },
        {
          binding: 8,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba32float' },
        },
      ],
    });
    const tracerBGL1 = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const tracerBGL2 = device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'float', viewDimension: '2d-array' },
        },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
      ],
    });
    const tracerPipeline = await device.createComputePipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [tracerBGL0, tracerBGL1, tracerBGL2] }),
      compute: { module: tracerMod, entryPoint: 'main' },
    });

    // 2b. ReSTIR DI Temporal & Spatial Reuse Pipelines (3 storage in group0 + 5 in group1 = 8 <= 8)
    const restirBGL1 = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });
    const restirTemporalBGL0 = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
      ],
    });
    const restirTemporalBGL2 = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
      ],
    });
    const restirTemporalPipeline = await device.createComputePipelineAsync({
      layout: device.createPipelineLayout({
        bindGroupLayouts: [restirTemporalBGL0, restirBGL1, restirTemporalBGL2],
      }),
      compute: { module: restirTemporalMod, entryPoint: 'main' },
    });

    const restirSpatialBGL0 = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        {
          binding: 7,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba32float' },
        },
        {
          binding: 8,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba32float' },
        },
      ],
    });
    const restirSpatialPipeline = await device.createComputePipelineAsync({
      layout: device.createPipelineLayout({
        bindGroupLayouts: [restirSpatialBGL0, restirBGL1],
      }),
      compute: { module: restirSpatialMod, entryPoint: 'main' },
    });

    // 3. SVGF Prepare Pipeline
    const svgfPrepareBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        {
          binding: 5,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba32float' },
        },
      ],
    });
    const svgfPreparePipeline = await device.createComputePipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [svgfPrepareBGL] }),
      compute: { module: svgfPrepareMod, entryPoint: 'main' },
    });

    // 4. SVGF À-Trous Pipeline
    const svgfAtrousBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        {
          binding: 4,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba32float' },
        },
      ],
    });
    const svgfAtrousPipeline = await device.createComputePipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [svgfAtrousBGL] }),
      compute: { module: svgfAtrousMod, entryPoint: 'main' },
    });

    // 5. Bloom Extract Pipeline
    const bloomExtractBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float' } },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba16float' },
        },
      ],
    });
    const bloomExtractPipeline = await device.createComputePipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [bloomExtractBGL] }),
      compute: { module: bloomExtractMod, entryPoint: 'main' },
    });

    // 6. Bloom Blur Pipeline
    const bloomBlurBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba16float' },
        },
      ],
    });
    const bloomBlurPipeline = await device.createComputePipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [bloomBlurBGL] }),
      compute: { module: bloomBlurMod, entryPoint: 'main' },
    });

    // 7. Display Render Pipeline
    const displayBGL = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    const displayPipeline = await device.createRenderPipelineAsync({
      layout: device.createPipelineLayout({ bindGroupLayouts: [displayBGL] }),
      vertex: { module: displayMod, entryPoint: 'vsMain' },
      fragment: {
        module: displayMod,
        entryPoint: 'fsMain',
        targets: [{ format: preferredFormat }],
      },
      primitive: { topology: 'triangle-list' },
    });

    const adapterMaxBufferSize = adapter.limits.maxBufferSize || 0;

    const context = canvas.getContext('webgpu');
    if (!context) {
      throw new Error('Failed to acquire WebGPU canvas context.');
    }
    context.configure({
      device,
      format: preferredFormat,
      alphaMode: 'opaque',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });

    return new PathTracerWebGPU(
      canvas,
      context,
      preferredFormat,
      device,
      {
        nishitaPipeline,
        nishitaBGL,
        tracerPipeline,
        tracerBGL0,
        tracerBGL1,
        tracerBGL2,
        restirTemporalPipeline,
        restirTemporalBGL0,
        restirBGL1,
        restirTemporalBGL2,
        restirSpatialPipeline,
        restirSpatialBGL0,
        svgfPreparePipeline,
        svgfPrepareBGL,
        svgfAtrousPipeline,
        svgfAtrousBGL,
        bloomExtractPipeline,
        bloomExtractBGL,
        bloomBlurPipeline,
        bloomBlurBGL,
        displayPipeline,
        displayBGL,
      },
      adapterMaxBufferSize
    );
  }

  private rebuildSceneBindGroups() {
    this.tracerGroup1 = this.device.createBindGroup({
      layout: this.tracerBGL1,
      entries: [
        { binding: 0, resource: { buffer: this.vertNormalsBuffer } },
        { binding: 1, resource: { buffer: this.uvTangentsBuffer } },
        { binding: 2, resource: { buffer: this.trianglesBuffer } },
        { binding: 3, resource: { buffer: this.primitivesBuffer } },
        { binding: 4, resource: { buffer: this.matLightsBuffer } },
        { binding: 5, resource: { buffer: this.nodesBuffer } },
        { binding: 6, resource: { buffer: this.restirGBuffer } },
      ],
    });
    this.restirGroup1 = this.device.createBindGroup({
      layout: this.restirBGL1,
      entries: [
        { binding: 0, resource: { buffer: this.vertNormalsBuffer } },
        { binding: 1, resource: { buffer: this.trianglesBuffer } },
        { binding: 2, resource: { buffer: this.primitivesBuffer } },
        { binding: 3, resource: { buffer: this.matLightsBuffer } },
        { binding: 4, resource: { buffer: this.nodesBuffer } },
      ],
    });
  }

  private rebuildEnvBindGroups() {
    this.tracerGroup2Standard = this.device.createBindGroup({
      layout: this.tracerBGL2,
      entries: [
        { binding: 0, resource: this.surfaceMapsView },
        { binding: 1, resource: this.surfaceSampler },
        { binding: 2, resource: this.envView },
        { binding: 3, resource: this.envSampler },
        { binding: 4, resource: this.envCdfView },
      ],
    });
    this.tracerGroup2Nishita = this.device.createBindGroup({
      layout: this.tracerBGL2,
      entries: [
        { binding: 0, resource: this.surfaceMapsView },
        { binding: 1, resource: this.surfaceSampler },
        { binding: 2, resource: this.nishitaSkyView },
        { binding: 3, resource: this.envSampler },
        { binding: 4, resource: this.envCdfView },
      ],
    });
    this.restirGroup2Standard = this.device.createBindGroup({
      layout: this.restirTemporalBGL2,
      entries: [
        { binding: 0, resource: this.envView },
        { binding: 1, resource: this.envSampler },
        { binding: 2, resource: this.envCdfView },
      ],
    });
    this.restirGroup2Nishita = this.device.createBindGroup({
      layout: this.restirTemporalBGL2,
      entries: [
        { binding: 0, resource: this.nishitaSkyView },
        { binding: 1, resource: this.envSampler },
        { binding: 2, resource: this.envCdfView },
      ],
    });
  }

  private createSurfaceTextureArray(): GPUTexture {
    const size = this.surfaceTexSize;
    const totalLayers = MAX_TEXTURE_LAYERS * 4;
    const tex = this.device.createTexture({
      size: [size, size, totalLayers],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });

    const white = new Uint8Array(size * size * 4);
    white.fill(255);
    const flatNorm = new Uint8Array(size * size * 4);
    for (let i = 0; i < size * size; i++) {
      flatNorm[i * 4 + 0] = 128;
      flatNorm[i * 4 + 1] = 128;
      flatNorm[i * 4 + 2] = 255;
      flatNorm[i * 4 + 3] = 255;
    }

    const writeLayer = (z: number, data: Uint8Array<ArrayBuffer>) => {
      this.device.queue.writeTexture(
        { texture: tex, origin: { x: 0, y: 0, z } },
        data,
        { bytesPerRow: size * 4, rowsPerImage: size },
        { width: size, height: size, depthOrArrayLayers: 1 }
      );
    };

    writeLayer(0, white);
    writeLayer(MAX_TEXTURE_LAYERS, flatNorm);
    writeLayer(MAX_TEXTURE_LAYERS * 2, white);
    writeLayer(MAX_TEXTURE_LAYERS * 3, white);
    return tex;
  }

  private createPlaceholderEnvTex(): TextureTarget2D {
    const tex = this.device.createTexture({
      size: [1, 1, 1],
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const px = new Uint16Array([
      floatToHalf(0.2),
      floatToHalf(0.2),
      floatToHalf(0.2),
      floatToHalf(1.0),
    ]);
    this.device.queue.writeTexture(
      { texture: tex },
      px,
      { bytesPerRow: 8, rowsPerImage: 1 },
      { width: 1, height: 1, depthOrArrayLayers: 1 }
    );
    return { tex, view: tex.createView() };
  }

  private createPlaceholderCdfTex(): TextureTarget2D {
    const tex = this.device.createTexture({
      size: [1, 1, 1],
      format: 'rgba32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture: tex },
      new Float32Array([1, 1, 1, 1]),
      { bytesPerRow: 16, rowsPerImage: 1 },
      { width: 1, height: 1, depthOrArrayLayers: 1 }
    );
    return { tex, view: tex.createView() };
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

    this.device.queue.writeTexture(
      { texture: this.surfaceMapsTex, origin: { x: 0, y: 0, z: zOffset } },
      uploadPixels.buffer,
      {
        offset: uploadPixels.byteOffset,
        bytesPerRow: size * 4,
        rowsPerImage: size,
      },
      { width: size, height: size, depthOrArrayLayers: 1 }
    );

    this.hasPrevFrame = false;
    this.clearAccumulator();
  }

  public uploadCustomHDRI(decoded: DecodedHDRI) {
    if (this.isDisposed) return;
    this.envTex.destroy();
    this.envCdfTex.destroy();

    this.envTex = this.device.createTexture({
      size: [decoded.width, decoded.height, 1],
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.envWidth = decoded.width;
    this.envHeight = decoded.height;
    this.device.queue.writeTexture(
      { texture: this.envTex },
      decoded.halfRGBA.buffer,
      {
        offset: decoded.halfRGBA.byteOffset,
        bytesPerRow: decoded.width * 8,
        rowsPerImage: decoded.height,
      },
      { width: decoded.width, height: decoded.height, depthOrArrayLayers: 1 }
    );
    this.envView = this.envTex.createView();

    this.envCdfTex = this.device.createTexture({
      size: [decoded.cdfWidth, decoded.cdfHeight, 1],
      format: 'rgba32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.envCdfWidth = decoded.cdfWidth;
    this.envCdfHeight = decoded.cdfHeight;
    this.device.queue.writeTexture(
      { texture: this.envCdfTex },
      decoded.cdfData.buffer,
      {
        offset: decoded.cdfData.byteOffset,
        bytesPerRow: decoded.cdfWidth * 16,
        rowsPerImage: decoded.cdfHeight,
      },
      { width: decoded.cdfWidth, height: decoded.cdfHeight, depthOrArrayLayers: 1 }
    );
    this.envCdfView = this.envCdfTex.createView();

    this.rebuildEnvBindGroups();
    this.hasCustomHdri = true;
    this.hasPrevFrame = false;
    this.clearAccumulator();
  }

  public clearCustomHDRI() {
    this.hasCustomHdri = false;
    this.hasPrevFrame = false;
    this.clearAccumulator();
  }

  private ensureStorageBuffer(
    current: GPUBuffer,
    data: ArrayBufferView
  ): { buffer: GPUBuffer; reallocated: boolean } {
    const needed = Math.max(16, Math.ceil(data.byteLength / 16) * 16);
    if (current.size >= needed) {
      this.device.queue.writeBuffer(
        current,
        0,
        data.buffer,
        data.byteOffset,
        data.byteLength
      );
      return { buffer: current, reallocated: false };
    }
    const maxBind = this.device.limits.maxStorageBufferBindingSize || needed;
    const grown = Math.min(maxBind, Math.ceil((needed * 1.25) / 16) * 16);
    const allocSize = Math.max(needed, grown);
    current.destroy();
    const next = this.device.createBuffer({
      size: allocSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(next, 0, data.buffer, data.byteOffset, data.byteLength);
    return { buffer: next, reallocated: true };
  }

  private uploadVertNormalsBuffer(
    verticesData: Float32Array<ArrayBufferLike>,
    normalsData: Float32Array<ArrayBufferLike>
  ): boolean {
    const texelCount = Math.max(1, Math.floor(verticesData.length / 4));
    this.vertexTexelCount = texelCount;
    const combined = new Float32Array(texelCount * 8);
    combined.set(verticesData.subarray(0, texelCount * 4), 0);
    combined.set(normalsData.subarray(0, texelCount * 4), texelCount * 4);
    const res = this.ensureStorageBuffer(this.vertNormalsBuffer, combined);
    this.vertNormalsBuffer = res.buffer;
    return res.reallocated;
  }

  private uploadMatLightsBuffer(
    materialsData: Float32Array<ArrayBufferLike>,
    lightsData: Float32Array<ArrayBufferLike>
  ): boolean {
    this.lastMaterialsData = materialsData;
    this.lastLightsData = lightsData;
    const nextMatVec4 = Math.max(16, Math.floor(materialsData.length / 4));
    this.matVec4Count = nextMatVec4;
    const combined = new Float32Array(nextMatVec4 * 4 + lightsData.length);
    combined.set(materialsData, 0);
    combined.set(lightsData, nextMatVec4 * 4);
    const res = this.ensureStorageBuffer(this.matLightsBuffer, combined);
    this.matLightsBuffer = res.buffer;
    return res.reallocated;
  }

  public uploadScene(bvh: BVHBuildResult) {
    if (this.isDisposed) return;
    let reallocated = false;

    reallocated ||= this.uploadVertNormalsBuffer(bvh.vertices, bvh.normals);

    const texelCount = this.vertexTexelCount;
    const uvTan = new Float32Array(texelCount * 8);
    uvTan.set(bvh.uvs.subarray(0, texelCount * 4), 0);
    uvTan.set(bvh.tangents.subarray(0, texelCount * 4), texelCount * 4);
    const rUvTan = this.ensureStorageBuffer(this.uvTangentsBuffer, uvTan);
    this.uvTangentsBuffer = rUvTan.buffer;
    reallocated ||= rUvTan.reallocated;

    const rTris = this.ensureStorageBuffer(this.trianglesBuffer, bvh.triangles);
    this.trianglesBuffer = rTris.buffer;
    reallocated ||= rTris.reallocated;

    const rPrims = this.ensureStorageBuffer(this.primitivesBuffer, bvh.primitives);
    this.primitivesBuffer = rPrims.buffer;
    reallocated ||= rPrims.reallocated;

    reallocated ||= this.uploadMatLightsBuffer(bvh.materials, bvh.lights);

    const rNodes = this.ensureStorageBuffer(this.nodesBuffer, bvh.nodes);
    this.nodesBuffer = rNodes.buffer;
    reallocated ||= rNodes.reallocated;

    if (reallocated) {
      this.rebuildSceneBindGroups();
    }

    this.totalLightCount = bvh.lightCount;
    this.totalLightArea = bvh.totalLightArea;
    this.totalLightFlux = bvh.totalLightFlux;
    this.hasPrevFrame = false;
    this.clearAccumulator();
  }

  public updateMaterials(materialsData: Float32Array) {
    if (this.isDisposed) return;
    const reallocated = this.uploadMatLightsBuffer(materialsData, this.lastLightsData);
    if (reallocated) {
      this.rebuildSceneBindGroups();
    }
    this.hasPrevFrame = false;
    this.clearAccumulator();
  }

  public updatePrimitiveTransform(
    primitivesData: Float32Array,
    nodesData: Float32Array,
    materialsData: Float32Array,
    lightsInfo?: LightsUploadInfo
  ) {
    if (this.isDisposed) return;
    let reallocated = false;
    const rp = this.ensureStorageBuffer(this.primitivesBuffer, primitivesData);
    this.primitivesBuffer = rp.buffer;
    reallocated ||= rp.reallocated;

    const rn = this.ensureStorageBuffer(this.nodesBuffer, nodesData);
    this.nodesBuffer = rn.buffer;
    reallocated ||= rn.reallocated;

    const lightsArr = lightsInfo ? lightsInfo.lights : this.lastLightsData;
    reallocated ||= this.uploadMatLightsBuffer(materialsData, lightsArr);

    if (lightsInfo) {
      this.totalLightCount = lightsInfo.lightCount;
      this.totalLightArea = lightsInfo.totalLightArea;
      this.totalLightFlux = lightsInfo.totalLightFlux;
    }

    if (reallocated) {
      this.rebuildSceneBindGroups();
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
    lightsInfo?: LightsUploadInfo
  ) {
    if (this.isDisposed) return;
    let reallocated = false;

    reallocated ||= this.uploadVertNormalsBuffer(verticesData, normalsData);

    const tanSlice = tangentsData.subarray(0, this.vertexTexelCount * 4);
    this.device.queue.writeBuffer(
      this.uvTangentsBuffer,
      this.vertexTexelCount * 16,
      tanSlice.buffer,
      tanSlice.byteOffset,
      tanSlice.byteLength
    );

    const rNodes = this.ensureStorageBuffer(this.nodesBuffer, nodesData);
    this.nodesBuffer = rNodes.buffer;
    reallocated ||= rNodes.reallocated;

    const lightsArr = lightsInfo ? lightsInfo.lights : this.lastLightsData;
    reallocated ||= this.uploadMatLightsBuffer(materialsData, lightsArr);

    if (lightsInfo) {
      this.totalLightCount = lightsInfo.lightCount;
      this.totalLightArea = lightsInfo.totalLightArea;
      this.totalLightFlux = lightsInfo.totalLightFlux;
    }

    if (reallocated) {
      this.rebuildSceneBindGroups();
    }
    this.hasPrevFrame = false;
    this.clearAccumulator();
  }

  public updateLights(lightsInfo: LightsUploadInfo) {
    if (this.isDisposed) return;
    const reallocated = this.uploadMatLightsBuffer(this.lastMaterialsData, lightsInfo.lights);
    if (reallocated) {
      this.rebuildSceneBindGroups();
    }
    this.totalLightCount = lightsInfo.lightCount;
    this.totalLightArea = lightsInfo.totalLightArea;
    this.totalLightFlux = lightsInfo.totalLightFlux;
    this.hasPrevFrame = false;
    this.clearAccumulator();
  }

  public markDeviceLost() {
    this.isDisposed = true;
    this.inFlightSubmits = 0;
    this.queueProbePending = false;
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
      this.maxTextureSize
    );
    if (dims.width === this.width && dims.height === this.height) return;
    // Zero-reallocation active sub-rect update eliminates preview-scale VRAM & swapchain thrashing
    this.applyActiveDimensions(dims);
  }

  private destroyRenderTargets() {
    if (this.pingPong) {
      for (const set of this.pingPong) {
        set.accumTex.destroy();
        set.momentsTex.destroy();
        set.normalTex.destroy();
        set.albedoTex.destroy();
      }
      this.pingPong = null;
    }
    if (this.denoiseTargets) {
      for (const d of this.denoiseTargets) d.tex.destroy();
      this.denoiseTargets = null;
    }
    if (this.bloomTargets) {
      for (const b of this.bloomTargets) b.tex.destroy();
      this.bloomTargets = null;
    }
    this.tracerGroup0Cache = [[], []];
    this.restirTemporalGroup0Cache.clear();
    this.restirSpatialGroup0Cache.clear();
    this.svgfPrepareGroups = [null, null];
    this.svgfAtrousGroups = [];
    this.bloomExtractGroupCache.clear();
    this.bloomBlurGroups = [];
    this.displayGroupCache.clear();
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
      this.maxTextureSize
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

    this.destroyRenderTargets();

    // Guard ReSTIR allocation both at >FHD pixel count (saves ~240 B/px at 2K/4K) and binding limits
    const pixelCount = w * h;
    const gbufBytes = pixelCount * RESTIR_GBUF_BYTES_PER_PIXEL;
    const resBytes = pixelCount * RESTIR_RESERVOIR_BYTES_PER_PIXEL;
    const maxBind = this.device.limits.maxStorageBufferBindingSize || 134217728;
    this.canUseRestir = shouldEnableRestir(w, h, maxBind);

    const storageUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const targetGbufBytes = this.canUseRestir ? gbufBytes : RESTIR_GBUF_BYTES_PER_PIXEL;
    const targetResBytes = this.canUseRestir ? resBytes : RESTIR_RESERVOIR_BYTES_PER_PIXEL;

    this.restirGBuffer.destroy();
    this.restirGBuffer = makeMinBuffer(this.device, targetGbufBytes, storageUsage);
    this.reservoirBuffers[0].destroy();
    this.reservoirBuffers[1].destroy();
    this.reservoirBuffers = [
      makeMinBuffer(this.device, targetResBytes, storageUsage),
      makeMinBuffer(this.device, targetResBytes, storageUsage),
    ];
    this.rebuildSceneBindGroups();

    const makeStorageRenderTex = (tw: number, th: number, format: GPUTextureFormat): TextureTarget2D => {
      const tex = this.device.createTexture({
        size: [tw, th, 1],
        format,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
      });
      return { tex, view: tex.createView() };
    };

    const makePingPongSet = (): PingPongTargets => {
      const accum = makeStorageRenderTex(w, h, 'rgba32float');
      const moments = makeStorageRenderTex(w, h, 'rgba32float');
      const normal = makeStorageRenderTex(w, h, 'rgba32float');
      const albedo = makeStorageRenderTex(w, h, 'rgba32float');
      return {
        accumTex: accum.tex,
        accumView: accum.view,
        momentsTex: moments.tex,
        momentsView: moments.view,
        normalTex: normal.tex,
        normalView: normal.view,
        albedoTex: albedo.tex,
        albedoView: albedo.view,
      };
    };

    this.pingPong = [makePingPongSet(), makePingPongSet()];
    this.denoiseTargets = [
      makeStorageRenderTex(w, h, 'rgba32float'),
      makeStorageRenderTex(w, h, 'rgba32float'),
    ];

    this.bloomTargets = [
      makeStorageRenderTex(this.allocBloomWidth, this.allocBloomHeight, 'rgba16float'),
      makeStorageRenderTex(this.allocBloomWidth, this.allocBloomHeight, 'rgba16float'),
    ];

    // Pre-build static per-resolution bind groups
    for (let readIdx = 0; readIdx < 2; readIdx++) {
      const readSet = this.pingPong[readIdx];
      const writeSet = this.pingPong[1 - readIdx];

      for (let r = 0; r < MAX_RAYS_PER_PIXEL; r++) {
        this.tracerGroup0Cache[readIdx].push(
          this.device.createBindGroup({
            layout: this.tracerBGL0,
            entries: [
              { binding: 0, resource: { buffer: this.tracerUniformBuffers[r] } },
              { binding: 1, resource: readSet.accumView },
              { binding: 2, resource: readSet.momentsView },
              { binding: 3, resource: readSet.normalView },
              { binding: 4, resource: readSet.albedoView },
              { binding: 5, resource: writeSet.accumView },
              { binding: 6, resource: writeSet.momentsView },
              { binding: 7, resource: writeSet.normalView },
              { binding: 8, resource: writeSet.albedoView },
            ],
          })
        );
      }

      this.svgfPrepareGroups[readIdx] = this.device.createBindGroup({
        layout: this.svgfPrepareBGL,
        entries: [
          { binding: 0, resource: { buffer: this.svgfPrepareUniformBuffer } },
          { binding: 1, resource: readSet.accumView },
          { binding: 2, resource: readSet.momentsView },
          { binding: 3, resource: readSet.normalView },
          { binding: 4, resource: readSet.albedoView },
          { binding: 5, resource: this.denoiseTargets[0].view },
        ],
      });
    }

    for (let i = 0; i < 4; i++) {
      const src = this.bloomTargets[i % 2];
      const dst = this.bloomTargets[1 - (i % 2)];
      this.bloomBlurGroups.push(
        this.device.createBindGroup({
          layout: this.bloomBlurBGL,
          entries: [
            { binding: 0, resource: { buffer: this.bloomBlurUniformBuffers[i] } },
            { binding: 1, resource: src.view },
            { binding: 2, resource: this.bloomSampler },
            { binding: 3, resource: dst.view },
          ],
        })
      );
    }

    this.applyActiveDimensions(dims);
  }

  private getRestirTemporalGroup0(readIdx: number, rayIdx: number): GPUBindGroup {
    const key = `${readIdx}:${rayIdx}`;
    const existing = this.restirTemporalGroup0Cache.get(key);
    if (existing) return existing;
    const bg = this.device.createBindGroup({
      layout: this.restirTemporalBGL0,
      entries: [
        { binding: 0, resource: { buffer: this.tracerUniformBuffers[rayIdx] } },
        { binding: 1, resource: { buffer: this.restirGBuffer } },
        { binding: 2, resource: { buffer: this.reservoirBuffers[1] } },
        { binding: 3, resource: { buffer: this.reservoirBuffers[0] } },
        { binding: 4, resource: this.pingPong![readIdx].normalView },
      ],
    });
    this.restirTemporalGroup0Cache.set(key, bg);
    return bg;
  }

  private getRestirSpatialGroup0(readIdx: number, rayIdx: number): GPUBindGroup {
    const key = `${readIdx}:${rayIdx}`;
    const existing = this.restirSpatialGroup0Cache.get(key);
    if (existing) return existing;
    const readSet = this.pingPong![readIdx];
    const writeSet = this.pingPong![1 - readIdx];
    const bg = this.device.createBindGroup({
      layout: this.restirSpatialBGL0,
      entries: [
        { binding: 0, resource: { buffer: this.tracerUniformBuffers[rayIdx] } },
        { binding: 1, resource: { buffer: this.restirGBuffer } },
        { binding: 2, resource: { buffer: this.reservoirBuffers[0] } },
        { binding: 3, resource: { buffer: this.reservoirBuffers[1] } },
        { binding: 4, resource: readSet.accumView },
        { binding: 5, resource: readSet.momentsView },
        { binding: 6, resource: readSet.normalView },
        { binding: 7, resource: writeSet.accumView },
        { binding: 8, resource: writeSet.momentsView },
      ],
    });
    this.restirSpatialGroup0Cache.set(key, bg);
    return bg;
  }

  private getSvgfAtrousGroup(
    passIdx: number,
    readIdx: number,
    srcView: GPUTextureView,
    dstView: GPUTextureView
  ): GPUBindGroup {
    const keyIdx = passIdx * 2 + readIdx;
    const existing = this.svgfAtrousGroups[keyIdx];
    if (existing) return existing;
    const currentSet = this.pingPong![readIdx];
    const bg = this.device.createBindGroup({
      layout: this.svgfAtrousBGL,
      entries: [
        { binding: 0, resource: { buffer: this.svgfAtrousUniformBuffers[passIdx] } },
        { binding: 1, resource: srcView },
        { binding: 2, resource: currentSet.normalView },
        { binding: 3, resource: currentSet.albedoView },
        { binding: 4, resource: dstView },
      ],
    });
    this.svgfAtrousGroups[keyIdx] = bg;
    return bg;
  }

  private getBloomExtractGroup(src: TextureTarget2D): GPUBindGroup {
    const existing = this.bloomExtractGroupCache.get(src.tex);
    if (existing) return existing;
    const bg = this.device.createBindGroup({
      layout: this.bloomExtractBGL,
      entries: [
        { binding: 0, resource: { buffer: this.bloomExtractUniformBuffer } },
        { binding: 1, resource: src.view },
        { binding: 2, resource: this.bloomTargets![0].view },
      ],
    });
    this.bloomExtractGroupCache.set(src.tex, bg);
    return bg;
  }

  private getDisplayGroup(
    colorTarget: TextureTarget2D,
    readIdx: number,
    bloomTarget: TextureTarget2D
  ): GPUBindGroup {
    const tag = `${readIdx}:${colorTarget === this.denoiseTargets?.[0] ? 'd0' : colorTarget === this.denoiseTargets?.[1] ? 'd1' : 'acc'}:${bloomTarget === this.blackBloomTarget ? 'blk' : 'blm'}`;
    const existing = this.displayGroupCache.get(tag);
    if (existing) return existing;
    const currentSet = this.pingPong![readIdx];
    const bg = this.device.createBindGroup({
      layout: this.displayBGL,
      entries: [
        { binding: 0, resource: { buffer: this.displayUniformBuffer } },
        { binding: 1, resource: colorTarget.view },
        { binding: 2, resource: currentSet.momentsView },
        { binding: 3, resource: currentSet.normalView },
        { binding: 4, resource: currentSet.albedoView },
        { binding: 5, resource: bloomTarget.view },
        { binding: 6, resource: this.bloomSampler },
      ],
    });
    this.displayGroupCache.set(tag, bg);
    return bg;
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
      adapterMaxBufferSize: this.adapterMaxBufferSize,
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
    let uniformAndQueryBytes =
      this.nishitaUniformBuffer.size +
      this.svgfPrepareUniformBuffer.size +
      this.bloomExtractUniformBuffer.size +
      this.displayUniformBuffer.size +
      (this.queryResolveBuffer?.size ?? 0);
    for (const b of this.tracerUniformBuffers) uniformAndQueryBytes += b.size;
    for (const b of this.svgfAtrousUniformBuffers) uniformAndQueryBytes += b.size;
    for (const b of this.bloomBlurUniformBuffers) uniformAndQueryBytes += b.size;
    for (const slot of this.queryReadbackRing) uniformAndQueryBytes += slot.buffer.size;

    const pingPongBytes = this.pingPong ? allocPixels * 16 * 4 * 2 : 0;
    const denoiseBytes = this.denoiseTargets ? allocPixels * 16 * 2 : 0;
    const bloomBytes = this.bloomTargets ? allocBloomPixels * 8 * 2 : 0;
    const swapchainBytes = allocPixels * 4;
    const renderTargetsBytes =
      pingPongBytes + denoiseBytes + bloomBytes + swapchainBytes + 8 + uniformAndQueryBytes;

    const restirBytes = this.canUseRestir
      ? this.restirGBuffer.size + this.reservoirBuffers[0].size + this.reservoirBuffers[1].size
      : 0;

    const sceneGeometryBytes =
      this.vertNormalsBuffer.size +
      this.uvTangentsBuffer.size +
      this.trianglesBuffer.size +
      this.primitivesBuffer.size +
      this.matLightsBuffer.size +
      this.nodesBuffer.size;

    const surfaceArrayBytes =
      this.surfaceTexSize * this.surfaceTexSize * (MAX_TEXTURE_LAYERS * 4) * 4;
    const nishitaBytes = this.nishitaWidth * this.nishitaHeight * 8;
    const envBytes = this.envWidth * this.envHeight * 8;
    const envCdfBytes = this.envCdfWidth * this.envCdfHeight * 16;
    const texturesEnvBytes = surfaceArrayBytes + nishitaBytes + envBytes + envCdfBytes;

    return assembleVramStats(
      {
        renderTargetsBytes,
        restirBytes,
        sceneGeometryBytes,
        texturesEnvBytes,
      },
      limitInfo
    );
  }

  private bakeNishitaSky(
    sunDir: [number, number, number],
    skyTurbidity: number,
    sunIntensity: number
  ) {
    const data = new Float32Array([
      sunDir[0],
      sunDir[1],
      sunDir[2],
      skyTurbidity,
      sunIntensity,
      this.nishitaWidth,
      this.nishitaHeight,
      0,
    ]);
    this.device.queue.writeBuffer(this.nishitaUniformBuffer, 0, data);

    const bg = this.device.createBindGroup({
      layout: this.nishitaBGL,
      entries: [
        { binding: 0, resource: { buffer: this.nishitaUniformBuffer } },
        { binding: 1, resource: this.nishitaSkyView },
      ],
    });

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.nishitaPipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(this.nishitaWidth / 8), Math.ceil(this.nishitaHeight / 8));
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  private writeTracerUniforms(
    buffer: GPUBuffer,
    camera: CameraState,
    settings: RenderSettings,
    basis: { forward: [number, number, number]; right: [number, number, number]; up: [number, number, number] },
    planeW: number,
    planeH: number,
    presetIdx: number,
    sunDir: [number, number, number],
    frameID: number,
    globalSampleCount: number,
    isCameraMoving: number,
    restirActive: boolean
  ) {
    const buf = new ArrayBuffer(304);
    const f32 = new Float32Array(buf);
    const i32 = new Int32Array(buf);
    const fogCol = hexToLinearRGB(settings.fogColor);

    // 0..3: resAndPlane
    f32[0] = this.width;
    f32[1] = this.height;
    f32[2] = planeW;
    f32[3] = planeH;
    // 4..7: camPosFocus
    f32[4] = camera.position[0];
    f32[5] = camera.position[1];
    f32[6] = camera.position[2];
    f32[7] = settings.focusDistance;
    // 8..11: camFwdAper
    f32[8] = basis.forward[0];
    f32[9] = basis.forward[1];
    f32[10] = basis.forward[2];
    f32[11] = settings.apertureSize;
    // 12..15: camRightAperRot
    f32[12] = basis.right[0];
    f32[13] = basis.right[1];
    f32[14] = basis.right[2];
    f32[15] = (settings.apertureRotation * Math.PI) / 180;
    // 16..19: camUpAmbientIor
    f32[16] = basis.up[0];
    f32[17] = basis.up[1];
    f32[18] = basis.up[2];
    f32[19] = settings.ambientIOR;
    // 20..23: envParams
    f32[20] = settings.noiseFloor;
    f32[21] = settings.environmentMapIntensity;
    f32[22] = (settings.hdriRotation * Math.PI) / 180;
    f32[23] = settings.skyTurbidity;
    // 24..27: sunDirIntensity
    f32[24] = sunDir[0];
    f32[25] = sunDir[1];
    f32[26] = sunDir[2];
    f32[27] = settings.sunIntensity;
    // 28..31: lightFogA
    f32[28] = this.totalLightArea;
    f32[29] = this.totalLightFlux;
    f32[30] = settings.causticIntensity;
    f32[31] = settings.fogDensity;
    // 32..35: fogColorRadius
    f32[32] = fogCol[0];
    f32[33] = fogCol[1];
    f32[34] = fogCol[2];
    f32[35] = settings.fogRadius;
    // 36..39: fogParamsB
    f32[36] = settings.fogHeightFalloff;
    f32[37] = settings.fogAnisotropy;
    f32[38] = 0;
    f32[39] = 0;
    // 40..43: prevCamPosFlag
    f32[40] = this.prevCamPos[0];
    f32[41] = this.prevCamPos[1];
    f32[42] = this.prevCamPos[2];
    f32[43] = this.hasPrevFrame ? 1 : 0;
    // 44..47: prevCamFwdPlaneX
    f32[44] = this.prevCamForward[0];
    f32[45] = this.prevCamForward[1];
    f32[46] = this.prevCamForward[2];
    f32[47] = this.prevPlaneSize[0];
    // 48..51: prevCamRightPlaneY
    f32[48] = this.prevCamRight[0];
    f32[49] = this.prevCamRight[1];
    f32[50] = this.prevCamRight[2];
    f32[51] = this.prevPlaneSize[1];
    // 52..55: prevCamUpPad
    f32[52] = this.prevCamUp[0];
    f32[53] = this.prevCamUp[1];
    f32[54] = this.prevCamUp[2];
    f32[55] = 0;

    // 56..59: ints0 (frameID, globalSampleCount, bounces, raysPerPixel)
    i32[56] = frameID;
    i32[57] = globalSampleCount;
    i32[58] = settings.bounces;
    i32[59] = Math.max(1, Math.min(MAX_RAYS_PER_PIXEL, Math.round(settings.raysPerPixel)));
    // 60..63: ints1 (apertureBlades, envPreset, hasCustomHdri, enableNEE)
    i32[60] = settings.apertureBlades;
    i32[61] = presetIdx;
    i32[62] = this.hasCustomHdri ? 1 : 0;
    i32[63] = settings.enableNEE ? 1 : 0;
    // 64..67: ints2 (totalLightCount, glassCausticsEnabled, temporalReproj, isCameraMoving)
    i32[64] = this.totalLightCount;
    i32[65] = settings.glassCausticsEnabled ? 1 : 0;
    i32[66] = settings.temporalReprojection ? 1 : 0;
    i32[67] = isCameraMoving;
    // 68..71: ints3 (fogEnabled, vertexCount, 0, 0)
    i32[68] = settings.fogEnabled ? 1 : 0;
    i32[69] = this.vertexTexelCount;
    i32[70] = 0;
    i32[71] = 0;
    // 72..75: ints4 (enableReSTIR, matVec4Count, isFinalSpatial, 0)
    i32[72] = restirActive ? 1 : 0;
    i32[73] = this.matVec4Count;
    i32[74] = 1;
    i32[75] = 0;

    this.device.queue.writeBuffer(buffer, 0, buf);
  }

  private writeDisplayUniforms(settings: RenderSettings) {
    const buf = new ArrayBuffer(80);
    const f32 = new Float32Array(buf);
    const i32 = new Int32Array(buf);

    f32[0] = settings.noiseFloor;
    f32[1] = settings.exposure;
    f32[2] = settings.bloomIntensity;
    f32[3] = settings.contrast;

    f32[4] = settings.saturation;
    f32[5] = settings.temperature;
    f32[6] = settings.vignette;
    f32[7] = settings.chromaticAberration;

    f32[8] = settings.lensDistortion;
    f32[9] = this.width;
    f32[10] = this.height;
    f32[11] = this.canvasFormat.endsWith('-srgb') ? 1 : 0;

    const toneMapperIdx =
      settings.toneMapper === 'agx' ? 1 : settings.toneMapper === 'reinhard' ? 2 : 0;
    i32[12] = settings.viewType;
    i32[13] = toneMapperIdx;
    i32[14] = settings.bloomEnabled ? 1 : 0;
    i32[15] = 0;

    const bloomUv = computeSubRectUvBounds(
      this.bloomWidth,
      this.bloomHeight,
      this.allocBloomWidth,
      this.allocBloomHeight
    );
    f32[16] = bloomUv.scaleX;
    f32[17] = bloomUv.scaleY;
    f32[18] = bloomUv.maxU;
    f32[19] = bloomUv.maxV;

    this.device.queue.writeBuffer(this.displayUniformBuffer, 0, buf);
  }

  private scheduleTimestampReadback(
    slot: TimestampReadbackSlot,
    traceActive: boolean,
    denoiseActive: boolean,
    tracedRaysCount: number
  ) {
    slot.inFlight = true;
    slot.buffer
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        if (this.isDisposed) {
          return;
        }
        try {
          const raw = new BigUint64Array(slot.buffer.getMappedRange());
          const traceNs = traceActive && raw[1] >= raw[0] ? Number(raw[1] - raw[0]) : 0;
          const denoiseNs = denoiseActive && raw[3] >= raw[2] ? Number(raw[3] - raw[2]) : 0;
          const displayNs = raw[5] >= raw[4] ? Number(raw[5] - raw[4]) : 0;

          const traceMs = traceNs / 1e6;
          const denoiseMs = denoiseNs / 1e6;
          const displayMs = displayNs / 1e6;
          const sumMs = traceMs + denoiseMs + displayMs;

          if (sumMs <= 0.0001) {
            this.zeroTimestampFrames++;
            if (this.zeroTimestampFrames >= 5) {
              this.timestampReliable = false;
              this.latestTimings.isGpuTimer = false;
            }
            return;
          }

          this.zeroTimestampFrames = 0;
          if (traceActive && traceMs > 0.01 && traceMs < 60000) {
            const perRay = traceMs / Math.max(1, tracedRaysCount);
            this.avgRayMs = this.avgRayMs > 0 ? this.avgRayMs * 0.65 + perRay * 0.35 : perRay;
          }

          if (sumMs < 60000) {
            this.latestTimings = smoothPassTimings(
              this.latestTimings,
              {
                traceMs: traceActive ? traceMs : 0,
                denoiseMs: denoiseActive ? denoiseMs : 0,
                displayMs,
                totalFrameMs: sumMs,
                isGpuTimer: true,
              },
              0.35,
              { trace: traceActive, denoise: denoiseActive, display: true }
            );
          }
        } finally {
          if (!this.isDisposed) {
            slot.buffer.unmap();
          }
        }
      })
      .catch(() => {})
      .finally(() => {
        slot.inFlight = false;
      });
  }

  public renderStep(
    camera: CameraState,
    settings: RenderSettings,
    traceNewSample: boolean,
    isCameraMoving = false
  ) {
    if (
      this.isDisposed ||
      !this.pingPong ||
      !this.denoiseTargets ||
      !this.bloomTargets ||
      this.width <= 0 ||
      this.height <= 0
    ) {
      return;
    }
    this.lastRenderSettings = settings;

    const plan = computeRenderDispatchPlan({
      requestedRays: settings.raysPerPixel,
      activePixels: this.width * this.height,
      isCameraMoving,
      traceNewSample,
      avgRayMs: this.avgRayMs,
      inFlightSubmits: this.inFlightSubmits,
    });
    if (plan.skipFrame) {
      return;
    }

    const wgX = Math.ceil(this.width / 8);
    const wgY = Math.ceil(this.height / 8);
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

    if (!plan.skipTrace && presetIdx === 4) {
      const nishitaKey = `${settings.sunElevation}|${settings.sunAzimuth}|${settings.skyTurbidity}|${settings.sunIntensity}`;
      if (nishitaKey !== this.lastNishitaKey) {
        this.bakeNishitaSky(sunDir, settings.skyTurbidity, settings.sunIntensity);
        this.lastNishitaKey = nishitaKey;
      }
    }

    const freeSlot =
      this.hasTimestampQuery && this.timestampReliable
        ? this.queryReadbackRing.find((s) => !s.inFlight) ?? null
        : null;
    const useTimestamps = Boolean(freeSlot && this.querySet && this.queryResolveBuffer);

    const aspect = this.width / this.height;
    const planeH = 2.0 * Math.tan(((settings.fieldOfView * Math.PI) / 180) * 0.5);
    const planeW = planeH * aspect;
    const basis = computeCameraBasis(camera);
    const group2 = presetIdx === 4 ? this.tracerGroup2Nishita! : this.tracerGroup2Standard!;
    const restirEnvGroup = presetIdx === 4 ? this.restirGroup2Nishita! : this.restirGroup2Standard!;
    const restirActive = settings.enableReSTIR && settings.enableNEE && this.canUseRestir;

    const encodeTraceRange = (
      encoder: GPUCommandEncoder,
      startRay: number,
      endRay: number,
      withTs: boolean
    ) => {
      for (let r = startRay; r < endRay; r++) {
        this.writeTracerUniforms(
          this.tracerUniformBuffers[r],
          camera,
          settings,
          basis,
          planeW,
          planeH,
          presetIdx,
          sunDir,
          this.frameID,
          this.globalSampleCount,
          isCameraMoving && r === 0 ? 1 : 0,
          restirActive
        );

        const isFirstTs = withTs && this.querySet && r === startRay;
        const isLastTs = withTs && this.querySet && r === endRay - 1;
        const tracerTsDesc: GPUComputePassTimestampWrites | undefined =
          isFirstTs || (!restirActive && isLastTs)
            ? {
                querySet: this.querySet!,
                ...(isFirstTs ? { beginningOfPassWriteIndex: 0 } : {}),
                ...(!restirActive && isLastTs ? { endOfPassWriteIndex: 1 } : {}),
              }
            : undefined;

        const pass = encoder.beginComputePass(tracerTsDesc ? { timestampWrites: tracerTsDesc } : undefined);
        pass.setPipeline(this.tracerPipeline);
        pass.setBindGroup(0, this.tracerGroup0Cache[this.readIdx][r]!);
        pass.setBindGroup(1, this.tracerGroup1);
        pass.setBindGroup(2, group2);
        pass.dispatchWorkgroups(wgX, wgY);
        pass.end();

        if (restirActive) {
          const tempPass = encoder.beginComputePass();
          tempPass.setPipeline(this.restirTemporalPipeline);
          tempPass.setBindGroup(0, this.getRestirTemporalGroup0(this.readIdx, r));
          tempPass.setBindGroup(1, this.restirGroup1);
          tempPass.setBindGroup(2, restirEnvGroup);
          tempPass.dispatchWorkgroups(wgX, wgY);
          tempPass.end();

          const spatTsDesc: GPUComputePassTimestampWrites | undefined =
            isLastTs
              ? { querySet: this.querySet!, endOfPassWriteIndex: 1 }
              : undefined;
          const spatPass = encoder.beginComputePass(spatTsDesc ? { timestampWrites: spatTsDesc } : undefined);
          spatPass.setPipeline(this.restirSpatialPipeline);
          spatPass.setBindGroup(0, this.getRestirSpatialGroup0(this.readIdx, r));
          spatPass.setBindGroup(1, this.restirGroup1);
          spatPass.dispatchWorkgroups(wgX, wgY);
          spatPass.end();
        }

        this.readIdx = 1 - this.readIdx;
        this.globalSampleCount++;
        this.frameID++;
      }

      if (endRay === plan.raysThisTurn) {
        this.prevCamPos = [...camera.position] as [number, number, number];
        this.prevCamForward = [...basis.forward] as [number, number, number];
        this.prevCamRight = [...basis.right] as [number, number, number];
        this.prevCamUp = [...basis.up] as [number, number, number];
        this.prevPlaneSize = [planeW, planeH];
        this.hasPrevFrame = true;
      }
    };

    const encodeDenoise = (encoder: GPUCommandEncoder, withTs: boolean): TextureTarget2D => {
      const activeReadIdx = this.readIdx;
      const currentSet = this.pingPong![activeReadIdx];
      let colorTarget: TextureTarget2D = {
        tex: currentSet.accumTex,
        view: currentSet.accumView,
      };
      if (!denoiseActive) return colorTarget;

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

      // SVGF Pass 0: Albedo Demodulation + Firefly Clipping + Spatial/Temporal Variance
      this.device.queue.writeBuffer(
        this.svgfPrepareUniformBuffer,
        0,
        new Float32Array([
          this.width,
          this.height,
          effStrength,
          isCameraMoving ? 1 : 0,
          settings.apertureSize,
          settings.focusDistance,
          0,
          0,
        ])
      );
      const prepPass = encoder.beginComputePass(
        withTs && this.querySet
          ? { timestampWrites: { querySet: this.querySet, beginningOfPassWriteIndex: 2 } }
          : undefined
      );
      prepPass.setPipeline(this.svgfPreparePipeline);
      prepPass.setBindGroup(0, this.svgfPrepareGroups[activeReadIdx]!);
      prepPass.dispatchWorkgroups(wgX, wgY);
      prepPass.end();

      // SVGF Passes 1..K: Variance-Guided Edge-Stopping À-Trous + Final Albedo Remodulation
      let srcTarget = this.denoiseTargets![0];
      let dstTarget = this.denoiseTargets![1];
      for (let s = 0; s < steps.length; s++) {
        const isLast = s === steps.length - 1;
        const buf = new ArrayBuffer(48);
        const f32 = new Float32Array(buf);
        const i32 = new Int32Array(buf);
        f32[0] = this.width;
        f32[1] = this.height;
        f32[2] = effStrength;
        f32[3] = isLast ? 1 : 0;
        i32[4] = steps[s];
        f32[8] = settings.apertureSize;
        f32[9] = settings.focusDistance;
        this.device.queue.writeBuffer(this.svgfAtrousUniformBuffers[s], 0, buf);

        const atPass = encoder.beginComputePass(
          withTs && this.querySet && isLast
            ? { timestampWrites: { querySet: this.querySet, endOfPassWriteIndex: 3 } }
            : undefined
        );
        atPass.setPipeline(this.svgfAtrousPipeline);
        atPass.setBindGroup(
          0,
          this.getSvgfAtrousGroup(s, activeReadIdx, srcTarget.view, dstTarget.view)
        );
        atPass.dispatchWorkgroups(wgX, wgY);
        atPass.end();

        colorTarget = dstTarget;
        const nextSrc = dstTarget;
        dstTarget = srcTarget;
        srcTarget = nextSrc;
      }

      return colorTarget;
    };

    const encodeDisplay = (
      encoder: GPUCommandEncoder,
      colorTarget: TextureTarget2D,
      withTs: boolean
    ) => {
      const bloomActive =
        settings.bloomEnabled && settings.viewType === 0 && settings.bloomIntensity > 0.001;
      let bloomToBind = this.blackBloomTarget;

      if (bloomActive) {
        this.device.queue.writeBuffer(
          this.bloomExtractUniformBuffer,
          0,
          new Float32Array([
            this.width,
            this.height,
            this.bloomWidth,
            this.bloomHeight,
            settings.bloomThreshold,
            0,
            0,
            0,
          ])
        );
        const exPass = encoder.beginComputePass(
          withTs && this.querySet
            ? { timestampWrites: { querySet: this.querySet, beginningOfPassWriteIndex: 4 } }
            : undefined
        );
        exPass.setPipeline(this.bloomExtractPipeline);
        exPass.setBindGroup(0, this.getBloomExtractGroup(colorTarget));
        exPass.dispatchWorkgroups(
          Math.ceil(this.bloomWidth / 8),
          Math.ceil(this.bloomHeight / 8)
        );
        exPass.end();

        const uvBounds = computeSubRectUvBounds(
          this.bloomWidth,
          this.bloomHeight,
          this.allocBloomWidth,
          this.allocBloomHeight
        );
        const stepX = uvBounds.stepX;
        const stepY = uvBounds.stepY;
        const blurSteps: [number, number][] = [
          [stepX, 0],
          [0, stepY],
          [stepX * 1.8, 0],
          [0, stepY * 1.8],
        ];
        const bWgX = Math.ceil(this.bloomWidth / 8);
        const bWgY = Math.ceil(this.bloomHeight / 8);

        for (let i = 0; i < blurSteps.length; i++) {
          this.device.queue.writeBuffer(
            this.bloomBlurUniformBuffers[i],
            0,
            new Float32Array([
              this.bloomWidth,
              this.bloomHeight,
              blurSteps[i][0],
              blurSteps[i][1],
              uvBounds.scaleX,
              uvBounds.scaleY,
              uvBounds.maxU,
              uvBounds.maxV,
            ])
          );
          const bPass = encoder.beginComputePass();
          bPass.setPipeline(this.bloomBlurPipeline);
          bPass.setBindGroup(0, this.bloomBlurGroups[i]);
          bPass.dispatchWorkgroups(bWgX, bWgY);
          bPass.end();
        }
        bloomToBind = this.bloomTargets![0];
      }

      this.writeDisplayUniforms(settings);
      const swapView = this.context.getCurrentTexture().createView();
      const renderPass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: swapView,
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
        ...(withTs && this.querySet
          ? {
              timestampWrites: {
                querySet: this.querySet,
                ...(!bloomActive ? { beginningOfPassWriteIndex: 4 } : {}),
                endOfPassWriteIndex: 5,
              },
            }
          : {}),
      });
      renderPass.setPipeline(this.displayPipeline);
      renderPass.setBindGroup(0, this.getDisplayGroup(colorTarget, this.readIdx, bloomToBind));
      renderPass.draw(3);
      renderPass.end();
    };

    const submitTracked = (
      encoder: GPUCommandEncoder,
      tracedRays: number,
      measureWorkDone: boolean,
      isFinalTurnSubmit: boolean
    ) => {
      this.inFlightSubmits++;
      const tStart = measureWorkDone ? performance.now() : 0;
      this.device.queue.submit([encoder.finish()]);
      this.device.queue
        .onSubmittedWorkDone()
        .then(() => {
          if (this.isDisposed || !measureWorkDone) return;
          const totalMs = Math.max(0.1, performance.now() - tStart);
          if (tracedRays > 0) {
            const perRay = totalMs / tracedRays;
            this.avgRayMs = this.avgRayMs > 0 ? this.avgRayMs * 0.65 + perRay * 0.35 : perRay;
          }
          if (isFinalTurnSubmit && !useTimestamps && settings.showProfiler && performance.now() >= this.nextQueueProbeAt) {
            this.nextQueueProbeAt = performance.now() + 350;
            const traceFrac = tracedRays > 0 ? (denoiseActive ? 0.8 : 0.92) : 0;
            const denFrac = denoiseActive ? (tracedRays > 0 ? 0.14 : 0.65) : 0;
            const dispFrac = Math.max(0.05, 1 - traceFrac - denFrac);
            this.latestTimings = smoothPassTimings(
              this.latestTimings,
              {
                traceMs: totalMs * traceFrac,
                denoiseMs: totalMs * denFrac,
                displayMs: totalMs * dispFrac,
                totalFrameMs: totalMs,
                isGpuTimer: false,
              },
              0.35,
              { trace: tracedRays > 0, denoise: denoiseActive, display: true }
            );
          }
        })
        .catch(() => {})
        .finally(() => {
          this.inFlightSubmits = Math.max(0, this.inFlightSubmits - 1);
        });
    };

    const totalRays = !plan.skipTrace ? plan.raysThisTurn : 0;
    let lastChunkRays = 0;

    if (totalRays > 0) {
      for (let startRay = 0; startRay < totalRays; startRay += plan.raysPerSubmit) {
        const endRay = Math.min(totalRays, startRay + plan.raysPerSubmit);
        const chunkRays = endRay - startRay;
        if (endRay < totalRays) {
          // Split multi-ray bursts across separate queue.submit() boundaries to prevent OS/browser GPU TDR
          const chunkEncoder = this.device.createCommandEncoder();
          encodeTraceRange(chunkEncoder, startRay, endRay, false);
          submitTracked(chunkEncoder, chunkRays, true, false);
        } else {
          lastChunkRays = chunkRays;
          const finalEncoder = this.device.createCommandEncoder();
          encodeTraceRange(finalEncoder, startRay, endRay, useTimestamps);
          const colorTarget = encodeDenoise(finalEncoder, useTimestamps);
          encodeDisplay(finalEncoder, colorTarget, useTimestamps);

          if (useTimestamps && freeSlot && this.querySet && this.queryResolveBuffer) {
            finalEncoder.resolveQuerySet(this.querySet, 0, TIMESTAMP_COUNT, this.queryResolveBuffer, 0);
            finalEncoder.copyBufferToBuffer(
              this.queryResolveBuffer,
              0,
              freeSlot.buffer,
              0,
              TIMESTAMP_COUNT * 8
            );
          }

          submitTracked(finalEncoder, lastChunkRays, !useTimestamps, true);
          if (useTimestamps && freeSlot) {
            this.scheduleTimestampReadback(freeSlot, true, denoiseActive, lastChunkRays);
          }
        }
      }
      return;
    }

    const encoder = this.device.createCommandEncoder();
    const colorTarget = encodeDenoise(encoder, useTimestamps);
    encodeDisplay(encoder, colorTarget, useTimestamps);

    if (useTimestamps && freeSlot && this.querySet && this.queryResolveBuffer) {
      encoder.resolveQuerySet(this.querySet, 0, TIMESTAMP_COUNT, this.queryResolveBuffer, 0);
      encoder.copyBufferToBuffer(
        this.queryResolveBuffer,
        0,
        freeSlot.buffer,
        0,
        TIMESTAMP_COUNT * 8
      );
    }

    submitTracked(encoder, 0, !useTimestamps, true);

    if (useTimestamps && freeSlot) {
      this.scheduleTimestampReadback(freeSlot, false, denoiseActive, 0);
    }
  }

  public exportPNG(sceneName: string) {
    if (this.isDisposed) return;
    if (this.lastRenderSettings && this.pingPong && this.denoiseTargets && this.bloomTargets) {
      this.renderStep(
        { position: this.prevCamPos, yaw: 0, pitch: 0 },
        this.lastRenderSettings,
        false,
        false
      );
    }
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
    this.destroyRenderTargets();

    this.vertNormalsBuffer.destroy();
    this.uvTangentsBuffer.destroy();
    this.trianglesBuffer.destroy();
    this.primitivesBuffer.destroy();
    this.matLightsBuffer.destroy();
    this.nodesBuffer.destroy();
    this.restirGBuffer.destroy();
    this.reservoirBuffers[0].destroy();
    this.reservoirBuffers[1].destroy();

    this.nishitaUniformBuffer.destroy();
    for (const b of this.tracerUniformBuffers) b.destroy();
    this.svgfPrepareUniformBuffer.destroy();
    for (const b of this.svgfAtrousUniformBuffers) b.destroy();
    this.bloomExtractUniformBuffer.destroy();
    for (const b of this.bloomBlurUniformBuffers) b.destroy();
    this.displayUniformBuffer.destroy();

    this.surfaceMapsTex.destroy();
    this.envTex.destroy();
    this.envCdfTex.destroy();
    this.nishitaSkyTex.destroy();
    this.blackBloomTarget.tex.destroy();

    this.querySet?.destroy();
    this.queryResolveBuffer?.destroy();
    for (const slot of this.queryReadbackRing) {
      slot.buffer.destroy();
    }
    this.device.destroy();
  }
}
