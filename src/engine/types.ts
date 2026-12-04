export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface Vec2 {
  x: number;
  y: number;
}

export interface Vec4 {
  x: number;
  y: number;
  z: number;
  w: number;
}

export interface MeshData {
  name: string;
  vertices: Float32Array;
  normals: Float32Array;
  uvs: Float32Array;
  tangents: Float32Array;
  indices: Uint32Array;
}

export type BuiltinMeshType =
  | 'box'
  | 'plane'
  | 'sphere'
  | 'cylinder'
  | 'toroid'
  | 'prism'
  | 'custom';

export type ProceduralTexType =
  | 'none'
  | 'checker'
  | 'marble'
  | 'wood'
  | 'noise'
  | 'scratches'
  | 'grass'
  | 'gravel'
  | 'fabric';

export interface SceneObject {
  id: string;
  name: string;
  meshType: BuiltinMeshType;
  meshAssetUrl?: string;
  customMesh?: MeshData;
  visible: boolean;

  // Transform & Geometry Shading
  position: [number, number, number];
  rotation: [number, number, number]; // Euler degrees (XYZ)
  scale: [number, number, number];
  smoothNormals: boolean;
  smoothAngle: number; // Crease angle threshold in degrees (0..180)
  toroidTubeRatio: number; // Minor tube radius in local unit-diameter toroid (0.05..0.45)

  // Material Feature Boolean Switches
  enableMetallic?: boolean;
  enableClearcoat?: boolean;
  enableSubsurface?: boolean;
  enableIridescence?: boolean;
  enableSheen?: boolean;
  enableAnisotropy?: boolean;
  enableTranslucency?: boolean;
  enableRetroreflection?: boolean;
  enableFlakes?: boolean;
  enableEmission?: boolean;
  enableProceduralTex?: boolean;
  enableSurfaceMaps?: boolean;

  // RayTraceObject PBR settings
  albedo: string; // Hex color '#rrggbb'
  roughness: number;
  metallic: number;

  // Coat settings
  clearcoat: number;
  coatRoughness: number;

  // Emission settings
  emissionColor: string;
  emissionIntensity: number;
  focusPower: number;

  // Transmission settings
  transmissive: boolean;
  IOR: number;
  dispersion: number;

  // Subsurface Scattering (SSS)
  subsurface: number;            // 0..1 blend weight
  subsurfaceColor: string;       // Scatter tint / mean free path color
  subsurfaceRadius: number;      // Mean free path distance scale (world units)
  subsurfaceAnisotropy: number;  // Henyey-Greenstein g (-0.8..0.8)

  // Thin-Film Iridescence
  iridescence: number;           // 0..1 strength
  iridescenceThickness: number;  // Film thickness in nanometers (100..900)
  iridescenceIOR: number;        // Thin-film refractive index (1.1..2.4)

  // Velvet / Cloth Sheen (Charlie microfiber BRDF)
  sheen: number;                 // 0..1 grazing microfiber weight
  sheenColor: string;            // Hex color '#rrggbb'
  sheenRoughness: number;        // 0.05..1

  // Anisotropic Brushed Specular
  anisotropy: number;            // 0..0.98 directional stretch
  anisotropyRotation: number;    // 0..1 turns (0..360 deg)

  // Thin-Shell Diffuse Translucency (Paper, Foliage, Lampshade)
  translucency: number;          // 0..1 backlit diffuse pass-through

  // Retroreflective Micro-Beads (Cat-eye, Hi-Vis)
  retroreflection: number;       // 0..1 view-aligned backscatter

  // Metallic Micro-Flakes (Automotive Car Paint, Mineral)
  flakeAmount: number;           // 0..1 flake density
  flakeScale: number;            // 10..600 micro-flake fineness
  flakeColor: string;            // Hex color '#rrggbb' for metallic flake tint
  flakeIrregularity: number;     // 0..1 (0 = uniform regular lattice, 1 = irregular warped shards)
  flakeNormalStrength: number;   // 0..2 strength of generated flake normal map relief

  // Texture settings
  albedoMapId: number;
  normalMapId: number;
  roughnessMapId: number;
  metallicMapId: number;
  tiling: [number, number];

  // 3D Procedural Surface Textures (object-space, seam-free)
  proceduralTexType: ProceduralTexType;
  proceduralScale: number;
  proceduralSeed: number;
  proceduralColor2: string;
  proceduralBump: number;
  proceduralRoughnessMod: number;
  proceduralDensity?: number;
  proceduralDetailSize?: number;
  proceduralIrregularity?: number;
}

export type ViewType = 0 | 1 | 2 | 3 | 4; // 0: Color, 1: Noise, 2: Sample Prob, 3: Normals, 4: Albedo

export type ToneMapperType = 'aces' | 'agx' | 'reinhard';

export type GizmoMode = 'select' | 'translate' | 'rotate' | 'scale';

export type TextureChannel = 'albedo' | 'normal' | 'roughness' | 'metallic';

export type GraphicsBackendType = 'webgpu' | 'webgl2';

export type PreferredBackendType = 'auto' | GraphicsBackendType;

export type ResolutionPreset =
  | '640x360'
  | '854x480'
  | '1280x720'
  | '1920x1080'
  | '2560x1440'
  | '3840x2160'
  | 'viewport'
  | 'custom';

export interface UploadedTextureEntry {
  id: number;
  channel: TextureChannel;
  name: string;
  previewUrl: string;
}

export interface RenderSettings {
  preferredBackend: PreferredBackendType;
  resolutionPreset: ResolutionPreset;
  customResolution: [number, number];
  bounces: number;
  raysPerPixel: number;
  noiseFloor: number;
  environmentMapIntensity: number;
  environmentPreset: 'studio' | 'sunset' | 'night' | 'dark' | 'nishita' | 'custom';
  ambientIOR: number;

  // Custom HDRI Map
  hdriRotation: number; // degrees (0..360)
  customHdriName: string | null;

  // Nishita Physical Sun & Sky
  sunElevation: number; // degrees (-5..90)
  sunAzimuth: number;   // degrees (0..360)
  skyTurbidity: number; // atmospheric haze (1..10)
  sunIntensity: number; // solar multiplier (0.2..5)

  // Glass Caustics & Tinted Shadows
  glassCausticsEnabled: boolean;
  causticIntensity: number;

  // Optimizations, Temporal & Spatial Denoiser
  enableNEE: boolean;
  enableReSTIR: boolean;
  enableDenoiser: boolean;
  denoiserStrength: number;
  temporalReprojection: boolean;
  interactivePreviewScale: 1 | 0.75 | 0.5;

  // Post-Processing Bloom & Color Grading
  exposure: number; // EV (-4..4)
  toneMapper: ToneMapperType;
  bloomEnabled: boolean;
  bloomIntensity: number;
  bloomThreshold: number;
  contrast: number;
  saturation: number;
  temperature: number; // -1..1 cool/warm
  vignette: number;
  chromaticAberration: number; // 0..1
  lensDistortion: number;      // -0.25..0.25

  // Volumetric Fog around player
  fogEnabled: boolean;
  fogDensity: number;
  fogRadius: number;
  fogHeightFalloff: number;
  fogColor: string;
  fogAnisotropy: number;

  // Camera & Optical Aperture settings
  autoFocus: boolean;
  focusDistance: number;
  apertureSize: number;
  apertureBlades: 0 | 5 | 6 | 8;
  apertureRotation: number; // degrees (0..360)
  fieldOfView: number;
  viewType: ViewType;

  // Diagnostics
  showProfiler: boolean;
}

export interface CameraState {
  position: [number, number, number];
  yaw: number;
  pitch: number;
}

export interface VramBreakdown {
  renderTargetsBytes: number;
  restirBytes: number;
  sceneGeometryBytes: number;
  texturesEnvBytes: number;
}

export interface VramStats {
  usedBytes: number;
  availableBytes: number;
  limitLabel: string;
  isEstimatedLimit: boolean;
  breakdown: VramBreakdown;
}

export interface RenderStats {
  backend: GraphicsBackendType;
  denoiserLabel: string;
  globalSampleCount: number;
  currentRenderTime: number;
  fps: number;
  vertexCount: number;
  triangleCount: number;
  primitiveCount: number;
  nodeCount: number;
  buildTimeMs: number;
  bvhTimeMs: number;
  maxDepth: number;
  avgLeafTriangles: number;
  sahCost: number;
  lightCount: number;
  totalLightArea: number;
  traceMs: number;
  denoiseMs: number;
  displayMs: number;
  totalFrameMs: number;
  isGpuTimer: boolean;
  raysPerSecond: number;
  frameHistory: number[];
  resolution: [number, number];
  vram: VramStats;
}

export interface RawPrimitive {
  primType: number; // 1: sphere, 2: box, 3: plane, 4: cylinder, 5: toroid
  worldMat: Float32Array; // 16 floats column-major
  invMat: Float32Array; // 16 floats column-major
  majorR: number;
  minorR: number;
  area: number;
  materialID: number;
  flags: number;
}

export interface BVHMeshRange {
  matID: number;
  vStart: number;
  vCount: number;
  mesh: MeshData;
}

export interface BVHBuildResult {
  vertices: Float32Array;
  normals: Float32Array;
  uvs: Float32Array;
  tangents: Float32Array;
  triangles: Int32Array;
  primitives: Float32Array;
  materials: Float32Array;
  nodes: Float32Array;
  lights: Float32Array;       // RGBA32F packed: (leafItemIdxBits, area, fluxCdf, pdfArea)
  lightCount: number;
  totalLightArea: number;
  totalLightFlux: number;
  rawVertices: Float32Array;
  rawTriangles: Int32Array;
  rawPrimitives: RawPrimitive[];
  rawNodes: {
    minX: number; minY: number; minZ: number;
    maxX: number; maxY: number; maxZ: number;
    leftChild: number;
    count: number;
  }[];
  itemBounds: Float32Array;
  nodeParents: Int32Array;
  itemLeafNode: Int32Array;
  objectItemIndices: number[][];
  meshObjectRanges: Record<string, BVHMeshRange>;
  objectIndexByMaterial: string[];
  vertexCount: number;
  triangleCount: number;
  primitiveCount: number;
  nodeCount: number;
  maxDepth: number;
  avgLeafTriangles: number;
  sahCost: number;
  buildTimeMs: number;
  bvhTimeMs: number;
}
