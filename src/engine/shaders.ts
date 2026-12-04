export const FULLSCREEN_VERTEX_SHADER = `#version 300 es
precision highp float;

out vec2 v_uv;

void main() {
  vec2 pos = vec2(
    float((gl_VertexID & 1) << 2) - 1.0,
    float((gl_VertexID & 2) << 1) - 1.0
  );
  v_uv = pos * 0.5 + 0.5;
  gl_Position = vec4(pos, 0.0, 1.0);
}
`;

export function buildTracerFragmentShader(maxBounces = 32): string {
  const safeMaxBounces = Math.max(1, Math.min(32, Math.floor(maxBounces)));
  return `#version 300 es
precision highp float;
precision highp int;
precision highp isampler2D;
precision highp sampler2DArray;

const float PI = 3.14159265;
const float EPSILON = 0.001;
const int TEX_WIDTH = 2048;
const int MAX_BOUNCES = ${safeMaxBounces};

in vec2 v_uv;

layout(location = 0) out vec4 outAccum;
layout(location = 1) out vec4 outMoments;
layout(location = 2) out vec4 outNormal;
layout(location = 3) out vec4 outAlbedo;

// Ping-pong state textures
uniform sampler2D u_prevAccum;
uniform sampler2D u_prevMoments;
uniform sampler2D u_prevNormal;
uniform sampler2D u_prevAlbedo;

// Scene BVH & geometry buffers packed in 2D textures
uniform sampler2D u_verticesTex;
uniform sampler2D u_normalsTex;
uniform sampler2D u_uvsTex;
uniform sampler2D u_tangentsTex;
uniform isampler2D u_trianglesTex;
uniform sampler2D u_primitivesTex;
uniform sampler2D u_materialsTex;
uniform sampler2D u_nodesTex;
uniform sampler2D u_lightsTex;

// Material texture array (0..15: Albedo, 16..31: Normal, 32..47: Roughness, 48..63: Metallic)
uniform sampler2DArray u_surfaceMaps;

// Custom Equirectangular HDRI & 2D Importance CDF
uniform sampler2D u_envTex;
uniform sampler2D u_envCdfTex;
uniform float u_hdriRotation;
uniform int u_hasCustomHdri;

// Camera & Render Settings
uniform ivec2 u_resolution;
uniform vec2 u_planeSize;
uniform vec3 u_camPos;
uniform vec3 u_camForward;
uniform vec3 u_camRight;
uniform vec3 u_camUp;

uniform int u_frameID;
uniform int u_globalSampleCount;
uniform int u_bounces;
uniform int u_raysPerPixel;
uniform float u_focusDistance;
uniform float u_apertureSize;
uniform int u_apertureBlades;
uniform float u_apertureRotation;
uniform float u_ambientIOR;
uniform float u_noiseFloor;
uniform float u_envIntensity;
uniform int u_envPreset;
uniform vec3 u_sunDir;
uniform float u_skyTurbidity;
uniform float u_sunIntensity;

// Optimizations, Caustics, Temporal Reprojection & Volumetric Fog
uniform int u_enableNEE;
uniform int u_totalLightCount;
uniform float u_totalLightArea;
uniform float u_totalLightFlux;
uniform int u_glassCausticsEnabled;
uniform float u_causticIntensity;

uniform int u_temporalReproj;
uniform int u_isCameraMoving;
uniform int u_hasPrevFrame;
uniform vec3 u_prevCamPos;
uniform vec3 u_prevCamForward;
uniform vec3 u_prevCamRight;
uniform vec3 u_prevCamUp;
uniform vec2 u_prevPlaneSize;

uniform int u_fogEnabled;
uniform float u_fogDensity;
uniform float u_fogRadius;
uniform float u_fogHeightFalloff;
uniform vec3 u_fogColor;
uniform float u_fogAnisotropy;

struct Ray {
  vec3 origin;
  vec3 direction;
};

struct Triangle {
  ivec3 vertexIndices;
  int materialID;
  int needsBackface;
  int primType;
  int isTransmissive;
};

struct RayHit {
  vec3 position;
  vec3 barycentrics; // x = t, y = u, z = v
  Triangle tri;
};

struct AABB {
  vec3 minB;
  vec3 maxB;
};

struct RTMaterial {
  vec3 albedo;
  float emissionIntensity;
  float roughness;
  float metallic;
  float IOR;
  float transmission;
  float dispersion;
  float clearcoat;
  float coatRoughness;
  float focusPower;
  vec2 tiling;
  int albedoMapID;
  int normalMapID;
  int roughnessMapID;
  int metallicMapID;
  float subsurface;
  vec3 ssRadius;
  float ssAnisotropy;
  float iridescence;
  float iridescenceThickness;
  float iridescenceIOR;
  float sheen;
  vec3 sheenColor;
  float sheenRoughness;
  float anisotropy;
  float anisotropyRotation;
  float translucency;
  float retroreflection;
  float flakeAmount;
  float flakeScale;
  vec3 flakeColor;
  float flakeIrregularity;
  float flakeNormalStrength;
  int procType;
  float procScale;
  float procSeed;
  float procBump;
  float procRoughMod;
  float procDensity;
  float procSize;
  float procIrregularity;
  vec3 procColor2;
  vec3 invRot0;
  vec3 invRot1;
  vec3 invRot2;
  vec3 objPos;
};

struct BVHNode {
  AABB bounds;
  int leftChild;
  int triangleCount;
};

ivec2 idxToCoord(int idx) {
  return ivec2(idx % TEX_WIDTH, idx / TEX_WIDTH);
}

vec4 fetchVertex(int idx) {
  return texelFetch(u_verticesTex, idxToCoord(idx), 0);
}
vec4 fetchNormal(int idx) {
  return texelFetch(u_normalsTex, idxToCoord(idx), 0);
}
vec2 fetchUV(int idx) {
  return texelFetch(u_uvsTex, idxToCoord(idx), 0).xy;
}
vec4 fetchTangent(int idx) {
  return texelFetch(u_tangentsTex, idxToCoord(idx), 0);
}
Triangle fetchTriangle(int idx) {
  ivec4 data = texelFetch(u_trianglesTex, idxToCoord(idx), 0);
  Triangle t;
  t.vertexIndices = data.xyz;
  t.materialID = data.w & 0xFFFF;
  t.needsBackface = (data.w >> 16) & 1;
  t.primType = (data.w >> 17) & 7;
  t.isTransmissive = (data.w >> 20) & 1;
  return t;
}
vec4 fetchPrim(int idx) {
  return texelFetch(u_primitivesTex, idxToCoord(idx), 0);
}
RTMaterial fetchMaterial(int matID) {
  int base = matID * 16;
  vec4 t0 = texelFetch(u_materialsTex, idxToCoord(base + 0), 0);
  vec4 t1 = texelFetch(u_materialsTex, idxToCoord(base + 1), 0);
  vec4 t2 = texelFetch(u_materialsTex, idxToCoord(base + 2), 0);
  vec4 t3 = texelFetch(u_materialsTex, idxToCoord(base + 3), 0);

  int matFlags = int(round(t1.w));

  RTMaterial m;
  m.albedo = t0.rgb;
  m.emissionIntensity = t0.w;
  m.roughness = t1.x;
  m.metallic = t1.y;
  m.IOR = t1.z;
  m.transmission = float(matFlags & 1);
  m.dispersion = t2.x;
  m.clearcoat = t2.y;
  m.coatRoughness = t2.z;
  m.focusPower = t2.w;
  m.tiling = t3.xy;
  m.albedoMapID = int(round(t3.z));
  m.normalMapID = int(round(t3.w));

  m.subsurface = 0.0;
  m.ssRadius = vec3(0.05);
  m.ssAnisotropy = 0.0;
  m.iridescence = 0.0;
  m.iridescenceThickness = 400.0;
  m.iridescenceIOR = 1.38;
  m.sheen = 0.0;
  m.sheenColor = vec3(1.0);
  m.sheenRoughness = 0.5;
  m.anisotropy = 0.0;
  m.anisotropyRotation = 0.0;
  m.translucency = 0.0;
  m.retroreflection = 0.0;
  m.flakeAmount = 0.0;
  m.flakeScale = 40.0;
  m.flakeColor = vec3(0.8);
  m.flakeIrregularity = 0.85;
  m.flakeNormalStrength = 1.0;
  m.roughnessMapID = -1;
  m.procType = 0;
  m.procScale = 2.5;
  m.procSeed = 0.0;
  m.procBump = 0.0;
  m.procRoughMod = 0.0;
  m.procDensity = 0.55;
  m.procSize = 0.5;
  m.procIrregularity = 0.6;
  m.procColor2 = vec3(0.0);
  m.metallicMapID = -1;
  m.invRot0 = vec3(1.0, 0.0, 0.0);
  m.invRot1 = vec3(0.0, 1.0, 0.0);
  m.invRot2 = vec3(0.0, 0.0, 1.0);
  m.objPos = vec3(0.0);

  if ((matFlags & 2) != 0) {
    vec4 t4 = texelFetch(u_materialsTex, idxToCoord(base + 4), 0);
    m.subsurface = t4.x;
    m.ssRadius = t4.yzw;
  }
  if ((matFlags & 6) != 0) {
    vec4 t5 = texelFetch(u_materialsTex, idxToCoord(base + 5), 0);
    m.ssAnisotropy = t5.x;
    m.iridescence = t5.y;
    m.iridescenceThickness = t5.z;
    m.iridescenceIOR = t5.w;
  }
  if ((matFlags & 8) != 0) {
    vec4 t6 = texelFetch(u_materialsTex, idxToCoord(base + 6), 0);
    m.sheen = t6.x;
    m.sheenColor = t6.yzw;
  }
  if ((matFlags & 24) != 0) {
    vec4 t7 = texelFetch(u_materialsTex, idxToCoord(base + 7), 0);
    m.sheenRoughness = t7.x;
    m.anisotropy = t7.y;
    m.anisotropyRotation = t7.z;
    m.translucency = t7.w;
  }
  if ((matFlags & 32) != 0) {
    vec4 t8 = texelFetch(u_materialsTex, idxToCoord(base + 8), 0);
    m.retroreflection = t8.x;
    m.flakeAmount = t8.y;
    m.flakeScale = t8.z;
    m.roughnessMapID = int(round(t8.w));
  }
  if ((matFlags & 64) != 0) {
    vec4 t9 = texelFetch(u_materialsTex, idxToCoord(base + 9), 0);
    vec4 t10 = texelFetch(u_materialsTex, idxToCoord(base + 10), 0);
    m.procType = int(round(t9.x));
    m.procScale = t9.y;
    m.procBump = t9.z;
    m.procRoughMod = t9.w;
    m.procColor2 = t10.rgb;
    m.metallicMapID = int(round(t10.w));
  }
  if (m.procType > 0 || m.flakeAmount > 0.001) {
    vec4 t11 = texelFetch(u_materialsTex, idxToCoord(base + 11), 0);
    vec4 t12 = texelFetch(u_materialsTex, idxToCoord(base + 12), 0);
    vec4 t13 = texelFetch(u_materialsTex, idxToCoord(base + 13), 0);
    m.invRot0 = t11.xyz;
    m.invRot1 = t12.xyz;
    m.invRot2 = t13.xyz;
    m.objPos = vec3(t11.w, t12.w, t13.w);
  }
  if (m.procType > 0) {
    vec4 t15p = texelFetch(u_materialsTex, idxToCoord(base + 15), 0);
    m.procSeed = clamp(t15p.y, 0.0, 100.0);
    m.procDensity = clamp(t15p.z, 0.0, 1.0);
    float packedVal = max(0.0, t15p.w);
    float qSizeInt = floor(packedVal);
    m.procSize = clamp(qSizeInt * 0.001, 0.0, 1.0);
    m.procIrregularity = clamp((packedVal - qSizeInt - 0.002) / 0.994, 0.0, 1.0);
  }
  if (m.flakeAmount > 0.001) {
    vec4 t14 = texelFetch(u_materialsTex, idxToCoord(base + 14), 0);
    vec4 t15 = texelFetch(u_materialsTex, idxToCoord(base + 15), 0);
    m.flakeColor = t14.rgb;
    m.flakeIrregularity = clamp(t14.w, 0.0, 1.0);
    m.flakeNormalStrength = clamp(t15.x, 0.0, 2.0);
  }
  return m;
}
BVHNode fetchNode(int nodeIdx) {
  int base = nodeIdx * 2;
  vec4 t0 = texelFetch(u_nodesTex, idxToCoord(base + 0), 0);
  vec4 t1 = texelFetch(u_nodesTex, idxToCoord(base + 1), 0);
  BVHNode n;
  n.bounds.minB = t0.xyz;
  n.leftChild = int(round(t0.w));
  n.bounds.maxB = t1.xyz;
  n.triangleCount = int(round(t1.w));
  return n;
}

float uintToFloat(uint v) {
  return float(v >> 8u) * (1.0 / 16777216.0);
}

// Chris Wellons' full-avalanche 32-bit bijective hash
uint Triple32(uint x) {
  x ^= x >> 17u;
  x *= 0xed5ad4bbu;
  x ^= x >> 11u;
  x *= 0xac4c1b51u;
  x ^= x >> 15u;
  x *= 0x31848babu;
  x ^= x >> 14u;
  return x;
}

float rand(inout uint state) {
  state = state * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return uintToFloat((word >> 22u) ^ word);
}

// Pure GLSL ES 3.00 32-bit bit reversal + Burley (JCGT 2020) hash-based Owen scrambling
uint ReverseBits32(uint x) {
  x = ((x & 0xaaaaaaaau) >> 1u) | ((x & 0x55555555u) << 1u);
  x = ((x & 0xccccccccu) >> 2u) | ((x & 0x33333333u) << 2u);
  x = ((x & 0xf0f0f0f0u) >> 4u) | ((x & 0x0f0f0f0fu) << 4u);
  x = ((x & 0xff00ff00u) >> 8u) | ((x & 0x00ff00ffu) << 8u);
  return (x >> 16u) | (x << 16u);
}

uint LaineKarrasPermutation(uint x, uint seed) {
  x += seed;
  x ^= x * 0x6c50b47cu;
  x ^= x * 0xb82f1e52u;
  x ^= x * 0xc7afe638u;
  x ^= x * 0x8d22f6e6u;
  return x;
}

uint OwenScramble(uint p, uint seed) {
  return ReverseBits32(LaineKarrasPermutation(ReverseBits32(p), seed));
}

uint SobolDim1(uint index) {
  uint r = 0u;
  for (uint v = 0x80000000u; index != 0u; index >>= 1u, v ^= v >> 1u) {
    if ((index & 1u) != 0u) r ^= v;
  }
  return r;
}

float SampleSobol1D(uint sampleIdx, uint pixelSeed, uint dimId) {
  uint dimSeed = Triple32(pixelSeed ^ (dimId * 0x9e3779b9u));
  uint idx = OwenScramble(sampleIdx, dimSeed);
  return uintToFloat(OwenScramble(ReverseBits32(idx), Triple32(dimSeed ^ 0x85ebca6bu)));
}

vec2 SampleSobol2D(uint sampleIdx, uint pixelSeed, uint pairId) {
  uint baseSeed = Triple32(pixelSeed ^ (pairId * 0x9e3779b9u));
  uint idx = OwenScramble(sampleIdx, baseSeed);
  uint d0 = OwenScramble(ReverseBits32(idx), Triple32(baseSeed ^ 0x85ebca6bu));
  uint d1 = OwenScramble(SobolDim1(idx), Triple32(baseSeed ^ 0xc2b2ae35u));
  return vec2(uintToFloat(d0), uintToFloat(d1));
}

vec3 WavelengthToVector(float wavelength) {
  float sigma = 75.0;
  float boost = 2.15;
  float invSigmaSq2 = -0.5 / (sigma * sigma);
  vec3 color;
  color.r = exp(pow(wavelength - 620.0, 2.0) * invSigmaSq2);
  color.g = exp(pow(wavelength - 540.0, 2.0) * invSigmaSq2);
  color.b = exp(pow(wavelength - 460.0, 2.0) * invSigmaSq2);
  return color * boost;
}

float Luminance(vec3 color) {
  return dot(color, vec3(0.2126, 0.7152, 0.0722));
}

float GetNoise(vec2 moments, float N) {
  float mean = moments.x / max(1.0, N);
  float meanOfSq = moments.y / max(1.0, N);
  float variance = abs(meanOfSq - (mean * mean));
  return sqrt(variance);
}

vec3 SampleHemisphereCosine2D(vec3 normal, vec2 rnd) {
  float r = sqrt(rnd.x);
  float phi = 2.0 * PI * rnd.y;
  float x = r * cos(phi);
  float y = r * sin(phi);
  float z = sqrt(max(0.0, 1.0 - rnd.x));

  vec3 helper = abs(normal.x) > 0.99 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
  vec3 tangent = normalize(cross(normal, helper));
  vec3 bitangent = cross(normal, tangent);
  return normalize(x * tangent + y * bitangent + z * normal);
}

vec3 SampleHemisphereCosine(vec3 normal, inout uint seed) {
  return SampleHemisphereCosine2D(normal, vec2(rand(seed), rand(seed)));
}

float SmithG1GGX(float NdotW, float a) {
  float a2 = a * a;
  float c = max(1e-4, NdotW);
  return (2.0 * c) / max(1e-4, c + sqrt(a2 + (1.0 - a2) * c * c));
}

vec3 SampleGGX2D(float roughness, vec3 N, vec2 rnd) {
  float a = max(0.002, roughness * roughness);
  float x1 = rnd.x;
  float x2 = rnd.y;

  float phi = 2.0 * PI * x1;
  float cosTheta = sqrt((1.0 - x2) / (1.0 + (a * a - 1.0) * x2));
  float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));

  vec3 H;
  H.x = cos(phi) * sinTheta;
  H.y = sin(phi) * sinTheta;
  H.z = cosTheta;

  vec3 up = abs(N.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
  vec3 tangent = normalize(cross(up, N));
  vec3 bitangent = cross(N, tangent);
  return normalize(tangent * H.x + bitangent * H.y + N * H.z);
}

vec3 SampleGGX(float roughness, vec3 N, inout uint seed) {
  return SampleGGX2D(roughness, N, vec2(rand(seed), rand(seed)));
}

vec3 SampleGGXAnisoVNDF2D(
  float roughness,
  float anisotropy,
  vec3 T,
  vec3 B,
  vec3 N,
  vec3 V,
  vec2 rnd
) {
  float aspect = sqrt(1.0 - 0.9 * clamp(anisotropy, 0.0, 0.98));
  float r2 = max(0.002, roughness * roughness);
  float ax = max(0.002, r2 / aspect);
  float ay = max(0.002, r2 * aspect);

  vec3 Vlocal = normalize(vec3(dot(V, T), dot(V, B), max(0.02, dot(V, N))));
  vec3 Vh = normalize(vec3(ax * Vlocal.x, ay * Vlocal.y, Vlocal.z));
  float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
  vec3 T1 = lensq > 1e-7 ? vec3(-Vh.y, Vh.x, 0.0) / sqrt(lensq) : vec3(1.0, 0.0, 0.0);
  vec3 T2 = cross(Vh, T1);

  float r = sqrt(rnd.x);
  float phi = 2.0 * PI * rnd.y;
  float t1 = r * cos(phi);
  float t2 = r * sin(phi);
  float s = 0.5 * (1.0 + Vh.z);
  t2 = (1.0 - s) * sqrt(max(0.0, 1.0 - t1 * t1)) + s * t2;
  vec3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;
  vec3 Hlocal = normalize(vec3(ax * Nh.x, ay * Nh.y, max(1e-4, Nh.z)));
  return normalize(T * Hlocal.x + B * Hlocal.y + N * Hlocal.z);
}

vec3 SampleGGXAnisoVNDF(
  float roughness,
  float anisotropy,
  vec3 T,
  vec3 B,
  vec3 N,
  vec3 V,
  inout uint seed
) {
  return SampleGGXAnisoVNDF2D(roughness, anisotropy, T, B, N, V, vec2(rand(seed), rand(seed)));
}

float EvalCharlieSheen(float sheenRoughness, float NdotH) {
  float alpha = clamp(sheenRoughness, 0.05, 1.0);
  float invAlpha = 1.0 / alpha;
  float cos2h = NdotH * NdotH;
  float sin2h = max(1.0 - cos2h, 0.0078125);
  return (2.0 + invAlpha) * pow(sin2h, invAlpha * 0.5) / (2.0 * PI);
}

vec3 Hash33(vec3 p) {
  p = fract(p * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.xxy + p.yxx) * p.zyx);
}

// Single octave of regular-to-irregular 3D Voronoi micro-flakes with procedural normal map relief
void EvalFlakeOctave(
  vec3 pos,
  float density,
  float irregularity,
  float normalStrength,
  float maxTilt,
  vec3 T,
  vec3 B,
  vec3 facingN,
  out float outCov,
  out vec3 outNormal,
  out float outRough,
  out float outTint
) {
  outCov = 0.0;
  outNormal = facingN;
  outRough = 0.08;
  outTint = 0.5;

  float irreg = clamp(irregularity, 0.0, 1.0);
  float nStr = clamp(normalStrength, 0.0, 2.0);

  // Domain warp scales with irregularity (0 = clean regular lattice, 1 = organic broken grid)
  vec3 wp = pos + irreg * (
    0.24 * sin(pos.yzx * 1.73 + vec3(0.5, 1.9, 3.1))
    + 0.13 * cos(pos.zxy * 3.17 + vec3(2.2, 0.7, 4.4))
  );

  vec3 baseCell = floor(wp);
  vec3 fracP = wp - baseCell;

  float d1Sq = 100.0;
  float d2Sq = 100.0;
  vec3 bestCell = baseCell;
  vec3 bestDelta = vec3(0.0);

  for (int z = -1; z <= 1; z++) {
    for (int y = -1; y <= 1; y++) {
      for (int x = -1; x <= 1; x++) {
        vec3 offset = vec3(float(x), float(y), float(z));
        vec3 cellId = baseCell + offset;
        vec3 jitter = Hash33(cellId);
        // 0 = centered regular grid points, 1 = scattered Voronoi centers
        vec3 featurePos = offset + mix(vec3(0.5), mix(vec3(0.12), vec3(0.88), jitter), irreg);
        vec3 delta = fracP - featurePos;
        float distSq = dot(delta, delta);
        if (distSq < d1Sq) {
          d2Sq = d1Sq;
          d1Sq = distSq;
          bestCell = cellId;
          bestDelta = delta;
        } else if (distSq < d2Sq) {
          d2Sq = distSq;
        }
      }
    }
  }

  vec3 h1 = Hash33(bestCell + vec3(7.13, 19.47, 3.89));
  vec3 h2 = Hash33(bestCell + vec3(43.21, 11.73, 29.57));

  // Regular mode (0) keeps deterministic cell occupancy; irregular mode (1) adds stochastic sparsity
  float presenceProb = mix(1.0, clamp(density * 0.96, 0.0, 0.96), smoothstep(0.0, 0.35, irreg));
  if (h1.x > presenceProb) {
    return;
  }

  float d1 = sqrt(max(1e-8, d1Sq));
  float d2 = sqrt(max(d1Sq, d2Sq));
  float edgeGap = d2 - d1;

  // Regular mode (0) yields circular dots; irregular mode (1) elongates & chips Voronoi shards
  vec3 shardAxis = normalize(h2 * 2.0 - 1.0 + vec3(1e-4, 0.0, 0.0));
  vec3 dir = bestDelta / max(1e-4, d1);
  float elong = mix(1.0, 0.74 + 0.52 * abs(dot(dir, shardAxis)), irreg);
  float chipWarp = irreg * 0.065 * sin(dot(bestDelta, shardAxis) * 21.0 + h1.y * 6.28318);
  float shapedDist = d1 * elong + chipWarp;

  float regularRadius = mix(0.14, 0.42, density);
  float irregularRadius = mix(0.19, 0.48, h1.y * h1.y * 0.55 + h1.y * 0.45) * mix(0.75, 1.12, density);
  float targetRadius = mix(regularRadius, irregularRadius, irreg);
  float radialMask = 1.0 - smoothstep(targetRadius * 0.72, targetRadius, shapedDist);
  float borderMask = mix(1.0, smoothstep(0.025, 0.11, edgeGap), irreg);
  float cov = radialMask * borderMask;

  if (cov <= 0.005) {
    return;
  }

  // Procedural flake normal map: beveled rim gradient + tilted platelet facet normal
  float edgeNorm = smoothstep(targetRadius * 0.48, targetRadius, shapedDist);
  vec2 rimTangent = vec2(dot(dir, T), dot(dir, B));
  float tiltMag = pow(h1.z, 1.55) * maxTilt * mix(0.10, 1.0, irreg);
  float azim = h2.x * 2.0 * PI;
  vec2 facetTilt = vec2(cos(azim), sin(azim)) * tiltMag;
  vec2 slope2D = (facetTilt + rimTangent * (0.36 * edgeNorm)) * nStr;
  float slopeLen = length(slope2D);
  if (slopeLen > 1.35) {
    slope2D *= (1.35 / slopeLen);
  }
  vec3 tiltedN = normalize(facingN + T * slope2D.x + B * slope2D.y);

  outCov = cov;
  outNormal = normalize(mix(facingN, tiltedN, cov));
  outRough = mix(0.032, 0.135, mix(0.25, h2.y, irreg));
  outTint = mix(0.5, h2.z, irreg);
}

// Two-octave metallic micro-flake evaluation (primary platelets + fine sparkle dust)
void EvalMetallicFlakes(
  vec3 localPos,
  float flakeAmount,
  float flakeScale,
  float flakeIrregularity,
  float flakeNormalStrength,
  vec3 facingN,
  vec3 facingGeomN,
  out float outCov,
  out vec3 outNormal,
  out float outRough,
  out float outTint
) {
  vec3 helper = abs(facingN.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  vec3 T = normalize(cross(helper, facingN));
  vec3 B = cross(facingN, T);

  float irreg = clamp(flakeIrregularity, 0.0, 1.0);
  float baseFreq = max(10.0, flakeScale) * 2.75;
  float fineFreq = baseFreq * 2.35;

  float cov1, rough1, tint1;
  vec3 n1;
  EvalFlakeOctave(
    localPos * baseFreq,
    flakeAmount,
    irreg,
    flakeNormalStrength,
    0.29,
    T,
    B,
    facingN,
    cov1,
    n1,
    rough1,
    tint1
  );

  float cov2, rough2, tint2;
  vec3 n2;
  EvalFlakeOctave(
    localPos * fineFreq + vec3(13.7, -9.4, 6.2),
    clamp(flakeAmount * 0.92, 0.0, 1.0),
    irreg,
    flakeNormalStrength,
    0.21,
    T,
    B,
    facingN,
    cov2,
    n2,
    rough2,
    tint2
  );

  // Fine dust layer fades in smoothly as irregularity moves above 0 (regular)
  float fineWeight = cov2 * (1.0 - cov1 * 0.72) * smoothstep(0.0, 0.35, irreg);
  outCov = clamp(cov1 + fineWeight * 0.85, 0.0, 1.0);

  if (outCov <= 0.001) {
    outNormal = facingN;
    outRough = 0.08;
    outTint = 0.5;
    return;
  }

  float w1 = cov1;
  float w2 = fineWeight;
  float wSum = max(1e-5, w1 + w2);
  vec3 blendedN = normalize(n1 * w1 + n2 * w2);
  if (dot(blendedN, facingGeomN) < 0.06) {
    blendedN = normalize(mix(blendedN, facingGeomN, 0.55));
  }
  outNormal = blendedN;
  outRough = (rough1 * w1 + rough2 * w2) / wSum;
  outTint = (tint1 * w1 + tint2 * w2) / wSum;
}

float PhaseHG(float cosTheta, float g) {
  float g2 = g * g;
  float denom = max(0.001, 1.0 + g2 - 2.0 * g * cosTheta);
  return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

vec3 SampleHG(vec3 dir, float g, inout uint seed) {
  float r1 = rand(seed);
  float r2 = rand(seed);
  float cosTheta;
  if (abs(g) < 1e-3) {
    cosTheta = 1.0 - 2.0 * r1;
  } else {
    float sqrTerm = (1.0 - g * g) / (1.0 - g + 2.0 * g * r1);
    cosTheta = (1.0 + g * g - sqrTerm * sqrTerm) / (2.0 * g);
  }
  float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
  float phi = 2.0 * PI * r2;

  vec3 up = abs(dir.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
  vec3 tangent = normalize(cross(up, dir));
  vec3 bitangent = cross(dir, tangent);
  return normalize(
    tangent * (sinTheta * cos(phi)) +
    bitangent * (sinTheta * sin(phi)) +
    dir * cosTheta
  );
}

vec2 SampleUnitDisk2D(vec2 rnd) {
  float r = sqrt(rnd.x);
  float theta = 2.0 * PI * rnd.y;
  return vec2(r * cos(theta), r * sin(theta));
}

vec2 SampleApertureDisk2D(vec2 rnd) {
  if (u_apertureBlades < 3) {
    return SampleUnitDisk2D(rnd);
  }
  float n = float(u_apertureBlades);
  float sectorAngle = (2.0 * PI) / n;
  float sectorScaled = rnd.x * n;
  float k = floor(sectorScaled);
  float u1 = fract(sectorScaled);
  float u2 = rnd.y;
  if (u1 + u2 > 1.0) {
    u1 = 1.0 - u1;
    u2 = 1.0 - u2;
  }
  float a0 = u_apertureRotation + k * sectorAngle;
  float a1 = a0 + sectorAngle;
  return u1 * vec2(cos(a0), sin(a0)) + u2 * vec2(cos(a1), sin(a1));
}

vec3 SampleTrianglePoint2D(vec3 v0, vec3 v1, vec3 v2, vec2 rnd) {
  float sqrtR1 = sqrt(rnd.x);
  float u = 1.0 - sqrtR1;
  float v = sqrtR1 * (1.0 - rnd.y);
  float w = sqrtR1 * rnd.y;
  return u * v0 + v * v1 + w * v2;
}

float Hash31(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}

float Noise3D(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

  float n000 = Hash31(i + vec3(0.0, 0.0, 0.0));
  float n100 = Hash31(i + vec3(1.0, 0.0, 0.0));
  float n010 = Hash31(i + vec3(0.0, 1.0, 0.0));
  float n110 = Hash31(i + vec3(1.0, 1.0, 0.0));
  float n001 = Hash31(i + vec3(0.0, 0.0, 1.0));
  float n101 = Hash31(i + vec3(1.0, 0.0, 1.0));
  float n011 = Hash31(i + vec3(0.0, 1.0, 1.0));
  float n111 = Hash31(i + vec3(1.0, 1.0, 1.0));

  float nx00 = mix(n000, n100, u.x);
  float nx10 = mix(n010, n110, u.x);
  float nx01 = mix(n001, n101, u.x);
  float nx11 = mix(n011, n111, u.x);
  return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

float Fbm3D(vec3 p) {
  float sum = 0.0;
  float amp = 0.5;
  for (int i = 0; i < 4; i++) {
    sum += amp * Noise3D(p);
    p = p * 2.03 + vec3(17.1, 31.7, 11.3);
    amp *= 0.5;
  }
  return sum;
}

vec3 RotateProcCoords(vec3 sp, float seed) {
  if (abs(seed) < 0.0001) return sp;
  float ay = seed * 1.1723;
  float ax = seed * 0.7319;
  float cy = cos(ay), sy = sin(ay);
  float cx = cos(ax), sx = sin(ax);
  float rx = sp.x * cy - sp.z * sy;
  float rz1 = sp.x * sy + sp.z * cy;
  float ry = sp.y * cx - rz1 * sx;
  float rz = sp.y * sx + rz1 * cx;
  vec3 shift = vec3(
    sin(seed * 12.9898 + 0.37) * 29.7 + seed * 3.17,
    cos(seed * 78.233 + 1.13) * 23.4 + seed * 4.71,
    sin(seed * 39.425 + 2.41) * 31.9 + seed * 2.53
  );
  return vec3(rx, ry, rz) + shift;
}

vec3 TriplanarWeights(vec3 localN, float powerExp) {
  vec3 an = max(abs(localN), vec3(1e-4));
  vec3 pw = pow(an, vec3(powerExp));
  return pw / max(1e-5, pw.x + pw.y + pw.z);
}

float EvalScratchPlane(vec2 uvIn, float amount, float sizeParam, float irreg, float seed) {
  float maxScratch = 0.0;
  for (int layer = 0; layer < 2; layer++) {
    float lFloat = float(layer);
    float freq = layer == 1 ? 3.85 : 2.2;
    float angBias = (layer == 1 ? 1.85 : 0.35) + seed * 0.43;
    vec2 uv = uvIn * freq + vec2(lFloat * 13.7, lFloat * -8.3);
    vec2 baseC = floor(uv);
    vec2 fracUV = uv - baseC;
    float prob = mix(0.05, 0.96, amount) * (layer == 1 ? 0.85 : 1.0);

    for (int dy = -1; dy <= 1; dy++) {
      for (int dx = -1; dx <= 1; dx++) {
        vec2 off = vec2(float(dx), float(dy));
        vec2 cellId = baseC + off;
        vec3 h1 = Hash33(vec3(cellId.x, cellId.y, seed * 0.37 + lFloat * 19.3 + 1.7));
        vec3 h2 = Hash33(vec3(cellId.x * 1.3 + 7.1, cellId.y * 0.9 - 3.4, seed * 0.71 + lFloat * 11.1));
        if (h1.x <= prob) {
          vec2 center = off + vec2(0.15) + vec2(0.7) * h1.yz;
          float ang = mix(angBias + (h2.x - 0.5) * 0.45, h2.x * 2.0 * PI, 0.22 + 0.78 * irreg);
          vec2 dir = vec2(cos(ang), sin(ang));
          vec2 perp = vec2(-dir.y, dir.x);
          vec2 delta = fracUV - center;
          float along = dot(delta, dir);
          float across = dot(delta, perp);
          float halfLen = mix(0.16, 0.62, sizeParam) * mix(1.0, 0.55 + 0.85 * h2.y, irreg);
          float halfW = mix(0.005, 0.036, sizeParam) * mix(1.0, 0.65 + 0.7 * h2.z, irreg);
          across += irreg * 0.14 * halfLen * sin((along / max(0.05, halfLen)) * 3.14159 + h2.y * 6.283);
          float clampedAlong = clamp(along, -halfLen, halfLen);
          float uFrac = abs(clampedAlong) / max(0.01, halfLen);
          float taper = max(0.18, 1.0 - uFrac * uFrac);
          float effW = max(0.002, halfW * taper);
          float dNorm = length(vec2((along - clampedAlong) / max(0.004, effW), across / effW));
          float sVal = (1.0 - smoothstep(0.32, 1.0, dNorm)) * mix(0.45, 1.0, h2.z) * (layer == 1 ? 0.82 : 1.0);
          maxScratch = max(maxScratch, sVal);
        }
      }
    }
  }
  return clamp(maxScratch, 0.0, 1.0);
}

void EvalGrassPlane(vec2 uvIn, float density, float sizeParam, float irreg, float seed, out float outFactor, out float outHeight) {
  float bestCov = 0.0;
  float bestH = 0.0;
  float clump = Noise3D(vec3(uvIn * 0.9, seed * 0.27));
  float soilH = 0.07 * Noise3D(vec3(uvIn * 7.5, seed * 0.41 + 3.2));

  for (int layer = 0; layer < 2; layer++) {
    float lFloat = float(layer);
    float freq = layer == 1 ? 5.4 : 3.6;
    vec2 uv = uvIn * freq + vec2(lFloat * 19.1, lFloat * -11.7);
    vec2 baseC = floor(uv);
    vec2 fracUV = uv - baseC;
    float baseProb = mix(0.10, 0.99, density);
    float prob = clamp(baseProb * mix(1.0, 0.5 + 0.85 * clump, irreg * 0.6), 0.03, 0.99);

    for (int dy = -1; dy <= 1; dy++) {
      for (int dx = -1; dx <= 1; dx++) {
        vec2 off = vec2(float(dx), float(dy));
        vec2 cellId = baseC + off;
        vec3 h1 = Hash33(vec3(cellId.x, cellId.y, seed * 0.43 + lFloat * 23.7 + 5.1));
        vec3 h2 = Hash33(vec3(cellId.x * 1.17 + 3.9, cellId.y * 0.83 - 7.2, seed * 0.67 + lFloat * 13.3));
        if (h1.x <= prob) {
          vec2 root = off + vec2(0.12) + vec2(0.76) * h1.yz;
          float windSwirl = irreg * 0.85 * sin(uvIn.x * 1.4 - uvIn.y * 1.1 + seed * 0.2);
          float ang = h2.x * 2.0 * PI + windSwirl;
          vec2 dir = vec2(cos(ang), sin(ang));
          vec2 perp = vec2(-dir.y, dir.x);
          vec2 delta = fracUV - root;
          float along = dot(delta, dir);
          float across = dot(delta, perp);
          float bLen = mix(0.24, 0.68, sizeParam) * mix(1.0, 0.62 + 0.72 * h2.y, irreg);
          float bHalfW = mix(0.022, 0.088, sizeParam);
          float uNorm = clamp(along / max(0.05, bLen), 0.0, 1.0);
          across -= irreg * 0.22 * uNorm * uNorm * bLen * (h2.z - 0.5) * 2.0;
          float wAtU = max(0.004, bHalfW * (1.0 - 0.86 * pow(uNorm, 1.2)));
          float lenMask = smoothstep(-0.02, 0.05, along) * (1.0 - smoothstep(bLen * 0.90, bLen, along));
          float widMask = 1.0 - smoothstep(wAtU * 0.42, wAtU, abs(across));
          float bMask = lenMask * widMask;
          if (bMask > 0.005) {
            float rib = 1.0 - 0.16 * min(1.0, abs(across) / wAtU);
            float hVal = bMask * (0.24 + 0.64 * uNorm + 0.12 * h2.z) * rib;
            if (hVal > bestH) {
              bestH = hVal;
            }
            bestCov = max(bestCov, bMask);
          }
        }
      }
    }
  }
  outFactor = clamp(bestCov * (0.72 + 0.28 * bestH), 0.0, 1.0);
  outHeight = mix(soilH, bestH, bestCov);
}

void EvalGravel3D(vec3 sp, float density, float sizeParam, float irreg, float seed, out float outFactor, out float outHeight) {
  vec3 scaledP = sp * 2.35;
  vec3 wp = scaledP + irreg * (
    0.20 * sin(scaledP.yzx * 2.3 + vec3(0.7, 2.1, 4.3))
    + 0.09 * cos(scaledP.zxy * 4.7 + vec3(2.4, 0.8, 3.6))
  );
  vec3 baseCell = floor(wp);
  vec3 fracP = wp - baseCell;

  float d1Sq = 100.0;
  float d2Sq = 100.0;
  vec3 bestCell = baseCell;
  vec3 bestDelta = vec3(0.0);

  for (int z = -1; z <= 1; z++) {
    for (int y = -1; y <= 1; y++) {
      for (int x = -1; x <= 1; x++) {
        vec3 off = vec3(float(x), float(y), float(z));
        vec3 cellId = baseCell + off;
        vec3 jitter = Hash33(cellId + vec3(seed * 0.13, seed * 0.29, seed * 0.41));
        vec3 featurePos = off + mix(vec3(0.5), mix(vec3(0.12), vec3(0.88), jitter), 0.22 + 0.78 * irreg);
        vec3 delta = fracP - featurePos;
        float distSq = dot(delta, delta);
        if (distSq < d1Sq) {
          d2Sq = d1Sq;
          d1Sq = distSq;
          bestCell = cellId;
          bestDelta = delta;
        } else if (distSq < d2Sq) {
          d2Sq = distSq;
        }
      }
    }
  }

  vec3 h1 = Hash33(bestCell + vec3(11.3, 27.9, 5.1));
  vec3 h2 = Hash33(bestCell + vec3(37.7, 13.1, 41.3));
  float grit = Noise3D(scaledP * 5.2);
  float presence = mix(0.20, 0.99, density);
  if (h1.x > presence) {
    outFactor = 0.08 * grit;
    outHeight = 0.08 * grit;
    return;
  }

  float d1 = sqrt(max(1e-8, d1Sq));
  float d2 = sqrt(max(d1Sq, d2Sq));
  float edgeGap = d2 - d1;
  vec3 shardAxis = normalize(h2 * 2.0 - 1.0 + vec3(1e-4, 0.0, 0.0));
  vec3 dir = bestDelta / max(1e-4, d1);
  float elong = mix(1.0, 0.68 + 0.62 * abs(dot(dir, shardAxis)), irreg);
  float facetWarp = irreg * 0.075 * sin(dot(bestDelta, shardAxis) * 16.0 + h1.y * 6.28318);
  float shapedDist = d1 * elong + facetWarp;

  float rad = mix(0.18, 0.47, sizeParam) * mix(1.0, 0.56 + 0.72 * h1.y, irreg);
  float borderMask = smoothstep(0.012, 0.085, edgeGap);
  float rockCov = (1.0 - smoothstep(rad * 0.76, rad, shapedDist)) * borderMask;
  float dome = pow(clamp(1.0 - shapedDist / max(0.05, rad), 0.0, 1.0), mix(0.40, 0.78, irreg));
  float rockH = 0.16 + 0.84 * dome + 0.06 * irreg * (grit - 0.5);
  float tone = mix(0.28, 1.0, h2.x);

  outFactor = mix(0.08 * grit, tone, rockCov);
  outHeight = mix(0.08 * grit, rockH, rockCov);
}

void EvalFabricPlane(vec2 uvIn, float density, float threadSize, float irreg, float seed, out float outFactor, out float outHeight) {
  float freqMult = mix(1.8, 5.4, density);
  vec2 scaledUV = uvIn * freqMult;
  vec2 wuv = scaledUV + irreg * 0.085 * vec2(
    sin(scaledUV.y * 1.4 + seed * 0.73),
    cos(scaledUV.x * 1.3 - seed * 0.59)
  );
  vec2 cell = floor(wuv);
  vec2 f = fract(wuv);
  int cx = int(cell.x);
  int cy = int(cell.y);

  vec3 hWarp = Hash33(vec3(cell.x, seed * 0.31, 1.7));
  vec3 hWeft = Hash33(vec3(cell.y, seed * 0.47, 8.3));
  float baseHalfW = mix(0.16, 0.48, threadSize) * mix(0.84, 1.06, density);
  float warpHalfW = clamp(baseHalfW * mix(1.0, 0.82 + 0.36 * hWarp.x, irreg), 0.08, 0.495);
  float weftHalfW = clamp(baseHalfW * mix(1.0, 0.82 + 0.36 * hWeft.x, irreg), 0.08, 0.495);

  float dx = abs(f.x - 0.5);
  float dy = abs(f.y - 0.5);
  float warpMask = 1.0 - smoothstep(warpHalfW * 0.74, warpHalfW, dx);
  float weftMask = 1.0 - smoothstep(weftHalfW * 0.74, weftHalfW, dy);

  float ux = min(1.0, dx / max(0.05, warpHalfW));
  float uy = min(1.0, dy / max(0.05, weftHalfW));
  float warpArch = sqrt(max(0.0, 1.0 - ux * ux));
  float weftArch = sqrt(max(0.0, 1.0 - uy * uy));

  float warpParity = ((cx & 1) == 0) ? 0.0 : 1.0;
  float weftParity = ((cy & 1) == 0) ? 0.0 : 1.0;
  float warpWave = 0.5 + 0.5 * cos((wuv.y - 0.5 + warpParity) * PI);
  float weftWave = 0.5 - 0.5 * cos((wuv.x - 0.5 + weftParity) * PI);

  float twistWarp = 0.06 * sin(wuv.y * 16.0 + dx * 24.0);
  float twistWeft = 0.06 * sin(wuv.x * 16.0 + dy * 24.0);
  float warpZ = warpMask * warpArch * (0.35 + 0.65 * warpWave);
  float weftZ = weftMask * weftArch * (0.35 + 0.65 * weftWave);

  if (warpZ >= weftZ && warpMask > 0.02) {
    outFactor = clamp(0.08 + irreg * (hWarp.y - 0.5) * 0.18, 0.0, 1.0);
    outHeight = max(0.0, warpZ + twistWarp);
  } else if (weftMask > 0.02) {
    outFactor = clamp(0.92 + irreg * (hWeft.y - 0.5) * 0.18, 0.0, 1.0);
    outHeight = max(0.0, weftZ + twistWeft);
  } else {
    outFactor = 0.5;
    outHeight = 0.0;
  }
}

void EvalProceduralPattern(
  int pType,
  vec3 p,
  vec3 localN,
  float scale,
  float seed,
  float density,
  float detailSize,
  float irreg,
  out float factor,
  out float height
) {
  factor = 0.0;
  height = 0.0;
  vec3 sp = RotateProcCoords(p * scale, seed);
  bool hasSeed = abs(seed) >= 0.0001;
  if (pType == 1) {
    // 3D Checkerboard
    ivec3 c = ivec3(floor(sp + 1e-4));
    factor = float((c.x + c.y + c.z) & 1);
    vec3 f = abs(fract(sp) - 0.5);
    float edge = max(max(f.x, f.y), f.z);
    height = 1.0 - smoothstep(0.45, 0.5, edge);
  } else if (pType == 2) {
    // Marble veins
    float turb = Fbm3D(sp);
    float warpAmp = hasSeed ? (5.2 + 1.45 * sin(seed * 1.91)) : 5.2;
    float v = 0.5 + 0.5 * sin(sp.x * 2.4 + sp.y * 1.1 + warpAmp * turb);
    factor = pow(max(v, 0.0), 0.55);
    height = factor;
  } else if (pType == 3) {
    // Concentric wood grain rings
    vec2 coreShift = hasSeed ? vec2(sin(seed * 2.13), cos(seed * 3.47)) * 0.9 : vec2(0.0);
    float warp = Fbm3D(sp * 0.65) * 1.8;
    float r = length(sp.xz + coreShift + vec2(warp * 0.35, warp * 0.25)) * 4.5 + warp;
    float ring = 0.5 + 0.5 * sin(r * PI);
    factor = smoothstep(0.15, 0.85, pow(max(ring, 0.0), 0.65));
    height = factor;
  } else if (pType == 4) {
    // 3D FBM Noise (domain-warped when seeded)
    vec3 np = sp;
    if (hasSeed) {
      float dWarp = 0.35 * (0.5 + 0.5 * cos(seed * 2.71));
      vec3 flow = vec3(
        Fbm3D(sp + vec3(5.2, 1.3, 8.7)) - 0.5,
        Fbm3D(sp + vec3(11.4, 3.9, 2.1)) - 0.5,
        Fbm3D(sp + vec3(1.7, 9.5, 6.4)) - 0.5
      );
      np = sp + flow * (dWarp * 2.4);
    }
    float n = clamp(Fbm3D(np) * 1.25 - 0.12, 0.0, 1.0);
    factor = n;
    height = n;
  } else if (pType == 5) {
    // Surface Scratches (triplanar)
    vec3 w = TriplanarWeights(localN, 4.0);
    float sYZ = EvalScratchPlane(sp.yz + vec2(17.3, 9.1), density, detailSize, irreg, seed);
    float sXZ = EvalScratchPlane(sp.xz + vec2(31.7, 23.4), density, detailSize, irreg, seed + 3.1);
    float sXY = EvalScratchPlane(sp.xy, density, detailSize, irreg, seed + 6.7);
    float mask = clamp(sYZ * w.x + sXZ * w.y + sXY * w.z, 0.0, 1.0);
    factor = mask;
    height = -mask;
  } else if (pType == 6) {
    // Grass Blades (triplanar)
    vec3 w = TriplanarWeights(localN, 5.0);
    float fYZ, hYZ, fXZ, hXZ, fXY, hXY;
    EvalGrassPlane(sp.yz + vec2(17.3, 9.1), density, detailSize, irreg, seed, fYZ, hYZ);
    EvalGrassPlane(sp.xz + vec2(31.7, 23.4), density, detailSize, irreg, seed + 2.7, fXZ, hXZ);
    EvalGrassPlane(sp.xy, density, detailSize, irreg, seed + 5.9, fXY, hXY);
    factor = clamp(fYZ * w.x + fXZ * w.y + fXY * w.z, 0.0, 1.0);
    height = hYZ * w.x + hXZ * w.y + hXY * w.z;
  } else if (pType == 7) {
    // 3D Cellular Gravel
    EvalGravel3D(sp, density, detailSize, irreg, seed, factor, height);
  } else if (pType == 8) {
    // Woven Fabric (triplanar)
    vec3 w = TriplanarWeights(localN, 6.0);
    float fYZ, hYZ, fXZ, hXZ, fXY, hXY;
    EvalFabricPlane(sp.yz + vec2(17.3, 9.1), density, detailSize, irreg, seed, fYZ, hYZ);
    EvalFabricPlane(sp.xz + vec2(31.7, 23.4), density, detailSize, irreg, seed + 4.1, fXZ, hXZ);
    EvalFabricPlane(sp.xy, density, detailSize, irreg, seed + 8.3, fXY, hXY);
    factor = clamp(fYZ * w.x + fXZ * w.y + fXY * w.z, 0.0, 1.0);
    height = hYZ * w.x + hXZ * w.y + hXY * w.z;
  }
}

const float SUN_COS_MAX = 0.9996;
const float SUN_OMEGA = 2.0 * PI * (1.0 - SUN_COS_MAX);

vec2 AtmoRaySphere(vec3 ro, vec3 rd, float rad) {
  float b = dot(ro, rd);
  float c = dot(ro, ro) - rad * rad;
  float d = b * b - c;
  if (d < 0.0) return vec2(1e20, -1e20);
  float s = sqrt(d);
  return vec2(-b - s, -b + s);
}

vec3 NishitaSunTransmittance(vec3 dir, float turbidity) {
  const float R_EARTH = 6360000.0;
  const float R_ATMO = 6420000.0;
  const float H_R = 7994.0;
  const float H_M = 1200.0;
  vec3 betaR = vec3(5.8e-6, 13.5e-6, 33.1e-6);
  vec3 betaM = vec3(21.0e-6) * (turbidity / 2.5);

  if (dir.y < -0.05) return vec3(0.0);
  vec3 d = normalize(vec3(dir.x, max(0.005, dir.y), dir.z));
  vec3 ro = vec3(0.0, R_EARTH + 15.0, 0.0);
  float tMax = AtmoRaySphere(ro, d, R_ATMO).y;
  float stepLen = tMax / 4.0;
  float odR = 0.0;
  float odM = 0.0;
  for (int i = 0; i < 4; i++) {
    vec3 p = ro + d * ((float(i) + 0.5) * stepLen);
    float h = max(0.0, length(p) - R_EARTH);
    odR += exp(-h / H_R) * stepLen;
    odM += exp(-h / H_M) * stepLen;
  }
  return exp(-(betaR * odR + 1.1 * betaM * odM));
}

vec3 ClampFirefly(vec3 v, float maxPeak) {
  float p = max(v.r, max(v.g, v.b));
  return p > maxPeak ? v * (maxPeak / p) : v;
}

vec3 RotateY(vec3 v, float angle) {
  float c = cos(angle);
  float s = sin(angle);
  return vec3(v.x * c - v.z * s, v.y, v.x * s + v.z * c);
}

vec2 DirToEquirectUV(vec3 dir) {
  vec3 d = RotateY(normalize(dir), u_hdriRotation);
  float u = atan(d.z, d.x) / (2.0 * PI) + 0.5;
  float v = acos(clamp(d.y, -1.0, 1.0)) / PI;
  return vec2(fract(u), clamp(v, 0.0005, 0.9995));
}

vec3 EquirectUVToDir(vec2 uv) {
  float phi = (uv.x - 0.5) * 2.0 * PI;
  float theta = clamp(uv.y, 0.0005, 0.9995) * PI;
  float sinT = sin(theta);
  vec3 localDir = vec3(sinT * cos(phi), cos(theta), sinT * sin(phi));
  return RotateY(localDir, -u_hdriRotation);
}

float EvalCustomHDRIPdf(vec3 dir) {
  if (u_hasCustomHdri == 0) return 0.0;
  vec2 euv = DirToEquirectUV(dir);
  ivec2 cell = clamp(ivec2(euv * vec2(256.0, 128.0)), ivec2(0), ivec2(255, 127));
  float pCell = texelFetch(u_envCdfTex, cell, 0).g;
  float sinTheta = max(1e-4, sin(clamp(euv.y, 0.0005, 0.9995) * PI));
  return (pCell * 256.0 * 128.0) / (2.0 * PI * PI * sinTheta);
}

vec3 SampleHDRI(vec3 direction, bool allowSunDisk, float maxSunDisk) {
  if (u_envPreset == 5 && u_hasCustomHdri == 1) {
    vec2 euv = DirToEquirectUV(direction);
    return textureLod(u_envTex, euv, 0.0).rgb * u_envIntensity;
  }
  if (u_envPreset == 4) {
    vec3 d = normalize(direction);
    vec2 skyUV = vec2(
      fract(atan(d.z, d.x) / (2.0 * PI) + 0.5),
      clamp(acos(clamp(d.y, -1.0, 1.0)) / PI, 0.0005, 0.9995)
    );
    vec3 skyColor = textureLod(u_envTex, skyUV, 0.0).rgb;
    if (allowSunDisk && d.y >= -0.02 && dot(d, u_sunDir) >= SUN_COS_MAX) {
      vec3 sunTrans = NishitaSunTransmittance(u_sunDir, u_skyTurbidity);
      vec3 sunDisk = (sunTrans * (8.5 * u_sunIntensity)) / SUN_OMEGA;
      if (maxSunDisk > 0.0) {
        sunDisk = ClampFirefly(sunDisk, maxSunDisk);
      }
      skyColor += sunDisk;
    }
    return skyColor * u_envIntensity;
  }
  if (u_envPreset == 3) {
    return vec3(0.03, 0.035, 0.045) * u_envIntensity;
  }
  float y = clamp(direction.y, -1.0, 1.0);
  if (u_envPreset == 1) {
    vec3 skyLow = vec3(1.1, 0.48, 0.24);
    vec3 skyHigh = vec3(0.18, 0.32, 0.65);
    vec3 ground = vec3(0.09, 0.08, 0.07);
    vec3 sky = y >= 0.0 ? mix(skyLow, skyHigh, pow(y, 0.55)) : mix(skyLow * 0.4, ground, clamp(-y * 4.0, 0.0, 1.0));
    vec3 sunDir = normalize(vec3(0.55, 0.25, 0.78));
    float sun = pow(max(0.0, dot(direction, sunDir)), 180.0) * 14.0;
    return (sky + vec3(1.0, 0.85, 0.65) * sun) * u_envIntensity;
  }
  if (u_envPreset == 2) {
    vec3 sky = y >= 0.0 ? mix(vec3(0.04, 0.07, 0.14), vec3(0.01, 0.02, 0.05), y) : vec3(0.02);
    vec3 moonDir = normalize(vec3(-0.4, 0.6, 0.65));
    float moon = pow(max(0.0, dot(direction, moonDir)), 240.0) * 8.0;
    return (sky + vec3(0.75, 0.85, 1.0) * moon) * u_envIntensity;
  }
  vec3 horizon = vec3(0.32, 0.36, 0.42);
  vec3 zenith = vec3(0.55, 0.68, 0.88);
  vec3 ground = vec3(0.10, 0.10, 0.12);
  vec3 sky = y >= 0.0 ? mix(horizon, zenith, pow(y, 0.6)) : mix(horizon * 0.5, ground, clamp(-y * 3.0, 0.0, 1.0));
  vec3 keyDir = normalize(vec3(-0.6, 0.7, -0.35));
  float softbox = smoothstep(0.92, 0.985, dot(direction, keyDir)) * 3.2;
  return (sky + vec3(1.0, 0.96, 0.9) * softbox) * u_envIntensity;
}

Ray GetPrimaryRay(ivec2 id, vec2 aaJitter, vec2 dofRnd, out vec3 pinholeDir) {
  vec2 uv = (vec2(id) + aaJitter) / vec2(u_resolution);
  vec2 screenCoords = uv * 2.0 - 1.0;

  float xWorld = screenCoords.x * (u_planeSize.x * 0.5);
  float yWorld = screenCoords.y * (u_planeSize.y * 0.5);
  vec3 pointOnPlane = u_camPos + u_camForward + xWorld * u_camRight + yWorld * u_camUp;
  pinholeDir = normalize(pointOnPlane - u_camPos);

  vec3 focalPoint = u_camPos + (pinholeDir * u_focusDistance);
  vec2 lensOffset = SampleApertureDisk2D(dofRnd) * u_apertureSize;

  vec3 newOrigin = u_camPos + (u_camRight * lensOffset.x) + (u_camUp * lensOffset.y);
  vec3 rayDirection = normalize(focalPoint - newOrigin);

  Ray ray;
  ray.origin = newOrigin;
  ray.direction = rayDirection;
  return ray;
}

bool RayTriangleIntersect(Ray ray, Triangle tri, out vec3 barycentrics) {
  float epsilon = 0.000001;
  barycentrics = vec3(0.0);

  vec3 v0 = fetchVertex(tri.vertexIndices.x).xyz;
  vec3 v1 = fetchVertex(tri.vertexIndices.y).xyz;
  vec3 v2 = fetchVertex(tri.vertexIndices.z).xyz;

  vec3 edge1 = v1 - v0;
  vec3 edge2 = v2 - v0;

  vec3 h = cross(ray.direction, edge2);
  float a = dot(edge1, h);
  if (a > -epsilon && a < epsilon) return false;

  float f = 1.0 / a;
  vec3 s = ray.origin - v0;
  float u = f * dot(s, h);
  if (u < 0.0 || u > 1.0) return false;

  vec3 q = cross(s, edge1);
  float v = f * dot(ray.direction, q);
  if (v < 0.0 || u + v > 1.0) return false;

  float t = f * dot(edge2, q);
  barycentrics = vec3(t, u, v);
  return t > epsilon;
}

float IntersectAABB(AABB box, vec3 rayOrigin, vec3 invDir) {
  vec3 t0 = (box.minB - rayOrigin) * invDir;
  vec3 t1 = (box.maxB - rayOrigin) * invDir;

  vec3 tSmall = min(t0, t1);
  vec3 tBig = max(t0, t1);

  float tMin = max(max(tSmall.x, tSmall.y), tSmall.z);
  float tMax = min(min(tBig.x, tBig.y), tBig.z);

  return (tMax >= tMin && tMax > 0.0) ? tMin : 1e20;
}

float cbrtSigned(float x) {
  return sign(x) * pow(abs(x), 1.0 / 3.0);
}

bool RayPrimitiveIntersect(Ray ray, int primType, int primIdx, int needsBackface, out float tHit) {
  tHit = 1e20;
  int base = primIdx * 9;
  mat4 invM = mat4(
    fetchPrim(base + 4),
    fetchPrim(base + 5),
    fetchPrim(base + 6),
    fetchPrim(base + 7)
  );
  vec4 params = fetchPrim(base + 8);

  vec3 o = (invM * vec4(ray.origin, 1.0)).xyz;
  vec3 localDir = (invM * vec4(ray.direction, 0.0)).xyz;
  float dirLen = length(localDir);
  if (dirLen < 1e-8) return false;
  vec3 d = localDir / dirLen;
  float epsLocal = 1e-4 * dirLen;

  if (primType == 1) {
    // Sphere (r = 0.5)
    float b = dot(o, d);
    float c = dot(o, o) - 0.25;
    float disc = b * b - c;
    if (disc < 0.0) return false;
    float s = sqrt(disc);
    float t0 = -b - s;
    float t1 = -b + s;
    float tLocal = (t0 > epsLocal) ? t0 : ((needsBackface == 1 && t1 > epsLocal) ? t1 : -1.0);
    if (tLocal <= 0.0) return false;
    tHit = tLocal / dirLen;
    return true;
  }

  if (primType == 2) {
    // Box [-0.5, 0.5]^3
    vec3 safeD = vec3(
      abs(d.x) > 1e-8 ? d.x : 1e-8,
      abs(d.y) > 1e-8 ? d.y : 1e-8,
      abs(d.z) > 1e-8 ? d.z : 1e-8
    );
    vec3 invD = 1.0 / safeD;
    vec3 t0 = (-0.5 - o) * invD;
    vec3 t1 = (0.5 - o) * invD;
    vec3 tSmall = min(t0, t1);
    vec3 tBig = max(t0, t1);
    float tNear = max(max(tSmall.x, tSmall.y), tSmall.z);
    float tFar = min(min(tBig.x, tBig.y), tBig.z);
    if (tNear > tFar || tFar <= epsLocal) return false;
    float tLocal = (tNear > epsLocal) ? tNear : ((needsBackface == 1) ? tFar : -1.0);
    if (tLocal <= 0.0) return false;
    tHit = tLocal / dirLen;
    return true;
  }

  if (primType == 3) {
    // Double-sided Plane (y = 0, x,z in [-0.5, 0.5])
    if (abs(d.y) < 1e-7) return false;
    float tLocal = -o.y / d.y;
    if (tLocal <= epsLocal) return false;
    vec3 hp = o + tLocal * d;
    if (abs(hp.x) > 0.5 || abs(hp.z) > 0.5) return false;
    tHit = tLocal / dirLen;
    return true;
  }

  if (primType == 4) {
    // Cylinder (r = 0.5, y in [-0.5, 0.5] with caps)
    float best = 1e20;
    float a = d.x * d.x + d.z * d.z;
    if (a > 1e-8) {
      float b = o.x * d.x + o.z * d.z;
      float c = o.x * o.x + o.z * o.z - 0.25;
      float disc = b * b - a * c;
      if (disc >= 0.0) {
        float s = sqrt(disc);
        float t0 = (-b - s) / a;
        if (t0 > epsLocal && t0 < best) {
          vec3 hp = o + t0 * d;
          if (abs(hp.y) <= 0.5) {
            vec3 nLoc = vec3(hp.x, 0.0, hp.z);
            if (needsBackface == 1 || dot(nLoc, d) <= 0.0) best = t0;
          }
        }
        float t1 = (-b + s) / a;
        if (t1 > epsLocal && t1 < best) {
          vec3 hp = o + t1 * d;
          if (abs(hp.y) <= 0.5) {
            vec3 nLoc = vec3(hp.x, 0.0, hp.z);
            if (needsBackface == 1 || dot(nLoc, d) <= 0.0) best = t1;
          }
        }
      }
    }
    if (abs(d.y) > 1e-7) {
      float tTop = (0.5 - o.y) / d.y;
      if (tTop > epsLocal && tTop < best) {
        vec3 hp = o + tTop * d;
        if (hp.x * hp.x + hp.z * hp.z <= 0.25 && (needsBackface == 1 || d.y <= 0.0)) best = tTop;
      }
      float tBot = (-0.5 - o.y) / d.y;
      if (tBot > epsLocal && tBot < best) {
        vec3 hp = o + tBot * d;
        if (hp.x * hp.x + hp.z * hp.z <= 0.25 && (needsBackface == 1 || d.y >= 0.0)) best = tBot;
      }
    }
    if (best >= 1e19) return false;
    tHit = best / dirLen;
    return true;
  }

  if (primType == 5) {
    // Toroid in XZ plane: majorR = params.x, minorR = params.y
    float R = params.x;
    float r = params.y;
    vec3 bExt = vec3(R + r + 0.004, r + 0.004, R + r + 0.004);
    vec3 safeD = vec3(
      abs(d.x) > 1e-8 ? d.x : 1e-8,
      abs(d.y) > 1e-8 ? d.y : 1e-8,
      abs(d.z) > 1e-8 ? d.z : 1e-8
    );
    vec3 invD = 1.0 / safeD;
    vec3 tb0 = (-bExt - o) * invD;
    vec3 tb1 = (bExt - o) * invD;
    vec3 tSmall = min(tb0, tb1);
    vec3 tBig = max(tb0, tb1);
    float tBoxNear = max(max(tSmall.x, tSmall.y), tSmall.z);
    float tBoxFar = min(min(tBig.x, tBig.y), tBig.z);
    if (tBoxNear > tBoxFar || tBoxFar <= epsLocal) return false;

    float tShift = max(0.0, tBoxNear - 0.02);
    vec3 os = o + tShift * d;

    float m = dot(os, d);
    vec3 q0 = os - m * d;
    float k = dot(q0, q0) + R * R - r * r;
    float d_xz2 = d.x * d.x + d.z * d.z;
    float q0d_xz = q0.x * d.x + q0.z * d.z;
    float q0_xz2 = q0.x * q0.x + q0.z * q0.z;

    float p = 2.0 * k - 4.0 * R * R * d_xz2;
    float q = -8.0 * R * R * q0d_xz;
    float s = k * k - 4.0 * R * R * q0_xz2;

    float uRoots[4];
    int rootCount = 0;

    if (abs(q) < 1e-5) {
      float disc = p * p - 4.0 * s;
      if (disc >= -1e-5) {
        float sd = sqrt(max(0.0, disc));
        float u2a = 0.5 * (-p - sd);
        float u2b = 0.5 * (-p + sd);
        if (u2a >= -1e-5) {
          float ua = sqrt(max(0.0, u2a));
          uRoots[rootCount++] = -ua;
          uRoots[rootCount++] = ua;
        }
        if (u2b >= -1e-5) {
          float ub = sqrt(max(0.0, u2b));
          uRoots[rootCount++] = -ub;
          uRoots[rootCount++] = ub;
        }
      }
    } else {
      // Solve W^3 + 2p W^2 + (p^2 - 4s) W - q^2 = 0 for largest real root W > 0
      float a2 = 2.0 * p;
      float a1 = p * p - 4.0 * s;
      float a0 = -q * q;
      float Pc = a1 - (a2 * a2) / 3.0;
      float Qc = (2.0 * a2 * a2 * a2) / 27.0 - (a2 * a1) / 3.0 + a0;
      float hc = Qc * 0.5;
      float gc = Pc / 3.0;
      float discC = hc * hc + gc * gc * gc;

      float W = 0.0;
      if (discC >= 0.0) {
        float sD = sqrt(discC);
        float v = cbrtSigned(-hc + sD) + cbrtSigned(-hc - sD);
        W = v - a2 / 3.0;
      } else {
        float mag = sqrt(max(1e-12, -gc));
        float cosArg = clamp(-hc / max(1e-12, mag * mag * mag), -1.0, 1.0);
        float theta = acos(cosArg) / 3.0;
        W = 2.0 * mag * cos(theta) - a2 / 3.0;
      }

      // 2 Newton polish iterations on W
      for (int iter = 0; iter < 2; iter++) {
        float fW = ((W + a2) * W + a1) * W + a0;
        float dfW = (3.0 * W + 2.0 * a2) * W + a1;
        if (abs(dfW) > 1e-8) W -= fW / dfW;
      }

      if (W > 1e-7) {
        float w = sqrt(W);
        float A = 0.5 * (p + W - q / w);
        float B = 0.5 * (p + W + q / w);

        float disc1 = W - 4.0 * A;
        if (disc1 >= -1e-5) {
          float sd1 = sqrt(max(0.0, disc1));
          uRoots[rootCount++] = 0.5 * (-w - sd1);
          uRoots[rootCount++] = 0.5 * (-w + sd1);
        }
        float disc2 = W - 4.0 * B;
        if (disc2 >= -1e-5) {
          float sd2 = sqrt(max(0.0, disc2));
          uRoots[rootCount++] = 0.5 * (w - sd2);
          uRoots[rootCount++] = 0.5 * (w + sd2);
        }
      }
    }

    float best = 1e20;
    for (int i = 0; i < 4; i++) {
      if (i >= rootCount) break;
      float t = tShift + uRoots[i] - m;
      if (t <= epsLocal || t >= best) continue;

      // 2 SDF Newton polish steps for 32-bit float precision
      for (int it = 0; it < 2; it++) {
        vec3 hp = o + t * d;
        float xzLen = max(1e-6, length(hp.xz));
        float sdf = length(vec2(xzLen - R, hp.y)) - r;
        vec3 grad = normalize(vec3(hp.x * (1.0 - R / xzLen), hp.y, hp.z * (1.0 - R / xzLen)) + vec3(1e-8));
        float denom = dot(grad, d);
        if (abs(denom) > 0.05) {
          t -= sdf / denom;
        }
      }

      if (t > epsLocal && t < best) {
        vec3 hp = o + t * d;
        float xzLen = max(1e-6, length(hp.xz));
        float sdfErr = abs(length(vec2(xzLen - R, hp.y)) - r);
        vec3 nLoc = vec3(hp.x * (1.0 - R / xzLen), hp.y, hp.z * (1.0 - R / xzLen));
        if (sdfErr < 0.004 && (needsBackface == 1 || dot(nLoc, d) <= 0.0)) {
          best = t;
        }
      }
    }

    if (best >= 1e19) return false;
    tHit = best / dirLen;
    return true;
  }

  return false;
}

void EvalPrimitiveHit(
  int primType,
  int primIdx,
  vec3 hitPos,
  out vec3 geomN,
  out vec2 uv,
  out vec3 tanT,
  out vec3 tanB
) {
  int base = primIdx * 9;
  mat4 worldM = mat4(
    fetchPrim(base + 0),
    fetchPrim(base + 1),
    fetchPrim(base + 2),
    fetchPrim(base + 3)
  );
  mat4 invM = mat4(
    fetchPrim(base + 4),
    fetchPrim(base + 5),
    fetchPrim(base + 6),
    fetchPrim(base + 7)
  );
  vec4 params = fetchPrim(base + 8);
  vec3 lp = (invM * vec4(hitPos, 1.0)).xyz;

  vec3 nLocal = vec3(0.0, 1.0, 0.0);
  vec3 tLocal = vec3(1.0, 0.0, 0.0);
  uv = vec2(0.0);

  if (primType == 1) {
    nLocal = length(lp) > 1e-6 ? normalize(lp) : vec3(0.0, 1.0, 0.0);
    float phi = (abs(nLocal.x) + abs(nLocal.z)) > 1e-5 ? atan(nLocal.z, nLocal.x) : 0.0;
    uv = vec2(phi / (2.0 * PI) + 0.5, 1.0 - acos(clamp(nLocal.y, -1.0, 1.0)) / PI);
    vec3 horiz = vec3(-nLocal.z, 0.0, nLocal.x);
    tLocal = length(horiz) > 1e-5 ? normalize(horiz) : vec3(1.0, 0.0, 0.0);
  } else if (primType == 2) {
    vec3 ap = abs(lp);
    if (ap.x >= ap.y && ap.x >= ap.z) {
      float sx = lp.x >= 0.0 ? 1.0 : -1.0;
      nLocal = vec3(sx, 0.0, 0.0);
      uv = vec2(-sx * lp.z + 0.5, lp.y + 0.5);
      tLocal = vec3(0.0, 0.0, -sx);
    } else if (ap.y >= ap.x && ap.y >= ap.z) {
      float sy = lp.y >= 0.0 ? 1.0 : -1.0;
      nLocal = vec3(0.0, sy, 0.0);
      uv = vec2(lp.x + 0.5, -sy * lp.z + 0.5);
      tLocal = vec3(1.0, 0.0, 0.0);
    } else {
      float sz = lp.z >= 0.0 ? 1.0 : -1.0;
      nLocal = vec3(0.0, 0.0, sz);
      uv = vec2(sz * lp.x + 0.5, lp.y + 0.5);
      tLocal = vec3(sz, 0.0, 0.0);
    }
  } else if (primType == 3) {
    nLocal = vec3(0.0, 1.0, 0.0);
    uv = vec2(lp.x + 0.5, lp.z + 0.5);
    tLocal = vec3(1.0, 0.0, 0.0);
  } else if (primType == 4) {
    if (abs(lp.y) > 0.4992 && dot(lp.xz, lp.xz) <= 0.2505) {
      float sy = lp.y >= 0.0 ? 1.0 : -1.0;
      nLocal = vec3(0.0, sy, 0.0);
      uv = vec2(lp.x + 0.5, lp.z + 0.5);
      tLocal = vec3(1.0, 0.0, 0.0);
    } else {
      float xzLen = length(lp.xz);
      vec2 xz = xzLen > 1e-6 ? lp.xz / xzLen : vec2(1.0, 0.0);
      nLocal = vec3(xz.x, 0.0, xz.y);
      float phi = atan(xz.y, xz.x);
      uv = vec2(phi / (2.0 * PI) + 0.5, lp.y + 0.5);
      tLocal = vec3(-xz.y, 0.0, xz.x);
    }
  } else if (primType == 5) {
    float R = params.x;
    float xzLen = max(1e-6, length(lp.xz));
    vec2 dirXZ = lp.xz / xzLen;
    vec3 ringCenter = vec3(dirXZ.x * R, 0.0, dirXZ.y * R);
    vec3 diff = lp - ringCenter;
    nLocal = length(diff) > 1e-6 ? normalize(diff) : vec3(0.0, 1.0, 0.0);
    float phi = (abs(lp.x) + abs(lp.z)) > 1e-5 ? atan(lp.z, lp.x) : 0.0;
    float theta = atan(lp.y, xzLen - R);
    uv = vec2(phi / (2.0 * PI) + 0.5, theta / (2.0 * PI) + 0.5);
    tLocal = vec3(-dirXZ.y, 0.0, dirXZ.x);
  }

  vec3 wn = transpose(mat3(invM)) * nLocal;
  geomN = length(wn) > 1e-6 ? normalize(wn) : vec3(0.0, 1.0, 0.0);
  vec3 wt = mat3(worldM) * tLocal;
  vec3 orthoT = wt - dot(wt, geomN) * geomN;
  if (length(orthoT) > 1e-5) {
    tanT = normalize(orthoT);
  } else {
    vec3 helper = abs(geomN.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    tanT = normalize(cross(helper, geomN));
  }
  tanB = normalize(cross(geomN, tanT));
}

void SamplePrimitiveLightPoint(
  int primType,
  int primIdx,
  vec3 refPos,
  vec2 surfRnd,
  inout uint seed,
  out vec3 lightPos,
  out vec3 lightN
) {
  int base = primIdx * 9;
  mat4 worldM = mat4(
    fetchPrim(base + 0),
    fetchPrim(base + 1),
    fetchPrim(base + 2),
    fetchPrim(base + 3)
  );
  mat4 invM = mat4(
    fetchPrim(base + 4),
    fetchPrim(base + 5),
    fetchPrim(base + 6),
    fetchPrim(base + 7)
  );
  vec4 params = fetchPrim(base + 8);

  vec3 lp = vec3(0.0);
  vec3 nLocal = vec3(0.0, 1.0, 0.0);
  float u = surfRnd.x;
  float v = surfRnd.y;

  if (primType == 1) {
    float z = 1.0 - 2.0 * u;
    float rxy = sqrt(max(0.0, 1.0 - z * z));
    float phi = 2.0 * PI * v;
    nLocal = vec3(rxy * cos(phi), z, rxy * sin(phi));
    lp = nLocal * 0.5;
  } else if (primType == 2) {
    // Area-weighted Box face sampling so thin emissive softboxes aren't oversampled on rim edges
    float sx = max(1e-4, length(worldM[0].xyz));
    float sy = max(1e-4, length(worldM[1].xyz));
    float sz = max(1e-4, length(worldM[2].xyz));
    float ax = sy * sz;
    float ay = sx * sz;
    float az = sx * sy;
    float totalHalfArea = max(1e-6, ax + ay + az);
    float rAxis = rand(seed) * totalHalfArea;
    float signFace = rand(seed) < 0.5 ? 1.0 : -1.0;
    float a = u - 0.5;
    float b = v - 0.5;
    if (rAxis < ax) {
      lp = vec3(signFace * 0.5, a, b);
      nLocal = vec3(signFace, 0.0, 0.0);
    } else if (rAxis < ax + ay) {
      lp = vec3(a, signFace * 0.5, b);
      nLocal = vec3(0.0, signFace, 0.0);
    } else {
      lp = vec3(a, b, signFace * 0.5);
      nLocal = vec3(0.0, 0.0, signFace);
    }
  } else if (primType == 3) {
    lp = vec3(u - 0.5, 0.0, v - 0.5);
    nLocal = vec3(0.0, 1.0, 0.0);
  } else if (primType == 4) {
    float sx = max(1e-4, length(worldM[0].xyz));
    float sy = max(1e-4, length(worldM[1].xyz));
    float sz = max(1e-4, length(worldM[2].xyz));
    float rx = 0.5 * sx;
    float rz = 0.5 * sz;
    float capArea = PI * rx * rz;
    float latArea = PI * sqrt(2.0 * (rx * rx + rz * rz)) * sy;
    float latProb = latArea / max(1e-6, latArea + 2.0 * capArea);
    float pick = rand(seed);
    if (pick < latProb) {
      float phi = 2.0 * PI * u;
      nLocal = vec3(cos(phi), 0.0, sin(phi));
      lp = vec3(0.5 * nLocal.x, v - 0.5, 0.5 * nLocal.z);
    } else {
      float rad = 0.5 * sqrt(u);
      float phi = 2.0 * PI * v;
      float sySign = pick < latProb + 0.5 * (1.0 - latProb) ? 1.0 : -1.0;
      lp = vec3(rad * cos(phi), sySign * 0.5, rad * sin(phi));
      nLocal = vec3(0.0, sySign, 0.0);
    }
  } else if (primType == 5) {
    float R = params.x;
    float r = params.y;
    float phi = 2.0 * PI * u;
    float theta = 2.0 * PI * v;
    float ring = R + r * cos(theta);
    lp = vec3(ring * cos(phi), r * sin(theta), ring * sin(phi));
    nLocal = vec3(cos(theta) * cos(phi), sin(theta), cos(theta) * sin(phi));
  }

  lightPos = (worldM * vec4(lp, 1.0)).xyz;
  lightN = normalize(transpose(mat3(invM)) * nLocal);
  if (primType == 3 && dot(lightN, refPos - lightPos) < 0.0) {
    lightN = -lightN;
  }
}

// Unified BVH traversal core for primary, SSS-filtered, any-hit shadow, and closest-hit shadow rays
bool CastRayCore(
  Ray ray,
  float maxDist,
  int filterMatID,
  bool backfaceCull,
  bool stopOnFirst,
  out RayHit bestHit
) {
  bestHit.position = vec3(0.0);
  bestHit.barycentrics = vec3(maxDist, 0.0, 0.0);
  bestHit.tri.vertexIndices = ivec3(0);
  bestHit.tri.materialID = 0;
  bestHit.tri.needsBackface = 0;
  bestHit.tri.primType = 0;
  bestHit.tri.isTransmissive = 0;
  bool found = false;

  vec3 invDir = 1.0 / (ray.direction + 1e-9);
  int nodeStack[40];
  int stackPtr = 0;
  nodeStack[stackPtr++] = 0;

  while (stackPtr > 0) {
    int nodeIndex = nodeStack[--stackPtr];
    BVHNode node = fetchNode(nodeIndex);

    float distToBox = IntersectAABB(node.bounds, ray.origin, invDir);
    if (distToBox < bestHit.barycentrics.x) {
      if (node.triangleCount > 0) {
        for (int i = 0; i < node.triangleCount; i++) {
          Triangle tri = fetchTriangle(node.leftChild + i);
          if (filterMatID >= 0 && tri.materialID != filterMatID) continue;
          if (tri.primType > 0) {
            float tPrim;
            if (RayPrimitiveIntersect(ray, tri.primType, tri.vertexIndices.x, tri.needsBackface, tPrim) && tPrim < bestHit.barycentrics.x) {
              bestHit.barycentrics = vec3(tPrim, 0.0, 0.0);
              bestHit.position = ray.origin + tPrim * ray.direction;
              bestHit.tri = tri;
              found = true;
              if (stopOnFirst) return true;
            }
          } else {
            vec3 barycentrics;
            if (RayTriangleIntersect(ray, tri, barycentrics) && barycentrics.x < bestHit.barycentrics.x) {
              bool accept = !backfaceCull || (tri.needsBackface == 1);
              if (!accept) {
                ivec3 idx = tri.vertexIndices;
                vec3 v0 = fetchVertex(idx.x).xyz;
                vec3 v1 = fetchVertex(idx.y).xyz;
                vec3 v2 = fetchVertex(idx.z).xyz;
                vec3 avgN = fetchNormal(idx.x).xyz + fetchNormal(idx.y).xyz + fetchNormal(idx.z).xyz;
                vec3 geomN = cross(v1 - v0, v2 - v0);
                if (dot(geomN, avgN) < 0.0) geomN = -geomN;
                accept = dot(geomN, ray.direction) <= 0.0;
              }
              if (accept) {
                bestHit.barycentrics = barycentrics;
                bestHit.position = ray.origin + barycentrics.x * ray.direction;
                bestHit.tri = tri;
                found = true;
                if (stopOnFirst) return true;
              }
            }
          }
        }
      } else if (node.triangleCount < 0) {
        int leftIndex = node.leftChild;
        int rightIndex = -node.triangleCount;
        float distLeft = IntersectAABB(fetchNode(leftIndex).bounds, ray.origin, invDir);
        float distRight = IntersectAABB(fetchNode(rightIndex).bounds, ray.origin, invDir);
        if (distLeft > distRight) {
          if (distLeft < bestHit.barycentrics.x && stackPtr < 39) nodeStack[stackPtr++] = leftIndex;
          if (distRight < bestHit.barycentrics.x && stackPtr < 39) nodeStack[stackPtr++] = rightIndex;
        } else {
          if (distRight < bestHit.barycentrics.x && stackPtr < 39) nodeStack[stackPtr++] = rightIndex;
          if (distLeft < bestHit.barycentrics.x && stackPtr < 39) nodeStack[stackPtr++] = leftIndex;
        }
      }
    }
  }

  return found;
}

RayHit CastRayFiltered(Ray ray, int filterMatID) {
  RayHit h;
  if (!CastRayCore(ray, 1e20, filterMatID, true, false, h)) {
    h.barycentrics.x = 1e20;
  }
  return h;
}

RayHit CastRay(Ray ray) {
  return CastRayFiltered(ray, -1);
}

bool CastShadowRay(Ray ray, float maxDist) {
  RayHit h;
  return CastRayCore(ray, maxDist, -1, false, true, h);
}

bool CastShadowHit(Ray ray, float maxDist, out float bestDist, out vec3 bestPos, out Triangle bestTri) {
  RayHit h;
  bool found = CastRayCore(ray, maxDist, -1, false, false, h);
  bestDist = h.barycentrics.x;
  bestPos = h.position;
  bestTri = h.tri;
  return found;
}

vec3 CastShadowTransmittance(Ray ray, float maxDist) {
  if (u_glassCausticsEnabled == 0) {
    return CastShadowRay(ray, maxDist) ? vec3(0.0) : vec3(1.0);
  }

  vec3 trans = vec3(1.0);
  float remDist = maxDist;
  Ray cur = ray;

  for (int seg = 0; seg < 6; seg++) {
    float hDist;
    vec3 hPos;
    Triangle hTri;
    if (!CastShadowHit(cur, remDist, hDist, hPos, hTri)) {
      return clamp(trans, vec3(0.0), vec3(1.0));
    }
    if (hTri.isTransmissive == 0) {
      return vec3(0.0);
    }

    RTMaterial smat = fetchMaterial(hTri.materialID);
    vec3 sN;
    if (hTri.primType > 0) {
      vec2 duv;
      vec3 dT, dB;
      EvalPrimitiveHit(hTri.primType, hTri.vertexIndices.x, hPos, sN, duv, dT, dB);
    } else {
      ivec3 idx = hTri.vertexIndices;
      vec3 v0 = fetchVertex(idx.x).xyz;
      vec3 v1 = fetchVertex(idx.y).xyz;
      vec3 v2 = fetchVertex(idx.z).xyz;
      vec3 avgN = fetchNormal(idx.x).xyz + fetchNormal(idx.y).xyz + fetchNormal(idx.z).xyz;
      vec3 gN = cross(v1 - v0, v2 - v0);
      sN = length(gN) > 1e-10 ? normalize(gN) : normalize(avgN);
      if (dot(sN, avgN) < 0.0) sN = -sN;
    }

    bool isExit = dot(sN, cur.direction) > 0.0;
    vec3 facingN = isExit ? -sN : sN;
    float ndotl = clamp(abs(dot(facingN, cur.direction)), 0.02, 1.0);
    float r0 = (1.0 - smat.IOR) / (1.0 + smat.IOR);
    float fresnel = r0 * r0 + (1.0 - r0 * r0) * pow(1.0 - ndotl, 5.0);
    float passT = clamp((1.0 - fresnel) * smat.transmission, 0.0, 1.0);

    if (isExit) {
      vec3 absorbance = -log(max(smat.albedo, vec3(0.001)));
      trans *= exp(-absorbance * hDist);
      float roughAtten = mix(1.0, 0.35, clamp((smat.roughness - 0.05) * 1.4, 0.0, 1.0));
      trans *= passT * roughAtten;
    } else {
      trans *= passT;
    }

    if (max(trans.r, max(trans.g, trans.b)) < 1e-4) return vec3(0.0);

    cur.origin = hPos + cur.direction * (EPSILON * 2.5);
    remDist -= hDist + EPSILON * 2.5;
    if (remDist <= 0.002) return clamp(trans, vec3(0.0), vec3(1.0));
  }
  return clamp(trans, vec3(0.0), vec3(1.0));
}

vec3 Schlick(float cosTheta, vec3 F0) {
  return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// Spectral Thin-Film Interference Fresnel (Airy approximation for R=650nm, G=510nm, B=475nm)
vec3 EvalThinFilmIridescence(float cosTheta, float filmThicknessNm, float filmIOR, vec3 baseF0) {
  float sinThetaTSq = (1.0 - cosTheta * cosTheta) / (filmIOR * filmIOR);
  if (sinThetaTSq >= 1.0) return vec3(1.0);
  float cosThetaT = sqrt(max(0.0, 1.0 - sinThetaTSq));

  float r01 = (1.0 - filmIOR) / (1.0 + filmIOR);
  float R01 = r01 * r01;
  float F01 = R01 + (1.0 - R01) * pow(1.0 - cosTheta, 5.0);

  vec3 F12 = Schlick(cosThetaT, baseF0);
  vec3 R12 = max(F12, vec3(0.001));

  // Optical path difference in nanometers
  float opd = 2.0 * filmIOR * filmThicknessNm * cosThetaT;
  vec3 wavelengths = vec3(650.0, 510.0, 475.0);
  vec3 phase = (2.0 * PI * opd) / wavelengths + PI;

  vec3 sqrtR = 2.0 * sqrt(vec3(F01) * R12) * cos(phase);
  vec3 num = vec3(F01) + R12 + sqrtR;
  vec3 den = 1.0 + vec3(F01) * R12 + sqrtR;
  return clamp(num / max(den, vec3(1e-4)), 0.0, 1.0);
}

// Player-centered Volumetric Fog density & sphere bounds
float FogDensityAt(vec3 p) {
  float dCam = length(p - u_camPos);
  if (dCam >= u_fogRadius) return 0.0;
  float radial = 1.0 - smoothstep(u_fogRadius * 0.15, u_fogRadius, dCam);
  float heightFactor = exp(-max(0.0, p.y) * u_fogHeightFalloff);
  return u_fogDensity * radial * heightFactor;
}

bool IntersectPlayerFogSphere(Ray ray, out float tEnter, out float tExit) {
  vec3 oc = ray.origin - u_camPos;
  float b = dot(oc, ray.direction);
  float c = dot(oc, oc) - u_fogRadius * u_fogRadius;
  float disc = b * b - c;
  if (disc < 0.0) return false;
  float s = sqrt(disc);
  tEnter = max(0.0, -b - s);
  tExit = -b + s;
  return tExit > tEnter;
}

float FogTransmittance(vec3 a, vec3 b) {
  if (u_fogEnabled == 0 || u_fogDensity <= 1e-5) return 1.0;
  vec3 diff = b - a;
  float len = length(diff);
  if (len < 1e-4) return 1.0;
  Ray seg;
  seg.origin = a;
  seg.direction = diff / len;
  float tEnter, tExit;
  if (!IntersectPlayerFogSphere(seg, tEnter, tExit)) return 1.0;
  tExit = min(tExit, len);
  if (tExit <= tEnter) return 1.0;

  float stepLen = (tExit - tEnter) / 6.0;
  float opticalDepth = 0.0;
  for (int k = 0; k < 6; k++) {
    float t = tEnter + (float(k) + 0.5) * stepLen;
    opticalDepth += FogDensityAt(seg.origin + seg.direction * t) * stepLen;
  }
  return exp(-opticalDepth);
}

int SampleLightIndex(inout uint seed) {
  float target = rand(seed);
  int lo = 0;
  int hi = max(0, u_totalLightCount - 1);
  for (int iter = 0; iter < 16; iter++) {
    if (lo >= hi) break;
    int mid = (lo + hi) >> 1;
    float cdf = texelFetch(u_lightsTex, idxToCoord(mid), 0).z;
    if (cdf < target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

struct NEEInfo {
  bool isSurface;
  vec3 pos;
  vec3 shadeN;
  vec3 geomN;
  vec3 V;
  vec3 T;
  vec3 B;
  vec3 diffColor;
  float diffPdfWeight;
  vec3 F0;
  vec3 specColor;
  float specWeight;
  float specPdfWeight;
  float roughness;
  float anisotropy;
  float iridescence;
  float iridescenceThickness;
  float iridescenceIOR;
  float coatWeight;
  float coatRoughness;
  float coatPdfWeight;
  float sheen;
  vec3 sheenColor;
  float sheenRoughness;
  float sheenPdfWeight;
  float retroreflection;
  float retroPdfWeight;
  float gAniso;
};

float EvalSurfaceMixturePdf(NEEInfo info, vec3 L) {
  if (!info.isSurface) {
    return PhaseHG(dot(-info.V, L), info.gAniso);
  }
  float cosSurf = max(0.0, dot(info.shadeN, L));
  if (cosSurf <= 1e-5) return 0.0;

  float pdf = 0.0;
  if (info.diffPdfWeight > 1e-5) {
    pdf += info.diffPdfWeight * (cosSurf / PI);
  }
  if (info.sheenPdfWeight > 1e-5) {
    pdf += info.sheenPdfWeight * (cosSurf / PI);
  }
  if (info.retroPdfWeight > 1e-5) {
    float VdotL = max(0.0, dot(info.V, L));
    float retroExp = mix(6.0, 48.0, 1.0 - info.roughness);
    float retroLobe = ((retroExp + 1.0) / (2.0 * PI)) * pow(VdotL, retroExp);
    pdf += info.retroPdfWeight * retroLobe;
  }

  vec3 Hsum = info.V + L;
  float hLen = length(Hsum);
  if (hLen > 1e-4) {
    vec3 H = Hsum / hLen;
    if (info.specPdfWeight > 1e-5 && info.roughness >= 0.05) {
      float NdotH = max(1e-4, dot(info.shadeN, H));
      float NdotV = max(0.02, dot(info.shadeN, info.V));
      float r2 = max(0.002, info.roughness * info.roughness);
      float D;
      float aAvg;
      if (info.anisotropy > 0.001) {
        float aspect = sqrt(1.0 - 0.9 * clamp(info.anisotropy, 0.0, 0.98));
        float ax = max(0.002, r2 / aspect);
        float ay = max(0.002, r2 * aspect);
        float TdotH = dot(info.T, H);
        float BdotH = dot(info.B, H);
        float denom = (TdotH * TdotH) / (ax * ax) + (BdotH * BdotH) / (ay * ay) + NdotH * NdotH;
        D = 1.0 / max(1e-4, PI * ax * ay * denom * denom);
        aAvg = clamp(0.5 * (ax + ay), 0.002, 1.0);
      } else {
        float denom = NdotH * NdotH * (r2 * r2 - 1.0) + 1.0;
        D = (r2 * r2) / max(1e-4, PI * denom * denom);
        aAvg = r2;
      }
      float G1V = SmithG1GGX(NdotV, aAvg);
      pdf += info.specPdfWeight * min(20.0, (G1V * D) / (4.0 * NdotV));
    }
    if (info.coatPdfWeight > 1e-5 && info.coatRoughness >= 0.05) {
      float NdotHc = max(1e-4, dot(info.geomN, H));
      float NdotVc = max(0.02, dot(info.geomN, info.V));
      float aC = max(0.002, info.coatRoughness * info.coatRoughness);
      float denomC = NdotHc * NdotHc * (aC * aC - 1.0) + 1.0;
      float DC = (aC * aC) / max(1e-4, PI * denomC * denomC);
      float G1Vc = SmithG1GGX(NdotVc, aC);
      pdf += info.coatPdfWeight * min(20.0, (G1Vc * DC) / (4.0 * NdotVc));
    }
  }
  return max(0.0, pdf);
}

vec3 EvalNEEBSDF(NEEInfo info, vec3 L, float cosSurf, out float bsdfPdf) {
  vec3 bsdfVal = vec3(0.0);
  bsdfPdf = EvalSurfaceMixturePdf(info, L);

  if (info.isSurface) {
    float diffLum = max(info.diffColor.r, max(info.diffColor.g, info.diffColor.b));
    if (diffLum > 1e-4) {
      bsdfVal += info.diffColor / PI;
    }

    vec3 Hsum = info.V + L;
    float hLen = length(Hsum);
    vec3 H = hLen > 1e-4 ? (Hsum / hLen) : info.shadeN;
    float VdotH = max(0.05, dot(info.V, H));

    if (info.sheen > 0.001 && hLen > 1e-4) {
      float NdotH = clamp(dot(info.shadeN, H), 0.0, 1.0);
      float NdotV = max(0.05, dot(info.shadeN, info.V));
      float Dsheen = EvalCharlieSheen(info.sheenRoughness, NdotH);
      float sheenTerm = Dsheen / (4.0 * max(0.1, NdotV + cosSurf - NdotV * cosSurf));
      bsdfVal += info.sheen * info.sheenColor * sheenTerm;
    }

    if (info.retroreflection > 0.001) {
      float VdotL = max(0.0, dot(info.V, L));
      float retroExp = mix(6.0, 48.0, 1.0 - info.roughness);
      float retroLobe = ((retroExp + 1.0) / (2.0 * PI)) * pow(VdotL, retroExp);
      bsdfVal += info.retroreflection * info.specColor * retroLobe;
    }

    if (info.specWeight > 0.001 && info.roughness >= 0.05 && hLen > 1e-4) {
      float NdotH = max(1e-4, dot(info.shadeN, H));
      float NdotV = max(0.05, dot(info.shadeN, info.V));
      float NdotL = max(0.05, cosSurf);
      float r2 = max(0.002, info.roughness * info.roughness);
      float D;
      float aAvg;
      if (info.anisotropy > 0.001) {
        float aspect = sqrt(1.0 - 0.9 * clamp(info.anisotropy, 0.0, 0.98));
        float ax = max(0.002, r2 / aspect);
        float ay = max(0.002, r2 * aspect);
        float TdotH = dot(info.T, H);
        float BdotH = dot(info.B, H);
        float denom = (TdotH * TdotH) / (ax * ax) + (BdotH * BdotH) / (ay * ay) + NdotH * NdotH;
        D = 1.0 / max(1e-4, PI * ax * ay * denom * denom);
        aAvg = clamp(0.5 * (ax + ay), 0.002, 1.0);
      } else {
        float denom = NdotH * NdotH * (r2 * r2 - 1.0) + 1.0;
        D = (r2 * r2) / max(1e-4, PI * denom * denom);
        aAvg = r2;
      }
      float a2 = aAvg * aAvg;
      float visV = NdotV + sqrt(a2 + (1.0 - a2) * NdotV * NdotV);
      float visL = NdotL + sqrt(a2 + (1.0 - a2) * NdotL * NdotL);
      float vis = 1.0 / max(0.02, visV * visL);
      vec3 F_spec = Schlick(VdotH, info.F0);
      if (info.iridescence > 0.001) {
        F_spec = mix(
          F_spec,
          EvalThinFilmIridescence(VdotH, info.iridescenceThickness, info.iridescenceIOR, info.F0),
          info.iridescence
        );
      }
      bsdfVal += info.specWeight * F_spec * min(20.0, D * vis);
    }

    if (info.coatWeight > 0.001 && info.coatRoughness >= 0.05 && hLen > 1e-4) {
      float NdotHc = max(1e-4, dot(info.geomN, H));
      float NdotVc = max(0.05, dot(info.geomN, info.V));
      float NdotLc = max(0.05, dot(info.geomN, L));
      float aC = max(0.002, info.coatRoughness * info.coatRoughness);
      float denomC = NdotHc * NdotHc * (aC * aC - 1.0) + 1.0;
      float DC = (aC * aC) / max(1e-4, PI * denomC * denomC);
      float a2C = aC * aC;
      float visVC = NdotVc + sqrt(a2C + (1.0 - a2C) * NdotVc * NdotVc);
      float visLC = NdotLc + sqrt(a2C + (1.0 - a2C) * NdotLc * NdotLc);
      float visC = 1.0 / max(0.02, visVC * visLC);
      vec3 F_coat = Schlick(VdotH, vec3(0.04));
      if (info.iridescence > 0.001) {
        F_coat = mix(
          F_coat,
          EvalThinFilmIridescence(VdotH, info.iridescenceThickness, info.iridescenceIOR, vec3(0.04)),
          info.iridescence
        );
      }
      bsdfVal += info.coatWeight * F_coat * min(20.0, DC * visC);
    }
  } else {
    bsdfVal = info.diffColor * bsdfPdf;
  }

  return bsdfVal;
}

vec3 SampleEnvNEE(NEEInfo info, vec2 envRnd, inout uint seed) {
  if (u_enableNEE == 0 || u_envIntensity <= 1e-4) return vec3(0.0);

  vec3 L = vec3(0.0, 1.0, 0.0);
  vec3 envRad = vec3(0.0);
  float envPdfSA = 0.0;

  if (u_envPreset == 4 && u_sunDir.y >= -0.02) {
    float r1 = envRnd.x;
    float r2 = envRnd.y;
    float cosTheta = mix(SUN_COS_MAX, 1.0, r1);
    float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    float phi = 2.0 * PI * r2;

    vec3 up = abs(u_sunDir.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 tanS = normalize(cross(up, u_sunDir));
    vec3 bitS = cross(u_sunDir, tanS);
    L = normalize(tanS * (sinTheta * cos(phi)) + bitS * (sinTheta * sin(phi)) + u_sunDir * cosTheta);
    envRad = NishitaSunTransmittance(L, u_skyTurbidity) * (8.5 * u_sunIntensity * u_envIntensity / SUN_OMEGA);
    envPdfSA = 1.0 / SUN_OMEGA;
  } else if (u_envPreset == 5 && u_hasCustomHdri == 1) {
    float rRow = envRnd.x;
    int loY = 0;
    int hiY = 127;
    for (int it = 0; it < 7; it++) {
      int mid = (loY + hiY) >> 1;
      float cdfY = texelFetch(u_envCdfTex, ivec2(mid, 128), 0).r;
      if (cdfY < rRow) loY = mid + 1;
      else hiY = mid;
    }
    int row = clamp(loY, 0, 127);

    float rCol = envRnd.y;
    int loX = 0;
    int hiX = 255;
    for (int it = 0; it < 8; it++) {
      int mid = (loX + hiX) >> 1;
      float cdfX = texelFetch(u_envCdfTex, ivec2(mid, row), 0).r;
      if (cdfX < rCol) loX = mid + 1;
      else hiX = mid;
    }
    int col = clamp(loX, 0, 255);

    vec2 euv = vec2(
      (float(col) + rand(seed)) / 256.0,
      (float(row) + rand(seed)) / 128.0
    );
    L = EquirectUVToDir(euv);
    float pCell = texelFetch(u_envCdfTex, ivec2(col, row), 0).g;
    float sinTheta = max(1e-4, sin(clamp(euv.y, 0.0005, 0.9995) * PI));
    envPdfSA = (pCell * 256.0 * 128.0) / (2.0 * PI * PI * sinTheta);
    if (envPdfSA < 1e-7) return vec3(0.0);
    envRad = textureLod(u_envTex, euv, 0.0).rgb * u_envIntensity;
  } else {
    return vec3(0.0);
  }

  float cosSurf = info.isSurface ? dot(info.shadeN, L) : 1.0;
  if (info.isSurface && (cosSurf <= 0.001 || dot(info.geomN, L) <= 0.001)) return vec3(0.0);

  vec3 shadowOrigin = info.isSurface ? (info.pos + info.geomN * (EPSILON * 2.0)) : info.pos;
  vec3 shadowTrans = CastShadowTransmittance(Ray(shadowOrigin, L), 1e10);
  if (max(shadowTrans.r, max(shadowTrans.g, shadowTrans.b)) < 1e-4) {
    return vec3(0.0);
  }

  float fogTrans = FogTransmittance(shadowOrigin, shadowOrigin + L * 250.0);
  if (fogTrans < 1e-4) return vec3(0.0);

  float bsdfPdf = 0.0;
  vec3 bsdfVal = EvalNEEBSDF(info, L, cosSurf, bsdfPdf);
  if (bsdfPdf < 1e-6) return vec3(0.0);

  float wNEE = (envPdfSA * envPdfSA) / (envPdfSA * envPdfSA + bsdfPdf * bsdfPdf + 1e-8);
  return bsdfVal * cosSurf * envRad * shadowTrans * fogTrans * (wNEE / envPdfSA);
}

vec3 SampleLightNEE(NEEInfo info, vec2 envRnd, vec2 areaRnd, inout uint seed) {
  vec3 total = SampleEnvNEE(info, envRnd, seed);
  if (u_enableNEE == 0 || u_totalLightCount <= 0 || u_totalLightArea <= 1e-6) {
    return total;
  }

  int lightEntryIdx = SampleLightIndex(seed);
  vec4 lightEntry = texelFetch(u_lightsTex, idxToCoord(lightEntryIdx), 0);
  int triIdx = int(round(lightEntry.x));
  float lightPdfArea = max(1e-7, lightEntry.w);
  Triangle lTri = fetchTriangle(triIdx);
  RTMaterial lMat = fetchMaterial(lTri.materialID);

  vec3 lightPos;
  vec3 lightN;
  if (lTri.primType > 0) {
    SamplePrimitiveLightPoint(lTri.primType, lTri.vertexIndices.x, info.pos, areaRnd, seed, lightPos, lightN);
  } else {
    vec3 lv0 = fetchVertex(lTri.vertexIndices.x).xyz;
    vec3 lv1 = fetchVertex(lTri.vertexIndices.y).xyz;
    vec3 lv2 = fetchVertex(lTri.vertexIndices.z).xyz;
    lightPos = SampleTrianglePoint2D(lv0, lv1, lv2, areaRnd);

    vec3 ln0 = fetchNormal(lTri.vertexIndices.x).xyz;
    vec3 ln1 = fetchNormal(lTri.vertexIndices.y).xyz;
    vec3 ln2 = fetchNormal(lTri.vertexIndices.z).xyz;
    vec3 avgLN = ln0 + ln1 + ln2;
    lightN = normalize(cross(lv1 - lv0, lv2 - lv0));
    if (dot(lightN, avgLN) < 0.0) lightN = -lightN;
  }

  vec3 toLight = lightPos - info.pos;
  float distSq = dot(toLight, toLight);
  float dist = sqrt(distSq);
  if (dist < 0.004) return total;
  vec3 L = toLight / dist;

  float cosLight = dot(lightN, -L);
  if (cosLight <= 0.001) return total;

  float cosSurf = info.isSurface ? dot(info.shadeN, L) : 1.0;
  if (info.isSurface && (cosSurf <= 0.001 || dot(info.geomN, L) <= 0.001)) return total;

  vec3 shadowOrigin = info.isSurface ? (info.pos + info.geomN * (EPSILON * 2.0)) : info.pos;
  vec3 shadowTrans = CastShadowTransmittance(Ray(shadowOrigin, L), dist - 0.003);
  if (max(shadowTrans.r, max(shadowTrans.g, shadowTrans.b)) < 1e-4) {
    return total;
  }

  float fogTrans = FogTransmittance(shadowOrigin, lightPos);
  if (fogTrans < 1e-4) return total;

  float angleFactor = pow(clamp(cosLight, 0.0, 1.0), lMat.focusPower);
  vec3 lightEmit = lMat.albedo * lMat.emissionIntensity * angleFactor * (lMat.focusPower + 1.0);

  float lightPdfSA = (distSq * lightPdfArea) / cosLight;
  float bsdfPdf = 0.0;
  vec3 bsdfVal = EvalNEEBSDF(info, L, cosSurf, bsdfPdf);

  if (bsdfPdf < 1e-6) return total;
  float wNEE = (lightPdfSA * lightPdfSA) / (lightPdfSA * lightPdfSA + bsdfPdf * bsdfPdf + 1e-8);
  return total + bsdfVal * cosSurf * lightEmit * shadowTrans * fogTrans * (wNEE / max(1e-6, lightPdfSA));
}

vec3 TraceRay(
  Ray ray,
  uint pxHash,
  uint sampleIdx,
  inout uint seed,
  out vec3 firstHitNormal,
  out vec3 firstHitAlbedo,
  out float firstHitDepth
) {
  vec3 incomingLight = vec3(0.0);
  vec3 rayThroughput = vec3(1.0);
  firstHitNormal = vec3(0.0);
  firstHitAlbedo = vec3(0.0);
  firstHitDepth = 1e4;

  bool lastBounceSpecular = true;
  bool seenNonSpecular = false;
  bool appliedSpectral = false;
  float pathLambda = -1.0;
  float prevPdfBRDF = 1.0;

  for (int i = 0; i < MAX_BOUNCES; i++) {
    if (i >= u_bounces) break;

    RayHit hit = CastRay(ray);
    float hitDist = hit.barycentrics.x;

    // Volumetric Fog around player (Woodcock Delta Tracking)
    if (u_fogEnabled == 1 && u_fogDensity > 1e-5) {
      float tEnter, tExit;
      if (IntersectPlayerFogSphere(ray, tEnter, tExit)) {
        float tMax = min(tExit, hitDist);
        if (tMax > tEnter) {
          float t = tEnter;
          bool scattered = false;
          for (int step = 0; step < 24; step++) {
            t += -log(max(1e-5, rand(seed))) / u_fogDensity;
            if (t >= tMax) break;
            vec3 samplePos = ray.origin + ray.direction * t;
            float localDensity = FogDensityAt(samplePos);
            if (rand(seed) < (localDensity / u_fogDensity)) {
              // Real volumetric fog scatter event
              NEEInfo fogNEE;
              fogNEE.isSurface = false;
              fogNEE.pos = samplePos;
              fogNEE.shadeN = vec3(0.0);
              fogNEE.geomN = vec3(0.0);
              fogNEE.V = -ray.direction;
              fogNEE.T = vec3(1.0, 0.0, 0.0);
              fogNEE.B = vec3(0.0, 0.0, 1.0);
              fogNEE.diffColor = u_fogColor;
              fogNEE.diffPdfWeight = 0.0;
              fogNEE.F0 = vec3(0.0);
              fogNEE.specColor = vec3(0.0);
              fogNEE.specWeight = 0.0;
              fogNEE.specPdfWeight = 0.0;
              fogNEE.roughness = 1.0;
              fogNEE.anisotropy = 0.0;
              fogNEE.iridescence = 0.0;
              fogNEE.iridescenceThickness = 400.0;
              fogNEE.iridescenceIOR = 1.38;
              fogNEE.coatWeight = 0.0;
              fogNEE.coatRoughness = 0.1;
              fogNEE.coatPdfWeight = 0.0;
              fogNEE.sheen = 0.0;
              fogNEE.sheenColor = vec3(0.0);
              fogNEE.sheenRoughness = 0.5;
              fogNEE.sheenPdfWeight = 0.0;
              fogNEE.retroreflection = 0.0;
              fogNEE.retroPdfWeight = 0.0;
              fogNEE.gAniso = u_fogAnisotropy;
              incomingLight += ClampFirefly(
                rayThroughput * SampleLightNEE(fogNEE, vec2(rand(seed), rand(seed)), vec2(rand(seed), rand(seed)), seed),
                i == 0 ? 12.0 : 6.0
              );

              vec3 nextDir = SampleHG(ray.direction, u_fogAnisotropy, seed);
              prevPdfBRDF = PhaseHG(dot(ray.direction, nextDir), u_fogAnisotropy);
              lastBounceSpecular = false;
              seenNonSpecular = true;
              ray.origin = samplePos;
              ray.direction = nextDir;
              rayThroughput *= u_fogColor;
              scattered = true;
              break;
            }
          }
          if (scattered) {
            float surv = clamp(max(rayThroughput.r, max(rayThroughput.g, rayThroughput.b)), 0.05, 1.0);
            if (rand(seed) > surv) break;
            rayThroughput = ClampFirefly(rayThroughput * (1.0 / surv), 4.0);
            continue;
          }
        }
      }
    }

    if (hitDist >= 1e19) {
      bool allowSun = (i == 0) || (u_enableNEE == 0) || lastBounceSpecular;
      float sunCap = (i == 0) ? -1.0 : (seenNonSpecular ? 5.0 : 10.0) * max(0.5, u_sunIntensity);
      vec3 skyVal = SampleHDRI(ray.direction, allowSun, sunCap);
      if (u_envPreset == 4 && u_enableNEE == 1 && !lastBounceSpecular && dot(ray.direction, u_sunDir) >= SUN_COS_MAX && ray.direction.y >= -0.02) {
        float sunPdfSA = 1.0 / SUN_OMEGA;
        float wBRDF = (prevPdfBRDF * prevPdfBRDF) / (prevPdfBRDF * prevPdfBRDF + sunPdfSA * sunPdfSA + 1e-8);
        vec3 sunTrans = NishitaSunTransmittance(ray.direction, u_skyTurbidity);
        vec3 misSun = (sunTrans * (8.5 * u_sunIntensity * u_envIntensity / SUN_OMEGA)) * wBRDF;
        skyVal += ClampFirefly(misSun, (seenNonSpecular ? 5.0 : 10.0) * max(0.5, u_sunIntensity));
      } else if (u_envPreset == 5 && u_hasCustomHdri == 1 && u_enableNEE == 1 && i >= 1 && !lastBounceSpecular) {
        float envPdfSA = EvalCustomHDRIPdf(ray.direction);
        float wBRDF = (prevPdfBRDF * prevPdfBRDF) / (prevPdfBRDF * prevPdfBRDF + envPdfSA * envPdfSA + 1e-8);
        skyVal *= wBRDF;
      }
      vec3 skyContrib = skyVal * rayThroughput;
      if (i >= 1) {
        skyContrib = ClampFirefly(skyContrib, seenNonSpecular ? 6.0 : 10.0);
      }
      incomingLight += skyContrib;
      break;
    }

    // Deferred material lookup: only executed ONCE for the winning closest hit!
    RTMaterial mat = fetchMaterial(hit.tri.materialID);

    vec3 N;
    vec3 geometricN;
    vec2 pixelUV;
    vec3 tangentT = vec3(1.0, 0.0, 0.0);
    vec3 tangentB = vec3(0.0, 0.0, 1.0);

    if (hit.tri.primType > 0) {
      vec2 baseUV;
      EvalPrimitiveHit(
        hit.tri.primType,
        hit.tri.vertexIndices.x,
        hit.position,
        geometricN,
        baseUV,
        tangentT,
        tangentB
      );
      N = geometricN;
      pixelUV = baseUV * mat.tiling;

      if (mat.normalMapID >= 0) {
        vec3 mapVal = textureLod(u_surfaceMaps, vec3(pixelUV, float(16 + clamp(mat.normalMapID, 0, 15))), 0.0).rgb;
        vec3 localNormal = mapVal * 2.0 - 1.0;
        N = normalize(tangentT * localNormal.x + tangentB * localNormal.y + N * localNormal.z);
        tangentT = normalize(tangentT - dot(tangentT, N) * N);
        tangentB = normalize(cross(N, tangentT));
      }
    } else {
      ivec3 vertInd = hit.tri.vertexIndices;
      vec3 bary = vec3(1.0 - hit.barycentrics.y - hit.barycentrics.z, hit.barycentrics.y, hit.barycentrics.z);

      vec3 v0 = fetchVertex(vertInd.x).xyz;
      vec3 v1 = fetchVertex(vertInd.y).xyz;
      vec3 v2 = fetchVertex(vertInd.z).xyz;
      vec3 n0 = fetchNormal(vertInd.x).xyz;
      vec3 n1 = fetchNormal(vertInd.y).xyz;
      vec3 n2 = fetchNormal(vertInd.z).xyz;
      vec2 uv0 = fetchUV(vertInd.x);
      vec2 uv1 = fetchUV(vertInd.y);
      vec2 uv2 = fetchUV(vertInd.z);

      N = normalize(n0 * bary.x + n1 * bary.y + n2 * bary.z);
      vec3 geomCross = cross(v1 - v0, v2 - v0);
      geometricN = length(geomCross) > 1e-10 ? normalize(geomCross) : N;
      if (dot(geometricN, n0 + n1 + n2) < 0.0) geometricN = -geometricN;

      pixelUV = (uv0 * bary.x + uv1 * bary.y + uv2 * bary.z) * mat.tiling;

      if (mat.normalMapID >= 0 || mat.anisotropy > 0.001) {
        vec4 t0 = fetchTangent(vertInd.x);
        vec4 t1 = fetchTangent(vertInd.y);
        vec4 t2 = fetchTangent(vertInd.z);
        vec4 interTan = t0 * bary.x + t1 * bary.y + t2 * bary.z;
        vec3 rawT = length(interTan.xyz) > 1e-5 ? normalize(interTan.xyz) : (abs(N.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0));
        tangentT = normalize(rawT - dot(rawT, N) * N);
        tangentB = normalize(cross(N, tangentT) * (interTan.w < 0.0 ? -1.0 : 1.0));

        if (mat.normalMapID >= 0) {
          vec3 mapVal = textureLod(u_surfaceMaps, vec3(pixelUV, float(16 + clamp(mat.normalMapID, 0, 15))), 0.0).rgb;
          vec3 localNormal = mapVal * 2.0 - 1.0;
          N = normalize(tangentT * localNormal.x + tangentB * localNormal.y + N * localNormal.z);
          tangentT = normalize(tangentT - dot(tangentT, N) * N);
          tangentB = normalize(cross(N, tangentT) * (interTan.w < 0.0 ? -1.0 : 1.0));
        }
      }
    }

    vec3 albedo = mat.albedo;
    float roughness = mat.roughness;
    float metallic = mat.metallic;

    if (mat.albedoMapID >= 0) {
      vec3 texColor = pow(textureLod(u_surfaceMaps, vec3(pixelUV, float(clamp(mat.albedoMapID, 0, 15))), 0.0).rgb, vec3(2.2));
      albedo *= texColor;
    }
    if (mat.roughnessMapID >= 0) {
      float rTex = textureLod(u_surfaceMaps, vec3(pixelUV, float(32 + clamp(mat.roughnessMapID, 0, 15))), 0.0).r;
      roughness = clamp(rTex * max(0.05, roughness), 0.02, 1.0);
    }
    if (mat.metallicMapID >= 0) {
      float mTex = textureLod(u_surfaceMaps, vec3(pixelUV, float(48 + clamp(mat.metallicMapID, 0, 15))), 0.0).r;
      metallic = clamp(metallic > 0.01 ? metallic * mTex : mTex, 0.0, 1.0);
    }

    vec3 localP = hit.position;
    if (mat.procType > 0 || mat.flakeAmount > 0.001) {
      vec3 dPos = hit.position - mat.objPos;
      localP = vec3(dot(mat.invRot0, dPos), dot(mat.invRot1, dPos), dot(mat.invRot2, dPos));
    }

    // 3D Object-Space Procedural Textures (seam-free across primitives & meshes)
    if (mat.procType > 0) {
      vec3 localN = normalize(vec3(dot(mat.invRot0, N), dot(mat.invRot1, N), dot(mat.invRot2, N)));
      float pat, h0;
      EvalProceduralPattern(
        mat.procType,
        localP,
        localN,
        mat.procScale,
        mat.procSeed,
        mat.procDensity,
        mat.procSize,
        mat.procIrregularity,
        pat,
        h0
      );
      albedo = mix(albedo, mat.procColor2, pat);
      roughness = clamp(roughness + (pat - 0.5) * mat.procRoughMod, 0.02, 1.0);
      if (mat.procBump > 0.001) {
        float eps = 0.012 / max(0.25, mat.procScale);
        float pDummy, hx, hy, hz;
        EvalProceduralPattern(mat.procType, localP + vec3(eps, 0.0, 0.0), localN, mat.procScale, mat.procSeed, mat.procDensity, mat.procSize, mat.procIrregularity, pDummy, hx);
        EvalProceduralPattern(mat.procType, localP + vec3(0.0, eps, 0.0), localN, mat.procScale, mat.procSeed, mat.procDensity, mat.procSize, mat.procIrregularity, pDummy, hy);
        EvalProceduralPattern(mat.procType, localP + vec3(0.0, 0.0, eps), localN, mat.procScale, mat.procSeed, mat.procDensity, mat.procSize, mat.procIrregularity, pDummy, hz);
        vec3 gLoc = vec3(hx - h0, hy - h0, hz - h0) / eps;
        vec3 gWorld = mat.invRot0 * gLoc.x + mat.invRot1 * gLoc.y + mat.invRot2 * gLoc.z;
        vec3 surfGrad = gWorld - dot(gWorld, N) * N;
        N = normalize(N - mat.procBump * 0.35 * surfGrad);
        if (dot(N, geometricN) < 0.05) N = normalize(mix(N, geometricN, 0.5));
      }
    }

    vec3 V = -ray.direction;
    bool hitBackface = dot(ray.direction, geometricN) > 0.0;
    vec3 facingN = hitBackface ? -N : N;
    vec3 facingGeometricN = hitBackface ? -geometricN : geometricN;
    vec3 Taniso = tangentT;
    vec3 Baniso = tangentB;
    if (mat.anisotropy > 0.001) {
      float rotAngle = mat.anisotropyRotation * 2.0 * PI;
      float cr = cos(rotAngle), sr = sin(rotAngle);
      Taniso = normalize(tangentT * cr + tangentB * sr);
      Baniso = normalize(cross(facingN, Taniso));
    }

    // Procedural object-space Metallic Micro-Flake normal map & tint perturbation
    vec3 flakeN = facingN;
    if (mat.flakeAmount > 0.001) {
      float flakeCov, flakeRough, flakeTint;
      vec3 perturbedFlakeN;
      EvalMetallicFlakes(
        localP,
        mat.flakeAmount,
        mat.flakeScale,
        mat.flakeIrregularity,
        mat.flakeNormalStrength,
        facingN,
        facingGeometricN,
        flakeCov,
        perturbedFlakeN,
        flakeRough,
        flakeTint
      );
      if (flakeCov > 0.001) {
        flakeN = perturbedFlakeN;
        metallic = mix(metallic, 1.0, 0.85 * flakeCov);
        roughness = mix(roughness, min(roughness, flakeRough), flakeCov);
        vec3 flakeCol = clamp(mat.flakeColor * mix(0.84, 1.18, flakeTint), vec3(0.0), vec3(1.0));
        albedo = mix(albedo, flakeCol, 0.85 * flakeCov);
      }
    }

    float NdotV = clamp(dot(facingN, V), 0.0, 1.0);

    if (i == 0) {
      firstHitNormal = flakeN;
      firstHitAlbedo = albedo;
      firstHitDepth = hitDist;
    }

    // Emission + flux-weighted MIS when NEE is active
    if (mat.emissionIntensity > 0.001) {
      float angleFactor = pow(max(0.0, dot(facingN, V)), mat.focusPower);
      angleFactor = clamp(angleFactor, 0.0, 1.0);
      vec3 emission = albedo * mat.emissionIntensity * angleFactor * (mat.focusPower + 1.0);

      float wBRDF = 1.0;
      if (u_enableNEE == 1 && !lastBounceSpecular && u_totalLightArea > 1e-6) {
        float cosLight = max(1e-5, dot(facingN, V));
        float lumEmit = max(0.001, Luminance(albedo));
        float lightPdfArea = (u_totalLightFlux > 1e-6)
          ? (lumEmit * mat.emissionIntensity * (mat.focusPower + 1.0)) / u_totalLightFlux
          : (1.0 / max(1e-6, u_totalLightArea));
        float lightPdfSA = (hitDist * hitDist * lightPdfArea) / cosLight;
        wBRDF = (prevPdfBRDF * prevPdfBRDF) / (prevPdfBRDF * prevPdfBRDF + lightPdfSA * lightPdfSA + 1e-8);
      }
      vec3 emitContrib = emission * rayThroughput * wBRDF;
      if (i >= 1) {
        emitContrib = ClampFirefly(emitContrib, seenNonSpecular ? 6.0 : 11.0);
      }
      incomingLight += emitContrib;
    }

    float r0 = (1.0 - mat.IOR) / (1.0 + mat.IOR);
    vec3 dielectricF0 = vec3(r0 * r0);
    vec3 F0 = mix(dielectricF0, albedo, metallic);

    float coatP = 0.0;
    float baseScale = 1.0;
    if (mat.clearcoat > 0.001) {
      float NdotVc = clamp(dot(facingGeometricN, V), 0.0, 1.0);
      vec3 coatF = Schlick(NdotVc, vec3(0.04));
      if (mat.iridescence > 0.001) {
        vec3 iridCoatF = EvalThinFilmIridescence(NdotVc, mat.iridescenceThickness, mat.iridescenceIOR, vec3(0.04));
        coatF = mix(coatF, iridCoatF, mat.iridescence);
      }
      float coatAvg = (coatF.r + coatF.g + coatF.b) / 3.0;
      coatP = coatAvg * mat.clearcoat;
      baseScale = max(0.0, 1.0 - coatP);
    }

    vec3 F_base = Schlick(NdotV, F0);
    vec3 F = F_base;
    if (mat.iridescence > 0.001) {
      vec3 iridF = EvalThinFilmIridescence(NdotV, mat.iridescenceThickness, mat.iridescenceIOR, F0);
      F = mix(F_base, iridF, mat.iridescence);
    }

    float fAvg = (F.r + F.g + F.b) / 3.0;
    float remEnergy = max(0.0, 1.0 - fAvg);
    float wTrans = remEnergy * mat.transmission;
    float nonTrans = remEnergy * (1.0 - mat.transmission);
    float wRetro = nonTrans * mat.retroreflection;
    float nonRetro = nonTrans * (1.0 - mat.retroreflection) * (1.0 - metallic);
    float wSheen = nonRetro * mat.sheen * (1.0 - 0.45 * NdotV);
    float wTranslucent = max(0.0, nonRetro - wSheen) * mat.translucency;
    float wDiffuse = max(0.0, nonRetro - wSheen - wTranslucent);

    float rawSpecP = (metallic > 0.01) ? mix(max(0.08, fAvg), 1.0, metallic) : max(0.08, fAvg);
    float rawSum = rawSpecP + wTrans + wRetro + wSheen + wTranslucent + wDiffuse;
    if (rawSum < EPSILON) rawSum = 1.0;

    float pSpec = rawSpecP / rawSum;
    float pTrans = wTrans / rawSum;
    float pRetro = wRetro / rawSum;
    float pSheen = wSheen / rawSum;
    float pTranslucent = wTranslucent / rawSum;
    float pDiffuse = wDiffuse / rawSum;

    // Build shared NEEInfo before sampling so EvalSurfaceMixturePdf matches EvalNEEBSDF identically
    NEEInfo surfNEE;
    surfNEE.isSurface = true;
    surfNEE.pos = hit.position;
    surfNEE.shadeN = flakeN;
    surfNEE.geomN = facingGeometricN;
    surfNEE.V = V;
    surfNEE.T = Taniso;
    surfNEE.B = Baniso;

    bool allowFrontSpecNEE = (mat.transmission < 0.5) || (roughness >= 0.05);
    bool allowDiffuseNEE = (mat.transmission < 0.5);
    surfNEE.diffColor = allowDiffuseNEE ? (albedo * baseScale * wDiffuse * (1.0 - mat.subsurface)) : vec3(0.0);
    surfNEE.diffPdfWeight = allowDiffuseNEE ? (baseScale * pDiffuse * (1.0 - mat.subsurface)) : 0.0;
    surfNEE.F0 = F0;
    vec3 retroSpecCol = mix(vec3(1.0), albedo, metallic);
    surfNEE.specColor = mat.retroreflection > 0.001 ? mix(retroSpecCol, albedo, mat.retroreflection) : retroSpecCol;
    surfNEE.specWeight = allowFrontSpecNEE ? baseScale : 0.0;
    surfNEE.specPdfWeight = (roughness >= 0.05 && allowFrontSpecNEE) ? (baseScale * pSpec) : 0.0;
    surfNEE.roughness = roughness;
    surfNEE.anisotropy = mat.anisotropy;
    surfNEE.iridescence = mat.iridescence;
    surfNEE.iridescenceThickness = mat.iridescenceThickness;
    surfNEE.iridescenceIOR = mat.iridescenceIOR;
    surfNEE.coatWeight = mat.clearcoat;
    surfNEE.coatRoughness = mat.coatRoughness;
    surfNEE.coatPdfWeight = (mat.coatRoughness >= 0.05) ? coatP : 0.0;
    surfNEE.sheen = allowDiffuseNEE ? (baseScale * wSheen) : 0.0;
    surfNEE.sheenColor = mat.sheenColor;
    surfNEE.sheenRoughness = mat.sheenRoughness;
    surfNEE.sheenPdfWeight = allowDiffuseNEE ? (baseScale * pSheen) : 0.0;
    surfNEE.retroreflection = allowDiffuseNEE ? (baseScale * wRetro) : 0.0;
    surfNEE.retroPdfWeight = allowDiffuseNEE ? (baseScale * pRetro) : 0.0;
    surfNEE.gAniso = 0.0;

    // Stratified Owen-scrambled 2D Sobol samples for bounces 0 & 1; warmed PCG32 beyond bounce 1
    vec2 neeEnvU = (i < 2) ? SampleSobol2D(sampleIdx, pxHash, uint(2 + i * 3)) : vec2(rand(seed), rand(seed));
    vec2 neeAreaU = (i < 2) ? SampleSobol2D(sampleIdx, pxHash, uint(3 + i * 3)) : vec2(rand(seed), rand(seed));
    vec2 brdfU = (i < 2) ? SampleSobol2D(sampleIdx, pxHash, uint(4 + i * 3)) : vec2(rand(seed), rand(seed));

    // Direct NEE evaluation for non-delta surface lobes (clearcoat, specular, diffuse, sheen, retro, translucency)
    float neeCap = (i == 0) ? 16.0 : (seenNonSpecular ? 6.0 : 10.0);
    if (allowDiffuseNEE || surfNEE.coatPdfWeight > 1e-5 || surfNEE.specPdfWeight > 1e-5) {
      vec3 neeDirect = rayThroughput * SampleLightNEE(surfNEE, neeEnvU, neeAreaU, seed);
      incomingLight += ClampFirefly(neeDirect, neeCap);

      if (allowDiffuseNEE && wTranslucent > 0.001) {
        NEEInfo backNEE = surfNEE;
        backNEE.shadeN = -facingN;
        backNEE.geomN = -facingGeometricN;
        backNEE.diffColor = albedo * baseScale * wTranslucent;
        backNEE.diffPdfWeight = baseScale * pTranslucent;
        backNEE.specWeight = 0.0;
        backNEE.specPdfWeight = 0.0;
        backNEE.coatWeight = 0.0;
        backNEE.coatPdfWeight = 0.0;
        backNEE.sheen = 0.0;
        backNEE.sheenPdfWeight = 0.0;
        backNEE.retroreflection = 0.0;
        backNEE.retroPdfWeight = 0.0;
        vec3 neeBack = rayThroughput * SampleLightNEE(backNEE, vec2(rand(seed), rand(seed)), vec2(rand(seed), rand(seed)), seed);
        incomingLight += ClampFirefly(neeBack, neeCap);
      }
    }

    float roulette = rand(seed);

    if (roulette < coatP) {
      vec3 cHelper = abs(facingGeometricN.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
      vec3 coatT = normalize(cross(cHelper, facingGeometricN));
      vec3 coatB = cross(facingGeometricN, coatT);
      vec3 H = SampleGGXAnisoVNDF2D(mat.coatRoughness, 0.0, coatT, coatB, facingGeometricN, V, brdfU);
      vec3 coatRefl = reflect(-V, H);
      if (dot(coatRefl, facingGeometricN) <= 0.001) {
        break;
      }
      ray.direction = coatRefl;
      ray.origin = hit.position + (facingGeometricN * (EPSILON * 2.0));
      float VdotH = max(0.05, dot(V, H));
      vec3 F_coatH = Schlick(VdotH, vec3(0.04));
      if (mat.iridescence > 0.001) {
        vec3 iridCoatH = EvalThinFilmIridescence(VdotH, mat.iridescenceThickness, mat.iridescenceIOR, vec3(0.04));
        F_coatH = mix(F_coatH, iridCoatH, mat.iridescence);
      }
      float aC = max(0.002, mat.coatRoughness * mat.coatRoughness);
      float G1Lc = mat.coatRoughness < 0.05 ? 1.0 : SmithG1GGX(max(0.02, dot(facingGeometricN, coatRefl)), aC);
      rayThroughput *= (mat.clearcoat * F_coatH / max(1e-4, coatP)) * G1Lc;

      if (mat.coatRoughness < 0.05) {
        lastBounceSpecular = true;
        prevPdfBRDF = 1.0;
      } else {
        lastBounceSpecular = false;
        prevPdfBRDF = max(1e-4, EvalSurfaceMixturePdf(surfNEE, coatRefl));
        if (mat.coatRoughness >= 0.10) seenNonSpecular = true;
      }
    } else {
      roulette = (roulette - coatP) / max(1e-5, 1.0 - coatP);

      if (roulette < pSpec) {
        vec3 H = SampleGGXAnisoVNDF2D(roughness, mat.anisotropy, Taniso, Baniso, flakeN, V, brdfU);
        vec3 specRefl = reflect(-V, H);
        if (dot(specRefl, facingGeometricN) <= 0.001) {
          break;
        }
        ray.direction = specRefl;
        ray.origin = hit.position + (facingGeometricN * (EPSILON * 2.0));

        float VdotH = max(0.05, dot(V, H));
        vec3 F_specH = Schlick(VdotH, F0);
        if (mat.iridescence > 0.001) {
          vec3 iridH = EvalThinFilmIridescence(VdotH, mat.iridescenceThickness, mat.iridescenceIOR, F0);
          F_specH = mix(F_specH, iridH, mat.iridescence);
        }
        float aspect = sqrt(1.0 - 0.9 * clamp(mat.anisotropy, 0.0, 0.98));
        float r2 = max(0.002, roughness * roughness);
        float aAvg = clamp(0.5 * (max(0.002, r2 / aspect) + max(0.002, r2 * aspect)), 0.002, 1.0);
        float G1L = roughness < 0.05 ? 1.0 : SmithG1GGX(max(0.02, dot(flakeN, specRefl)), aAvg);
        rayThroughput *= (F_specH / max(1e-4, pSpec)) * G1L;

        if (roughness < 0.05) {
          lastBounceSpecular = true;
          prevPdfBRDF = 1.0;
        } else {
          lastBounceSpecular = false;
          prevPdfBRDF = max(1e-4, EvalSurfaceMixturePdf(surfNEE, specRefl));
          if (roughness >= 0.12) seenNonSpecular = true;
        }
      } else if (roulette < (pSpec + pTrans)) {
        rayThroughput *= (wTrans / max(1e-4, pTrans));
        if (hitBackface) {
          vec3 transmissionColor = max(albedo, vec3(0.001));
          vec3 absorbance = -log(transmissionColor);
          rayThroughput *= exp(-absorbance * hitDist);
        }

        float ior = mat.IOR;
        float eta = !hitBackface ? (u_ambientIOR / ior) : (ior / u_ambientIOR);

        if (mat.dispersion > 0.0) {
          if (pathLambda < 0.0) {
            pathLambda = 350.0 + (SampleSobol1D(sampleIdx, pxHash, 15u) * 400.0);
          }
          float lambdaMicrons = pathLambda / 1000.0;
          float centerLambda = 0.58;
          float offset = mat.dispersion * (1.0 / (lambdaMicrons * lambdaMicrons) - 1.0 / (centerLambda * centerLambda));
          eta = !hitBackface ? (u_ambientIOR / max(1.001, ior + offset)) : (max(1.001, ior + offset) / u_ambientIOR);
          if (!appliedSpectral) {
            rayThroughput *= WavelengthToVector(pathLambda);
            appliedSpectral = true;
          }
        }

        vec3 H = SampleGGX2D(roughness, facingN, brdfU);
        vec3 refractDir = refract(ray.direction, H, eta);
        bool isTIR = length(refractDir) < 0.0001;

        if (isTIR) {
          ray.direction = reflect(ray.direction, H);
          ray.origin = hit.position + (facingGeometricN * EPSILON);
        } else {
          ray.direction = normalize(refractDir);
          ray.origin = hit.position - (facingGeometricN * EPSILON);
        }

        if (roughness < 0.08) {
          lastBounceSpecular = true;
          prevPdfBRDF = 1.0;
        } else {
          float aR = max(0.002, roughness * roughness);
          float NdotHr = max(1e-4, dot(facingN, H));
          float denomR = NdotHr * NdotHr * (aR * aR - 1.0) + 1.0;
          float DR = (aR * aR) / max(1e-4, PI * denomR * denomR);
          float VdotHr = dot(V, H);
          float pdfH = DR * NdotHr;
          float pdfOut;
          if (isTIR) {
            pdfOut = pdfH / max(0.05, 4.0 * abs(VdotHr));
          } else {
            float LdotHr = dot(ray.direction, H);
            float jacobianDenom = eta * (-VdotHr) + LdotHr;
            pdfOut = (pdfH * abs(LdotHr)) / max(1e-4, jacobianDenom * jacobianDenom);
          }
          lastBounceSpecular = false;
          prevPdfBRDF = max(1e-4, baseScale * pTrans * pdfOut);
          if (roughness >= 0.12) seenNonSpecular = true;
        }
      } else if (roulette < (pSpec + pTrans + pRetro)) {
        // Retroreflective Micro-Beads: bounce tightly back toward viewer/source axis
        vec3 retroDir = SampleGGX2D(mix(0.06, 0.35, roughness), V, brdfU);
        if (dot(retroDir, facingGeometricN) <= 0.001) {
          retroDir = normalize(retroDir - facingGeometricN * (dot(retroDir, facingGeometricN) - 0.02));
        }
        ray.direction = retroDir;
        ray.origin = hit.position + (facingGeometricN * (EPSILON * 2.0));
        rayThroughput *= surfNEE.specColor * (wRetro / max(1e-4, pRetro));
        prevPdfBRDF = max(1e-4, EvalSurfaceMixturePdf(surfNEE, retroDir));
        lastBounceSpecular = false;
        seenNonSpecular = true;
      } else if (roulette < (pSpec + pTrans + pRetro + pSheen)) {
        // Velvet / Cloth Charlie Sheen grazing bounce
        vec3 sheenDir = SampleHemisphereCosine2D(facingN, brdfU);
        if (dot(sheenDir, facingGeometricN) <= 0.001) {
          break;
        }
        ray.direction = sheenDir;
        ray.origin = hit.position + (facingGeometricN * (EPSILON * 2.0));
        rayThroughput *= mix(albedo, mat.sheenColor, 0.75) * (wSheen / max(1e-4, pSheen));
        prevPdfBRDF = max(1e-4, EvalSurfaceMixturePdf(surfNEE, sheenDir));
        lastBounceSpecular = false;
        seenNonSpecular = true;
      } else if (roulette < (pSpec + pTrans + pRetro + pSheen + pTranslucent)) {
        // Thin-Shell Diffuse Translucency (paper, leaves, lampshade)
        vec3 transDir = SampleHemisphereCosine2D(-facingN, brdfU);
        if (dot(transDir, -facingGeometricN) <= 0.001) {
          break;
        }
        ray.direction = transDir;
        ray.origin = hit.position - (facingGeometricN * (EPSILON * 2.0));
        rayThroughput *= albedo * (wTranslucent / max(1e-4, pTranslucent));
        prevPdfBRDF = max(1e-4, baseScale * pTranslucent * (dot(transDir, -facingN) / PI));
        lastBounceSpecular = false;
        seenNonSpecular = true;
      } else if (mat.subsurface > 0.001 && rand(seed) < mat.subsurface) {
        // Material-Isolated Random-Walk Subsurface Scattering (SSS)
        vec3 walkOrigin = hit.position - facingGeometricN * (EPSILON * 2.0);
        vec3 walkDir = SampleHemisphereCosine(-facingN, seed);
        float meanRadius = max(0.02, (mat.ssRadius.r + mat.ssRadius.g + mat.ssRadius.b) / 3.0);
        vec3 sssTint = vec3(1.0);
        bool exited = false;
        float diffWeightRatio = wDiffuse / max(1e-4, pDiffuse);

        for (int s = 0; s < 6; s++) {
          float stepDist = -log(max(1e-5, rand(seed))) * meanRadius;
          RayHit subHit = CastRayFiltered(Ray(walkOrigin, walkDir), hit.tri.materialID);
          if (subHit.barycentrics.x < stepDist) {
            float d = subHit.barycentrics.x;
            sssTint *= exp(-d / mat.ssRadius);

            vec3 exitN;
            vec3 exitGeomN;
            if (subHit.tri.primType > 0) {
              vec2 dummyUV;
              vec3 dummyT, dummyB;
              EvalPrimitiveHit(
                subHit.tri.primType,
                subHit.tri.vertexIndices.x,
                subHit.position,
                exitGeomN,
                dummyUV,
                dummyT,
                dummyB
              );
              if (dot(exitGeomN, walkDir) < 0.0) exitGeomN = -exitGeomN;
              exitN = exitGeomN;
            } else {
              ivec3 sInd = subHit.tri.vertexIndices;
              vec3 sBary = vec3(
                1.0 - subHit.barycentrics.y - subHit.barycentrics.z,
                subHit.barycentrics.y,
                subHit.barycentrics.z
              );
              vec3 sn0 = fetchNormal(sInd.x).xyz;
              vec3 sn1 = fetchNormal(sInd.y).xyz;
              vec3 sn2 = fetchNormal(sInd.z).xyz;
              exitN = normalize(sn0 * sBary.x + sn1 * sBary.y + sn2 * sBary.z);
              vec3 sv0 = fetchVertex(sInd.x).xyz;
              vec3 sv1 = fetchVertex(sInd.y).xyz;
              vec3 sv2 = fetchVertex(sInd.z).xyz;
              vec3 exitGeomCross = cross(sv1 - sv0, sv2 - sv0);
              exitGeomN = length(exitGeomCross) > 1e-10 ? normalize(exitGeomCross) : exitN;
              if (dot(exitGeomN, walkDir) < 0.0) exitGeomN = -exitGeomN;
              if (dot(exitN, exitGeomN) < 0.0) exitN = -exitN;
            }

            vec3 exitPos = subHit.position + exitGeomN * (EPSILON * 2.0);
            rayThroughput *= albedo * sssTint * diffWeightRatio;

            // Direct NEE at SSS exit point
            NEEInfo sssNEE;
            sssNEE.isSurface = true;
            sssNEE.pos = exitPos;
            sssNEE.shadeN = exitN;
            sssNEE.geomN = exitGeomN;
            sssNEE.V = -walkDir;
            sssNEE.T = vec3(1.0, 0.0, 0.0);
            sssNEE.B = vec3(0.0, 0.0, 1.0);
            sssNEE.diffColor = vec3(1.0);
            sssNEE.diffPdfWeight = 1.0;
            sssNEE.F0 = vec3(0.0);
            sssNEE.specColor = vec3(0.0);
            sssNEE.specWeight = 0.0;
            sssNEE.specPdfWeight = 0.0;
            sssNEE.roughness = 1.0;
            sssNEE.anisotropy = 0.0;
            sssNEE.iridescence = 0.0;
            sssNEE.iridescenceThickness = 400.0;
            sssNEE.iridescenceIOR = 1.38;
            sssNEE.coatWeight = 0.0;
            sssNEE.coatRoughness = 0.1;
            sssNEE.coatPdfWeight = 0.0;
            sssNEE.sheen = 0.0;
            sssNEE.sheenColor = vec3(0.0);
            sssNEE.sheenRoughness = 0.5;
            sssNEE.sheenPdfWeight = 0.0;
            sssNEE.retroreflection = 0.0;
            sssNEE.retroPdfWeight = 0.0;
            sssNEE.gAniso = 0.0;
            vec3 sssDirect = rayThroughput * SampleLightNEE(sssNEE, vec2(rand(seed), rand(seed)), vec2(rand(seed), rand(seed)), seed);
            incomingLight += ClampFirefly(sssDirect, seenNonSpecular ? 6.0 : 10.0);

            ray.origin = exitPos;
            vec3 exitDir = SampleHemisphereCosine(exitN, seed);
            if (dot(exitDir, exitGeomN) <= 0.001) {
              break;
            }
            ray.direction = exitDir;
            prevPdfBRDF = max(1e-4, dot(ray.direction, exitN) / PI);
            lastBounceSpecular = false;
            seenNonSpecular = true;
            exited = true;
            break;
          } else {
            sssTint *= exp(-stepDist / mat.ssRadius);
            walkOrigin += walkDir * stepDist;
            walkDir = SampleHG(walkDir, mat.ssAnisotropy, seed);
          }
        }
        if (!exited) {
          break;
        }
      } else if (pDiffuse > 1e-5) {
        // Diffuse Reflection bounce (direct NEE already accumulated above)
        vec3 bounceDir = SampleHemisphereCosine2D(facingN, brdfU);
        if (dot(bounceDir, facingGeometricN) <= 0.001) {
          break;
        }
        ray.direction = bounceDir;
        ray.origin = hit.position + (facingGeometricN * (EPSILON * 2.0));
        rayThroughput *= albedo * (wDiffuse / max(1e-4, pDiffuse));
        prevPdfBRDF = max(1e-4, EvalSurfaceMixturePdf(surfNEE, bounceDir));
        lastBounceSpecular = false;
        seenNonSpecular = true;
      } else {
        break;
      }
    }

    float survivalP = clamp(max(rayThroughput.r, max(rayThroughput.g, rayThroughput.b)), 0.05, 1.0);
    if (rand(seed) > survivalP) {
      break;
    }
    rayThroughput = ClampFirefly(rayThroughput * (1.0 / survivalP), 4.0);
  }

  return incomingLight;
}

void main() {
  ivec2 id = ivec2(gl_FragCoord.xy);
  bool reprojectMode = (u_isCameraMoving == 1 && u_temporalReproj == 1 && u_hasPrevFrame == 1);

  vec4 prevAccum = texelFetch(u_prevAccum, id, 0);
  vec4 prevMoments = texelFetch(u_prevMoments, id, 0);
  vec4 prevNorm = texelFetch(u_prevNormal, id, 0);
  vec4 prevAlbedo = texelFetch(u_prevAlbedo, id, 0);

  if (u_globalSampleCount == 0 && !reprojectMode) {
    prevAccum = vec4(0.0);
    prevMoments = vec4(0.0);
    prevNorm = vec4(0.0, 0.0, 0.0, 1e4);
    prevAlbedo = vec4(0.0);
  }

  uint pxHash = Triple32(uint(id.x) ^ Triple32(uint(id.y)));
  uint seed = Triple32(pxHash ^ Triple32(uint(u_globalSampleCount + 1)) ^ Triple32(uint(u_frameID + 1)));

  float N0 = reprojectMode ? 0.0 : prevAccum.a;
  float sampleP = 1.0;

  if (!reprojectMode && u_globalSampleCount > 32) {
    float sumY = prevMoments.r;
    if (sumY < 0.05) {
      sampleP = 1.0;
    } else {
      float mean = sumY / max(1.0, N0);
      float sigma = GetNoise(prevMoments.rg, N0);
      float standardError = sigma / sqrt(max(1.0, N0));
      float noise = standardError / (mean + EPSILON);
      float eta = max(0.001, u_noiseFloor * pow(max(mean, 1e-4), 0.8));
      float R = noise / eta;
      sampleP = clamp(R * R, 0.03, 1.0);
    }
  }

  vec3 newAverageColor = prevAccum.rgb;
  float N = N0;
  vec2 newMoments = prevMoments.rg;
  float latestNoise = prevMoments.a;
  vec3 firstNormal = prevNorm.rgb;
  float firstDepth = prevNorm.a;
  vec3 firstAlbedo = prevAlbedo.rgb;

  if (rand(seed) < sampleP) {
    uint sampleIdx = (u_isCameraMoving == 1)
      ? uint(max(0, u_frameID))
      : uint(max(0, u_globalSampleCount));
    vec2 aaJitter = SampleSobol2D(sampleIdx, pxHash, 0u);
    vec2 dofRnd = SampleSobol2D(sampleIdx, pxHash, 1u);
    vec3 hitN;
    vec3 hitAlb;
    float hitD;
    vec3 primaryPinhole = u_camForward;
    Ray pRay = GetPrimaryRay(id, aaJitter, dofRnd, primaryPinhole);
    vec3 newColor = TraceRay(pRay, pxHash, sampleIdx, seed, hitN, hitAlb, hitD);

    if (!any(isnan(newColor)) && !any(isinf(newColor))) {
      firstNormal = normalize(hitN + 1e-5);
      firstAlbedo = hitAlb;
      firstDepth = hitD;

      if (reprojectMode) {
        bool isSky = firstDepth >= 900.0;
        vec3 worldPos = u_camPos + primaryPinhole * firstDepth;
        vec3 rel = isSky ? primaryPinhole : (worldPos - u_prevCamPos);
        float prevZ = dot(rel, u_prevCamForward);

        vec3 reprojSum = vec3(0.0);
        float reprojW = 0.0;

        if (prevZ > 0.02) {
          float prevX = dot(rel, u_prevCamRight) / prevZ;
          float prevY = dot(rel, u_prevCamUp) / prevZ;
          vec2 prevNDC = vec2(
            prevX / max(1e-4, u_prevPlaneSize.x * 0.5),
            prevY / max(1e-4, u_prevPlaneSize.y * 0.5)
          );
          vec2 prevUV = prevNDC * 0.5 + 0.5;
          if (prevUV.x >= 0.0 && prevUV.x <= 1.0 && prevUV.y >= 0.0 && prevUV.y <= 1.0) {
            ivec2 prevRes = u_resolution;
            vec2 prevF = prevUV * vec2(prevRes) - 0.5;
            ivec2 p0 = ivec2(floor(prevF));
            vec2 frac = clamp(prevF - vec2(p0), 0.0, 1.0);
            float expectedPrevDist = isSky ? 1e4 : length(rel);

            for (int oy = 0; oy <= 1; oy++) {
              float wy = oy == 0 ? (1.0 - frac.y) : frac.y;
              for (int ox = 0; ox <= 1; ox++) {
                float wx = ox == 0 ? (1.0 - frac.x) : frac.x;
                ivec2 tp = clamp(p0 + ivec2(ox, oy), ivec2(0), prevRes - 1);
                vec4 tapC = texelFetch(u_prevAccum, tp, 0);
                if (tapC.a < 0.5 || any(isnan(tapC.rgb)) || any(isinf(tapC.rgb))) continue;
                vec4 tapND = texelFetch(u_prevNormal, tp, 0);

                bool valid = false;
                if (isSky) {
                  valid = tapND.w >= 900.0;
                } else if (tapND.w < 900.0) {
                  float nMatch = dot(firstNormal, tapND.xyz);
                  float dMatch = abs(expectedPrevDist - tapND.w);
                  valid = (nMatch > 0.80) && (dMatch < 0.14 * max(1.0, tapND.w));
                }

                if (valid) {
                  float w = wx * wy;
                  reprojSum += tapC.rgb * w;
                  reprojW += w;
                }
              }
            }
          }
        }

        if (reprojW > 0.05) {
          vec3 histColor = reprojSum / reprojW;
          float alpha = isSky ? 0.35 : 0.24;
          newAverageColor = mix(histColor, newColor, alpha);
        } else {
          newAverageColor = newColor;
        }
        N = 1.0;
        float lum = Luminance(newAverageColor);
        newMoments = vec2(lum, lum * lum);
        latestNoise = 0.0;
      } else {
        N = N0 + 1.0;
        newAverageColor = (prevAccum.rgb * N0 + newColor) / max(1.0, N);

        float lum = Luminance(newColor);
        newMoments.x = prevMoments.x + lum;
        newMoments.y = prevMoments.y + (lum * lum);

        float sigma = GetNoise(newMoments, N);
        float mean = newMoments.x / max(1.0, N);
        latestNoise = (sigma / sqrt(max(1.0, N))) / (mean + EPSILON);
      }
    }
  }

  outAccum = vec4(newAverageColor, N);
  outMoments = vec4(newMoments.x, newMoments.y, sampleP, latestNoise);
  outNormal = vec4(firstNormal, firstDepth);
  outAlbedo = vec4(firstAlbedo, 1.0);
}
`;
}

export const TRACER_FRAGMENT_SHADER = buildTracerFragmentShader(32);

export const NISHITA_BAKE_FRAGMENT_SHADER = `#version 300 es
precision highp float;

const float PI = 3.14159265;

in vec2 v_uv;
out vec4 fragColor;

uniform vec3 u_sunDir;
uniform float u_skyTurbidity;
uniform float u_sunIntensity;

vec2 AtmoRaySphere(vec3 ro, vec3 rd, float rad) {
  float b = dot(ro, rd);
  float c = dot(ro, ro) - rad * rad;
  float d = b * b - c;
  if (d < 0.0) return vec2(1e20, -1e20);
  float s = sqrt(d);
  return vec2(-b - s, -b + s);
}

void main() {
  float phi = (v_uv.x - 0.5) * 2.0 * PI;
  float theta = clamp(v_uv.y, 0.0005, 0.9995) * PI;
  float sinT = sin(theta);
  vec3 direction = vec3(sinT * cos(phi), cos(theta), sinT * sin(phi));

  const float R_EARTH = 6360000.0;
  const float R_ATMO = 6420000.0;
  const float H_R = 7994.0;
  const float H_M = 1200.0;
  vec3 betaR = vec3(5.8e-6, 13.5e-6, 33.1e-6);
  vec3 betaM = vec3(21.0e-6) * (u_skyTurbidity / 2.5);

  vec3 ro = vec3(0.0, R_EARTH + 15.0, 0.0);
  vec3 viewDir = normalize(vec3(direction.x, max(0.002, direction.y), direction.z));
  float tMax = AtmoRaySphere(ro, viewDir, R_ATMO).y;
  float stepLen = tMax / 6.0;

  float odR = 0.0;
  float odM = 0.0;
  vec3 sumR = vec3(0.0);
  vec3 sumM = vec3(0.0);

  for (int i = 0; i < 6; i++) {
    vec3 p = ro + viewDir * ((float(i) + 0.5) * stepLen);
    float h = max(0.0, length(p) - R_EARTH);
    float hr = exp(-h / H_R) * stepLen;
    float hm = exp(-h / H_M) * stepLen;
    odR += hr;
    odM += hm;

    float tSun = AtmoRaySphere(p, u_sunDir, R_ATMO).y;
    float sStep = tSun / 4.0;
    float sOdR = 0.0;
    float sOdM = 0.0;
    for (int j = 0; j < 4; j++) {
      vec3 sp = p + u_sunDir * ((float(j) + 0.5) * sStep);
      float sh = max(0.0, length(sp) - R_EARTH);
      sOdR += exp(-sh / H_R) * sStep;
      sOdM += exp(-sh / H_M) * sStep;
    }
    vec3 tau = betaR * (odR + sOdR) + 1.1 * betaM * (odM + sOdM);
    vec3 atten = exp(-tau);
    sumR += hr * atten;
    sumM += hm * atten;
  }

  float mu = dot(viewDir, u_sunDir);
  float phaseR = (3.0 / (16.0 * PI)) * (1.0 + mu * mu);
  float g = 0.76;
  float phaseM = (3.0 / (8.0 * PI)) * ((1.0 - g * g) * (1.0 + mu * mu)) / ((2.0 + g * g) * pow(max(1e-4, 1.0 + g * g - 2.0 * g * mu), 1.5));
  vec3 skyColor = (sumR * betaR * phaseR + sumM * betaM * phaseM) * (18.0 * u_sunIntensity);

  if (direction.y < 0.0) {
    vec3 groundAlbedo = vec3(0.09, 0.085, 0.08) * clamp(u_sunDir.y * 2.5 + 0.25, 0.04, 1.0);
    skyColor = mix(skyColor, groundAlbedo, smoothstep(0.0, -0.06, direction.y));
  }

  fragColor = vec4(skyColor, 1.0);
}
`;

export const DENOISE_FRAGMENT_SHADER = `#version 300 es
precision highp float;

in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_colorTex;
uniform sampler2D u_normalDepthTex;
uniform sampler2D u_albedoTex;
uniform ivec2 u_resolution;
uniform int u_stepSize;
uniform float u_strength;

const float KERNEL[3] = float[3](0.375, 0.25, 0.0625);

void main() {
  ivec2 centerId = ivec2(gl_FragCoord.xy);
  vec4 c0 = texelFetch(u_colorTex, centerId, 0);
  vec4 nd0 = texelFetch(u_normalDepthTex, centerId, 0);
  vec3 a0 = texelFetch(u_albedoTex, centerId, 0).rgb;

  // On step 1, tame isolated single-pixel HDR fireflies relative to immediate 3x3 ring
  if (u_stepSize == 1 && u_strength > 0.05) {
    float lum0 = max(c0.r, max(c0.g, c0.b));
    float ringMax1 = 0.0;
    for (int oy = -1; oy <= 1; oy++) {
      for (int ox = -1; ox <= 1; ox++) {
        if (ox == 0 && oy == 0) continue;
        ivec2 np = clamp(centerId + ivec2(ox, oy), ivec2(0), u_resolution - 1);
        vec3 nc = texelFetch(u_colorTex, np, 0).rgb;
        ringMax1 = max(ringMax1, max(nc.r, max(nc.g, nc.b)));
      }
    }
    if (lum0 > max(2.0, ringMax1 * 2.4)) {
      c0.rgb *= max(1.0, ringMax1 * 1.45) / lum0;
    }
  }

  vec3 n0 = nd0.xyz;
  float d0 = nd0.w;

  float cPhi = max(0.05, u_strength * 0.65 / float(max(1, u_stepSize)));
  float nPhi = 0.08;
  float dPhi = 0.25 * max(1.0, d0);

  vec3 sum = vec3(0.0);
  float cumW = 0.0;

  for (int dy = -2; dy <= 2; dy++) {
    for (int dx = -2; dx <= 2; dx++) {
      ivec2 p = clamp(centerId + ivec2(dx, dy) * u_stepSize, ivec2(0), u_resolution - 1);
      vec3 c1 = (dx == 0 && dy == 0) ? c0.rgb : texelFetch(u_colorTex, p, 0).rgb;
      vec4 nd1 = texelFetch(u_normalDepthTex, p, 0);
      vec3 a1 = texelFetch(u_albedoTex, p, 0).rgb;

      vec3 cDiff = c0.rgb - c1;
      float wC = exp(-dot(cDiff, cDiff) / (cPhi * cPhi + 1e-5));

      vec3 nDiff = n0 - nd1.xyz;
      float wN = exp(-dot(nDiff, nDiff) / nPhi);

      float dDiff = abs(d0 - nd1.w);
      float wD = exp(-(dDiff * dDiff) / (dPhi * dPhi + 1e-5));

      vec3 aDiff = a0 - a1;
      float wA = exp(-dot(aDiff, aDiff) / 0.08);

      float kW = KERNEL[abs(dx)] * KERNEL[abs(dy)];
      float weight = kW * wC * wN * wD * wA;
      sum += c1 * weight;
      cumW += weight;
    }
  }

  fragColor = vec4(sum / max(cumW, 1e-5), c0.a);
}
`;

export const BLOOM_EXTRACT_FRAGMENT_SHADER = `#version 300 es
precision highp float;

in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_colorTex;
uniform vec2 u_texelSize;
uniform float u_bloomThreshold;
uniform vec2 u_uvScale;
uniform vec2 u_uvMax;

void main() {
  // 3x3 firefly-rejecting downsample: isolated 1px HDR spikes are clamped before bloom blur
  // so they never blossom into 30px soft glowing RGB spots, while genuine lights >=2px pass intact.
  vec2 centerUV = clamp(v_uv * u_uvScale, vec2(0.0), u_uvMax);
  float max1 = 0.0;
  float max2 = 0.0;

  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      vec2 suv = clamp(centerUV + vec2(float(dx), float(dy)) * u_texelSize, vec2(0.0), u_uvMax);
      vec3 s = max(texture(u_colorTex, suv).rgb, vec3(0.0));
      float l = max(s.r, max(s.g, s.b));
      if (l > max1) {
        max2 = max1;
        max1 = l;
      } else if (l > max2) {
        max2 = l;
      }
    }
  }

  float spikeTrigger = max(u_bloomThreshold * 1.15, max2 * 2.1);
  float outlierCap = max(u_bloomThreshold * 0.9, max2 * 1.5);
  vec3 avgColor = vec3(0.0);
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      vec2 suv = clamp(centerUV + vec2(float(dx), float(dy)) * u_texelSize, vec2(0.0), u_uvMax);
      vec3 s = max(texture(u_colorTex, suv).rgb, vec3(0.0));
      float l = max(s.r, max(s.g, s.b));
      if (l > spikeTrigger) {
        s *= outlierCap / max(l, 1e-4);
      }
      avgColor += s;
    }
  }
  vec3 c = avgColor / 9.0;

  float brightness = max(c.r, max(c.g, c.b));
  float knee = u_bloomThreshold * 0.5 + 1e-4;
  float soft = clamp(brightness - u_bloomThreshold + knee, 0.0, 2.0 * knee);
  soft = (soft * soft) / (4.0 * knee);
  float contrib = max(soft, brightness - u_bloomThreshold) / max(brightness, 1e-4);
  vec3 bloom = c * max(0.0, contrib);
  float bloomPeak = max(bloom.r, max(bloom.g, bloom.b));
  if (bloomPeak > 8.0) {
    bloom *= 8.0 / bloomPeak;
  }
  fragColor = vec4(bloom, 1.0);
}
`;

export const BLOOM_BLUR_FRAGMENT_SHADER = `#version 300 es
precision highp float;

in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_tex;
uniform vec2 u_texelStep;
uniform vec2 u_uvScale;
uniform vec2 u_uvMax;

void main() {
  const float weights[5] = float[5](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
  vec2 uv = clamp(v_uv * u_uvScale, vec2(0.0), u_uvMax);
  vec3 result = texture(u_tex, uv).rgb * weights[0];
  for (int i = 1; i < 5; i++) {
    vec2 off = u_texelStep * float(i);
    result += texture(u_tex, clamp(uv + off, vec2(0.0), u_uvMax)).rgb * weights[i];
    result += texture(u_tex, clamp(uv - off, vec2(0.0), u_uvMax)).rgb * weights[i];
  }
  fragColor = vec4(result, 1.0);
}
`;

export const DISPLAY_FRAGMENT_SHADER = `#version 300 es
precision highp float;

in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_colorTex;
uniform sampler2D u_bloomTex;
uniform sampler2D u_momentsTex;
uniform sampler2D u_normalTex;
uniform sampler2D u_albedoTex;
uniform int u_viewType; // 0: Color, 1: Noise, 2: Sample Prob, 3: Normals, 4: Albedo
uniform float u_noiseFloor;

uniform float u_exposure;
uniform int u_toneMapper; // 0: ACES, 1: AgX, 2: Reinhard
uniform int u_bloomEnabled;
uniform float u_bloomIntensity;
uniform float u_contrast;
uniform float u_saturation;
uniform float u_temperature;
uniform float u_vignette;
uniform float u_chromaticAberration;
uniform float u_lensDistortion;
uniform vec2 u_colorUvScale;
uniform vec2 u_colorUvMax;
uniform vec2 u_bloomUvScale;
uniform vec2 u_bloomUvMax;

vec3 ToneMapACES(vec3 x) {
  float a = 2.51;
  float b = 0.03;
  float c = 2.43;
  float d = 0.59;
  float e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 ToneMapAgX(vec3 x) {
  const mat3 agxIn = mat3(
    0.84247906, 0.04232824, 0.04237565,
    0.07843360, 0.87846864, 0.07843360,
    0.07922375, 0.07916613, 0.87914297
  );
  const mat3 agxOut = mat3(
     1.19687900, -0.05289685, -0.05297163,
    -0.09802088,  1.15190313, -0.09804345,
    -0.09902974, -0.09896118,  1.15107367
  );
  vec3 v = max(agxIn * x, vec3(1e-6));
  v = clamp((log2(v) + 12.47393) / 16.5, 0.0, 1.0);
  vec3 v2 = v * v;
  vec3 v4 = v2 * v2;
  vec3 poly = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232;
  return clamp(agxOut * poly, 0.0, 1.0);
}

vec3 ToneMapReinhard(vec3 x) {
  float lum = dot(x, vec3(0.2126, 0.7152, 0.0722));
  float mappedLum = lum / (1.0 + lum);
  return clamp(x * (mappedLum / max(lum, 1e-5)), 0.0, 1.0);
}

vec3 heatmap(float v) {
  float t = clamp(v, 0.0, 1.0);
  vec3 c0 = vec3(0.06, 0.10, 0.25);
  vec3 c1 = vec3(0.10, 0.65, 0.78);
  vec3 c2 = vec3(0.95, 0.85, 0.18);
  vec3 c3 = vec3(0.98, 0.22, 0.12);
  if (t < 0.33) return mix(c0, c1, t / 0.33);
  if (t < 0.66) return mix(c1, c2, (t - 0.33) / 0.33);
  return mix(c2, c3, (t - 0.66) / 0.34);
}

void main() {
  vec2 auxUV = clamp(v_uv * u_colorUvScale, vec2(0.0), u_colorUvMax);
  vec4 moments = texture(u_momentsTex, auxUV);
  vec4 norm = texture(u_normalTex, auxUV);
  vec4 alb = texture(u_albedoTex, auxUV);

  vec3 outputColor = vec3(0.0);

  if (u_viewType == 0) {
    vec2 centered = v_uv * 2.0 - 1.0;
    float r2 = dot(centered, centered);
    vec2 warpedCenter = centered * (1.0 + u_lensDistortion * r2);
    vec2 baseUV = clamp(warpedCenter * 0.5 + 0.5, vec2(0.0), vec2(1.0));

    vec3 hdr;
    if (u_chromaticAberration > 0.001) {
      vec2 caOffset = centered * (u_chromaticAberration * 0.009 * sqrt(max(0.0, r2)));
      vec2 uvR = clamp(clamp(baseUV + caOffset, vec2(0.0), vec2(1.0)) * u_colorUvScale, vec2(0.0), u_colorUvMax);
      vec2 uvG = clamp(baseUV * u_colorUvScale, vec2(0.0), u_colorUvMax);
      vec2 uvB = clamp(clamp(baseUV - caOffset, vec2(0.0), vec2(1.0)) * u_colorUvScale, vec2(0.0), u_colorUvMax);
      float hdrR = max(texture(u_colorTex, uvR).r, 0.0);
      float hdrG = max(texture(u_colorTex, uvG).g, 0.0);
      float hdrB = max(texture(u_colorTex, uvB).b, 0.0);
      hdr = vec3(hdrR, hdrG, hdrB);
    } else {
      hdr = max(texture(u_colorTex, clamp(baseUV * u_colorUvScale, vec2(0.0), u_colorUvMax)).rgb, vec3(0.0));
    }

    if (u_bloomEnabled == 1 && u_bloomIntensity > 0.001) {
      hdr += max(texture(u_bloomTex, clamp(baseUV * u_bloomUvScale, vec2(0.0), u_bloomUvMax)).rgb, vec3(0.0)) * u_bloomIntensity;
    }

    // White balance temperature shift & Exposure EV
    vec3 wb = vec3(
      1.0 + max(0.0, u_temperature) * 0.28 - max(0.0, -u_temperature) * 0.18,
      1.0 + u_temperature * 0.04,
      1.0 + max(0.0, -u_temperature) * 0.32 - max(0.0, u_temperature) * 0.22
    );
    hdr *= wb * exp2(u_exposure);

    vec3 mapped = u_toneMapper == 1 ? ToneMapAgX(hdr) : (u_toneMapper == 2 ? ToneMapReinhard(hdr) : ToneMapACES(hdr));

    // Contrast & Saturation in display-linear space
    mapped = clamp((mapped - 0.18) * u_contrast + 0.18, 0.0, 1.0);
    float luma = dot(mapped, vec3(0.2126, 0.7152, 0.0722));
    mapped = clamp(mix(vec3(luma), mapped, u_saturation), 0.0, 1.0);

    // Optical vignette
    if (u_vignette > 0.001) {
      float vig = 1.0 - u_vignette * smoothstep(0.45, 1.45, length(centered));
      mapped *= clamp(vig, 0.15, 1.0);
    }

    outputColor = pow(mapped, vec3(1.0 / 2.2));
  } else if (u_viewType == 1) {
    float relNoise = moments.a / max(0.005, u_noiseFloor * 4.0);
    outputColor = heatmap(relNoise);
  } else if (u_viewType == 2) {
    outputColor = vec3(moments.b);
  } else if (u_viewType == 3) {
    outputColor = norm.rgb * 0.5 + 0.5;
  } else {
    outputColor = pow(clamp(alb.rgb, 0.0, 1.0), vec3(1.0 / 2.2));
  }

  fragColor = vec4(outputColor, 1.0);
}
`;
