// WGSL Compute & Render Shaders for WebGPU Path Tracer + SVGF Denoiser

export const NISHITA_BAKE_WGSL = /* wgsl */ `
const PI: f32 = 3.14159265;

struct NishitaUniforms {
  sunDirAndTurbidity: vec4<f32>, // xyz: sunDir, w: skyTurbidity
  params: vec4<f32>,             // x: sunIntensity, y: width, z: height, w: 0
};

@group(0) @binding(0) var<uniform> u: NishitaUniforms;
@group(0) @binding(1) var outSky: texture_storage_2d<rgba16float, write>;

fn atmoRaySphere(ro: vec3<f32>, rd: vec3<f32>, rad: f32) -> vec2<f32> {
  let b = dot(ro, rd);
  let c = dot(ro, ro) - rad * rad;
  let d = b * b - c;
  if (d < 0.0) {
    return vec2<f32>(1e20, -1e20);
  }
  let s = sqrt(d);
  return vec2<f32>(-b - s, -b + s);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let width = i32(u.params.y);
  let height = i32(u.params.z);
  let id = vec2<i32>(i32(gid.x), i32(gid.y));
  if (id.x >= width || id.y >= height) {
    return;
  }

  let uv = (vec2<f32>(id) + 0.5) / vec2<f32>(f32(width), f32(height));
  let phi = (uv.x - 0.5) * 2.0 * PI;
  let theta = clamp(uv.y, 0.0005, 0.9995) * PI;
  let sinT = sin(theta);
  let direction = vec3<f32>(sinT * cos(phi), cos(theta), sinT * sin(phi));

  let sunDir = u.sunDirAndTurbidity.xyz;
  let skyTurbidity = u.sunDirAndTurbidity.w;
  let sunIntensity = u.params.x;

  let R_EARTH: f32 = 6360000.0;
  let R_ATMO: f32 = 6420000.0;
  let H_R: f32 = 7994.0;
  let H_M: f32 = 1200.0;
  let betaR = vec3<f32>(5.8e-6, 13.5e-6, 33.1e-6);
  let betaM = vec3<f32>(21.0e-6) * (skyTurbidity / 2.5);

  let ro = vec3<f32>(0.0, R_EARTH + 15.0, 0.0);
  let viewDir = normalize(vec3<f32>(direction.x, max(0.002, direction.y), direction.z));
  let tMax = atmoRaySphere(ro, viewDir, R_ATMO).y;
  let stepLen = tMax / 6.0;

  var odR: f32 = 0.0;
  var odM: f32 = 0.0;
  var sumR = vec3<f32>(0.0);
  var sumM = vec3<f32>(0.0);

  for (var i: i32 = 0; i < 6; i++) {
    let p = ro + viewDir * ((f32(i) + 0.5) * stepLen);
    let h = max(0.0, length(p) - R_EARTH);
    let hr = exp(-h / H_R) * stepLen;
    let hm = exp(-h / H_M) * stepLen;
    odR += hr;
    odM += hm;

    let tSun = atmoRaySphere(p, sunDir, R_ATMO).y;
    let sStep = tSun / 4.0;
    var sOdR: f32 = 0.0;
    var sOdM: f32 = 0.0;
    for (var j: i32 = 0; j < 4; j++) {
      let sp = p + sunDir * ((f32(j) + 0.5) * sStep);
      let sh = max(0.0, length(sp) - R_EARTH);
      sOdR += exp(-sh / H_R) * sStep;
      sOdM += exp(-sh / H_M) * sStep;
    }
    let tau = betaR * (odR + sOdR) + 1.1 * betaM * (odM + sOdM);
    let atten = exp(-tau);
    sumR += hr * atten;
    sumM += hm * atten;
  }

  let mu = dot(viewDir, sunDir);
  let phaseR = (3.0 / (16.0 * PI)) * (1.0 + mu * mu);
  let g: f32 = 0.76;
  let denomM = max(1e-4, 1.0 + g * g - 2.0 * g * mu);
  let phaseM = (3.0 / (8.0 * PI)) * ((1.0 - g * g) * (1.0 + mu * mu)) / ((2.0 + g * g) * pow(denomM, 1.5));
  var skyColor = (sumR * betaR * phaseR + sumM * betaM * phaseM) * (18.0 * sunIntensity);

  if (direction.y < 0.0) {
    let groundAlbedo = vec3<f32>(0.09, 0.085, 0.08) * clamp(sunDir.y * 2.5 + 0.25, 0.04, 1.0);
    skyColor = mix(skyColor, groundAlbedo, smoothstep(0.0, -0.06, direction.y));
  }

  textureStore(outSky, id, vec4<f32>(skyColor, 1.0));
}
`;

const WGSL_COMMON_TYPES = /* wgsl */ `
const PI: f32 = 3.14159265;
const EPSILON: f32 = 0.001;
const SUN_COS_MAX: f32 = 0.9996;
const SUN_OMEGA: f32 = 2.0 * PI * (1.0 - 0.9996);

struct TracerUniforms {
  resAndPlane: vec4<f32>,         // x: width, y: height, z: planeW, w: planeH
  camPosFocus: vec4<f32>,         // xyz: camPos, w: focusDistance
  camFwdAper: vec4<f32>,          // xyz: camForward, w: apertureSize
  camRightAperRot: vec4<f32>,     // xyz: camRight, w: apertureRotation
  camUpAmbientIor: vec4<f32>,     // xyz: camUp, w: ambientIOR
  envParams: vec4<f32>,           // x: noiseFloor, y: envIntensity, z: hdriRotation, w: skyTurbidity
  sunDirIntensity: vec4<f32>,     // xyz: sunDir, w: sunIntensity
  lightFogA: vec4<f32>,           // x: totalLightArea, y: totalLightFlux, z: causticIntensity, w: fogDensity
  fogColorRadius: vec4<f32>,      // xyz: fogColor, w: fogRadius
  fogParamsB: vec4<f32>,          // x: fogHeightFalloff, y: fogAnisotropy, z: 0, w: 0
  prevCamPosFlag: vec4<f32>,      // xyz: prevCamPos, w: hasPrevFrame
  prevCamFwdPlaneX: vec4<f32>,    // xyz: prevCamForward, w: prevPlaneW
  prevCamRightPlaneY: vec4<f32>,  // xyz: prevCamRight, w: prevPlaneH
  prevCamUpPad: vec4<f32>,        // xyz: prevCamUp, w: 0
  ints0: vec4<i32>,               // x: frameID, y: globalSampleCount, z: bounces, w: raysPerPixel
  ints1: vec4<i32>,               // x: apertureBlades, y: envPreset, z: hasCustomHdri, w: enableNEE
  ints2: vec4<i32>,               // x: totalLightCount, y: glassCausticsEnabled, z: temporalReproj, w: isCameraMoving
  ints3: vec4<i32>,               // x: fogEnabled, y: vertexCount, z: 0, w: 0
  ints4: vec4<i32>,               // x: enableReSTIR, y: matVec4Count, z: isFinalSpatial, w: 0
};

struct RestirGBufPixel {
  posAndSampleP: vec4<f32>,     // xyz: hitPos (or pinholeDir if !isReSTIRSurface), w: sampleP
  indirectAndFlags: vec4<f32>,  // xyz: indirect + emission + sky/fog, w: bitcast<f32>(flagsUint)
  shadeNAndGeomN: vec4<u32>,    // packed f16x2 (or raw bitcast normal + pad for !isReSTIRSurface)
  vAndTan: vec4<u32>,           // packed f16x2 (V, Taniso, coat) or bitcast pinholeDir
  diffAndSpec: vec4<u32>,       // packed f16x2 (diffColor, diffPdfWeight, specColor, specPdfWeight)
  f0AndSheen: vec4<u32>,        // packed f16x2 (F0, specWeight, sheenColor, sheenPdfWeight) or x: bitcast firstDepth
  extraWeights: vec4<u32>,      // packed f16x2 (sheen, sheenRough, coatPdf, retro, retroPdf, irid, iridThick*1e-3, iridIOR)
};

struct Reservoir {
  posOrDirKind: vec4<f32>,      // xyz: lightPos (kind=1) or L (kind=2), w: kind (0=empty, 1=area, 2=env)
  normalSrcPdf: vec4<f32>,      // xyz: lightN (kind=1), w: srcPdf (pdfArea or pdfSA)
  emitFocus: vec4<f32>,         // rgb: baseEmit or envRad, w: focusPower
  stats: vec4<f32>,             // x: wSum, y: M, z: W, w: targetPdf
};

struct Ray {
  origin: vec3<f32>,
  direction: vec3<f32>,
};

struct Triangle {
  vertexIndices: vec3<i32>,
  materialID: i32,
  needsBackface: i32,
  primType: i32,
  isTransmissive: i32,
};

struct RayHit {
  position: vec3<f32>,
  barycentrics: vec3<f32>,
  tri: Triangle,
};

struct AABB {
  minB: vec3<f32>,
  maxB: vec3<f32>,
};

struct BVHNode {
  bounds: AABB,
  leftChild: i32,
  triangleCount: i32,
};

struct RTMaterial {
  albedo: vec3<f32>,
  emissionIntensity: f32,
  roughness: f32,
  metallic: f32,
  IOR: f32,
  transmission: f32,
  dispersion: f32,
  clearcoat: f32,
  coatRoughness: f32,
  focusPower: f32,
  tiling: vec2<f32>,
  albedoMapID: i32,
  normalMapID: i32,
  roughnessMapID: i32,
  metallicMapID: i32,
  subsurface: f32,
  ssRadius: vec3<f32>,
  ssAnisotropy: f32,
  iridescence: f32,
  iridescenceThickness: f32,
  iridescenceIOR: f32,
  sheen: f32,
  sheenColor: vec3<f32>,
  sheenRoughness: f32,
  anisotropy: f32,
  anisotropyRotation: f32,
  translucency: f32,
  retroreflection: f32,
  flakeAmount: f32,
  flakeScale: f32,
  flakeColor: vec3<f32>,
  flakeIrregularity: f32,
  flakeNormalStrength: f32,
  procType: i32,
  procScale: f32,
  procSeed: f32,
  procBump: f32,
  procRoughMod: f32,
  procDensity: f32,
  procSize: f32,
  procIrregularity: f32,
  procColor2: vec3<f32>,
  invRot0: vec3<f32>,
  invRot1: vec3<f32>,
  invRot2: vec3<f32>,
  objPos: vec3<f32>,
};

struct NEEInfo {
  isSurface: bool,
  pos: vec3<f32>,
  shadeN: vec3<f32>,
  geomN: vec3<f32>,
  V: vec3<f32>,
  T: vec3<f32>,
  B: vec3<f32>,
  diffColor: vec3<f32>,
  diffPdfWeight: f32,
  F0: vec3<f32>,
  specColor: vec3<f32>,
  specWeight: f32,
  specPdfWeight: f32,
  roughness: f32,
  anisotropy: f32,
  iridescence: f32,
  iridescenceThickness: f32,
  iridescenceIOR: f32,
  coatWeight: f32,
  coatRoughness: f32,
  coatPdfWeight: f32,
  sheen: f32,
  sheenColor: vec3<f32>,
  sheenRoughness: f32,
  sheenPdfWeight: f32,
  retroreflection: f32,
  retroPdfWeight: f32,
  gAniso: f32,
};

struct FlakeResult {
  cov: f32,
  normal: vec3<f32>,
  rough: f32,
  tint: f32,
};

struct PrimEvalResult {
  geomN: vec3<f32>,
  uv: vec2<f32>,
  tanT: vec3<f32>,
  tanB: vec3<f32>,
};

struct PrimLightResult {
  lightPos: vec3<f32>,
  lightN: vec3<f32>,
};

struct ProcPatternResult {
  factor: f32,
  height: f32,
};

struct TraceResult {
  color: vec3<f32>,
  firstHitNormal: vec3<f32>,
  firstHitAlbedo: vec3<f32>,
  firstHitRoughness: f32,
  firstHitDepth: f32,
  hasReSTIRSurface: bool,
  surfNEE: NEEInfo,
};

fn packRestirGBuf(
  info: NEEInfo,
  indirectLight: vec3<f32>,
  sampleP: f32,
  flagsUint: u32,
  firstNormal: vec3<f32>,
  firstDepth: f32,
  pinholeDir: vec3<f32>
) -> RestirGBufPixel {
  var g: RestirGBufPixel;
  g.indirectAndFlags = vec4<f32>(indirectLight, bitcast<f32>(flagsUint));
  if ((flagsUint & 1u) != 0u) {
    g.posAndSampleP = vec4<f32>(info.pos, sampleP);
    g.shadeNAndGeomN = vec4<u32>(
      pack2x16float(info.shadeN.xy),
      pack2x16float(vec2<f32>(info.shadeN.z, info.geomN.x)),
      pack2x16float(info.geomN.yz),
      pack2x16float(vec2<f32>(info.roughness, info.anisotropy))
    );
    g.vAndTan = vec4<u32>(
      pack2x16float(info.V.xy),
      pack2x16float(vec2<f32>(info.V.z, info.T.x)),
      pack2x16float(info.T.yz),
      pack2x16float(vec2<f32>(info.coatWeight, info.coatRoughness))
    );
    g.diffAndSpec = vec4<u32>(
      pack2x16float(info.diffColor.rg),
      pack2x16float(vec2<f32>(info.diffColor.b, info.diffPdfWeight)),
      pack2x16float(info.specColor.rg),
      pack2x16float(vec2<f32>(info.specColor.b, info.specPdfWeight))
    );
    g.f0AndSheen = vec4<u32>(
      pack2x16float(info.F0.rg),
      pack2x16float(vec2<f32>(info.F0.b, info.specWeight)),
      pack2x16float(info.sheenColor.rg),
      pack2x16float(vec2<f32>(info.sheenColor.b, info.sheenPdfWeight))
    );
    g.extraWeights = vec4<u32>(
      pack2x16float(vec2<f32>(info.sheen, info.sheenRoughness)),
      pack2x16float(vec2<f32>(info.coatPdfWeight, info.retroreflection)),
      pack2x16float(vec2<f32>(info.retroPdfWeight, info.iridescence)),
      pack2x16float(vec2<f32>(info.iridescenceThickness * 0.001, info.iridescenceIOR))
    );
  } else {
    g.posAndSampleP = vec4<f32>(pinholeDir, sampleP);
    g.shadeNAndGeomN = vec4<u32>(
      bitcast<u32>(firstNormal.x),
      bitcast<u32>(firstNormal.y),
      bitcast<u32>(firstNormal.z),
      0u
    );
    g.vAndTan = vec4<u32>(0u);
    g.diffAndSpec = vec4<u32>(0u);
    g.f0AndSheen = vec4<u32>(bitcast<u32>(firstDepth), 0u, 0u, 0u);
    g.extraWeights = vec4<u32>(0u);
  }
  return g;
}

fn unpackRestirGBuf(g: RestirGBufPixel) -> NEEInfo {
  var info: NEEInfo;
  info.isSurface = true;
  info.pos = g.posAndSampleP.xyz;

  let sn0 = unpack2x16float(g.shadeNAndGeomN.x);
  let sn1 = unpack2x16float(g.shadeNAndGeomN.y);
  let gn1 = unpack2x16float(g.shadeNAndGeomN.z);
  let ra = unpack2x16float(g.shadeNAndGeomN.w);
  let rawSN = vec3<f32>(sn0.x, sn0.y, sn1.x);
  let rawGN = vec3<f32>(sn1.y, gn1.x, gn1.y);
  info.shadeN = select(vec3<f32>(0.0, 1.0, 0.0), normalize(rawSN), length(rawSN) > 1e-6);
  info.geomN = select(info.shadeN, normalize(rawGN), length(rawGN) > 1e-6);
  info.roughness = ra.x;
  info.anisotropy = ra.y;

  let vt0 = unpack2x16float(g.vAndTan.x);
  let vt1 = unpack2x16float(g.vAndTan.y);
  let vt2 = unpack2x16float(g.vAndTan.z);
  let cc = unpack2x16float(g.vAndTan.w);
  let rawV = vec3<f32>(vt0.x, vt0.y, vt1.x);
  let rawT = vec3<f32>(vt1.y, vt2.x, vt2.y);
  info.V = select(info.shadeN, normalize(rawV), length(rawV) > 1e-6);
  let orthoT = rawT - dot(rawT, info.shadeN) * info.shadeN;
  let fallbackT = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(info.shadeN.y) < 0.99);
  info.T = select(normalize(cross(fallbackT, info.shadeN)), normalize(orthoT), length(orthoT) > 1e-5);
  info.B = normalize(cross(info.shadeN, info.T));
  info.coatWeight = cc.x;
  info.coatRoughness = cc.y;

  let ds0 = unpack2x16float(g.diffAndSpec.x);
  let ds1 = unpack2x16float(g.diffAndSpec.y);
  let ds2 = unpack2x16float(g.diffAndSpec.z);
  let ds3 = unpack2x16float(g.diffAndSpec.w);
  info.diffColor = vec3<f32>(ds0.x, ds0.y, ds1.x);
  info.diffPdfWeight = ds1.y;
  info.specColor = vec3<f32>(ds2.x, ds2.y, ds3.x);
  info.specPdfWeight = ds3.y;

  let fs0 = unpack2x16float(g.f0AndSheen.x);
  let fs1 = unpack2x16float(g.f0AndSheen.y);
  let fs2 = unpack2x16float(g.f0AndSheen.z);
  let fs3 = unpack2x16float(g.f0AndSheen.w);
  info.F0 = vec3<f32>(fs0.x, fs0.y, fs1.x);
  info.specWeight = fs1.y;
  info.sheenColor = vec3<f32>(fs2.x, fs2.y, fs3.x);
  info.sheenPdfWeight = fs3.y;

  let ew0 = unpack2x16float(g.extraWeights.x);
  let ew1 = unpack2x16float(g.extraWeights.y);
  let ew2 = unpack2x16float(g.extraWeights.z);
  let ew3 = unpack2x16float(g.extraWeights.w);
  info.sheen = ew0.x;
  info.sheenRoughness = ew0.y;
  info.coatPdfWeight = ew1.x;
  info.retroreflection = ew1.y;
  info.retroPdfWeight = ew2.x;
  info.iridescence = ew2.y;
  info.iridescenceThickness = ew3.x * 1000.0;
  info.iridescenceIOR = ew3.y;
  info.gAniso = 0.0;
  return info;
}
`;

const WGSL_COMMON_FETCH_AND_NEE = /* wgsl */ `
fn fetchVertex(idx: i32) -> vec3<f32> {
  return vertNormals[idx].xyz;
}

fn fetchNormal(idx: i32) -> vec3<f32> {
  return vertNormals[u.ints3.y + idx].xyz;
}

fn fetchLight(idx: i32) -> vec4<f32> {
  return matLights[u.ints4.y + idx];
}

fn fetchTriangle(idx: i32) -> Triangle {
  let data = triangles[idx];
  var t: Triangle;
  t.vertexIndices = data.xyz;
  t.materialID = data.w & 0xFFFF;
  t.needsBackface = (data.w >> 16u) & 1;
  t.primType = (data.w >> 17u) & 7;
  t.isTransmissive = (data.w >> 20u) & 1;
  return t;
}

fn fetchMaterial(matID: i32) -> RTMaterial {
  let base = matID * 16;
  let t0 = matLights[base + 0];
  let t1 = matLights[base + 1];
  let t2 = matLights[base + 2];
  let t3 = matLights[base + 3];
  let matFlags = i32(round(t1.w));

  var m: RTMaterial;
  m.albedo = t0.rgb;
  m.emissionIntensity = t0.w;
  m.roughness = t1.x;
  m.metallic = t1.y;
  m.IOR = t1.z;
  m.transmission = f32(matFlags & 1);
  m.dispersion = t2.x;
  m.clearcoat = t2.y;
  m.coatRoughness = t2.z;
  m.focusPower = t2.w;
  m.tiling = t3.xy;
  m.albedoMapID = i32(round(t3.z));
  m.normalMapID = i32(round(t3.w));

  m.subsurface = 0.0;
  m.ssRadius = vec3<f32>(0.05);
  m.ssAnisotropy = 0.0;
  m.iridescence = 0.0;
  m.iridescenceThickness = 400.0;
  m.iridescenceIOR = 1.38;
  m.sheen = 0.0;
  m.sheenColor = vec3<f32>(1.0);
  m.sheenRoughness = 0.5;
  m.anisotropy = 0.0;
  m.anisotropyRotation = 0.0;
  m.translucency = 0.0;
  m.retroreflection = 0.0;
  m.flakeAmount = 0.0;
  m.flakeScale = 40.0;
  m.flakeColor = vec3<f32>(0.8);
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
  m.procColor2 = vec3<f32>(0.0);
  m.metallicMapID = -1;
  m.invRot0 = vec3<f32>(1.0, 0.0, 0.0);
  m.invRot1 = vec3<f32>(0.0, 1.0, 0.0);
  m.invRot2 = vec3<f32>(0.0, 0.0, 1.0);
  m.objPos = vec3<f32>(0.0);

  if ((matFlags & 2) != 0) {
    let t4 = matLights[base + 4];
    m.subsurface = t4.x;
    m.ssRadius = t4.yzw;
  }
  if ((matFlags & 6) != 0) {
    let t5 = matLights[base + 5];
    m.ssAnisotropy = t5.x;
    m.iridescence = t5.y;
    m.iridescenceThickness = t5.z;
    m.iridescenceIOR = t5.w;
  }
  if ((matFlags & 8) != 0) {
    let t6 = matLights[base + 6];
    m.sheen = t6.x;
    m.sheenColor = t6.yzw;
  }
  if ((matFlags & 24) != 0) {
    let t7 = matLights[base + 7];
    m.sheenRoughness = t7.x;
    m.anisotropy = t7.y;
    m.anisotropyRotation = t7.z;
    m.translucency = t7.w;
  }
  if ((matFlags & 32) != 0) {
    let t8 = matLights[base + 8];
    m.retroreflection = t8.x;
    m.flakeAmount = t8.y;
    m.flakeScale = t8.z;
    m.roughnessMapID = i32(round(t8.w));
  }
  if ((matFlags & 64) != 0) {
    let t9 = matLights[base + 9];
    let t10 = matLights[base + 10];
    m.procType = i32(round(t9.x));
    m.procScale = t9.y;
    m.procBump = t9.z;
    m.procRoughMod = t9.w;
    m.procColor2 = t10.rgb;
    m.metallicMapID = i32(round(t10.w));
  }
  if (m.procType > 0 || m.flakeAmount > 0.001) {
    let t11 = matLights[base + 11];
    let t12 = matLights[base + 12];
    let t13 = matLights[base + 13];
    m.invRot0 = t11.xyz;
    m.invRot1 = t12.xyz;
    m.invRot2 = t13.xyz;
    m.objPos = vec3<f32>(t11.w, t12.w, t13.w);
  }
  if (m.procType > 0) {
    let t15p = matLights[base + 15];
    m.procSeed = clamp(t15p.y, 0.0, 100.0);
    m.procDensity = clamp(t15p.z, 0.0, 1.0);
    let packedVal = max(0.0, t15p.w);
    let qSizeInt = floor(packedVal);
    m.procSize = clamp(qSizeInt * 0.001, 0.0, 1.0);
    m.procIrregularity = clamp((packedVal - qSizeInt - 0.002) / 0.994, 0.0, 1.0);
  }
  if (m.flakeAmount > 0.001) {
    let t14 = matLights[base + 14];
    let t15 = matLights[base + 15];
    m.flakeColor = t14.rgb;
    m.flakeIrregularity = clamp(t14.w, 0.0, 1.0);
    m.flakeNormalStrength = clamp(t15.x, 0.0, 2.0);
  }
  return m;
}

fn fetchNode(nodeIdx: i32) -> BVHNode {
  let base = nodeIdx * 2;
  let t0 = nodes[base + 0];
  let t1 = nodes[base + 1];
  var n: BVHNode;
  n.bounds.minB = t0.xyz;
  n.leftChild = i32(round(t0.w));
  n.bounds.maxB = t1.xyz;
  n.triangleCount = i32(round(t1.w));
  return n;
}

fn uintToFloat(v: u32) -> f32 {
  return f32(v >> 8u) * (1.0 / 16777216.0);
}

fn triple32(xIn: u32) -> u32 {
  var x = xIn;
  x ^= x >> 17u;
  x *= 0xed5ad4bbu;
  x ^= x >> 11u;
  x *= 0xac4c1b51u;
  x ^= x >> 15u;
  x *= 0x31848babu;
  x ^= x >> 14u;
  return x;
}

fn rand(state: ptr<function, u32>) -> f32 {
  *state = *state * 747796405u + 2891336453u;
  let s = *state;
  let word = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return uintToFloat((word >> 22u) ^ word);
}

fn laineKarrasPermutation(xIn: u32, seed: u32) -> u32 {
  var x = xIn + seed;
  x ^= x * 0x6c50b47cu;
  x ^= x * 0xb82f1e52u;
  x ^= x * 0xc7afe638u;
  x ^= x * 0x8d22f6e6u;
  return x;
}

fn owenScramble(p: u32, seed: u32) -> u32 {
  return reverseBits(laineKarrasPermutation(reverseBits(p), seed));
}

fn sobolDim1(indexIn: u32) -> u32 {
  var r: u32 = 0u;
  var index = indexIn;
  var v: u32 = 0x80000000u;
  while (index != 0u) {
    if ((index & 1u) != 0u) {
      r ^= v;
    }
    index >>= 1u;
    v ^= v >> 1u;
  }
  return r;
}

fn sampleSobol1D(sampleIdx: u32, pixelSeed: u32, dimId: u32) -> f32 {
  let dimSeed = triple32(pixelSeed ^ (dimId * 0x9e3779b9u));
  let idx = owenScramble(sampleIdx, dimSeed);
  return uintToFloat(owenScramble(reverseBits(idx), triple32(dimSeed ^ 0x85ebca6bu)));
}

fn sampleSobol2D(sampleIdx: u32, pixelSeed: u32, pairId: u32) -> vec2<f32> {
  let baseSeed = triple32(pixelSeed ^ (pairId * 0x9e3779b9u));
  let idx = owenScramble(sampleIdx, baseSeed);
  let d0 = owenScramble(reverseBits(idx), triple32(baseSeed ^ 0x85ebca6bu));
  let d1 = owenScramble(sobolDim1(idx), triple32(baseSeed ^ 0xc2b2ae35u));
  return vec2<f32>(uintToFloat(d0), uintToFloat(d1));
}

fn wavelengthToVector(wavelength: f32) -> vec3<f32> {
  let sigma: f32 = 75.0;
  let boost: f32 = 2.15;
  let invSigmaSq2 = -0.5 / (sigma * sigma);
  let dr = wavelength - 620.0;
  let dg = wavelength - 540.0;
  let db = wavelength - 460.0;
  return vec3<f32>(
    exp(dr * dr * invSigmaSq2),
    exp(dg * dg * invSigmaSq2),
    exp(db * db * invSigmaSq2)
  ) * boost;
}

fn luminance(color: vec3<f32>) -> f32 {
  return dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn getNoise(moments: vec2<f32>, N: f32) -> f32 {
  let mean = moments.x / max(1.0, N);
  let meanOfSq = moments.y / max(1.0, N);
  let variance = abs(meanOfSq - (mean * mean));
  return sqrt(variance);
}

fn sampleHemisphereCosine2D(normal: vec3<f32>, rnd: vec2<f32>) -> vec3<f32> {
  let r = sqrt(rnd.x);
  let phi = 2.0 * PI * rnd.y;
  let x = r * cos(phi);
  let y = r * sin(phi);
  let z = sqrt(max(0.0, 1.0 - rnd.x));

  let helper = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(normal.x) > 0.99);
  let tangent = normalize(cross(normal, helper));
  let bitangent = cross(normal, tangent);
  return normalize(x * tangent + y * bitangent + z * normal);
}

fn sampleHemisphereCosine(normal: vec3<f32>, seed: ptr<function, u32>) -> vec3<f32> {
  let r0 = rand(seed);
  let r1 = rand(seed);
  return sampleHemisphereCosine2D(normal, vec2<f32>(r0, r1));
}

fn smithG1GGX(NdotW: f32, a: f32) -> f32 {
  let a2 = a * a;
  let c = max(1e-4, NdotW);
  return (2.0 * c) / max(1e-4, c + sqrt(a2 + (1.0 - a2) * c * c));
}

fn sampleGGX2D(roughness: f32, N: vec3<f32>, rnd: vec2<f32>) -> vec3<f32> {
  let a = max(0.002, roughness * roughness);
  let phi = 2.0 * PI * rnd.x;
  let cosTheta = sqrt((1.0 - rnd.y) / (1.0 + (a * a - 1.0) * rnd.y));
  let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
  let H = vec3<f32>(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);

  let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(N.z) < 0.999);
  let tangent = normalize(cross(up, N));
  let bitangent = cross(N, tangent);
  return normalize(tangent * H.x + bitangent * H.y + N * H.z);
}

fn sampleGGXAnisoVNDF2D(
  roughness: f32,
  anisotropy: f32,
  T: vec3<f32>,
  B: vec3<f32>,
  N: vec3<f32>,
  V: vec3<f32>,
  rnd: vec2<f32>
) -> vec3<f32> {
  let aspect = sqrt(1.0 - 0.9 * clamp(anisotropy, 0.0, 0.98));
  let r2 = max(0.002, roughness * roughness);
  let ax = max(0.002, r2 / aspect);
  let ay = max(0.002, r2 * aspect);

  let Vlocal = normalize(vec3<f32>(dot(V, T), dot(V, B), max(0.02, dot(V, N))));
  let Vh = normalize(vec3<f32>(ax * Vlocal.x, ay * Vlocal.y, Vlocal.z));
  let lensq = Vh.x * Vh.x + Vh.y * Vh.y;
  let T1 = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(-Vh.y, Vh.x, 0.0) / sqrt(lensq), lensq > 1e-7);
  let T2 = cross(Vh, T1);

  let r = sqrt(rnd.x);
  let phi = 2.0 * PI * rnd.y;
  let t1 = r * cos(phi);
  var t2 = r * sin(phi);
  let s = 0.5 * (1.0 + Vh.z);
  t2 = (1.0 - s) * sqrt(max(0.0, 1.0 - t1 * t1)) + s * t2;
  let Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;
  let Hlocal = normalize(vec3<f32>(ax * Nh.x, ay * Nh.y, max(1e-4, Nh.z)));
  return normalize(T * Hlocal.x + B * Hlocal.y + N * Hlocal.z);
}

fn evalCharlieSheen(sheenRoughness: f32, NdotH: f32) -> f32 {
  let alpha = clamp(sheenRoughness, 0.05, 1.0);
  let invAlpha = 1.0 / alpha;
  let cos2h = NdotH * NdotH;
  let sin2h = max(1.0 - cos2h, 0.0078125);
  return (2.0 + invAlpha) * pow(sin2h, invAlpha * 0.5) / (2.0 * PI);
}

fn hash33(pIn: vec3<f32>) -> vec3<f32> {
  var p = fract(pIn * vec3<f32>(0.1031, 0.1030, 0.0973));
  p += vec3<f32>(dot(p, p.yxz + vec3<f32>(33.33)));
  return fract((p.xxy + p.yxx) * p.zyx);
}

fn evalFlakeOctave(
  pos: vec3<f32>,
  density: f32,
  irregularity: f32,
  normalStrength: f32,
  maxTilt: f32,
  T: vec3<f32>,
  B: vec3<f32>,
  facingN: vec3<f32>
) -> FlakeResult {
  var res: FlakeResult;
  res.cov = 0.0;
  res.normal = facingN;
  res.rough = 0.08;
  res.tint = 0.5;

  let irreg = clamp(irregularity, 0.0, 1.0);
  let nStr = clamp(normalStrength, 0.0, 2.0);

  let wp = pos + irreg * (
    0.24 * sin(pos.yzx * 1.73 + vec3<f32>(0.5, 1.9, 3.1))
    + 0.13 * cos(pos.zxy * 3.17 + vec3<f32>(2.2, 0.7, 4.4))
  );

  let baseCell = floor(wp);
  let fracP = wp - baseCell;

  var d1Sq: f32 = 100.0;
  var d2Sq: f32 = 100.0;
  var bestCell = baseCell;
  var bestDelta = vec3<f32>(0.0);

  for (var z: i32 = -1; z <= 1; z++) {
    for (var y: i32 = -1; y <= 1; y++) {
      for (var x: i32 = -1; x <= 1; x++) {
        let offset = vec3<f32>(f32(x), f32(y), f32(z));
        let cellId = baseCell + offset;
        let jitter = hash33(cellId);
        let featurePos = offset + mix(vec3<f32>(0.5), mix(vec3<f32>(0.12), vec3<f32>(0.88), jitter), irreg);
        let delta = fracP - featurePos;
        let distSq = dot(delta, delta);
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

  let h1 = hash33(bestCell + vec3<f32>(7.13, 19.47, 3.89));
  let h2 = hash33(bestCell + vec3<f32>(43.21, 11.73, 29.57));

  let presenceProb = mix(1.0, clamp(density * 0.96, 0.0, 0.96), smoothstep(0.0, 0.35, irreg));
  if (h1.x > presenceProb) {
    return res;
  }

  let d1 = sqrt(max(1e-8, d1Sq));
  let d2 = sqrt(max(d1Sq, d2Sq));
  let edgeGap = d2 - d1;

  let shardAxis = normalize(h2 * 2.0 - vec3<f32>(1.0) + vec3<f32>(1e-4, 0.0, 0.0));
  let dir = bestDelta / max(1e-4, d1);
  let elong = mix(1.0, 0.74 + 0.52 * abs(dot(dir, shardAxis)), irreg);
  let chipWarp = irreg * 0.065 * sin(dot(bestDelta, shardAxis) * 21.0 + h1.y * 6.28318);
  let shapedDist = d1 * elong + chipWarp;

  let regularRadius = mix(0.14, 0.42, density);
  let irregularRadius = mix(0.19, 0.48, h1.y * h1.y * 0.55 + h1.y * 0.45) * mix(0.75, 1.12, density);
  let targetRadius = mix(regularRadius, irregularRadius, irreg);
  let radialMask = 1.0 - smoothstep(targetRadius * 0.72, targetRadius, shapedDist);
  let borderMask = mix(1.0, smoothstep(0.025, 0.11, edgeGap), irreg);
  let cov = radialMask * borderMask;

  if (cov <= 0.005) {
    return res;
  }

  let edgeNorm = smoothstep(targetRadius * 0.48, targetRadius, shapedDist);
  let rimTangent = vec2<f32>(dot(dir, T), dot(dir, B));
  let tiltMag = pow(max(h1.z, 1e-6), 1.55) * maxTilt * mix(0.10, 1.0, irreg);
  let azim = h2.x * 2.0 * PI;
  let facetTilt = vec2<f32>(cos(azim), sin(azim)) * tiltMag;
  var slope2D = (facetTilt + rimTangent * (0.36 * edgeNorm)) * nStr;
  let slopeLen = length(slope2D);
  if (slopeLen > 1.35) {
    slope2D *= (1.35 / slopeLen);
  }
  let tiltedN = normalize(facingN + T * slope2D.x + B * slope2D.y);

  res.cov = cov;
  res.normal = normalize(mix(facingN, tiltedN, cov));
  res.rough = mix(0.032, 0.135, mix(0.25, h2.y, irreg));
  res.tint = mix(0.5, h2.z, irreg);
  return res;
}

fn evalMetallicFlakes(
  localPos: vec3<f32>,
  flakeAmount: f32,
  flakeScale: f32,
  flakeIrregularity: f32,
  flakeNormalStrength: f32,
  facingN: vec3<f32>,
  facingGeomN: vec3<f32>
) -> FlakeResult {
  var outRes: FlakeResult;
  outRes.cov = 0.0;
  outRes.normal = facingN;
  outRes.rough = 0.08;
  outRes.tint = 0.5;

  let helper = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(facingN.y) < 0.99);
  let T = normalize(cross(helper, facingN));
  let B = cross(facingN, T);

  let irreg = clamp(flakeIrregularity, 0.0, 1.0);
  let baseFreq = max(10.0, flakeScale) * 2.75;
  let fineFreq = baseFreq * 2.35;

  let r1 = evalFlakeOctave(
    localPos * baseFreq,
    flakeAmount,
    irreg,
    flakeNormalStrength,
    0.29,
    T,
    B,
    facingN
  );

  let r2 = evalFlakeOctave(
    localPos * fineFreq + vec3<f32>(13.7, -9.4, 6.2),
    clamp(flakeAmount * 0.92, 0.0, 1.0),
    irreg,
    flakeNormalStrength,
    0.21,
    T,
    B,
    facingN
  );

  let fineWeight = r2.cov * (1.0 - r1.cov * 0.72) * smoothstep(0.0, 0.35, irreg);
  outRes.cov = clamp(r1.cov + fineWeight * 0.85, 0.0, 1.0);

  if (outRes.cov <= 0.001) {
    return outRes;
  }

  let w1 = r1.cov;
  let w2 = fineWeight;
  let wSum = max(1e-5, w1 + w2);
  var blendedN = normalize(r1.normal * w1 + r2.normal * w2);
  if (dot(blendedN, facingGeomN) < 0.06) {
    blendedN = normalize(mix(blendedN, facingGeomN, 0.55));
  }
  outRes.normal = blendedN;
  outRes.rough = (r1.rough * w1 + r2.rough * w2) / wSum;
  outRes.tint = (r1.tint * w1 + r2.tint * w2) / wSum;
  return outRes;
}

fn phaseHG(cosTheta: f32, g: f32) -> f32 {
  let g2 = g * g;
  let denom = max(0.001, 1.0 + g2 - 2.0 * g * cosTheta);
  return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

fn sampleHG(dir: vec3<f32>, g: f32, seed: ptr<function, u32>) -> vec3<f32> {
  let r1 = rand(seed);
  let r2 = rand(seed);
  var cosTheta: f32;
  if (abs(g) < 1e-3) {
    cosTheta = 1.0 - 2.0 * r1;
  } else {
    let sqrTerm = (1.0 - g * g) / (1.0 - g + 2.0 * g * r1);
    cosTheta = (1.0 + g * g - sqrTerm * sqrTerm) / (2.0 * g);
  }
  let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
  let phi = 2.0 * PI * r2;

  let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(dir.z) < 0.999);
  let tangent = normalize(cross(up, dir));
  let bitangent = cross(dir, tangent);
  return normalize(
    tangent * (sinTheta * cos(phi)) +
    bitangent * (sinTheta * sin(phi)) +
    dir * cosTheta
  );
}

fn sampleUnitDisk2D(rnd: vec2<f32>) -> vec2<f32> {
  let r = sqrt(rnd.x);
  let theta = 2.0 * PI * rnd.y;
  return vec2<f32>(r * cos(theta), r * sin(theta));
}

fn sampleApertureDisk2D(rnd: vec2<f32>) -> vec2<f32> {
  let blades = u.ints1.x;
  if (blades < 3) {
    return sampleUnitDisk2D(rnd);
  }
  let n = f32(blades);
  let sectorAngle = (2.0 * PI) / n;
  let sectorScaled = rnd.x * n;
  let k = floor(sectorScaled);
  var u1 = fract(sectorScaled);
  var u2 = rnd.y;
  if (u1 + u2 > 1.0) {
    u1 = 1.0 - u1;
    u2 = 1.0 - u2;
  }
  let a0 = u.camRightAperRot.w + k * sectorAngle;
  let a1 = a0 + sectorAngle;
  return u1 * vec2<f32>(cos(a0), sin(a0)) + u2 * vec2<f32>(cos(a1), sin(a1));
}

fn sampleTrianglePoint2D(v0: vec3<f32>, v1: vec3<f32>, v2: vec3<f32>, rnd: vec2<f32>) -> vec3<f32> {
  let sqrtR1 = sqrt(rnd.x);
  let bu = 1.0 - sqrtR1;
  let bv = sqrtR1 * (1.0 - rnd.y);
  let bw = sqrtR1 * rnd.y;
  return bu * v0 + bv * v1 + bw * v2;
}

fn hash31(pIn: vec3<f32>) -> f32 {
  var p = fract(pIn * 0.1031);
  p += vec3<f32>(dot(p, p.yzx + vec3<f32>(33.33)));
  return fract((p.x + p.y) * p.z);
}

fn noise3D(p: vec3<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let uf = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

  let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
  let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
  let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
  let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
  let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
  let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
  let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
  let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));

  let nx00 = mix(n000, n100, uf.x);
  let nx10 = mix(n010, n110, uf.x);
  let nx01 = mix(n001, n101, uf.x);
  let nx11 = mix(n011, n111, uf.x);
  return mix(mix(nx00, nx10, uf.y), mix(nx01, nx11, uf.y), uf.z);
}

fn fbm3D(pIn: vec3<f32>) -> f32 {
  var p = pIn;
  var sum: f32 = 0.0;
  var amp: f32 = 0.5;
  for (var i: i32 = 0; i < 4; i++) {
    sum += amp * noise3D(p);
    p = p * 2.03 + vec3<f32>(17.1, 31.7, 11.3);
    amp *= 0.5;
  }
  return sum;
}

fn rotateProcCoords(sp: vec3<f32>, seed: f32) -> vec3<f32> {
  if (abs(seed) < 0.0001) {
    return sp;
  }
  let ay = seed * 1.1723;
  let ax = seed * 0.7319;
  let cy = cos(ay);
  let sy = sin(ay);
  let cx = cos(ax);
  let sx = sin(ax);
  let rx = sp.x * cy - sp.z * sy;
  let rz1 = sp.x * sy + sp.z * cy;
  let ry = sp.y * cx - rz1 * sx;
  let rz = sp.y * sx + rz1 * cx;
  let shift = vec3<f32>(
    sin(seed * 12.9898 + 0.37) * 29.7 + seed * 3.17,
    cos(seed * 78.233 + 1.13) * 23.4 + seed * 4.71,
    sin(seed * 39.425 + 2.41) * 31.9 + seed * 2.53
  );
  return vec3<f32>(rx, ry, rz) + shift;
}

fn triplanarWeights(localN: vec3<f32>, powerExp: f32) -> vec3<f32> {
  let an = max(abs(localN), vec3<f32>(1e-4));
  let pw = pow(an, vec3<f32>(powerExp));
  return pw / max(1e-5, pw.x + pw.y + pw.z);
}

fn evalScratchPlane(uvIn: vec2<f32>, amount: f32, sizeParam: f32, irreg: f32, seed: f32) -> f32 {
  var maxScratch: f32 = 0.0;
  for (var layer: i32 = 0; layer < 2; layer++) {
    let lFloat = f32(layer);
    let freq = select(2.2, 3.85, layer == 1);
    let angBias = select(0.35, 1.85, layer == 1) + seed * 0.43;
    let uv = uvIn * freq + vec2<f32>(lFloat * 13.7, lFloat * -8.3);
    let baseC = floor(uv);
    let fracUV = uv - baseC;
    let prob = mix(0.05, 0.96, amount) * select(1.0, 0.85, layer == 1);

    for (var dy: i32 = -1; dy <= 1; dy++) {
      for (var dx: i32 = -1; dx <= 1; dx++) {
        let off = vec2<f32>(f32(dx), f32(dy));
        let cellId = baseC + off;
        let h1 = hash33(vec3<f32>(cellId.x, cellId.y, seed * 0.37 + lFloat * 19.3 + 1.7));
        let h2 = hash33(vec3<f32>(cellId.x * 1.3 + 7.1, cellId.y * 0.9 - 3.4, seed * 0.71 + lFloat * 11.1));
        if (h1.x <= prob) {
          let center = off + vec2<f32>(0.15) + vec2<f32>(0.7) * h1.yz;
          let ang = mix(angBias + (h2.x - 0.5) * 0.45, h2.x * 2.0 * PI, 0.22 + 0.78 * irreg);
          let dir = vec2<f32>(cos(ang), sin(ang));
          let perp = vec2<f32>(-dir.y, dir.x);
          let delta = fracUV - center;
          let along = dot(delta, dir);
          var across = dot(delta, perp);
          let halfLen = mix(0.16, 0.62, sizeParam) * mix(1.0, 0.55 + 0.85 * h2.y, irreg);
          let halfW = mix(0.005, 0.036, sizeParam) * mix(1.0, 0.65 + 0.7 * h2.z, irreg);
          across += irreg * 0.14 * halfLen * sin((along / max(0.05, halfLen)) * 3.14159 + h2.y * 6.283);
          let clampedAlong = clamp(along, -halfLen, halfLen);
          let uFrac = abs(clampedAlong) / max(0.01, halfLen);
          let taper = max(0.18, 1.0 - uFrac * uFrac);
          let effW = max(0.002, halfW * taper);
          let dNorm = length(vec2<f32>((along - clampedAlong) / max(0.004, effW), across / effW));
          let sVal = (1.0 - smoothstep(0.32, 1.0, dNorm)) * mix(0.45, 1.0, h2.z) * select(1.0, 0.82, layer == 1);
          maxScratch = max(maxScratch, sVal);
        }
      }
    }
  }
  return clamp(maxScratch, 0.0, 1.0);
}

fn evalGrassPlane(uvIn: vec2<f32>, density: f32, sizeParam: f32, irreg: f32, seed: f32) -> ProcPatternResult {
  var res: ProcPatternResult;
  var bestCov: f32 = 0.0;
  var bestH: f32 = 0.0;
  let clump = noise3D(vec3<f32>(uvIn * 0.9, seed * 0.27));
  let soilH = 0.07 * noise3D(vec3<f32>(uvIn * 7.5, seed * 0.41 + 3.2));

  for (var layer: i32 = 0; layer < 2; layer++) {
    let lFloat = f32(layer);
    let freq = select(3.6, 5.4, layer == 1);
    let uv = uvIn * freq + vec2<f32>(lFloat * 19.1, lFloat * -11.7);
    let baseC = floor(uv);
    let fracUV = uv - baseC;
    let baseProb = mix(0.10, 0.99, density);
    let prob = clamp(baseProb * mix(1.0, 0.5 + 0.85 * clump, irreg * 0.6), 0.03, 0.99);

    for (var dy: i32 = -1; dy <= 1; dy++) {
      for (var dx: i32 = -1; dx <= 1; dx++) {
        let off = vec2<f32>(f32(dx), f32(dy));
        let cellId = baseC + off;
        let h1 = hash33(vec3<f32>(cellId.x, cellId.y, seed * 0.43 + lFloat * 23.7 + 5.1));
        let h2 = hash33(vec3<f32>(cellId.x * 1.17 + 3.9, cellId.y * 0.83 - 7.2, seed * 0.67 + lFloat * 13.3));
        if (h1.x <= prob) {
          let root = off + vec2<f32>(0.12) + vec2<f32>(0.76) * h1.yz;
          let windSwirl = irreg * 0.85 * sin(uvIn.x * 1.4 - uvIn.y * 1.1 + seed * 0.2);
          let ang = h2.x * 2.0 * PI + windSwirl;
          let dir = vec2<f32>(cos(ang), sin(ang));
          let perp = vec2<f32>(-dir.y, dir.x);
          let delta = fracUV - root;
          let along = dot(delta, dir);
          var across = dot(delta, perp);
          let bLen = mix(0.24, 0.68, sizeParam) * mix(1.0, 0.62 + 0.72 * h2.y, irreg);
          let bHalfW = mix(0.022, 0.088, sizeParam);
          let uNorm = clamp(along / max(0.05, bLen), 0.0, 1.0);
          across -= irreg * 0.22 * uNorm * uNorm * bLen * (h2.z - 0.5) * 2.0;
          let wAtU = max(0.004, bHalfW * (1.0 - 0.86 * pow(uNorm, 1.2)));
          let lenMask = smoothstep(-0.02, 0.05, along) * (1.0 - smoothstep(bLen * 0.90, bLen, along));
          let widMask = 1.0 - smoothstep(wAtU * 0.42, wAtU, abs(across));
          let bMask = lenMask * widMask;
          if (bMask > 0.005) {
            let rib = 1.0 - 0.16 * min(1.0, abs(across) / wAtU);
            let hVal = bMask * (0.24 + 0.64 * uNorm + 0.12 * h2.z) * rib;
            if (hVal > bestH) {
              bestH = hVal;
            }
            bestCov = max(bestCov, bMask);
          }
        }
      }
    }
  }
  res.factor = clamp(bestCov * (0.72 + 0.28 * bestH), 0.0, 1.0);
  res.height = mix(soilH, bestH, bestCov);
  return res;
}

fn evalGravel3D(sp: vec3<f32>, density: f32, sizeParam: f32, irreg: f32, seed: f32) -> ProcPatternResult {
  var res: ProcPatternResult;
  let scaledP = sp * 2.35;
  let wp = scaledP + irreg * (
    0.20 * sin(scaledP.yzx * 2.3 + vec3<f32>(0.7, 2.1, 4.3))
    + 0.09 * cos(scaledP.zxy * 4.7 + vec3<f32>(2.4, 0.8, 3.6))
  );
  let baseCell = floor(wp);
  let fracP = wp - baseCell;

  var d1Sq: f32 = 100.0;
  var d2Sq: f32 = 100.0;
  var bestCell = baseCell;
  var bestDelta = vec3<f32>(0.0);

  for (var z: i32 = -1; z <= 1; z++) {
    for (var y: i32 = -1; y <= 1; y++) {
      for (var x: i32 = -1; x <= 1; x++) {
        let off = vec3<f32>(f32(x), f32(y), f32(z));
        let cellId = baseCell + off;
        let jitter = hash33(cellId + vec3<f32>(seed * 0.13, seed * 0.29, seed * 0.41));
        let featurePos = off + mix(vec3<f32>(0.5), mix(vec3<f32>(0.12), vec3<f32>(0.88), jitter), 0.22 + 0.78 * irreg);
        let delta = fracP - featurePos;
        let distSq = dot(delta, delta);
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

  let h1 = hash33(bestCell + vec3<f32>(11.3, 27.9, 5.1));
  let h2 = hash33(bestCell + vec3<f32>(37.7, 13.1, 41.3));
  let grit = noise3D(scaledP * 5.2);
  let presence = mix(0.20, 0.99, density);
  if (h1.x > presence) {
    res.factor = 0.08 * grit;
    res.height = 0.08 * grit;
    return res;
  }

  let d1 = sqrt(max(1e-8, d1Sq));
  let d2 = sqrt(max(d1Sq, d2Sq));
  let edgeGap = d2 - d1;
  let shardAxis = normalize(h2 * 2.0 - vec3<f32>(1.0) + vec3<f32>(1e-4, 0.0, 0.0));
  let dir = bestDelta / max(1e-4, d1);
  let elong = mix(1.0, 0.68 + 0.62 * abs(dot(dir, shardAxis)), irreg);
  let facetWarp = irreg * 0.075 * sin(dot(bestDelta, shardAxis) * 16.0 + h1.y * 6.28318);
  let shapedDist = d1 * elong + facetWarp;

  let rad = mix(0.18, 0.47, sizeParam) * mix(1.0, 0.56 + 0.72 * h1.y, irreg);
  let borderMask = smoothstep(0.012, 0.085, edgeGap);
  let rockCov = (1.0 - smoothstep(rad * 0.76, rad, shapedDist)) * borderMask;
  let dome = pow(clamp(1.0 - shapedDist / max(0.05, rad), 0.0, 1.0), mix(0.40, 0.78, irreg));
  let rockH = 0.16 + 0.84 * dome + 0.06 * irreg * (grit - 0.5);
  let tone = mix(0.28, 1.0, h2.x);

  res.factor = mix(0.08 * grit, tone, rockCov);
  res.height = mix(0.08 * grit, rockH, rockCov);
  return res;
}

fn evalFabricPlane(uvIn: vec2<f32>, density: f32, threadSize: f32, irreg: f32, seed: f32) -> ProcPatternResult {
  var res: ProcPatternResult;
  let freqMult = mix(1.8, 5.4, density);
  let scaledUV = uvIn * freqMult;
  let wuv = scaledUV + irreg * 0.085 * vec2<f32>(
    sin(scaledUV.y * 1.4 + seed * 0.73),
    cos(scaledUV.x * 1.3 - seed * 0.59)
  );
  let cell = floor(wuv);
  let f = fract(wuv);
  let cx = i32(cell.x);
  let cy = i32(cell.y);

  let hWarp = hash33(vec3<f32>(cell.x, seed * 0.31, 1.7));
  let hWeft = hash33(vec3<f32>(cell.y, seed * 0.47, 8.3));
  let baseHalfW = mix(0.16, 0.48, threadSize) * mix(0.84, 1.06, density);
  let warpHalfW = clamp(baseHalfW * mix(1.0, 0.82 + 0.36 * hWarp.x, irreg), 0.08, 0.495);
  let weftHalfW = clamp(baseHalfW * mix(1.0, 0.82 + 0.36 * hWeft.x, irreg), 0.08, 0.495);

  let dx = abs(f.x - 0.5);
  let dy = abs(f.y - 0.5);
  let warpMask = 1.0 - smoothstep(warpHalfW * 0.74, warpHalfW, dx);
  let weftMask = 1.0 - smoothstep(weftHalfW * 0.74, weftHalfW, dy);

  let ux = min(1.0, dx / max(0.05, warpHalfW));
  let uy = min(1.0, dy / max(0.05, weftHalfW));
  let warpArch = sqrt(max(0.0, 1.0 - ux * ux));
  let weftArch = sqrt(max(0.0, 1.0 - uy * uy));

  let warpParity = select(1.0, 0.0, (cx & 1) == 0);
  let weftParity = select(1.0, 0.0, (cy & 1) == 0);
  let warpWave = 0.5 + 0.5 * cos((wuv.y - 0.5 + warpParity) * PI);
  let weftWave = 0.5 - 0.5 * cos((wuv.x - 0.5 + weftParity) * PI);

  let twistWarp = 0.06 * sin(wuv.y * 16.0 + dx * 24.0);
  let twistWeft = 0.06 * sin(wuv.x * 16.0 + dy * 24.0);
  let warpZ = warpMask * warpArch * (0.35 + 0.65 * warpWave);
  let weftZ = weftMask * weftArch * (0.35 + 0.65 * weftWave);

  if (warpZ >= weftZ && warpMask > 0.02) {
    res.factor = clamp(0.08 + irreg * (hWarp.y - 0.5) * 0.18, 0.0, 1.0);
    res.height = max(0.0, warpZ + twistWarp);
  } else if (weftMask > 0.02) {
    res.factor = clamp(0.92 + irreg * (hWeft.y - 0.5) * 0.18, 0.0, 1.0);
    res.height = max(0.0, weftZ + twistWeft);
  } else {
    res.factor = 0.5;
    res.height = 0.0;
  }
  return res;
}

fn evalProceduralPattern(
  pType: i32,
  p: vec3<f32>,
  localN: vec3<f32>,
  scale: f32,
  seed: f32,
  density: f32,
  detailSize: f32,
  irreg: f32
) -> ProcPatternResult {
  var res: ProcPatternResult;
  res.factor = 0.0;
  res.height = 0.0;
  let sp = rotateProcCoords(p * scale, seed);
  let hasSeed = abs(seed) >= 0.0001;
  if (pType == 1) {
    let c = vec3<i32>(floor(sp + vec3<f32>(1e-4)));
    res.factor = f32((c.x + c.y + c.z) & 1);
    let f = abs(fract(sp) - vec3<f32>(0.5));
    let edge = max(max(f.x, f.y), f.z);
    res.height = 1.0 - smoothstep(0.45, 0.5, edge);
  } else if (pType == 2) {
    let turb = fbm3D(sp);
    let warpAmp = select(5.2, 5.2 + 1.45 * sin(seed * 1.91), hasSeed);
    let v = 0.5 + 0.5 * sin(sp.x * 2.4 + sp.y * 1.1 + warpAmp * turb);
    res.factor = pow(max(v, 0.0), 0.55);
    res.height = res.factor;
  } else if (pType == 3) {
    let coreShift = select(
      vec2<f32>(0.0),
      vec2<f32>(sin(seed * 2.13), cos(seed * 3.47)) * 0.9,
      hasSeed
    );
    let warp = fbm3D(sp * 0.65) * 1.8;
    let r = length(sp.xz + coreShift + vec2<f32>(warp * 0.35, warp * 0.25)) * 4.5 + warp;
    let ring = 0.5 + 0.5 * sin(r * PI);
    res.factor = smoothstep(0.15, 0.85, pow(max(ring, 0.0), 0.65));
    res.height = res.factor;
  } else if (pType == 4) {
    var np = sp;
    if (hasSeed) {
      let dWarp = 0.35 * (0.5 + 0.5 * cos(seed * 2.71));
      let flow = vec3<f32>(
        fbm3D(sp + vec3<f32>(5.2, 1.3, 8.7)) - 0.5,
        fbm3D(sp + vec3<f32>(11.4, 3.9, 2.1)) - 0.5,
        fbm3D(sp + vec3<f32>(1.7, 9.5, 6.4)) - 0.5
      );
      np = sp + flow * (dWarp * 2.4);
    }
    let n = clamp(fbm3D(np) * 1.25 - 0.12, 0.0, 1.0);
    res.factor = n;
    res.height = n;
  } else if (pType == 5) {
    let w = triplanarWeights(localN, 4.0);
    let sYZ = evalScratchPlane(sp.yz + vec2<f32>(17.3, 9.1), density, detailSize, irreg, seed);
    let sXZ = evalScratchPlane(sp.xz + vec2<f32>(31.7, 23.4), density, detailSize, irreg, seed + 3.1);
    let sXY = evalScratchPlane(sp.xy, density, detailSize, irreg, seed + 6.7);
    let mask = clamp(sYZ * w.x + sXZ * w.y + sXY * w.z, 0.0, 1.0);
    res.factor = mask;
    res.height = -mask;
  } else if (pType == 6) {
    let w = triplanarWeights(localN, 5.0);
    let gYZ = evalGrassPlane(sp.yz + vec2<f32>(17.3, 9.1), density, detailSize, irreg, seed);
    let gXZ = evalGrassPlane(sp.xz + vec2<f32>(31.7, 23.4), density, detailSize, irreg, seed + 2.7);
    let gXY = evalGrassPlane(sp.xy, density, detailSize, irreg, seed + 5.9);
    res.factor = clamp(gYZ.factor * w.x + gXZ.factor * w.y + gXY.factor * w.z, 0.0, 1.0);
    res.height = gYZ.height * w.x + gXZ.height * w.y + gXY.height * w.z;
  } else if (pType == 7) {
    res = evalGravel3D(sp, density, detailSize, irreg, seed);
  } else if (pType == 8) {
    let w = triplanarWeights(localN, 6.0);
    let fYZ = evalFabricPlane(sp.yz + vec2<f32>(17.3, 9.1), density, detailSize, irreg, seed);
    let fXZ = evalFabricPlane(sp.xz + vec2<f32>(31.7, 23.4), density, detailSize, irreg, seed + 4.1);
    let fXY = evalFabricPlane(sp.xy, density, detailSize, irreg, seed + 8.3);
    res.factor = clamp(fYZ.factor * w.x + fXZ.factor * w.y + fXY.factor * w.z, 0.0, 1.0);
    res.height = fYZ.height * w.x + fXZ.height * w.y + fXY.height * w.z;
  }
  return res;
}

fn atmoRaySphere(ro: vec3<f32>, rd: vec3<f32>, rad: f32) -> vec2<f32> {
  let b = dot(ro, rd);
  let c = dot(ro, ro) - rad * rad;
  let d = b * b - c;
  if (d < 0.0) {
    return vec2<f32>(1e20, -1e20);
  }
  let s = sqrt(d);
  return vec2<f32>(-b - s, -b + s);
}

fn nishitaSunTransmittance(dir: vec3<f32>, turbidity: f32) -> vec3<f32> {
  let R_EARTH: f32 = 6360000.0;
  let R_ATMO: f32 = 6420000.0;
  let H_R: f32 = 7994.0;
  let H_M: f32 = 1200.0;
  let betaR = vec3<f32>(5.8e-6, 13.5e-6, 33.1e-6);
  let betaM = vec3<f32>(21.0e-6) * (turbidity / 2.5);

  if (dir.y < -0.05) {
    return vec3<f32>(0.0);
  }
  let d = normalize(vec3<f32>(dir.x, max(0.005, dir.y), dir.z));
  let ro = vec3<f32>(0.0, R_EARTH + 15.0, 0.0);
  let tMax = atmoRaySphere(ro, d, R_ATMO).y;
  let stepLen = tMax / 4.0;
  var odR: f32 = 0.0;
  var odM: f32 = 0.0;
  for (var i: i32 = 0; i < 4; i++) {
    let p = ro + d * ((f32(i) + 0.5) * stepLen);
    let h = max(0.0, length(p) - R_EARTH);
    odR += exp(-h / H_R) * stepLen;
    odM += exp(-h / H_M) * stepLen;
  }
  return exp(-(betaR * odR + 1.1 * betaM * odM));
}

fn clampFirefly(v: vec3<f32>, maxPeak: f32) -> vec3<f32> {
  let p = max(v.r, max(v.g, v.b));
  return select(v, v * (maxPeak / p), p > maxPeak);
}

fn rotateY(v: vec3<f32>, angle: f32) -> vec3<f32> {
  let c = cos(angle);
  let s = sin(angle);
  return vec3<f32>(v.x * c - v.z * s, v.y, v.x * s + v.z * c);
}

fn dirToEquirectUV(dir: vec3<f32>) -> vec2<f32> {
  let d = rotateY(normalize(dir), u.envParams.z);
  let uu = atan2(d.z, d.x) / (2.0 * PI) + 0.5;
  let vv = acos(clamp(d.y, -1.0, 1.0)) / PI;
  return vec2<f32>(fract(uu), clamp(vv, 0.0005, 0.9995));
}

fn equirectUVToDir(uv: vec2<f32>) -> vec3<f32> {
  let phi = (uv.x - 0.5) * 2.0 * PI;
  let theta = clamp(uv.y, 0.0005, 0.9995) * PI;
  let sinT = sin(theta);
  let localDir = vec3<f32>(sinT * cos(phi), cos(theta), sinT * sin(phi));
  return rotateY(localDir, -u.envParams.z);
}

fn rayTriangleIntersect(ray: Ray, tri: Triangle, baryOut: ptr<function, vec3<f32>>) -> bool {
  let epsilon: f32 = 0.000001;
  *baryOut = vec3<f32>(0.0);

  let v0 = fetchVertex(tri.vertexIndices.x);
  let v1 = fetchVertex(tri.vertexIndices.y);
  let v2 = fetchVertex(tri.vertexIndices.z);

  let edge1 = v1 - v0;
  let edge2 = v2 - v0;
  let h = cross(ray.direction, edge2);
  let a = dot(edge1, h);
  if (a > -epsilon && a < epsilon) {
    return false;
  }

  let f = 1.0 / a;
  let s = ray.origin - v0;
  let bu = f * dot(s, h);
  if (bu < 0.0 || bu > 1.0) {
    return false;
  }

  let q = cross(s, edge1);
  let bv = f * dot(ray.direction, q);
  if (bv < 0.0 || bu + bv > 1.0) {
    return false;
  }

  let t = f * dot(edge2, q);
  *baryOut = vec3<f32>(t, bu, bv);
  return t > epsilon;
}

fn intersectAABB(box: AABB, rayOrigin: vec3<f32>, invDir: vec3<f32>) -> f32 {
  let t0 = (box.minB - rayOrigin) * invDir;
  let t1 = (box.maxB - rayOrigin) * invDir;
  let tSmall = min(t0, t1);
  let tBig = max(t0, t1);
  let tMin = max(max(tSmall.x, tSmall.y), tSmall.z);
  let tMax = min(min(tBig.x, tBig.y), tBig.z);
  return select(1e20, tMin, tMax >= tMin && tMax > 0.0);
}

fn cbrtSigned(x: f32) -> f32 {
  return sign(x) * pow(abs(x), 1.0 / 3.0);
}

fn rayPrimitiveIntersect(
  ray: Ray,
  primType: i32,
  primIdx: i32,
  needsBackface: i32,
  tHitOut: ptr<function, f32>
) -> bool {
  *tHitOut = 1e20;
  let base = primIdx * 9;
  let invM = mat4x4<f32>(
    primitives[base + 4],
    primitives[base + 5],
    primitives[base + 6],
    primitives[base + 7]
  );
  let params = primitives[base + 8];

  let o = (invM * vec4<f32>(ray.origin, 1.0)).xyz;
  let localDir = (invM * vec4<f32>(ray.direction, 0.0)).xyz;
  let dirLen = length(localDir);
  if (dirLen < 1e-8) {
    return false;
  }
  let d = localDir / dirLen;
  let epsLocal = 1e-4 * dirLen;

  if (primType == 1) {
    let b = dot(o, d);
    let c = dot(o, o) - 0.25;
    let disc = b * b - c;
    if (disc < 0.0) { return false; }
    let s = sqrt(disc);
    let t0 = -b - s;
    let t1 = -b + s;
    let tLocal = select(select(-1.0, t1, needsBackface == 1 && t1 > epsLocal), t0, t0 > epsLocal);
    if (tLocal <= 0.0) { return false; }
    *tHitOut = tLocal / dirLen;
    return true;
  }

  if (primType == 2) {
    let safeD = vec3<f32>(
      select(1e-8, d.x, abs(d.x) > 1e-8),
      select(1e-8, d.y, abs(d.y) > 1e-8),
      select(1e-8, d.z, abs(d.z) > 1e-8)
    );
    let invD = vec3<f32>(1.0) / safeD;
    let t0 = (vec3<f32>(-0.5) - o) * invD;
    let t1 = (vec3<f32>(0.5) - o) * invD;
    let tSmall = min(t0, t1);
    let tBig = max(t0, t1);
    let tNear = max(max(tSmall.x, tSmall.y), tSmall.z);
    let tFar = min(min(tBig.x, tBig.y), tBig.z);
    if (tNear > tFar || tFar <= epsLocal) { return false; }
    let tLocal = select(select(-1.0, tFar, needsBackface == 1), tNear, tNear > epsLocal);
    if (tLocal <= 0.0) { return false; }
    *tHitOut = tLocal / dirLen;
    return true;
  }

  if (primType == 3) {
    if (abs(d.y) < 1e-7) { return false; }
    let tLocal = -o.y / d.y;
    if (tLocal <= epsLocal) { return false; }
    let hp = o + tLocal * d;
    if (abs(hp.x) > 0.5 || abs(hp.z) > 0.5) { return false; }
    *tHitOut = tLocal / dirLen;
    return true;
  }

  if (primType == 4) {
    var best: f32 = 1e20;
    let a = d.x * d.x + d.z * d.z;
    if (a > 1e-8) {
      let b = o.x * d.x + o.z * d.z;
      let c = o.x * o.x + o.z * o.z - 0.25;
      let disc = b * b - a * c;
      if (disc >= 0.0) {
        let s = sqrt(disc);
        let t0 = (-b - s) / a;
        if (t0 > epsLocal && t0 < best) {
          let hp = o + t0 * d;
          if (abs(hp.y) <= 0.5) {
            let nLoc = vec3<f32>(hp.x, 0.0, hp.z);
            if (needsBackface == 1 || dot(nLoc, d) <= 0.0) { best = t0; }
          }
        }
        let t1 = (-b + s) / a;
        if (t1 > epsLocal && t1 < best) {
          let hp = o + t1 * d;
          if (abs(hp.y) <= 0.5) {
            let nLoc = vec3<f32>(hp.x, 0.0, hp.z);
            if (needsBackface == 1 || dot(nLoc, d) <= 0.0) { best = t1; }
          }
        }
      }
    }
    if (abs(d.y) > 1e-7) {
      let tTop = (0.5 - o.y) / d.y;
      if (tTop > epsLocal && tTop < best) {
        let hp = o + tTop * d;
        if (hp.x * hp.x + hp.z * hp.z <= 0.25 && (needsBackface == 1 || d.y <= 0.0)) { best = tTop; }
      }
      let tBot = (-0.5 - o.y) / d.y;
      if (tBot > epsLocal && tBot < best) {
        let hp = o + tBot * d;
        if (hp.x * hp.x + hp.z * hp.z <= 0.25 && (needsBackface == 1 || d.y >= 0.0)) { best = tBot; }
      }
    }
    if (best >= 1e19) { return false; }
    *tHitOut = best / dirLen;
    return true;
  }

  if (primType == 5) {
    let R = params.x;
    let r = params.y;
    let bExt = vec3<f32>(R + r + 0.004, r + 0.004, R + r + 0.004);
    let safeD = vec3<f32>(
      select(1e-8, d.x, abs(d.x) > 1e-8),
      select(1e-8, d.y, abs(d.y) > 1e-8),
      select(1e-8, d.z, abs(d.z) > 1e-8)
    );
    let invD = vec3<f32>(1.0) / safeD;
    let tb0 = (-bExt - o) * invD;
    let tb1 = (bExt - o) * invD;
    let tSmall = min(tb0, tb1);
    let tBig = max(tb0, tb1);
    let tBoxNear = max(max(tSmall.x, tSmall.y), tSmall.z);
    let tBoxFar = min(min(tBig.x, tBig.y), tBig.z);
    if (tBoxNear > tBoxFar || tBoxFar <= epsLocal) { return false; }

    let tShift = max(0.0, tBoxNear - 0.02);
    let os = o + tShift * d;
    let m = dot(os, d);
    let q0 = os - m * d;
    let k = dot(q0, q0) + R * R - r * r;
    let d_xz2 = d.x * d.x + d.z * d.z;
    let q0d_xz = q0.x * d.x + q0.z * d.z;
    let q0_xz2 = q0.x * q0.x + q0.z * q0.z;

    let p = 2.0 * k - 4.0 * R * R * d_xz2;
    let q = -8.0 * R * R * q0d_xz;
    let s = k * k - 4.0 * R * R * q0_xz2;

    var uRoots = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    var rootCount: i32 = 0;

    if (abs(q) < 1e-5) {
      let disc = p * p - 4.0 * s;
      if (disc >= -1e-5) {
        let sd = sqrt(max(0.0, disc));
        let u2a = 0.5 * (-p - sd);
        let u2b = 0.5 * (-p + sd);
        if (u2a >= -1e-5) {
          let ua = sqrt(max(0.0, u2a));
          uRoots[rootCount] = -ua; rootCount++;
          uRoots[rootCount] = ua; rootCount++;
        }
        if (u2b >= -1e-5) {
          let ub = sqrt(max(0.0, u2b));
          uRoots[rootCount] = -ub; rootCount++;
          uRoots[rootCount] = ub; rootCount++;
        }
      }
    } else {
      let a2 = 2.0 * p;
      let a1 = p * p - 4.0 * s;
      let a0 = -q * q;
      let Pc = a1 - (a2 * a2) / 3.0;
      let Qc = (2.0 * a2 * a2 * a2) / 27.0 - (a2 * a1) / 3.0 + a0;
      let hc = Qc * 0.5;
      let gc = Pc / 3.0;
      let discC = hc * hc + gc * gc * gc;

      var W: f32 = 0.0;
      if (discC >= 0.0) {
        let sD = sqrt(discC);
        let v = cbrtSigned(-hc + sD) + cbrtSigned(-hc - sD);
        W = v - a2 / 3.0;
      } else {
        let mag = sqrt(max(1e-12, -gc));
        let cosArg = clamp(-hc / max(1e-12, mag * mag * mag), -1.0, 1.0);
        let theta = acos(cosArg) / 3.0;
        W = 2.0 * mag * cos(theta) - a2 / 3.0;
      }

      for (var iter: i32 = 0; iter < 2; iter++) {
        let fW = ((W + a2) * W + a1) * W + a0;
        let dfW = (3.0 * W + 2.0 * a2) * W + a1;
        if (abs(dfW) > 1e-8) { W -= fW / dfW; }
      }

      if (W > 1e-7) {
        let w = sqrt(W);
        let A = 0.5 * (p + W - q / w);
        let B = 0.5 * (p + W + q / w);
        let disc1 = W - 4.0 * A;
        if (disc1 >= -1e-5) {
          let sd1 = sqrt(max(0.0, disc1));
          uRoots[rootCount] = 0.5 * (-w - sd1); rootCount++;
          uRoots[rootCount] = 0.5 * (-w + sd1); rootCount++;
        }
        let disc2 = W - 4.0 * B;
        if (disc2 >= -1e-5) {
          let sd2 = sqrt(max(0.0, disc2));
          uRoots[rootCount] = 0.5 * (w - sd2); rootCount++;
          uRoots[rootCount] = 0.5 * (w + sd2); rootCount++;
        }
      }
    }

    var best: f32 = 1e20;
    for (var i: i32 = 0; i < 4; i++) {
      if (i >= rootCount) { break; }
      var t = tShift + uRoots[i] - m;
      if (t <= epsLocal || t >= best) { continue; }

      for (var it: i32 = 0; it < 2; it++) {
        let hp = o + t * d;
        let xzLen = max(1e-6, length(hp.xz));
        let sdf = length(vec2<f32>(xzLen - R, hp.y)) - r;
        let grad = normalize(vec3<f32>(hp.x * (1.0 - R / xzLen), hp.y, hp.z * (1.0 - R / xzLen)) + vec3<f32>(1e-8));
        let denom = dot(grad, d);
        if (abs(denom) > 0.05) { t -= sdf / denom; }
      }

      if (t > epsLocal && t < best) {
        let hp = o + t * d;
        let xzLen = max(1e-6, length(hp.xz));
        let sdfErr = abs(length(vec2<f32>(xzLen - R, hp.y)) - r);
        let nLoc = vec3<f32>(hp.x * (1.0 - R / xzLen), hp.y, hp.z * (1.0 - R / xzLen));
        if (sdfErr < 0.004 && (needsBackface == 1 || dot(nLoc, d) <= 0.0)) {
          best = t;
        }
      }
    }

    if (best >= 1e19) { return false; }
    *tHitOut = best / dirLen;
    return true;
  }

  return false;
}

fn evalPrimitiveHit(primType: i32, primIdx: i32, hitPos: vec3<f32>) -> PrimEvalResult {
  let base = primIdx * 9;
  let worldM = mat4x4<f32>(
    primitives[base + 0],
    primitives[base + 1],
    primitives[base + 2],
    primitives[base + 3]
  );
  let invM = mat4x4<f32>(
    primitives[base + 4],
    primitives[base + 5],
    primitives[base + 6],
    primitives[base + 7]
  );
  let params = primitives[base + 8];
  let lp = (invM * vec4<f32>(hitPos, 1.0)).xyz;

  var nLocal = vec3<f32>(0.0, 1.0, 0.0);
  var tLocal = vec3<f32>(1.0, 0.0, 0.0);
  var uv = vec2<f32>(0.0);

  if (primType == 1) {
    nLocal = select(vec3<f32>(0.0, 1.0, 0.0), normalize(lp), length(lp) > 1e-6);
    let phi = select(0.0, atan2(nLocal.z, nLocal.x), (abs(nLocal.x) + abs(nLocal.z)) > 1e-5);
    uv = vec2<f32>(phi / (2.0 * PI) + 0.5, 1.0 - acos(clamp(nLocal.y, -1.0, 1.0)) / PI);
    let horiz = vec3<f32>(-nLocal.z, 0.0, nLocal.x);
    tLocal = select(vec3<f32>(1.0, 0.0, 0.0), normalize(horiz), length(horiz) > 1e-5);
  } else if (primType == 2) {
    let ap = abs(lp);
    if (ap.x >= ap.y && ap.x >= ap.z) {
      let sx = select(-1.0, 1.0, lp.x >= 0.0);
      nLocal = vec3<f32>(sx, 0.0, 0.0);
      uv = vec2<f32>(-sx * lp.z + 0.5, lp.y + 0.5);
      tLocal = vec3<f32>(0.0, 0.0, -sx);
    } else if (ap.y >= ap.x && ap.y >= ap.z) {
      let sy = select(-1.0, 1.0, lp.y >= 0.0);
      nLocal = vec3<f32>(0.0, sy, 0.0);
      uv = vec2<f32>(lp.x + 0.5, -sy * lp.z + 0.5);
      tLocal = vec3<f32>(1.0, 0.0, 0.0);
    } else {
      let sz = select(-1.0, 1.0, lp.z >= 0.0);
      nLocal = vec3<f32>(0.0, 0.0, sz);
      uv = vec2<f32>(sz * lp.x + 0.5, lp.y + 0.5);
      tLocal = vec3<f32>(sz, 0.0, 0.0);
    }
  } else if (primType == 3) {
    nLocal = vec3<f32>(0.0, 1.0, 0.0);
    uv = vec2<f32>(lp.x + 0.5, lp.z + 0.5);
    tLocal = vec3<f32>(1.0, 0.0, 0.0);
  } else if (primType == 4) {
    if (abs(lp.y) > 0.4992 && dot(lp.xz, lp.xz) <= 0.2505) {
      let sy = select(-1.0, 1.0, lp.y >= 0.0);
      nLocal = vec3<f32>(0.0, sy, 0.0);
      uv = vec2<f32>(lp.x + 0.5, lp.z + 0.5);
      tLocal = vec3<f32>(1.0, 0.0, 0.0);
    } else {
      let xzLen = length(lp.xz);
      let xz = select(vec2<f32>(1.0, 0.0), lp.xz / xzLen, xzLen > 1e-6);
      nLocal = vec3<f32>(xz.x, 0.0, xz.y);
      let phi = atan2(xz.y, xz.x);
      uv = vec2<f32>(phi / (2.0 * PI) + 0.5, lp.y + 0.5);
      tLocal = vec3<f32>(-xz.y, 0.0, xz.x);
    }
  } else if (primType == 5) {
    let R = params.x;
    let xzLen = max(1e-6, length(lp.xz));
    let dirXZ = lp.xz / xzLen;
    let ringCenter = vec3<f32>(dirXZ.x * R, 0.0, dirXZ.y * R);
    let diff = lp - ringCenter;
    nLocal = select(vec3<f32>(0.0, 1.0, 0.0), normalize(diff), length(diff) > 1e-6);
    let phi = select(0.0, atan2(lp.z, lp.x), (abs(lp.x) + abs(lp.z)) > 1e-5);
    let theta = atan2(lp.y, xzLen - R);
    uv = vec2<f32>(phi / (2.0 * PI) + 0.5, theta / (2.0 * PI) + 0.5);
    tLocal = vec3<f32>(-dirXZ.y, 0.0, dirXZ.x);
  }

  let invM3 = mat3x3<f32>(invM[0].xyz, invM[1].xyz, invM[2].xyz);
  let worldM3 = mat3x3<f32>(worldM[0].xyz, worldM[1].xyz, worldM[2].xyz);
  let wn = transpose(invM3) * nLocal;
  let geomN = select(vec3<f32>(0.0, 1.0, 0.0), normalize(wn), length(wn) > 1e-6);
  let wt = worldM3 * tLocal;
  let orthoT = wt - dot(wt, geomN) * geomN;
  var tanT: vec3<f32>;
  if (length(orthoT) > 1e-5) {
    tanT = normalize(orthoT);
  } else {
    let helper = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(geomN.y) < 0.99);
    tanT = normalize(cross(helper, geomN));
  }
  let tanB = normalize(cross(geomN, tanT));

  var res: PrimEvalResult;
  res.geomN = geomN;
  res.uv = uv;
  res.tanT = tanT;
  res.tanB = tanB;
  return res;
}

fn samplePrimitiveLightPoint(
  primType: i32,
  primIdx: i32,
  refPos: vec3<f32>,
  surfRnd: vec2<f32>,
  seed: ptr<function, u32>
) -> PrimLightResult {
  let base = primIdx * 9;
  let worldM = mat4x4<f32>(
    primitives[base + 0],
    primitives[base + 1],
    primitives[base + 2],
    primitives[base + 3]
  );
  let invM = mat4x4<f32>(
    primitives[base + 4],
    primitives[base + 5],
    primitives[base + 6],
    primitives[base + 7]
  );
  let params = primitives[base + 8];

  var lp = vec3<f32>(0.0);
  var nLocal = vec3<f32>(0.0, 1.0, 0.0);
  let su = surfRnd.x;
  let sv = surfRnd.y;

  if (primType == 1) {
    let z = 1.0 - 2.0 * su;
    let rxy = sqrt(max(0.0, 1.0 - z * z));
    let phi = 2.0 * PI * sv;
    nLocal = vec3<f32>(rxy * cos(phi), z, rxy * sin(phi));
    lp = nLocal * 0.5;
  } else if (primType == 2) {
    let sx = max(1e-4, length(worldM[0].xyz));
    let sy = max(1e-4, length(worldM[1].xyz));
    let sz = max(1e-4, length(worldM[2].xyz));
    let ax = sy * sz;
    let ay = sx * sz;
    let az = sx * sy;
    let totalHalfArea = max(1e-6, ax + ay + az);
    let rAxis = rand(seed) * totalHalfArea;
    let signFace = select(-1.0, 1.0, rand(seed) < 0.5);
    let a = su - 0.5;
    let b = sv - 0.5;
    if (rAxis < ax) {
      lp = vec3<f32>(signFace * 0.5, a, b);
      nLocal = vec3<f32>(signFace, 0.0, 0.0);
    } else if (rAxis < ax + ay) {
      lp = vec3<f32>(a, signFace * 0.5, b);
      nLocal = vec3<f32>(0.0, signFace, 0.0);
    } else {
      lp = vec3<f32>(a, b, signFace * 0.5);
      nLocal = vec3<f32>(0.0, 0.0, signFace);
    }
  } else if (primType == 3) {
    lp = vec3<f32>(su - 0.5, 0.0, sv - 0.5);
    nLocal = vec3<f32>(0.0, 1.0, 0.0);
  } else if (primType == 4) {
    let sx = max(1e-4, length(worldM[0].xyz));
    let sy = max(1e-4, length(worldM[1].xyz));
    let sz = max(1e-4, length(worldM[2].xyz));
    let rx = 0.5 * sx;
    let rz = 0.5 * sz;
    let capArea = PI * rx * rz;
    let latArea = PI * sqrt(2.0 * (rx * rx + rz * rz)) * sy;
    let latProb = latArea / max(1e-6, latArea + 2.0 * capArea);
    let pick = rand(seed);
    if (pick < latProb) {
      let phi = 2.0 * PI * su;
      nLocal = vec3<f32>(cos(phi), 0.0, sin(phi));
      lp = vec3<f32>(0.5 * nLocal.x, sv - 0.5, 0.5 * nLocal.z);
    } else {
      let rad = 0.5 * sqrt(su);
      let phi = 2.0 * PI * sv;
      let sySign = select(-1.0, 1.0, pick < latProb + 0.5 * (1.0 - latProb));
      lp = vec3<f32>(rad * cos(phi), sySign * 0.5, rad * sin(phi));
      nLocal = vec3<f32>(0.0, sySign, 0.0);
    }
  } else if (primType == 5) {
    let R = params.x;
    let r = params.y;
    let phi = 2.0 * PI * su;
    let theta = 2.0 * PI * sv;
    let ring = R + r * cos(theta);
    lp = vec3<f32>(ring * cos(phi), r * sin(theta), ring * sin(phi));
    nLocal = vec3<f32>(cos(theta) * cos(phi), sin(theta), cos(theta) * sin(phi));
  }

  let invM3 = mat3x3<f32>(invM[0].xyz, invM[1].xyz, invM[2].xyz);
  let lightPos = (worldM * vec4<f32>(lp, 1.0)).xyz;
  var lightN = normalize(transpose(invM3) * nLocal);
  if (primType == 3 && dot(lightN, refPos - lightPos) < 0.0) {
    lightN = -lightN;
  }

  var res: PrimLightResult;
  res.lightPos = lightPos;
  res.lightN = lightN;
  return res;
}

fn castRayCore(
  ray: Ray,
  maxDist: f32,
  filterMatID: i32,
  backfaceCull: bool,
  stopOnFirst: bool,
  bestHit: ptr<function, RayHit>
) -> bool {
  (*bestHit).position = vec3<f32>(0.0);
  (*bestHit).barycentrics = vec3<f32>(maxDist, 0.0, 0.0);
  (*bestHit).tri.vertexIndices = vec3<i32>(0);
  (*bestHit).tri.materialID = 0;
  (*bestHit).tri.needsBackface = 0;
  (*bestHit).tri.primType = 0;
  (*bestHit).tri.isTransmissive = 0;
  var found = false;

  let invDir = vec3<f32>(1.0) / (ray.direction + vec3<f32>(1e-9));
  var nodeStack: array<i32, 40>;
  var stackPtr: i32 = 0;
  nodeStack[stackPtr] = 0;
  stackPtr++;

  while (stackPtr > 0) {
    stackPtr--;
    let nodeIndex = nodeStack[stackPtr];
    let node = fetchNode(nodeIndex);

    let distToBox = intersectAABB(node.bounds, ray.origin, invDir);
    if (distToBox < (*bestHit).barycentrics.x) {
      if (node.triangleCount > 0) {
        for (var i: i32 = 0; i < node.triangleCount; i++) {
          let tri = fetchTriangle(node.leftChild + i);
          if (filterMatID >= 0 && tri.materialID != filterMatID) { continue; }
          if (tri.primType > 0) {
            var tPrim: f32 = 1e20;
            if (rayPrimitiveIntersect(ray, tri.primType, tri.vertexIndices.x, tri.needsBackface, &tPrim) && tPrim < (*bestHit).barycentrics.x) {
              (*bestHit).barycentrics = vec3<f32>(tPrim, 0.0, 0.0);
              (*bestHit).position = ray.origin + tPrim * ray.direction;
              (*bestHit).tri = tri;
              found = true;
              if (stopOnFirst) { return true; }
            }
          } else {
            var bary: vec3<f32>;
            if (rayTriangleIntersect(ray, tri, &bary) && bary.x < (*bestHit).barycentrics.x) {
              var accept = !backfaceCull || (tri.needsBackface == 1);
              if (!accept) {
                let idx = tri.vertexIndices;
                let v0 = fetchVertex(idx.x);
                let v1 = fetchVertex(idx.y);
                let v2 = fetchVertex(idx.z);
                let avgN = fetchNormal(idx.x) + fetchNormal(idx.y) + fetchNormal(idx.z);
                var geomN = cross(v1 - v0, v2 - v0);
                if (dot(geomN, avgN) < 0.0) { geomN = -geomN; }
                accept = dot(geomN, ray.direction) <= 0.0;
              }
              if (accept) {
                (*bestHit).barycentrics = bary;
                (*bestHit).position = ray.origin + bary.x * ray.direction;
                (*bestHit).tri = tri;
                found = true;
                if (stopOnFirst) { return true; }
              }
            }
          }
        }
      } else if (node.triangleCount < 0) {
        let leftIndex = node.leftChild;
        let rightIndex = -node.triangleCount;
        let distLeft = intersectAABB(fetchNode(leftIndex).bounds, ray.origin, invDir);
        let distRight = intersectAABB(fetchNode(rightIndex).bounds, ray.origin, invDir);
        if (distLeft > distRight) {
          if (distLeft < (*bestHit).barycentrics.x && stackPtr < 39) {
            nodeStack[stackPtr] = leftIndex;
            stackPtr++;
          }
          if (distRight < (*bestHit).barycentrics.x && stackPtr < 39) {
            nodeStack[stackPtr] = rightIndex;
            stackPtr++;
          }
        } else {
          if (distRight < (*bestHit).barycentrics.x && stackPtr < 39) {
            nodeStack[stackPtr] = rightIndex;
            stackPtr++;
          }
          if (distLeft < (*bestHit).barycentrics.x && stackPtr < 39) {
            nodeStack[stackPtr] = leftIndex;
            stackPtr++;
          }
        }
      }
    }
  }

  return found;
}

fn castRayFiltered(ray: Ray, filterMatID: i32) -> RayHit {
  var h: RayHit;
  if (!castRayCore(ray, 1e20, filterMatID, true, false, &h)) {
    h.barycentrics.x = 1e20;
  }
  return h;
}

fn castRay(ray: Ray) -> RayHit {
  return castRayFiltered(ray, -1);
}

fn castShadowRay(ray: Ray, maxDist: f32) -> bool {
  var h: RayHit;
  return castRayCore(ray, maxDist, -1, false, true, &h);
}

fn castShadowTransmittance(ray: Ray, maxDist: f32) -> vec3<f32> {
  if (u.ints2.y == 0) {
    return select(vec3<f32>(1.0), vec3<f32>(0.0), castShadowRay(ray, maxDist));
  }

  var trans = vec3<f32>(1.0);
  var remDist = maxDist;
  var cur = ray;

  for (var seg: i32 = 0; seg < 6; seg++) {
    var h: RayHit;
    if (!castRayCore(cur, remDist, -1, false, false, &h)) {
      return clamp(trans, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    if (h.tri.isTransmissive == 0) {
      return vec3<f32>(0.0);
    }

    let hDist = h.barycentrics.x;
    let hPos = h.position;
    let smat = fetchMaterial(h.tri.materialID);
    var sN: vec3<f32>;
    if (h.tri.primType > 0) {
      sN = evalPrimitiveHit(h.tri.primType, h.tri.vertexIndices.x, hPos).geomN;
    } else {
      let idx = h.tri.vertexIndices;
      let v0 = fetchVertex(idx.x);
      let v1 = fetchVertex(idx.y);
      let v2 = fetchVertex(idx.z);
      let avgN = fetchNormal(idx.x) + fetchNormal(idx.y) + fetchNormal(idx.z);
      let gN = cross(v1 - v0, v2 - v0);
      sN = select(normalize(avgN), normalize(gN), length(gN) > 1e-10);
      if (dot(sN, avgN) < 0.0) { sN = -sN; }
    }

    let isExit = dot(sN, cur.direction) > 0.0;
    let facingN = select(sN, -sN, isExit);
    let ndotl = clamp(abs(dot(facingN, cur.direction)), 0.02, 1.0);
    let r0 = (1.0 - smat.IOR) / (1.0 + smat.IOR);
    let fresnel = r0 * r0 + (1.0 - r0 * r0) * pow(max(0.0, 1.0 - ndotl), 5.0);
    let passT = clamp((1.0 - fresnel) * smat.transmission, 0.0, 1.0);

    if (isExit) {
      let absorbance = -log(max(smat.albedo, vec3<f32>(0.001)));
      trans *= exp(-absorbance * hDist);
      let roughAtten = mix(1.0, 0.35, clamp((smat.roughness - 0.05) * 1.4, 0.0, 1.0));
      trans *= passT * roughAtten;
    } else {
      trans *= passT;
    }

    if (max(trans.r, max(trans.g, trans.b)) < 1e-4) {
      return vec3<f32>(0.0);
    }

    cur.origin = hPos + cur.direction * (EPSILON * 2.5);
    remDist -= hDist + EPSILON * 2.5;
    if (remDist <= 0.002) {
      return clamp(trans, vec3<f32>(0.0), vec3<f32>(1.0));
    }
  }
  return clamp(trans, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn schlick(cosTheta: f32, F0: vec3<f32>) -> vec3<f32> {
  return F0 + (vec3<f32>(1.0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

fn evalThinFilmIridescence(cosTheta: f32, filmThicknessNm: f32, filmIOR: f32, baseF0: vec3<f32>) -> vec3<f32> {
  let sinThetaTSq = (1.0 - cosTheta * cosTheta) / (filmIOR * filmIOR);
  if (sinThetaTSq >= 1.0) { return vec3<f32>(1.0); }
  let cosThetaT = sqrt(max(0.0, 1.0 - sinThetaTSq));

  let r01 = (1.0 - filmIOR) / (1.0 + filmIOR);
  let R01 = r01 * r01;
  let F01 = R01 + (1.0 - R01) * pow(max(0.0, 1.0 - cosTheta), 5.0);
  let F12 = schlick(cosThetaT, baseF0);
  let R12 = max(F12, vec3<f32>(0.001));

  let opd = 2.0 * filmIOR * filmThicknessNm * cosThetaT;
  let wavelengths = vec3<f32>(650.0, 510.0, 475.0);
  let phase = (vec3<f32>(2.0 * PI * opd) / wavelengths) + vec3<f32>(PI);

  let sqrtR = 2.0 * sqrt(vec3<f32>(F01) * R12) * cos(phase);
  let num = vec3<f32>(F01) + R12 + sqrtR;
  let den = 1.0 + vec3<f32>(F01) * R12 + sqrtR;
  return clamp(num / max(den, vec3<f32>(1e-4)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn fogDensityAt(p: vec3<f32>) -> f32 {
  let fogRadius = u.fogColorRadius.w;
  let dCam = length(p - u.camPosFocus.xyz);
  if (dCam >= fogRadius) { return 0.0; }
  let radial = 1.0 - smoothstep(fogRadius * 0.15, fogRadius, dCam);
  let heightFactor = exp(-max(0.0, p.y) * u.fogParamsB.x);
  return u.lightFogA.w * radial * heightFactor;
}

fn intersectPlayerFogSphere(ray: Ray, tEnterOut: ptr<function, f32>, tExitOut: ptr<function, f32>) -> bool {
  let fogRadius = u.fogColorRadius.w;
  let oc = ray.origin - u.camPosFocus.xyz;
  let b = dot(oc, ray.direction);
  let c = dot(oc, oc) - fogRadius * fogRadius;
  let disc = b * b - c;
  if (disc < 0.0) { return false; }
  let s = sqrt(disc);
  *tEnterOut = max(0.0, -b - s);
  *tExitOut = -b + s;
  return *tExitOut > *tEnterOut;
}

fn fogTransmittance(a: vec3<f32>, b: vec3<f32>) -> f32 {
  if (u.ints3.x == 0 || u.lightFogA.w <= 1e-5) { return 1.0; }
  let diff = b - a;
  let len = length(diff);
  if (len < 1e-4) { return 1.0; }
  var seg: Ray;
  seg.origin = a;
  seg.direction = diff / len;
  var tEnter: f32 = 0.0;
  var tExit: f32 = 0.0;
  if (!intersectPlayerFogSphere(seg, &tEnter, &tExit)) { return 1.0; }
  tExit = min(tExit, len);
  if (tExit <= tEnter) { return 1.0; }

  let stepLen = (tExit - tEnter) / 6.0;
  var opticalDepth: f32 = 0.0;
  for (var k: i32 = 0; k < 6; k++) {
    let t = tEnter + (f32(k) + 0.5) * stepLen;
    opticalDepth += fogDensityAt(seg.origin + seg.direction * t) * stepLen;
  }
  return exp(-opticalDepth);
}

fn sampleLightIndex(seed: ptr<function, u32>) -> i32 {
  let targetRand = rand(seed);
  var lo: i32 = 0;
  var hi = max(0, u.ints2.x - 1);
  for (var iter: i32 = 0; iter < 16; iter++) {
    if (lo >= hi) { break; }
    let mid = (lo + hi) >> 1u;
    let cdf = fetchLight(mid).z;
    if (cdf < targetRand) { lo = mid + 1; }
    else { hi = mid; }
  }
  return lo;
}

fn evalSurfaceMixturePdf(info: NEEInfo, L: vec3<f32>) -> f32 {
  if (!info.isSurface) {
    return phaseHG(dot(-info.V, L), info.gAniso);
  }
  let cosSurf = max(0.0, dot(info.shadeN, L));
  if (cosSurf <= 1e-5) { return 0.0; }

  var pdf: f32 = 0.0;
  if (info.diffPdfWeight > 1e-5) {
    pdf += info.diffPdfWeight * (cosSurf / PI);
  }
  if (info.sheenPdfWeight > 1e-5) {
    pdf += info.sheenPdfWeight * (cosSurf / PI);
  }
  if (info.retroPdfWeight > 1e-5) {
    let VdotL = max(0.0, dot(info.V, L));
    let retroExp = mix(6.0, 48.0, 1.0 - info.roughness);
    let retroLobe = ((retroExp + 1.0) / (2.0 * PI)) * pow(max(VdotL, 0.0), retroExp);
    pdf += info.retroPdfWeight * retroLobe;
  }

  let Hsum = info.V + L;
  let hLen = length(Hsum);
  if (hLen > 1e-4) {
    let H = Hsum / hLen;
    if (info.specPdfWeight > 1e-5 && info.roughness >= 0.05) {
      let NdotH = max(1e-4, dot(info.shadeN, H));
      let NdotV = max(0.02, dot(info.shadeN, info.V));
      let r2 = max(0.002, info.roughness * info.roughness);
      var D: f32;
      var aAvg: f32;
      if (info.anisotropy > 0.001) {
        let aspect = sqrt(1.0 - 0.9 * clamp(info.anisotropy, 0.0, 0.98));
        let ax = max(0.002, r2 / aspect);
        let ay = max(0.002, r2 * aspect);
        let TdotH = dot(info.T, H);
        let BdotH = dot(info.B, H);
        let denom = (TdotH * TdotH) / (ax * ax) + (BdotH * BdotH) / (ay * ay) + NdotH * NdotH;
        D = 1.0 / max(1e-4, PI * ax * ay * denom * denom);
        aAvg = clamp(0.5 * (ax + ay), 0.002, 1.0);
      } else {
        let denom = NdotH * NdotH * (r2 * r2 - 1.0) + 1.0;
        D = (r2 * r2) / max(1e-4, PI * denom * denom);
        aAvg = r2;
      }
      let G1V = smithG1GGX(NdotV, aAvg);
      pdf += info.specPdfWeight * min(20.0, (G1V * D) / (4.0 * NdotV));
    }
    if (info.coatPdfWeight > 1e-5 && info.coatRoughness >= 0.05) {
      let NdotHc = max(1e-4, dot(info.geomN, H));
      let NdotVc = max(0.02, dot(info.geomN, info.V));
      let aC = max(0.002, info.coatRoughness * info.coatRoughness);
      let denomC = NdotHc * NdotHc * (aC * aC - 1.0) + 1.0;
      let DC = (aC * aC) / max(1e-4, PI * denomC * denomC);
      let G1Vc = smithG1GGX(NdotVc, aC);
      pdf += info.coatPdfWeight * min(20.0, (G1Vc * DC) / (4.0 * NdotVc));
    }
  }
  return max(0.0, pdf);
}

fn evalNEEBSDF(info: NEEInfo, L: vec3<f32>, cosSurf: f32, bsdfPdfOut: ptr<function, f32>) -> vec3<f32> {
  var bsdfVal = vec3<f32>(0.0);
  let bsdfPdf = evalSurfaceMixturePdf(info, L);
  *bsdfPdfOut = bsdfPdf;

  if (info.isSurface) {
    let diffLum = max(info.diffColor.r, max(info.diffColor.g, info.diffColor.b));
    if (diffLum > 1e-4) {
      bsdfVal += info.diffColor / PI;
    }

    let Hsum = info.V + L;
    let hLen = length(Hsum);
    let H = select(info.shadeN, Hsum / hLen, hLen > 1e-4);
    let VdotH = max(0.05, dot(info.V, H));

    if (info.sheen > 0.001 && hLen > 1e-4) {
      let NdotH = clamp(dot(info.shadeN, H), 0.0, 1.0);
      let NdotV = max(0.05, dot(info.shadeN, info.V));
      let Dsheen = evalCharlieSheen(info.sheenRoughness, NdotH);
      let sheenTerm = Dsheen / (4.0 * max(0.1, NdotV + cosSurf - NdotV * cosSurf));
      bsdfVal += info.sheen * info.sheenColor * sheenTerm;
    }

    if (info.retroreflection > 0.001) {
      let VdotL = max(0.0, dot(info.V, L));
      let retroExp = mix(6.0, 48.0, 1.0 - info.roughness);
      let retroLobe = ((retroExp + 1.0) / (2.0 * PI)) * pow(max(VdotL, 0.0), retroExp);
      bsdfVal += info.retroreflection * info.specColor * retroLobe;
    }

    if (info.specWeight > 0.001 && info.roughness >= 0.05 && hLen > 1e-4) {
      let NdotH = max(1e-4, dot(info.shadeN, H));
      let NdotV = max(0.05, dot(info.shadeN, info.V));
      let NdotL = max(0.05, cosSurf);
      let r2 = max(0.002, info.roughness * info.roughness);
      var D: f32;
      var aAvg: f32;
      if (info.anisotropy > 0.001) {
        let aspect = sqrt(1.0 - 0.9 * clamp(info.anisotropy, 0.0, 0.98));
        let ax = max(0.002, r2 / aspect);
        let ay = max(0.002, r2 * aspect);
        let TdotH = dot(info.T, H);
        let BdotH = dot(info.B, H);
        let denom = (TdotH * TdotH) / (ax * ax) + (BdotH * BdotH) / (ay * ay) + NdotH * NdotH;
        D = 1.0 / max(1e-4, PI * ax * ay * denom * denom);
        aAvg = clamp(0.5 * (ax + ay), 0.002, 1.0);
      } else {
        let denom = NdotH * NdotH * (r2 * r2 - 1.0) + 1.0;
        D = (r2 * r2) / max(1e-4, PI * denom * denom);
        aAvg = r2;
      }
      let a2 = aAvg * aAvg;
      let visV = NdotV + sqrt(a2 + (1.0 - a2) * NdotV * NdotV);
      let visL = NdotL + sqrt(a2 + (1.0 - a2) * NdotL * NdotL);
      let vis = 1.0 / max(0.02, visV * visL);
      var F_spec = schlick(VdotH, info.F0);
      if (info.iridescence > 0.001) {
        F_spec = mix(
          F_spec,
          evalThinFilmIridescence(VdotH, info.iridescenceThickness, info.iridescenceIOR, info.F0),
          info.iridescence
        );
      }
      bsdfVal += info.specWeight * F_spec * min(20.0, D * vis);
    }

    if (info.coatWeight > 0.001 && info.coatRoughness >= 0.05 && hLen > 1e-4) {
      let NdotHc = max(1e-4, dot(info.geomN, H));
      let NdotVc = max(0.05, dot(info.geomN, info.V));
      let NdotLc = max(0.05, dot(info.geomN, L));
      let aC = max(0.002, info.coatRoughness * info.coatRoughness);
      let denomC = NdotHc * NdotHc * (aC * aC - 1.0) + 1.0;
      let DC = (aC * aC) / max(1e-4, PI * denomC * denomC);
      let a2C = aC * aC;
      let visVC = NdotVc + sqrt(a2C + (1.0 - a2C) * NdotVc * NdotVc);
      let visLC = NdotLc + sqrt(a2C + (1.0 - a2C) * NdotLc * NdotLc);
      let visC = 1.0 / max(0.02, visVC * visLC);
      var F_coat = schlick(VdotH, vec3<f32>(0.04));
      if (info.iridescence > 0.001) {
        F_coat = mix(
          F_coat,
          evalThinFilmIridescence(VdotH, info.iridescenceThickness, info.iridescenceIOR, vec3<f32>(0.04)),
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

struct ReservoirEval {
  unshadowedContrib: vec3<f32>,
  targetPdf: f32,
  L: vec3<f32>,
  dist: f32,
};

fn evalReservoirUnshadowed(info: NEEInfo, res: Reservoir) -> ReservoirEval {
  var outEval: ReservoirEval;
  outEval.unshadowedContrib = vec3<f32>(0.0);
  outEval.targetPdf = 0.0;
  outEval.L = vec3<f32>(0.0, 1.0, 0.0);
  outEval.dist = 1e10;

  let kind = i32(round(res.posOrDirKind.w));
  if (kind <= 0) {
    return outEval;
  }

  if (kind == 1) {
    let toLight = res.posOrDirKind.xyz - info.pos;
    let distSq = dot(toLight, toLight);
    let dist = sqrt(distSq);
    if (dist < 0.004) { return outEval; }
    let L = toLight / dist;
    let cosLight = dot(res.normalSrcPdf.xyz, -L);
    if (cosLight <= 0.001) { return outEval; }
    let cosSurf = dot(info.shadeN, L);
    if (cosSurf <= 0.001 || dot(info.geomN, L) <= 0.001) { return outEval; }

    let angleFactor = pow(clamp(cosLight, 0.0, 1.0), res.emitFocus.w);
    let lightEmit = res.emitFocus.rgb * angleFactor;
    let lightPdfSA = (distSq * max(1e-7, res.normalSrcPdf.w)) / cosLight;

    var bsdfPdf: f32 = 0.0;
    let bsdfVal = evalNEEBSDF(info, L, cosSurf, &bsdfPdf);
    if (bsdfPdf < 1e-6) { return outEval; }

    let wNEE = (lightPdfSA * lightPdfSA) / (lightPdfSA * lightPdfSA + bsdfPdf * bsdfPdf + 1e-8);
    let contrib = bsdfVal * cosSurf * lightEmit * (wNEE * cosLight / max(1e-6, distSq));
    let tPdf = luminance(contrib);
    if (tPdf <= 1e-7) { return outEval; }

    outEval.unshadowedContrib = contrib;
    outEval.targetPdf = tPdf;
    outEval.L = L;
    outEval.dist = dist;
    return outEval;
  }

  let L = normalize(res.posOrDirKind.xyz);
  let cosSurf = dot(info.shadeN, L);
  if (cosSurf <= 0.001 || dot(info.geomN, L) <= 0.001) { return outEval; }

  let envPdfSA = max(1e-7, res.normalSrcPdf.w);
  var bsdfPdf: f32 = 0.0;
  let bsdfVal = evalNEEBSDF(info, L, cosSurf, &bsdfPdf);
  if (bsdfPdf < 1e-6) { return outEval; }

  let wNEE = (envPdfSA * envPdfSA) / (envPdfSA * envPdfSA + bsdfPdf * bsdfPdf + 1e-8);
  let contrib = bsdfVal * cosSurf * res.emitFocus.rgb * wNEE;
  let tPdf = luminance(contrib);
  if (tPdf <= 1e-7) { return outEval; }

  outEval.unshadowedContrib = contrib;
  outEval.targetPdf = tPdf;
  outEval.L = L;
  outEval.dist = 1e10;
  return outEval;
}

fn evalReservoirTransmittance(
  surfPos: vec3<f32>,
  geomN: vec3<f32>,
  res: Reservoir,
  evalRes: ReservoirEval
) -> vec3<f32> {
  let kind = i32(round(res.posOrDirKind.w));
  if (kind <= 0 || evalRes.targetPdf <= 1e-7) {
    return vec3<f32>(0.0);
  }
  let shadowOrigin = surfPos + geomN * (EPSILON * 2.0);
  let maxShadowDist = select(1e10, evalRes.dist - 0.003, kind == 1);
  let shadowTrans = castShadowTransmittance(Ray(shadowOrigin, evalRes.L), maxShadowDist);
  if (max(shadowTrans.r, max(shadowTrans.g, shadowTrans.b)) < 1e-4) {
    return vec3<f32>(0.0);
  }
  let fogEnd = select(shadowOrigin + evalRes.L * 250.0, res.posOrDirKind.xyz, kind == 1);
  let fogTrans = fogTransmittance(shadowOrigin, fogEnd);
  if (fogTrans < 1e-4) {
    return vec3<f32>(0.0);
  }
  return shadowTrans * fogTrans;
}
`;

export function buildTracerComputeWGSL(maxBounces = 32): string {
  const safeMaxBounces = Math.max(1, Math.min(32, Math.floor(maxBounces)));
  return /* wgsl */ `
const MAX_BOUNCES: i32 = ${safeMaxBounces};
${WGSL_COMMON_TYPES}

@group(0) @binding(0) var<uniform> u: TracerUniforms;
@group(0) @binding(1) var prevAccum: texture_2d<f32>;
@group(0) @binding(2) var prevMoments: texture_2d<f32>;
@group(0) @binding(3) var prevNormalDepth: texture_2d<f32>;
@group(0) @binding(4) var prevAlbedoRough: texture_2d<f32>;
@group(0) @binding(5) var outAccum: texture_storage_2d<rgba32float, write>;
@group(0) @binding(6) var outMoments: texture_storage_2d<rgba32float, write>;
@group(0) @binding(7) var outNormalDepth: texture_storage_2d<rgba32float, write>;
@group(0) @binding(8) var outAlbedoRough: texture_storage_2d<rgba32float, write>;

@group(1) @binding(0) var<storage, read> vertNormals: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read> uvTangents: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read> triangles: array<vec4<i32>>;
@group(1) @binding(3) var<storage, read> primitives: array<vec4<f32>>;
@group(1) @binding(4) var<storage, read> matLights: array<vec4<f32>>;
@group(1) @binding(5) var<storage, read> nodes: array<vec4<f32>>;
@group(1) @binding(6) var<storage, read_write> gbuffer: array<RestirGBufPixel>;

@group(2) @binding(0) var surfaceMaps: texture_2d_array<f32>;
@group(2) @binding(1) var surfaceSampler: sampler;
@group(2) @binding(2) var envTex: texture_2d<f32>;
@group(2) @binding(3) var envSampler: sampler;
@group(2) @binding(4) var envCdfTex: texture_2d<f32>;

${WGSL_COMMON_FETCH_AND_NEE}

fn fetchUV(idx: i32) -> vec2<f32> {
  return uvTangents[idx].xy;
}

fn fetchTangent(idx: i32) -> vec4<f32> {
  return uvTangents[u.ints3.y + idx];
}

fn evalCustomHDRIPdf(dir: vec3<f32>) -> f32 {
  if (u.ints1.z == 0) {
    return 0.0;
  }
  let euv = dirToEquirectUV(dir);
  let cell = clamp(vec2<i32>(euv * vec2<f32>(256.0, 128.0)), vec2<i32>(0), vec2<i32>(255, 127));
  let pCell = textureLoad(envCdfTex, cell, 0).g;
  let sinTheta = max(1e-4, sin(clamp(euv.y, 0.0005, 0.9995) * PI));
  return (pCell * 256.0 * 128.0) / (2.0 * PI * PI * sinTheta);
}

fn sampleHDRI(direction: vec3<f32>, allowSunDisk: bool, maxSunDisk: f32) -> vec3<f32> {
  let envPreset = u.ints1.y;
  let envIntensity = u.envParams.y;
  let sunDir = u.sunDirIntensity.xyz;
  let sunIntensity = u.sunDirIntensity.w;
  let skyTurbidity = u.envParams.w;

  if (envPreset == 5 && u.ints1.z == 1) {
    let euv = dirToEquirectUV(direction);
    return textureSampleLevel(envTex, envSampler, euv, 0.0).rgb * envIntensity;
  }
  if (envPreset == 4) {
    let d = normalize(direction);
    let skyUV = vec2<f32>(
      fract(atan2(d.z, d.x) / (2.0 * PI) + 0.5),
      clamp(acos(clamp(d.y, -1.0, 1.0)) / PI, 0.0005, 0.9995)
    );
    var skyColor = textureSampleLevel(envTex, envSampler, skyUV, 0.0).rgb;
    if (allowSunDisk && d.y >= -0.02 && dot(d, sunDir) >= SUN_COS_MAX) {
      let sunTrans = nishitaSunTransmittance(sunDir, skyTurbidity);
      var sunDisk = (sunTrans * (8.5 * sunIntensity)) / SUN_OMEGA;
      if (maxSunDisk > 0.0) {
        sunDisk = clampFirefly(sunDisk, maxSunDisk);
      }
      skyColor += sunDisk;
    }
    return skyColor * envIntensity;
  }
  if (envPreset == 3) {
    return vec3<f32>(0.03, 0.035, 0.045) * envIntensity;
  }
  let y = clamp(direction.y, -1.0, 1.0);
  if (envPreset == 1) {
    let skyLow = vec3<f32>(1.1, 0.48, 0.24);
    let skyHigh = vec3<f32>(0.18, 0.32, 0.65);
    let ground = vec3<f32>(0.09, 0.08, 0.07);
    let sky = select(
      mix(skyLow * 0.4, ground, clamp(-y * 4.0, 0.0, 1.0)),
      mix(skyLow, skyHigh, pow(max(y, 0.0), 0.55)),
      y >= 0.0
    );
    let sDir = normalize(vec3<f32>(0.55, 0.25, 0.78));
    let sun = pow(max(0.0, dot(direction, sDir)), 180.0) * 14.0;
    return (sky + vec3<f32>(1.0, 0.85, 0.65) * sun) * envIntensity;
  }
  if (envPreset == 2) {
    let sky = select(vec3<f32>(0.02), mix(vec3<f32>(0.04, 0.07, 0.14), vec3<f32>(0.01, 0.02, 0.05), y), y >= 0.0);
    let moonDir = normalize(vec3<f32>(-0.4, 0.6, 0.65));
    let moon = pow(max(0.0, dot(direction, moonDir)), 240.0) * 8.0;
    return (sky + vec3<f32>(0.75, 0.85, 1.0) * moon) * envIntensity;
  }
  let horizon = vec3<f32>(0.32, 0.36, 0.42);
  let zenith = vec3<f32>(0.55, 0.68, 0.88);
  let ground = vec3<f32>(0.10, 0.10, 0.12);
  let sky = select(
    mix(horizon * 0.5, ground, clamp(-y * 3.0, 0.0, 1.0)),
    mix(horizon, zenith, pow(max(y, 0.0), 0.6)),
    y >= 0.0
  );
  let keyDir = normalize(vec3<f32>(-0.6, 0.7, -0.35));
  let softbox = smoothstep(0.92, 0.985, dot(direction, keyDir)) * 3.2;
  return (sky + vec3<f32>(1.0, 0.96, 0.9) * softbox) * envIntensity;
}

struct PrimaryRayResult {
  ray: Ray,
  pinholeDir: vec3<f32>,
};

fn getPrimaryRay(id: vec2<i32>, aaJitter: vec2<f32>, dofRnd: vec2<f32>) -> PrimaryRayResult {
  let uv = (vec2<f32>(id) + aaJitter) / u.resAndPlane.xy;
  let screenCoords = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);

  let xWorld = screenCoords.x * (u.resAndPlane.z * 0.5);
  let yWorld = screenCoords.y * (u.resAndPlane.w * 0.5);
  let camPos = u.camPosFocus.xyz;
  let camForward = u.camFwdAper.xyz;
  let camRight = u.camRightAperRot.xyz;
  let camUp = u.camUpAmbientIor.xyz;
  let pointOnPlane = camPos + camForward + xWorld * camRight + yWorld * camUp;
  let pinholeDir = normalize(pointOnPlane - camPos);

  let focalPoint = camPos + pinholeDir * u.camPosFocus.w;
  let lensOffset = sampleApertureDisk2D(dofRnd) * u.camFwdAper.w;

  let newOrigin = camPos + camRight * lensOffset.x + camUp * lensOffset.y;
  let rayDirection = normalize(focalPoint - newOrigin);

  var outRes: PrimaryRayResult;
  outRes.ray.origin = newOrigin;
  outRes.ray.direction = rayDirection;
  outRes.pinholeDir = pinholeDir;
  return outRes;
}

fn sampleEnvNEE(info: NEEInfo, envRnd: vec2<f32>, seed: ptr<function, u32>) -> vec3<f32> {
  if (u.ints1.w == 0 || u.envParams.y <= 1e-4) {
    return vec3<f32>(0.0);
  }

  let envPreset = u.ints1.y;
  let sunDir = u.sunDirIntensity.xyz;
  let sunIntensity = u.sunDirIntensity.w;
  let envIntensity = u.envParams.y;
  let skyTurbidity = u.envParams.w;

  var L = vec3<f32>(0.0, 1.0, 0.0);
  var envRad = vec3<f32>(0.0);
  var envPdfSA: f32 = 0.0;

  if (envPreset == 4 && sunDir.y >= -0.02) {
    let cosTheta = mix(SUN_COS_MAX, 1.0, envRnd.x);
    let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    let phi = 2.0 * PI * envRnd.y;

    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(sunDir.z) < 0.999);
    let tanS = normalize(cross(up, sunDir));
    let bitS = cross(sunDir, tanS);
    L = normalize(tanS * (sinTheta * cos(phi)) + bitS * (sinTheta * sin(phi)) + sunDir * cosTheta);
    envRad = nishitaSunTransmittance(L, skyTurbidity) * (8.5 * sunIntensity * envIntensity / SUN_OMEGA);
    envPdfSA = 1.0 / SUN_OMEGA;
  } else if (envPreset == 5 && u.ints1.z == 1) {
    let rRow = envRnd.x;
    var loY: i32 = 0;
    var hiY: i32 = 127;
    for (var it: i32 = 0; it < 7; it++) {
      let mid = (loY + hiY) >> 1u;
      let cdfY = textureLoad(envCdfTex, vec2<i32>(mid, 128), 0).r;
      if (cdfY < rRow) { loY = mid + 1; } else { hiY = mid; }
    }
    let row = clamp(loY, 0, 127);

    let rCol = envRnd.y;
    var loX: i32 = 0;
    var hiX: i32 = 255;
    for (var it: i32 = 0; it < 8; it++) {
      let mid = (loX + hiX) >> 1u;
      let cdfX = textureLoad(envCdfTex, vec2<i32>(mid, row), 0).r;
      if (cdfX < rCol) { loX = mid + 1; } else { hiX = mid; }
    }
    let col = clamp(loX, 0, 255);

    let euv = vec2<f32>(
      (f32(col) + rand(seed)) / 256.0,
      (f32(row) + rand(seed)) / 128.0
    );
    L = equirectUVToDir(euv);
    let pCell = textureLoad(envCdfTex, vec2<i32>(col, row), 0).g;
    let sinTheta = max(1e-4, sin(clamp(euv.y, 0.0005, 0.9995) * PI));
    envPdfSA = (pCell * 256.0 * 128.0) / (2.0 * PI * PI * sinTheta);
    if (envPdfSA < 1e-7) { return vec3<f32>(0.0); }
    envRad = textureSampleLevel(envTex, envSampler, euv, 0.0).rgb * envIntensity;
  } else {
    return vec3<f32>(0.0);
  }

  let cosSurf = select(1.0, dot(info.shadeN, L), info.isSurface);
  if (info.isSurface && (cosSurf <= 0.001 || dot(info.geomN, L) <= 0.001)) {
    return vec3<f32>(0.0);
  }

  let shadowOrigin = select(info.pos, info.pos + info.geomN * (EPSILON * 2.0), info.isSurface);
  let shadowTrans = castShadowTransmittance(Ray(shadowOrigin, L), 1e10);
  if (max(shadowTrans.r, max(shadowTrans.g, shadowTrans.b)) < 1e-4) {
    return vec3<f32>(0.0);
  }

  let fogTrans = fogTransmittance(shadowOrigin, shadowOrigin + L * 250.0);
  if (fogTrans < 1e-4) { return vec3<f32>(0.0); }

  var bsdfPdf: f32 = 0.0;
  let bsdfVal = evalNEEBSDF(info, L, cosSurf, &bsdfPdf);
  if (bsdfPdf < 1e-6) { return vec3<f32>(0.0); }

  let wNEE = (envPdfSA * envPdfSA) / (envPdfSA * envPdfSA + bsdfPdf * bsdfPdf + 1e-8);
  return bsdfVal * cosSurf * envRad * shadowTrans * fogTrans * (wNEE / envPdfSA);
}

fn sampleLightNEE(info: NEEInfo, envRnd: vec2<f32>, areaRnd: vec2<f32>, seed: ptr<function, u32>) -> vec3<f32> {
  let total = sampleEnvNEE(info, envRnd, seed);
  if (u.ints1.w == 0 || u.ints2.x <= 0 || u.lightFogA.x <= 1e-6) {
    return total;
  }

  let lightEntryIdx = sampleLightIndex(seed);
  let lightEntry = fetchLight(lightEntryIdx);
  let triIdx = i32(round(lightEntry.x));
  let lightPdfArea = max(1e-7, lightEntry.w);
  let lTri = fetchTriangle(triIdx);
  let lMat = fetchMaterial(lTri.materialID);

  var lightPos: vec3<f32>;
  var lightN: vec3<f32>;
  if (lTri.primType > 0) {
    let pRes = samplePrimitiveLightPoint(lTri.primType, lTri.vertexIndices.x, info.pos, areaRnd, seed);
    lightPos = pRes.lightPos;
    lightN = pRes.lightN;
  } else {
    let lv0 = fetchVertex(lTri.vertexIndices.x);
    let lv1 = fetchVertex(lTri.vertexIndices.y);
    let lv2 = fetchVertex(lTri.vertexIndices.z);
    lightPos = sampleTrianglePoint2D(lv0, lv1, lv2, areaRnd);

    let ln0 = fetchNormal(lTri.vertexIndices.x);
    let ln1 = fetchNormal(lTri.vertexIndices.y);
    let ln2 = fetchNormal(lTri.vertexIndices.z);
    let avgLN = ln0 + ln1 + ln2;
    lightN = normalize(cross(lv1 - lv0, lv2 - lv0));
    if (dot(lightN, avgLN) < 0.0) { lightN = -lightN; }
  }

  let toLight = lightPos - info.pos;
  let distSq = dot(toLight, toLight);
  let dist = sqrt(distSq);
  if (dist < 0.004) { return total; }
  let L = toLight / dist;

  let cosLight = dot(lightN, -L);
  if (cosLight <= 0.001) { return total; }

  let cosSurf = select(1.0, dot(info.shadeN, L), info.isSurface);
  if (info.isSurface && (cosSurf <= 0.001 || dot(info.geomN, L) <= 0.001)) { return total; }

  let shadowOrigin = select(info.pos, info.pos + info.geomN * (EPSILON * 2.0), info.isSurface);
  let shadowTrans = castShadowTransmittance(Ray(shadowOrigin, L), dist - 0.003);
  if (max(shadowTrans.r, max(shadowTrans.g, shadowTrans.b)) < 1e-4) {
    return total;
  }

  let fogTrans = fogTransmittance(shadowOrigin, lightPos);
  if (fogTrans < 1e-4) { return total; }

  let angleFactor = pow(clamp(cosLight, 0.0, 1.0), lMat.focusPower);
  let lightEmit = lMat.albedo * lMat.emissionIntensity * angleFactor * (lMat.focusPower + 1.0);

  let lightPdfSA = (distSq * lightPdfArea) / cosLight;
  var bsdfPdf: f32 = 0.0;
  let bsdfVal = evalNEEBSDF(info, L, cosSurf, &bsdfPdf);

  if (bsdfPdf < 1e-6) { return total; }
  let wNEE = (lightPdfSA * lightPdfSA) / (lightPdfSA * lightPdfSA + bsdfPdf * bsdfPdf + 1e-8);
  return total + bsdfVal * cosSurf * lightEmit * shadowTrans * fogTrans * (wNEE / max(1e-6, lightPdfSA));
}

fn traceRay(
  rayIn: Ray,
  pxHash: u32,
  sampleIdx: u32,
  seed: ptr<function, u32>
) -> TraceResult {
  var ray = rayIn;
  var incomingLight = vec3<f32>(0.0);
  var rayThroughput = vec3<f32>(1.0);

  var outRes: TraceResult;
  outRes.firstHitNormal = vec3<f32>(0.0);
  outRes.firstHitAlbedo = vec3<f32>(0.0);
  outRes.firstHitRoughness = 1.0;
  outRes.firstHitDepth = 1e4;
  outRes.hasReSTIRSurface = false;
  var emptyNEE: NEEInfo;
  outRes.surfNEE = emptyNEE;

  var lastBounceSpecular = true;
  var seenNonSpecular = false;
  var appliedSpectral = false;
  var pathLambda: f32 = -1.0;
  var prevPdfBRDF: f32 = 1.0;

  let maxBounces = u.ints0.z;
  let enableNEE = u.ints1.w;
  let envPreset = u.ints1.y;
  let sunDir = u.sunDirIntensity.xyz;
  let sunIntensity = u.sunDirIntensity.w;
  let skyTurbidity = u.envParams.w;
  let envIntensity = u.envParams.y;
  let ambientIOR = u.camUpAmbientIor.w;

  for (var i: i32 = 0; i < MAX_BOUNCES; i++) {
    if (i >= maxBounces) { break; }

    let hit = castRay(ray);
    let hitDist = hit.barycentrics.x;

    // Volumetric Fog around player
    if (u.ints3.x == 1 && u.lightFogA.w > 1e-5) {
      var tEnter: f32 = 0.0;
      var tExit: f32 = 0.0;
      if (intersectPlayerFogSphere(ray, &tEnter, &tExit)) {
        let tMax = min(tExit, hitDist);
        if (tMax > tEnter) {
          var t = tEnter;
          var scattered = false;
          for (var fogStep: i32 = 0; fogStep < 24; fogStep++) {
            t += -log(max(1e-5, rand(seed))) / u.lightFogA.w;
            if (t >= tMax) { break; }
            let samplePos = ray.origin + ray.direction * t;
            let localDensity = fogDensityAt(samplePos);
            if (rand(seed) < (localDensity / u.lightFogA.w)) {
              var fogNEE: NEEInfo;
              fogNEE.isSurface = false;
              fogNEE.pos = samplePos;
              fogNEE.shadeN = vec3<f32>(0.0);
              fogNEE.geomN = vec3<f32>(0.0);
              fogNEE.V = -ray.direction;
              fogNEE.T = vec3<f32>(1.0, 0.0, 0.0);
              fogNEE.B = vec3<f32>(0.0, 0.0, 1.0);
              fogNEE.diffColor = u.fogColorRadius.xyz;
              fogNEE.diffPdfWeight = 0.0;
              fogNEE.F0 = vec3<f32>(0.0);
              fogNEE.specColor = vec3<f32>(0.0);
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
              fogNEE.sheenColor = vec3<f32>(0.0);
              fogNEE.sheenRoughness = 0.5;
              fogNEE.sheenPdfWeight = 0.0;
              fogNEE.retroreflection = 0.0;
              fogNEE.retroPdfWeight = 0.0;
              fogNEE.gAniso = u.fogParamsB.y;
              let fe0 = vec2<f32>(rand(seed), rand(seed));
              let fa0 = vec2<f32>(rand(seed), rand(seed));
              incomingLight += clampFirefly(
                rayThroughput * sampleLightNEE(fogNEE, fe0, fa0, seed),
                select(6.0, 12.0, i == 0)
              );

              let nextDir = sampleHG(ray.direction, u.fogParamsB.y, seed);
              prevPdfBRDF = phaseHG(dot(ray.direction, nextDir), u.fogParamsB.y);
              lastBounceSpecular = false;
              seenNonSpecular = true;
              ray.origin = samplePos;
              ray.direction = nextDir;
              rayThroughput *= u.fogColorRadius.xyz;
              scattered = true;
              break;
            }
          }
          if (scattered) {
            let surv = clamp(max(rayThroughput.r, max(rayThroughput.g, rayThroughput.b)), 0.05, 1.0);
            if (rand(seed) > surv) { break; }
            rayThroughput = clampFirefly(rayThroughput * (1.0 / surv), 4.0);
            continue;
          }
        }
      }
    }

    if (hitDist >= 1e19) {
      let allowSun = (i == 0) || (enableNEE == 0) || lastBounceSpecular;
      let sunCap = select(select(10.0, 5.0, seenNonSpecular) * max(0.5, sunIntensity), -1.0, i == 0);
      var skyVal = sampleHDRI(ray.direction, allowSun, sunCap);
      if (envPreset == 4 && enableNEE == 1 && !lastBounceSpecular && dot(ray.direction, sunDir) >= SUN_COS_MAX && ray.direction.y >= -0.02) {
        let sunPdfSA = 1.0 / SUN_OMEGA;
        let wBRDF = (prevPdfBRDF * prevPdfBRDF) / (prevPdfBRDF * prevPdfBRDF + sunPdfSA * sunPdfSA + 1e-8);
        let sunTrans = nishitaSunTransmittance(ray.direction, skyTurbidity);
        let misSun = (sunTrans * (8.5 * sunIntensity * envIntensity / SUN_OMEGA)) * wBRDF;
        skyVal += clampFirefly(misSun, select(10.0, 5.0, seenNonSpecular) * max(0.5, sunIntensity));
      } else if (envPreset == 5 && u.ints1.z == 1 && enableNEE == 1 && i >= 1 && !lastBounceSpecular) {
        let envPdfSA = evalCustomHDRIPdf(ray.direction);
        let wBRDF = (prevPdfBRDF * prevPdfBRDF) / (prevPdfBRDF * prevPdfBRDF + envPdfSA * envPdfSA + 1e-8);
        skyVal *= wBRDF;
      }
      var skyContrib = skyVal * rayThroughput;
      if (i >= 1) {
        skyContrib = clampFirefly(skyContrib, select(10.0, 6.0, seenNonSpecular));
      }
      incomingLight += skyContrib;
      break;
    }

    let mat = fetchMaterial(hit.tri.materialID);

    var N: vec3<f32>;
    var geometricN: vec3<f32>;
    var pixelUV: vec2<f32>;
    var tangentT = vec3<f32>(1.0, 0.0, 0.0);
    var tangentB = vec3<f32>(0.0, 0.0, 1.0);

    if (hit.tri.primType > 0) {
      let pe = evalPrimitiveHit(hit.tri.primType, hit.tri.vertexIndices.x, hit.position);
      geometricN = pe.geomN;
      N = geometricN;
      pixelUV = pe.uv * mat.tiling;
      tangentT = pe.tanT;
      tangentB = pe.tanB;

      if (mat.normalMapID >= 0) {
        let layer = 16 + clamp(mat.normalMapID, 0, 15);
        let mapVal = textureSampleLevel(surfaceMaps, surfaceSampler, pixelUV, layer, 0.0).rgb;
        let localNormal = mapVal * 2.0 - vec3<f32>(1.0);
        N = normalize(tangentT * localNormal.x + tangentB * localNormal.y + N * localNormal.z);
        tangentT = normalize(tangentT - dot(tangentT, N) * N);
        tangentB = normalize(cross(N, tangentT));
      }
    } else {
      let vertInd = hit.tri.vertexIndices;
      let bary = vec3<f32>(1.0 - hit.barycentrics.y - hit.barycentrics.z, hit.barycentrics.y, hit.barycentrics.z);

      let v0 = fetchVertex(vertInd.x);
      let v1 = fetchVertex(vertInd.y);
      let v2 = fetchVertex(vertInd.z);
      let n0 = fetchNormal(vertInd.x);
      let n1 = fetchNormal(vertInd.y);
      let n2 = fetchNormal(vertInd.z);
      let uv0 = fetchUV(vertInd.x);
      let uv1 = fetchUV(vertInd.y);
      let uv2 = fetchUV(vertInd.z);

      N = normalize(n0 * bary.x + n1 * bary.y + n2 * bary.z);
      let geomCross = cross(v1 - v0, v2 - v0);
      geometricN = select(N, normalize(geomCross), length(geomCross) > 1e-10);
      if (dot(geometricN, n0 + n1 + n2) < 0.0) { geometricN = -geometricN; }

      pixelUV = (uv0 * bary.x + uv1 * bary.y + uv2 * bary.z) * mat.tiling;

      if (mat.normalMapID >= 0 || mat.anisotropy > 0.001) {
        let t0 = fetchTangent(vertInd.x);
        let t1 = fetchTangent(vertInd.y);
        let t2 = fetchTangent(vertInd.z);
        let interTan = t0 * bary.x + t1 * bary.y + t2 * bary.z;
        let fallbackT = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(N.y) < 0.99);
        let rawT = select(fallbackT, normalize(interTan.xyz), length(interTan.xyz) > 1e-5);
        let signB = select(1.0, -1.0, interTan.w < 0.0);
        tangentT = normalize(rawT - dot(rawT, N) * N);
        tangentB = normalize(cross(N, tangentT) * signB);

        if (mat.normalMapID >= 0) {
          let layer = 16 + clamp(mat.normalMapID, 0, 15);
          let mapVal = textureSampleLevel(surfaceMaps, surfaceSampler, pixelUV, layer, 0.0).rgb;
          let localNormal = mapVal * 2.0 - vec3<f32>(1.0);
          N = normalize(tangentT * localNormal.x + tangentB * localNormal.y + N * localNormal.z);
          tangentT = normalize(tangentT - dot(tangentT, N) * N);
          tangentB = normalize(cross(N, tangentT) * signB);
        }
      }
    }

    var albedo = mat.albedo;
    var roughness = mat.roughness;
    var metallic = mat.metallic;

    if (mat.albedoMapID >= 0) {
      let layer = clamp(mat.albedoMapID, 0, 15);
      let sampled = max(textureSampleLevel(surfaceMaps, surfaceSampler, pixelUV, layer, 0.0).rgb, vec3<f32>(0.0));
      albedo *= pow(sampled, vec3<f32>(2.2));
    }
    if (mat.roughnessMapID >= 0) {
      let layer = 32 + clamp(mat.roughnessMapID, 0, 15);
      let rTex = textureSampleLevel(surfaceMaps, surfaceSampler, pixelUV, layer, 0.0).r;
      roughness = clamp(rTex * max(0.05, roughness), 0.02, 1.0);
    }
    if (mat.metallicMapID >= 0) {
      let layer = 48 + clamp(mat.metallicMapID, 0, 15);
      let mTex = textureSampleLevel(surfaceMaps, surfaceSampler, pixelUV, layer, 0.0).r;
      metallic = clamp(select(mTex, metallic * mTex, metallic > 0.01), 0.0, 1.0);
    }

    var localP = hit.position;
    if (mat.procType > 0 || mat.flakeAmount > 0.001) {
      let dPos = hit.position - mat.objPos;
      localP = vec3<f32>(dot(mat.invRot0, dPos), dot(mat.invRot1, dPos), dot(mat.invRot2, dPos));
    }

    if (mat.procType > 0) {
      let localN = normalize(vec3<f32>(dot(mat.invRot0, N), dot(mat.invRot1, N), dot(mat.invRot2, N)));
      let pRes = evalProceduralPattern(
        mat.procType,
        localP,
        localN,
        mat.procScale,
        mat.procSeed,
        mat.procDensity,
        mat.procSize,
        mat.procIrregularity
      );
      albedo = mix(albedo, mat.procColor2, pRes.factor);
      roughness = clamp(roughness + (pRes.factor - 0.5) * mat.procRoughMod, 0.02, 1.0);
      if (mat.procBump > 0.001) {
        let eps = 0.012 / max(0.25, mat.procScale);
        let hx = evalProceduralPattern(mat.procType, localP + vec3<f32>(eps, 0.0, 0.0), localN, mat.procScale, mat.procSeed, mat.procDensity, mat.procSize, mat.procIrregularity).height;
        let hy = evalProceduralPattern(mat.procType, localP + vec3<f32>(0.0, eps, 0.0), localN, mat.procScale, mat.procSeed, mat.procDensity, mat.procSize, mat.procIrregularity).height;
        let hz = evalProceduralPattern(mat.procType, localP + vec3<f32>(0.0, 0.0, eps), localN, mat.procScale, mat.procSeed, mat.procDensity, mat.procSize, mat.procIrregularity).height;
        let gLoc = vec3<f32>(hx - pRes.height, hy - pRes.height, hz - pRes.height) / eps;
        let gWorld = mat.invRot0 * gLoc.x + mat.invRot1 * gLoc.y + mat.invRot2 * gLoc.z;
        let surfGrad = gWorld - dot(gWorld, N) * N;
        N = normalize(N - mat.procBump * 0.35 * surfGrad);
        if (dot(N, geometricN) < 0.05) { N = normalize(mix(N, geometricN, 0.5)); }
      }
    }

    let V = -ray.direction;
    let hitBackface = dot(ray.direction, geometricN) > 0.0;
    let facingN = select(N, -N, hitBackface);
    let facingGeometricN = select(geometricN, -geometricN, hitBackface);
    var Taniso = tangentT;
    var Baniso = tangentB;
    if (mat.anisotropy > 0.001) {
      let rotAngle = mat.anisotropyRotation * 2.0 * PI;
      let cr = cos(rotAngle);
      let sr = sin(rotAngle);
      Taniso = normalize(tangentT * cr + tangentB * sr);
      Baniso = normalize(cross(facingN, Taniso));
    }

    var flakeN = facingN;
    let baseAlbedo = albedo;
    let baseRoughness = roughness;
    if (mat.flakeAmount > 0.001) {
      let fRes = evalMetallicFlakes(
        localP,
        mat.flakeAmount,
        mat.flakeScale,
        mat.flakeIrregularity,
        mat.flakeNormalStrength,
        facingN,
        facingGeometricN
      );
      if (fRes.cov > 0.001) {
        flakeN = fRes.normal;
        metallic = mix(metallic, 1.0, 0.85 * fRes.cov);
        roughness = mix(roughness, min(roughness, fRes.rough), fRes.cov);
        let flakeCol = clamp(mat.flakeColor * mix(0.84, 1.18, fRes.tint), vec3<f32>(0.0), vec3<f32>(1.0));
        albedo = mix(albedo, flakeCol, 0.85 * fRes.cov);
      }
    }

    let NdotV = clamp(dot(facingN, V), 0.0, 1.0);

    if (mat.emissionIntensity > 0.001) {
      let angleFactor = clamp(pow(max(0.0, dot(facingN, V)), mat.focusPower), 0.0, 1.0);
      let emission = albedo * mat.emissionIntensity * angleFactor * (mat.focusPower + 1.0);

      var wBRDF: f32 = 1.0;
      if (enableNEE == 1 && !lastBounceSpecular && u.lightFogA.x > 1e-6) {
        let cosLight = max(1e-5, dot(facingN, V));
        let lumEmit = max(0.001, luminance(albedo));
        let lightPdfArea = select(
          1.0 / max(1e-6, u.lightFogA.x),
          (lumEmit * mat.emissionIntensity * (mat.focusPower + 1.0)) / u.lightFogA.y,
          u.lightFogA.y > 1e-6
        );
        let lightPdfSA = (hitDist * hitDist * lightPdfArea) / cosLight;
        wBRDF = (prevPdfBRDF * prevPdfBRDF) / (prevPdfBRDF * prevPdfBRDF + lightPdfSA * lightPdfSA + 1e-8);
      }
      var emitContrib = emission * rayThroughput * wBRDF;
      if (i >= 1) {
        emitContrib = clampFirefly(emitContrib, select(11.0, 6.0, seenNonSpecular));
      }
      incomingLight += emitContrib;
    }

    let r0 = (1.0 - mat.IOR) / (1.0 + mat.IOR);
    let dielectricF0 = vec3<f32>(r0 * r0);
    let F0 = mix(dielectricF0, albedo, metallic);

    var coatP: f32 = 0.0;
    var baseScale: f32 = 1.0;
    if (mat.clearcoat > 0.001) {
      let NdotVc = clamp(dot(facingGeometricN, V), 0.0, 1.0);
      var coatF = schlick(NdotVc, vec3<f32>(0.04));
      if (mat.iridescence > 0.001) {
        let iridCoatF = evalThinFilmIridescence(NdotVc, mat.iridescenceThickness, mat.iridescenceIOR, vec3<f32>(0.04));
        coatF = mix(coatF, iridCoatF, mat.iridescence);
      }
      let coatAvg = (coatF.r + coatF.g + coatF.b) / 3.0;
      coatP = coatAvg * mat.clearcoat;
      baseScale = max(0.0, 1.0 - coatP);
    }

    let F_base = schlick(NdotV, F0);
    var F = F_base;
    if (mat.iridescence > 0.001) {
      let iridF = evalThinFilmIridescence(NdotV, mat.iridescenceThickness, mat.iridescenceIOR, F0);
      F = mix(F_base, iridF, mat.iridescence);
    }

    let fAvg = (F.r + F.g + F.b) / 3.0;
    let remEnergy = max(0.0, 1.0 - fAvg);
    let wTrans = remEnergy * mat.transmission;
    let nonTrans = remEnergy * (1.0 - mat.transmission);
    let wRetro = nonTrans * mat.retroreflection;
    let nonRetro = nonTrans * (1.0 - mat.retroreflection) * (1.0 - metallic);
    let wSheen = nonRetro * mat.sheen * (1.0 - 0.45 * NdotV);
    let wTranslucent = max(0.0, nonRetro - wSheen) * mat.translucency;
    let wDiffuse = max(0.0, nonRetro - wSheen - wTranslucent);

    let rawSpecP = select(max(0.08, fAvg), mix(max(0.08, fAvg), 1.0, metallic), metallic > 0.01);
    var rawSum = rawSpecP + wTrans + wRetro + wSheen + wTranslucent + wDiffuse;
    if (rawSum < EPSILON) { rawSum = 1.0; }

    let pSpec = rawSpecP / rawSum;
    let pTrans = wTrans / rawSum;
    let pRetro = wRetro / rawSum;
    let pSheen = wSheen / rawSum;
    let pTranslucent = wTranslucent / rawSum;
    let pDiffuse = wDiffuse / rawSum;

    if (i == 0) {
      var guideNormal = facingN;
      var guideRoughness = baseRoughness;
      var guideBaseAlb = baseAlbedo;
      if (mat.flakeAmount > 0.001) {
        guideNormal = normalize(mix(facingN, flakeN, 0.2));
        guideRoughness = mix(baseRoughness, 0.14, 0.3 * mat.flakeAmount);
        let macroFlakeFrac = clamp(0.45 * mat.flakeAmount, 0.0, 0.85);
        guideBaseAlb = mix(
          baseAlbedo,
          clamp(mat.flakeColor, vec3<f32>(0.0), vec3<f32>(1.0)),
          0.85 * macroFlakeFrac
        );
      }
      let avgF0 = (F.r + F.g + F.b) / 3.0;
      let specCoatMix = clamp(
        coatP +
        (1.0 - coatP) * max(metallic, avgF0) +
        mat.iridescence * 0.45 +
        clamp(mat.flakeAmount, 0.0, 1.0) * 0.55,
        0.0,
        0.92
      );
      let metalTint = mix(
        vec3<f32>(1.0),
        max(guideBaseAlb, vec3<f32>(0.35)),
        metallic * 0.65 * (1.0 - coatP) * (1.0 - mat.transmission)
      );
      var guideAlb = mix(guideBaseAlb, metalTint, specCoatMix);
      if (mat.transmission > 0.001) {
        guideAlb = mix(guideAlb, vec3<f32>(0.95), mat.transmission * 0.85);
      }
      if (mat.subsurface > 0.001) {
        let ssMax = max(1e-4, max(mat.ssRadius.r, max(mat.ssRadius.g, mat.ssRadius.b)));
        let ssTintNorm = clamp(mat.ssRadius / ssMax, vec3<f32>(0.2), vec3<f32>(1.0));
        guideAlb = mix(guideAlb, max(guideBaseAlb * ssTintNorm, vec3<f32>(0.28)), mat.subsurface * 0.65);
      }
      if (mat.emissionIntensity > 0.001) {
        guideAlb = mix(guideAlb, vec3<f32>(1.0), clamp(mat.emissionIntensity * 0.35, 0.0, 0.95));
      }
      outRes.firstHitNormal = guideNormal;
      outRes.firstHitAlbedo = guideAlb;
      outRes.firstHitRoughness = guideRoughness;
      outRes.firstHitDepth = hitDist;
    }

    var surfNEE: NEEInfo;
    surfNEE.isSurface = true;
    surfNEE.pos = hit.position;
    surfNEE.shadeN = flakeN;
    surfNEE.geomN = facingGeometricN;
    surfNEE.V = V;
    surfNEE.T = Taniso;
    surfNEE.B = Baniso;

    let allowFrontSpecNEE = (mat.transmission < 0.5) || (roughness >= 0.05);
    let allowDiffuseNEE = (mat.transmission < 0.5);
    surfNEE.diffColor = select(vec3<f32>(0.0), albedo * baseScale * wDiffuse * (1.0 - mat.subsurface), allowDiffuseNEE);
    surfNEE.diffPdfWeight = select(0.0, baseScale * pDiffuse * (1.0 - mat.subsurface), allowDiffuseNEE);
    surfNEE.F0 = F0;
    let retroSpecCol = mix(vec3<f32>(1.0), albedo, metallic);
    surfNEE.specColor = select(retroSpecCol, mix(retroSpecCol, albedo, mat.retroreflection), mat.retroreflection > 0.001);
    surfNEE.specWeight = select(0.0, baseScale, allowFrontSpecNEE);
    surfNEE.specPdfWeight = select(0.0, baseScale * pSpec, roughness >= 0.05 && allowFrontSpecNEE);
    surfNEE.roughness = roughness;
    surfNEE.anisotropy = mat.anisotropy;
    surfNEE.iridescence = mat.iridescence;
    surfNEE.iridescenceThickness = mat.iridescenceThickness;
    surfNEE.iridescenceIOR = mat.iridescenceIOR;
    surfNEE.coatWeight = mat.clearcoat;
    surfNEE.coatRoughness = mat.coatRoughness;
    surfNEE.coatPdfWeight = select(0.0, coatP, mat.coatRoughness >= 0.05);
    surfNEE.sheen = select(0.0, baseScale * wSheen, allowDiffuseNEE);
    surfNEE.sheenColor = mat.sheenColor;
    surfNEE.sheenRoughness = mat.sheenRoughness;
    surfNEE.sheenPdfWeight = select(0.0, baseScale * pSheen, allowDiffuseNEE);
    surfNEE.retroreflection = select(0.0, baseScale * wRetro, allowDiffuseNEE);
    surfNEE.retroPdfWeight = select(0.0, baseScale * pRetro, allowDiffuseNEE);
    surfNEE.gAniso = 0.0;

    var neeEnvU: vec2<f32>;
    var neeAreaU: vec2<f32>;
    var brdfU: vec2<f32>;
    if (i < 2) {
      neeEnvU = sampleSobol2D(sampleIdx, pxHash, u32(2 + i * 3));
      neeAreaU = sampleSobol2D(sampleIdx, pxHash, u32(3 + i * 3));
      brdfU = sampleSobol2D(sampleIdx, pxHash, u32(4 + i * 3));
    } else {
      neeEnvU = vec2<f32>(rand(seed), rand(seed));
      neeAreaU = vec2<f32>(rand(seed), rand(seed));
      brdfU = vec2<f32>(rand(seed), rand(seed));
    }

    let neeCap = select(select(10.0, 6.0, seenNonSpecular), 16.0, i == 0);
    if (allowDiffuseNEE || surfNEE.coatPdfWeight > 1e-5 || surfNEE.specPdfWeight > 1e-5) {
      let useReSTIRHere = (i == 0 && u.ints4.x == 1 && enableNEE == 1);
      if (useReSTIRHere) {
        outRes.hasReSTIRSurface = true;
        outRes.surfNEE = surfNEE;
      } else {
        let neeDirect = rayThroughput * sampleLightNEE(surfNEE, neeEnvU, neeAreaU, seed);
        incomingLight += clampFirefly(neeDirect, neeCap);
      }

      if (allowDiffuseNEE && wTranslucent > 0.001) {
        var backNEE = surfNEE;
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
        let be0 = vec2<f32>(rand(seed), rand(seed));
        let ba0 = vec2<f32>(rand(seed), rand(seed));
        let neeBack = rayThroughput * sampleLightNEE(backNEE, be0, ba0, seed);
        incomingLight += clampFirefly(neeBack, neeCap);
      }
    }

    var roulette = rand(seed);

    if (roulette < coatP) {
      let cHelper = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(facingGeometricN.y) < 0.99);
      let coatT = normalize(cross(cHelper, facingGeometricN));
      let coatB = cross(facingGeometricN, coatT);
      let H = sampleGGXAnisoVNDF2D(mat.coatRoughness, 0.0, coatT, coatB, facingGeometricN, V, brdfU);
      let coatRefl = reflect(-V, H);
      if (dot(coatRefl, facingGeometricN) <= 0.001) { break; }
      ray.direction = coatRefl;
      ray.origin = hit.position + facingGeometricN * (EPSILON * 2.0);
      let VdotH = max(0.05, dot(V, H));
      var F_coatH = schlick(VdotH, vec3<f32>(0.04));
      if (mat.iridescence > 0.001) {
        let iridCoatH = evalThinFilmIridescence(VdotH, mat.iridescenceThickness, mat.iridescenceIOR, vec3<f32>(0.04));
        F_coatH = mix(F_coatH, iridCoatH, mat.iridescence);
      }
      let aC = max(0.002, mat.coatRoughness * mat.coatRoughness);
      let G1Lc = select(smithG1GGX(max(0.02, dot(facingGeometricN, coatRefl)), aC), 1.0, mat.coatRoughness < 0.05);
      rayThroughput *= (mat.clearcoat * F_coatH / max(1e-4, coatP)) * G1Lc;

      if (mat.coatRoughness < 0.05) {
        lastBounceSpecular = true;
        prevPdfBRDF = 1.0;
      } else {
        lastBounceSpecular = false;
        prevPdfBRDF = max(1e-4, evalSurfaceMixturePdf(surfNEE, coatRefl));
        if (mat.coatRoughness >= 0.10) { seenNonSpecular = true; }
      }
    } else {
      roulette = (roulette - coatP) / max(1e-5, 1.0 - coatP);

      if (roulette < pSpec) {
        let H = sampleGGXAnisoVNDF2D(roughness, mat.anisotropy, Taniso, Baniso, flakeN, V, brdfU);
        let specRefl = reflect(-V, H);
        if (dot(specRefl, facingGeometricN) <= 0.001) { break; }
        ray.direction = specRefl;
        ray.origin = hit.position + facingGeometricN * (EPSILON * 2.0);

        let VdotH = max(0.05, dot(V, H));
        var F_specH = schlick(VdotH, F0);
        if (mat.iridescence > 0.001) {
          let iridH = evalThinFilmIridescence(VdotH, mat.iridescenceThickness, mat.iridescenceIOR, F0);
          F_specH = mix(F_specH, iridH, mat.iridescence);
        }
        let aspect = sqrt(1.0 - 0.9 * clamp(mat.anisotropy, 0.0, 0.98));
        let r2 = max(0.002, roughness * roughness);
        let aAvg = clamp(0.5 * (max(0.002, r2 / aspect) + max(0.002, r2 * aspect)), 0.002, 1.0);
        let G1L = select(smithG1GGX(max(0.02, dot(flakeN, specRefl)), aAvg), 1.0, roughness < 0.05);
        rayThroughput *= (F_specH / max(1e-4, pSpec)) * G1L;

        if (roughness < 0.05) {
          lastBounceSpecular = true;
          prevPdfBRDF = 1.0;
        } else {
          lastBounceSpecular = false;
          prevPdfBRDF = max(1e-4, evalSurfaceMixturePdf(surfNEE, specRefl));
          if (roughness >= 0.12) { seenNonSpecular = true; }
        }
      } else if (roulette < (pSpec + pTrans)) {
        rayThroughput *= (wTrans / max(1e-4, pTrans));
        if (hitBackface) {
          let transmissionColor = max(albedo, vec3<f32>(0.001));
          let absorbance = -log(transmissionColor);
          rayThroughput *= exp(-absorbance * hitDist);
        }

        let ior = mat.IOR;
        var eta = select(ior / ambientIOR, ambientIOR / ior, !hitBackface);

        if (mat.dispersion > 0.0) {
          if (pathLambda < 0.0) {
            pathLambda = 350.0 + (sampleSobol1D(sampleIdx, pxHash, 15u) * 400.0);
          }
          let lambdaMicrons = pathLambda / 1000.0;
          let centerLambda: f32 = 0.58;
          let offset = mat.dispersion * (1.0 / (lambdaMicrons * lambdaMicrons) - 1.0 / (centerLambda * centerLambda));
          let dispIOR = max(1.001, ior + offset);
          eta = select(dispIOR / ambientIOR, ambientIOR / dispIOR, !hitBackface);
          if (!appliedSpectral) {
            rayThroughput *= wavelengthToVector(pathLambda);
            appliedSpectral = true;
          }
        }

        let H = sampleGGX2D(roughness, facingN, brdfU);
        let refractDir = refract(ray.direction, H, eta);
        let isTIR = length(refractDir) < 0.0001;

        if (isTIR) {
          ray.direction = reflect(ray.direction, H);
          ray.origin = hit.position + facingGeometricN * EPSILON;
        } else {
          ray.direction = normalize(refractDir);
          ray.origin = hit.position - facingGeometricN * EPSILON;
        }

        if (roughness < 0.08) {
          lastBounceSpecular = true;
          prevPdfBRDF = 1.0;
        } else {
          let aR = max(0.002, roughness * roughness);
          let NdotHr = max(1e-4, dot(facingN, H));
          let denomR = NdotHr * NdotHr * (aR * aR - 1.0) + 1.0;
          let DR = (aR * aR) / max(1e-4, PI * denomR * denomR);
          let VdotHr = dot(V, H);
          let pdfH = DR * NdotHr;
          var pdfOut: f32;
          if (isTIR) {
            pdfOut = pdfH / max(0.05, 4.0 * abs(VdotHr));
          } else {
            let LdotHr = dot(ray.direction, H);
            let jacobianDenom = eta * (-VdotHr) + LdotHr;
            pdfOut = (pdfH * abs(LdotHr)) / max(1e-4, jacobianDenom * jacobianDenom);
          }
          lastBounceSpecular = false;
          prevPdfBRDF = max(1e-4, baseScale * pTrans * pdfOut);
          if (roughness >= 0.12) { seenNonSpecular = true; }
        }
      } else if (roulette < (pSpec + pTrans + pRetro)) {
        var retroDir = sampleGGX2D(mix(0.06, 0.35, roughness), V, brdfU);
        if (dot(retroDir, facingGeometricN) <= 0.001) {
          retroDir = normalize(retroDir - facingGeometricN * (dot(retroDir, facingGeometricN) - 0.02));
        }
        ray.direction = retroDir;
        ray.origin = hit.position + facingGeometricN * (EPSILON * 2.0);
        rayThroughput *= surfNEE.specColor * (wRetro / max(1e-4, pRetro));
        prevPdfBRDF = max(1e-4, evalSurfaceMixturePdf(surfNEE, retroDir));
        lastBounceSpecular = false;
        seenNonSpecular = true;
      } else if (roulette < (pSpec + pTrans + pRetro + pSheen)) {
        let sheenDir = sampleHemisphereCosine2D(facingN, brdfU);
        if (dot(sheenDir, facingGeometricN) <= 0.001) { break; }
        ray.direction = sheenDir;
        ray.origin = hit.position + facingGeometricN * (EPSILON * 2.0);
        rayThroughput *= mix(albedo, mat.sheenColor, 0.75) * (wSheen / max(1e-4, pSheen));
        prevPdfBRDF = max(1e-4, evalSurfaceMixturePdf(surfNEE, sheenDir));
        lastBounceSpecular = false;
        seenNonSpecular = true;
      } else if (roulette < (pSpec + pTrans + pRetro + pSheen + pTranslucent)) {
        let transDir = sampleHemisphereCosine2D(-facingN, brdfU);
        if (dot(transDir, -facingGeometricN) <= 0.001) { break; }
        ray.direction = transDir;
        ray.origin = hit.position - facingGeometricN * (EPSILON * 2.0);
        rayThroughput *= albedo * (wTranslucent / max(1e-4, pTranslucent));
        prevPdfBRDF = max(1e-4, baseScale * pTranslucent * (dot(transDir, -facingN) / PI));
        lastBounceSpecular = false;
        seenNonSpecular = true;
      } else if (mat.subsurface > 0.001 && rand(seed) < mat.subsurface) {
        var walkOrigin = hit.position - facingGeometricN * (EPSILON * 2.0);
        var walkDir = sampleHemisphereCosine(-facingN, seed);
        let meanRadius = max(0.02, (mat.ssRadius.r + mat.ssRadius.g + mat.ssRadius.b) / 3.0);
        var sssTint = vec3<f32>(1.0);
        var exited = false;
        let diffWeightRatio = wDiffuse / max(1e-4, pDiffuse);

        for (var s: i32 = 0; s < 6; s++) {
          let stepDist = -log(max(1e-5, rand(seed))) * meanRadius;
          let subHit = castRayFiltered(Ray(walkOrigin, walkDir), hit.tri.materialID);
          if (subHit.barycentrics.x < stepDist) {
            let d = subHit.barycentrics.x;
            sssTint *= exp(-d / mat.ssRadius);

            var exitN: vec3<f32>;
            var exitGeomN: vec3<f32>;
            if (subHit.tri.primType > 0) {
              exitGeomN = evalPrimitiveHit(subHit.tri.primType, subHit.tri.vertexIndices.x, subHit.position).geomN;
              if (dot(exitGeomN, walkDir) < 0.0) { exitGeomN = -exitGeomN; }
              exitN = exitGeomN;
            } else {
              let sInd = subHit.tri.vertexIndices;
              let sBary = vec3<f32>(
                1.0 - subHit.barycentrics.y - subHit.barycentrics.z,
                subHit.barycentrics.y,
                subHit.barycentrics.z
              );
              let sn0 = fetchNormal(sInd.x);
              let sn1 = fetchNormal(sInd.y);
              let sn2 = fetchNormal(sInd.z);
              exitN = normalize(sn0 * sBary.x + sn1 * sBary.y + sn2 * sBary.z);
              let sv0 = fetchVertex(sInd.x);
              let sv1 = fetchVertex(sInd.y);
              let sv2 = fetchVertex(sInd.z);
              let exitGeomCross = cross(sv1 - sv0, sv2 - sv0);
              exitGeomN = select(exitN, normalize(exitGeomCross), length(exitGeomCross) > 1e-10);
              if (dot(exitGeomN, walkDir) < 0.0) { exitGeomN = -exitGeomN; }
              if (dot(exitN, exitGeomN) < 0.0) { exitN = -exitN; }
            }

            let exitPos = subHit.position + exitGeomN * (EPSILON * 2.0);
            rayThroughput *= albedo * sssTint * diffWeightRatio;

            var sssNEE: NEEInfo;
            sssNEE.isSurface = true;
            sssNEE.pos = exitPos;
            sssNEE.shadeN = exitN;
            sssNEE.geomN = exitGeomN;
            sssNEE.V = -walkDir;
            sssNEE.T = vec3<f32>(1.0, 0.0, 0.0);
            sssNEE.B = vec3<f32>(0.0, 0.0, 1.0);
            sssNEE.diffColor = vec3<f32>(1.0);
            sssNEE.diffPdfWeight = 1.0;
            sssNEE.F0 = vec3<f32>(0.0);
            sssNEE.specColor = vec3<f32>(0.0);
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
            sssNEE.sheenColor = vec3<f32>(0.0);
            sssNEE.sheenRoughness = 0.5;
            sssNEE.sheenPdfWeight = 0.0;
            sssNEE.retroreflection = 0.0;
            sssNEE.retroPdfWeight = 0.0;
            sssNEE.gAniso = 0.0;
            let se0 = vec2<f32>(rand(seed), rand(seed));
            let sa0 = vec2<f32>(rand(seed), rand(seed));
            let sssDirect = rayThroughput * sampleLightNEE(sssNEE, se0, sa0, seed);
            incomingLight += clampFirefly(sssDirect, select(10.0, 6.0, seenNonSpecular));

            ray.origin = exitPos;
            let exitDir = sampleHemisphereCosine(exitN, seed);
            if (dot(exitDir, exitGeomN) <= 0.001) { break; }
            ray.direction = exitDir;
            prevPdfBRDF = max(1e-4, dot(ray.direction, exitN) / PI);
            lastBounceSpecular = false;
            seenNonSpecular = true;
            exited = true;
            break;
          } else {
            sssTint *= exp(-stepDist / mat.ssRadius);
            walkOrigin += walkDir * stepDist;
            walkDir = sampleHG(walkDir, mat.ssAnisotropy, seed);
          }
        }
        if (!exited) { break; }
      } else if (pDiffuse > 1e-5) {
        let bounceDir = sampleHemisphereCosine2D(facingN, brdfU);
        if (dot(bounceDir, facingGeometricN) <= 0.001) { break; }
        ray.direction = bounceDir;
        ray.origin = hit.position + facingGeometricN * (EPSILON * 2.0);
        rayThroughput *= albedo * (wDiffuse / max(1e-4, pDiffuse));
        prevPdfBRDF = max(1e-4, evalSurfaceMixturePdf(surfNEE, bounceDir));
        lastBounceSpecular = false;
        seenNonSpecular = true;
      } else {
        break;
      }
    }

    let survivalP = clamp(max(rayThroughput.r, max(rayThroughput.g, rayThroughput.b)), 0.05, 1.0);
    if (rand(seed) > survivalP) { break; }
    rayThroughput = clampFirefly(rayThroughput * (1.0 / survivalP), 4.0);
  }

  outRes.color = incomingLight;
  return outRes;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let width = i32(u.resAndPlane.x);
  let height = i32(u.resAndPlane.y);
  let id = vec2<i32>(i32(gid.x), i32(gid.y));
  if (id.x >= width || id.y >= height) {
    return;
  }

  let frameID = u.ints0.x;
  let globalSampleCount = u.ints0.y;
  let isCameraMoving = u.ints2.w;
  let temporalReproj = u.ints2.z;
  let hasPrevFrame = u.prevCamPosFlag.w > 0.5;
  let reprojectMode = (isCameraMoving == 1 && temporalReproj == 1 && hasPrevFrame);

  var pAccum = textureLoad(prevAccum, id, 0);
  var pMoments = textureLoad(prevMoments, id, 0);
  var pNorm = textureLoad(prevNormalDepth, id, 0);
  var pAlbedo = textureLoad(prevAlbedoRough, id, 0);

  if (globalSampleCount == 0 && !reprojectMode) {
    pAccum = vec4<f32>(0.0);
    pMoments = vec4<f32>(0.0);
    pNorm = vec4<f32>(0.0, 0.0, 0.0, 1e4);
    pAlbedo = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }

  let pxHash = triple32(u32(id.x) ^ triple32(u32(id.y)));
  var seed = triple32(pxHash ^ triple32(u32(globalSampleCount + 1)) ^ triple32(u32(frameID + 1)));

  let N0 = select(pAccum.a, 0.0, reprojectMode);
  var sampleP: f32 = 1.0;

  if (!reprojectMode && globalSampleCount > 32) {
    let sumY = pMoments.r;
    if (sumY < 0.05) {
      sampleP = 1.0;
    } else {
      let mean = sumY / max(1.0, N0);
      let sigma = getNoise(pMoments.rg, N0);
      let standardError = sigma / sqrt(max(1.0, N0));
      let noise = standardError / (mean + EPSILON);
      let eta = max(0.001, u.envParams.x * pow(max(mean, 1e-4), 0.8));
      let R = noise / eta;
      sampleP = clamp(R * R, 0.03, 1.0);
    }
  }

  var newAverageColor = pAccum.rgb;
  var N = N0;
  var newMoments = pMoments.rg;
  var latestNoise = pMoments.a;
  var firstNormal = pNorm.rgb;
  var firstDepth = pNorm.a;
  var firstAlbedo = pAlbedo.rgb;
  var firstRoughness = pAlbedo.a;

  let useRestir = (u.ints4.x == 1 && u.ints1.w == 1);
  let pixIdx = u32(id.y * width + id.x);

  if (useRestir) {
    var tracedThisFrame = false;
    var isReSTIRSurface = false;
    var invalidTrace = false;
    var indirectOut = vec3<f32>(0.0);
    var pinholeDirOut = vec3<f32>(0.0, 0.0, 1.0);
    var outNEE: NEEInfo;

    if (rand(&seed) < sampleP) {
      let sampleIdx = select(u32(max(0, globalSampleCount)), u32(max(0, frameID)), isCameraMoving == 1);
      let aaJitter = sampleSobol2D(sampleIdx, pxHash, 0u);
      let dofRnd = sampleSobol2D(sampleIdx, pxHash, 1u);
      let pRayRes = getPrimaryRay(id, aaJitter, dofRnd);
      let traced = traceRay(pRayRes.ray, pxHash, sampleIdx, &seed);
      let newColor = traced.color;

      let invalid =
        !(newColor.r >= -1e30 && newColor.r <= 1e30) ||
        !(newColor.g >= -1e30 && newColor.g <= 1e30) ||
        !(newColor.b >= -1e30 && newColor.b <= 1e30);

      if (invalid) {
        invalidTrace = true;
      } else {
        tracedThisFrame = true;
        let rawFirstN = normalize(traced.firstHitNormal + vec3<f32>(1e-5));
        let rawFirstD = traced.firstHitDepth;
        let rawFirstA = traced.firstHitAlbedo;
        let rawFirstR = traced.firstHitRoughness;
        if (reprojectMode) {
          let isSkyR = rawFirstD >= 900.0;
          let worldPosR = u.camPosFocus.xyz + pRayRes.pinholeDir * rawFirstD;
          let relR = select(worldPosR - u.prevCamPosFlag.xyz, pRayRes.pinholeDir, isSkyR);
          let prevZR = dot(relR, u.prevCamFwdPlaneX.xyz);
          var rAlbSum = vec3<f32>(0.0);
          var rRoughSum: f32 = 0.0;
          var rHistSum: f32 = 0.0;
          var rW: f32 = 0.0;
          if (prevZR > 0.02) {
            let prevXR = dot(relR, u.prevCamRightPlaneY.xyz) / prevZR;
            let prevYR = dot(relR, u.prevCamUpPad.xyz) / prevZR;
            let prevNDCR = vec2<f32>(
              prevXR / max(1e-4, u.prevCamFwdPlaneX.w * 0.5),
              prevYR / max(1e-4, u.prevCamRightPlaneY.w * 0.5)
            );
            let prevUVR = vec2<f32>(prevNDCR.x * 0.5 + 0.5, 0.5 - prevNDCR.y * 0.5);
            if (prevUVR.x >= 0.0 && prevUVR.x <= 1.0 && prevUVR.y >= 0.0 && prevUVR.y <= 1.0) {
              let prevResR = vec2<i32>(i32(u.resAndPlane.x), i32(u.resAndPlane.y));
              let prevFR = prevUVR * vec2<f32>(prevResR) - vec2<f32>(0.5);
              let p0R = vec2<i32>(floor(prevFR));
              let fracR = clamp(prevFR - vec2<f32>(p0R), vec2<f32>(0.0), vec2<f32>(1.0));
              let expectedPrevDistR = select(length(relR), 1e4, isSkyR);
              for (var oy: i32 = 0; oy <= 1; oy++) {
                let wy = select(fracR.y, 1.0 - fracR.y, oy == 0);
                for (var ox: i32 = 0; ox <= 1; ox++) {
                  let wx = select(fracR.x, 1.0 - fracR.x, ox == 0);
                  let tp = clamp(p0R + vec2<i32>(ox, oy), vec2<i32>(0), prevResR - vec2<i32>(1));
                  let tapC = textureLoad(prevAccum, tp, 0);
                  if (tapC.a < 0.5) { continue; }
                  let tapND = textureLoad(prevNormalDepth, tp, 0);
                  var valid = false;
                  if (isSkyR) {
                    valid = tapND.w >= 900.0;
                  } else if (tapND.w < 900.0) {
                    let nMatch = dot(rawFirstN, tapND.xyz);
                    let dMatch = abs(expectedPrevDistR - tapND.w);
                    valid = (nMatch > 0.78) && (dMatch < 0.14 * max(1.0, tapND.w));
                  }
                  if (valid) {
                    let w = wx * wy;
                    let tapAR = textureLoad(prevAlbedoRough, tp, 0);
                    rAlbSum += tapAR.rgb * w;
                    rRoughSum += tapAR.a * w;
                    rHistSum += tapC.a * w;
                    rW += w;
                  }
                }
              }
            }
          }
          if (rW > 0.05) {
            let histLenR = min(14.0, (rHistSum / rW) + 1.0);
            let alphaR = max(select(0.20, 0.35, isSkyR), 1.0 / histLenR);
            firstAlbedo = mix(rAlbSum / rW, rawFirstA, alphaR);
            firstRoughness = mix(rRoughSum / rW, rawFirstR, alphaR);
          } else {
            firstAlbedo = rawFirstA;
            firstRoughness = rawFirstR;
          }
          firstNormal = rawFirstN;
          firstDepth = rawFirstD;
        } else {
          let nextN = N0 + 1.0;
          if (N0 < 0.5) {
            firstNormal = rawFirstN;
            firstDepth = rawFirstD;
            firstAlbedo = rawFirstA;
            firstRoughness = rawFirstR;
          } else {
            firstAlbedo = mix(pAlbedo.rgb, rawFirstA, 1.0 / nextN);
            firstRoughness = mix(pAlbedo.a, rawFirstR, 1.0 / nextN);
            let bothSurface = (rawFirstD < 900.0) && (pNorm.a < 900.0);
            if (bothSurface && abs(rawFirstD - pNorm.a) < 0.25 * max(1.0, pNorm.a)) {
              firstNormal = normalize(mix(pNorm.xyz, rawFirstN, 1.0 / nextN));
              firstDepth = mix(pNorm.a, rawFirstD, 1.0 / nextN);
            } else {
              firstNormal = rawFirstN;
              firstDepth = rawFirstD;
            }
          }
        }
        indirectOut = newColor;
        pinholeDirOut = pRayRes.pinholeDir;
        isReSTIRSurface = traced.hasReSTIRSurface;
        outNEE = traced.surfNEE;
      }
    }

    let flagsUint: u32 =
      select(0u, 1u, isReSTIRSurface) |
      select(0u, 2u, tracedThisFrame) |
      select(0u, 4u, reprojectMode) |
      select(0u, 8u, invalidTrace);

    gbuffer[pixIdx] = packRestirGBuf(
      outNEE,
      indirectOut,
      sampleP,
      flagsUint,
      firstNormal,
      firstDepth,
      pinholeDirOut
    );

    textureStore(outAccum, id, pAccum);
    textureStore(outMoments, id, pMoments);
    textureStore(outNormalDepth, id, vec4<f32>(firstNormal, firstDepth));
    textureStore(outAlbedoRough, id, vec4<f32>(firstAlbedo, firstRoughness));
    return;
  }

  if (rand(&seed) < sampleP) {
    let sampleIdx = select(u32(max(0, globalSampleCount)), u32(max(0, frameID)), isCameraMoving == 1);
    let aaJitter = sampleSobol2D(sampleIdx, pxHash, 0u);
    let dofRnd = sampleSobol2D(sampleIdx, pxHash, 1u);
    let pRayRes = getPrimaryRay(id, aaJitter, dofRnd);
    let traced = traceRay(pRayRes.ray, pxHash, sampleIdx, &seed);
    let newColor = traced.color;

    let invalid =
      !(newColor.r >= -1e30 && newColor.r <= 1e30) ||
      !(newColor.g >= -1e30 && newColor.g <= 1e30) ||
      !(newColor.b >= -1e30 && newColor.b <= 1e30);

    if (!invalid) {
      let rawFirstN = normalize(traced.firstHitNormal + vec3<f32>(1e-5));
      let rawFirstD = traced.firstHitDepth;
      let rawFirstA = traced.firstHitAlbedo;
      let rawFirstR = traced.firstHitRoughness;

      if (reprojectMode) {
        let isSky = rawFirstD >= 900.0;
        let worldPos = u.camPosFocus.xyz + pRayRes.pinholeDir * rawFirstD;
        let rel = select(worldPos - u.prevCamPosFlag.xyz, pRayRes.pinholeDir, isSky);
        let prevZ = dot(rel, u.prevCamFwdPlaneX.xyz);

        var reprojSum = vec3<f32>(0.0);
        var reprojAlbSum = vec3<f32>(0.0);
        var reprojRoughSum: f32 = 0.0;
        var reprojMomSum = vec2<f32>(0.0);
        var reprojHistSum: f32 = 0.0;
        var reprojW: f32 = 0.0;

        if (prevZ > 0.02) {
          let prevX = dot(rel, u.prevCamRightPlaneY.xyz) / prevZ;
          let prevY = dot(rel, u.prevCamUpPad.xyz) / prevZ;
          let prevNDC = vec2<f32>(
            prevX / max(1e-4, u.prevCamFwdPlaneX.w * 0.5),
            prevY / max(1e-4, u.prevCamRightPlaneY.w * 0.5)
          );
          let prevUV = vec2<f32>(prevNDC.x * 0.5 + 0.5, 0.5 - prevNDC.y * 0.5);
          if (prevUV.x >= 0.0 && prevUV.x <= 1.0 && prevUV.y >= 0.0 && prevUV.y <= 1.0) {
            let prevRes = vec2<i32>(i32(u.resAndPlane.x), i32(u.resAndPlane.y));
            let prevF = prevUV * vec2<f32>(prevRes) - vec2<f32>(0.5);
            let p0 = vec2<i32>(floor(prevF));
            let frac = clamp(prevF - vec2<f32>(p0), vec2<f32>(0.0), vec2<f32>(1.0));
            let expectedPrevDist = select(length(rel), 1e4, isSky);

            for (var oy: i32 = 0; oy <= 1; oy++) {
              let wy = select(frac.y, 1.0 - frac.y, oy == 0);
              for (var ox: i32 = 0; ox <= 1; ox++) {
                let wx = select(frac.x, 1.0 - frac.x, ox == 0);
                let tp = clamp(p0 + vec2<i32>(ox, oy), vec2<i32>(0), prevRes - vec2<i32>(1));
                let tapC = textureLoad(prevAccum, tp, 0);
                let tapOk = tapC.a >= 0.5 &&
                  (tapC.r >= -1e30 && tapC.r <= 1e30) &&
                  (tapC.g >= -1e30 && tapC.g <= 1e30) &&
                  (tapC.b >= -1e30 && tapC.b <= 1e30);
                if (!tapOk) { continue; }
                let tapND = textureLoad(prevNormalDepth, tp, 0);
                let tapM = textureLoad(prevMoments, tp, 0);

                var valid = false;
                if (isSky) {
                  valid = tapND.w >= 900.0;
                } else if (tapND.w < 900.0) {
                  let nMatch = dot(rawFirstN, tapND.xyz);
                  let dMatch = abs(expectedPrevDist - tapND.w);
                  valid = (nMatch > 0.78) && (dMatch < 0.14 * max(1.0, tapND.w));
                }

                if (valid) {
                  let w = wx * wy;
                  let tapAR = textureLoad(prevAlbedoRough, tp, 0);
                  reprojSum += tapC.rgb * w;
                  reprojAlbSum += tapAR.rgb * w;
                  reprojRoughSum += tapAR.a * w;
                  reprojMomSum += (tapM.rg / max(1.0, tapC.a)) * w;
                  reprojHistSum += tapC.a * w;
                  reprojW += w;
                }
              }
            }
          }
        }

        if (reprojW > 0.05) {
          let histColor = reprojSum / reprojW;
          let histMoments = reprojMomSum / reprojW;
          let histLen = min(14.0, (reprojHistSum / reprojW) + 1.0);
          let alpha = max(select(0.20, 0.35, isSky), 1.0 / histLen);
          newAverageColor = mix(histColor, newColor, alpha);
          firstAlbedo = mix(reprojAlbSum / reprojW, rawFirstA, alpha);
          firstRoughness = mix(reprojRoughSum / reprojW, rawFirstR, alpha);
          N = histLen;
          let lum = luminance(newColor);
          let avgMoments = mix(histMoments, vec2<f32>(lum, lum * lum), alpha);
          newMoments = avgMoments * N;
        } else {
          newAverageColor = newColor;
          firstAlbedo = rawFirstA;
          firstRoughness = rawFirstR;
          N = 1.0;
          let lum = luminance(newColor);
          newMoments = vec2<f32>(lum, lum * lum);
        }
        firstNormal = rawFirstN;
        firstDepth = rawFirstD;
        latestNoise = 0.0;
      } else {
        N = N0 + 1.0;
        newAverageColor = (pAccum.rgb * N0 + newColor) / max(1.0, N);
        if (N0 < 0.5) {
          firstNormal = rawFirstN;
          firstDepth = rawFirstD;
          firstAlbedo = rawFirstA;
          firstRoughness = rawFirstR;
        } else {
          firstAlbedo = mix(pAlbedo.rgb, rawFirstA, 1.0 / N);
          firstRoughness = mix(pAlbedo.a, rawFirstR, 1.0 / N);
          let bothSurface = (rawFirstD < 900.0) && (pNorm.a < 900.0);
          if (bothSurface && abs(rawFirstD - pNorm.a) < 0.25 * max(1.0, pNorm.a)) {
            firstNormal = normalize(mix(pNorm.xyz, rawFirstN, 1.0 / N));
            firstDepth = mix(pNorm.a, rawFirstD, 1.0 / N);
          } else {
            firstNormal = rawFirstN;
            firstDepth = rawFirstD;
          }
        }

        let lum = luminance(newColor);
        newMoments.x = pMoments.x + lum;
        newMoments.y = pMoments.y + (lum * lum);

        let sigma = getNoise(newMoments, N);
        let mean = newMoments.x / max(1.0, N);
        latestNoise = (sigma / sqrt(max(1.0, N))) / (mean + EPSILON);
      }
    }
  }

  textureStore(outAccum, id, vec4<f32>(newAverageColor, N));
  textureStore(outMoments, id, vec4<f32>(newMoments.x, newMoments.y, sampleP, latestNoise));
  textureStore(outNormalDepth, id, vec4<f32>(firstNormal, firstDepth));
  textureStore(outAlbedoRough, id, vec4<f32>(firstAlbedo, firstRoughness));
}
`;
}

// SVGF Pass 0: Albedo Demodulation + Firefly Clipping + Spatial/Temporal Variance Estimation
export const SVGF_PREPARE_WGSL = /* wgsl */ `
struct PrepareUniforms {
  params: vec4<f32>, // x: width, y: height, z: strength, w: isMoving
  dof: vec4<f32>,    // x: apertureSize, y: focusDistance, z: 0, w: 0
};

@group(0) @binding(0) var<uniform> u: PrepareUniforms;
@group(0) @binding(1) var accumTex: texture_2d<f32>;
@group(0) @binding(2) var momentsTex: texture_2d<f32>;
@group(0) @binding(3) var normalDepthTex: texture_2d<f32>;
@group(0) @binding(4) var albedoRoughTex: texture_2d<f32>;
@group(0) @binding(5) var outDemodVar: texture_storage_2d<rgba32float, write>;

fn luminance(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let res = vec2<i32>(i32(u.params.x), i32(u.params.y));
  let id = vec2<i32>(i32(gid.x), i32(gid.y));
  if (id.x >= res.x || id.y >= res.y) {
    return;
  }

  let c0 = textureLoad(accumTex, id, 0);
  let m0 = textureLoad(momentsTex, id, 0);
  let nd0 = textureLoad(normalDepthTex, id, 0);
  let ar0 = textureLoad(albedoRoughTex, id, 0);
  let strength = u.params.z;

  var hdr = c0.rgb;
  let N = max(1.0, c0.a);
  let isSky = nd0.w >= 900.0;
  let coc = select(0.0, u.dof.x * abs(nd0.w - u.dof.y) / max(0.25, nd0.w), !isSky && u.dof.x > 1e-4);
  let dofBlend = smoothstep(0.004, 0.03, coc);

  // Temporal variance of the N-sample accumulated mean
  let meanY = m0.x / N;
  let meanY2 = m0.y / N;
  let rawVar = max(0.0, meanY2 - meanY * meanY);
  var variance = rawVar / N;

  // Tame isolated 1-2px HDR fireflies relative to 3x3 ring before demodulation
  if (strength > 0.05 && !isSky && (N < 32.0 || rawVar > 0.04)) {
    let lum0 = max(hdr.r, max(hdr.g, hdr.b));
    var max1: f32 = 0.0;
    var max2: f32 = 0.0;
    for (var oy: i32 = -1; oy <= 1; oy++) {
      for (var ox: i32 = -1; ox <= 1; ox++) {
        if (ox == 0 && oy == 0) { continue; }
        let np = clamp(id + vec2<i32>(ox, oy), vec2<i32>(0), res - vec2<i32>(1));
        let nc = textureLoad(accumTex, np, 0).rgb;
        let nl = max(nc.r, max(nc.g, nc.b));
        if (nl > max1) {
          max2 = max1;
          max1 = nl;
        } else if (nl > max2) {
          max2 = nl;
        }
      }
    }
    if (lum0 > max(2.0, max2 * 2.4)) {
      hdr *= max(1.2, max2 * 1.45) / max(lum0, 1e-4);
    }
  }

  let baseDenom = max(ar0.rgb, vec3<f32>(0.12));
  let denom = select(mix(baseDenom, vec3<f32>(1.0), dofBlend), vec3<f32>(1.0), isSky);
  let demod = hdr / denom;

  // Normalize variance into demodulated space cleanly without dark-channel blowup
  let avgDenomLum = max(0.12, luminance(denom));
  variance = min(variance / (avgDenomLum * avgDenomLum), 16.0);

  // When history is very short (< 4 samples), reinforce with 3x3 spatial bilateral variance
  if (N < 4.0) {
    var sumLum: f32 = 0.0;
    var sumLumSq: f32 = 0.0;
    var sumW: f32 = 0.0;
    let n0 = nd0.xyz;
    let d0 = nd0.w;
    let nPhiInit = mix(0.16, 0.85, dofBlend);
    let dPhiInit = mix(0.25, 0.90, dofBlend) * max(1.0, d0);

    for (var oy: i32 = -1; oy <= 1; oy++) {
      for (var ox: i32 = -1; ox <= 1; ox++) {
        let np = clamp(id + vec2<i32>(ox, oy), vec2<i32>(0), res - vec2<i32>(1));
        let nc = textureLoad(accumTex, np, 0).rgb;
        let nnd = textureLoad(normalDepthTex, np, 0);
        let nar = textureLoad(albedoRoughTex, np, 0);
        let nSky = nnd.w >= 900.0;
        let nCoc = select(0.0, u.dof.x * abs(nnd.w - u.dof.y) / max(0.25, nnd.w), !nSky && u.dof.x > 1e-4);
        let nDofBlend = smoothstep(0.004, 0.03, nCoc);
        let nBaseDenom = max(nar.rgb, vec3<f32>(0.12));
        let ndenom = select(mix(nBaseDenom, vec3<f32>(1.0), nDofBlend), vec3<f32>(1.0), nSky);
        let ndemod = nc / ndenom;

        let nDiff = n0 - nnd.xyz;
        let wN = exp(-dot(nDiff, nDiff) / nPhiInit);
        let dDiff = abs(d0 - nnd.w);
        let wD = exp(-(dDiff * dDiff) / (dPhiInit * dPhiInit + 1e-5));
        let w = wN * wD;

        let l = luminance(ndemod);
        sumLum += l * w;
        sumLumSq += l * l * w;
        sumW += w;
      }
    }

    let invW = 1.0 / max(sumW, 1e-4);
    let m1 = sumLum * invW;
    let m2 = sumLumSq * invW;
    let spatialVar = min(max(0.0, m2 - m1 * m1), 16.0);
    let blend = clamp((N - 1.0) / 3.0, 0.0, 1.0);
    variance = mix(spatialVar, variance, blend * 0.65);
  }

  textureStore(outDemodVar, id, vec4<f32>(demod, max(variance, 1e-5)));
}
`;

// SVGF Pass 1..K: Variance-Guided Edge-Stopping A-Trous + Final Albedo Remodulation
export const SVGF_ATROUS_WGSL = /* wgsl */ `
struct AtrousUniforms {
  params: vec4<f32>, // x: width, y: height, z: strength, w: isFinalPass (1.0 or 0.0)
  ints: vec4<i32>,   // x: stepSize, y: 0, z: 0, w: 0
  dof: vec4<f32>,    // x: apertureSize, y: focusDistance, z: 0, w: 0
};

@group(0) @binding(0) var<uniform> u: AtrousUniforms;
@group(0) @binding(1) var inColorVar: texture_2d<f32>;
@group(0) @binding(2) var normalDepthTex: texture_2d<f32>;
@group(0) @binding(3) var albedoRoughTex: texture_2d<f32>;
@group(0) @binding(4) var outColorVar: texture_storage_2d<rgba32float, write>;

fn atrousKernel(d: i32) -> f32 {
  switch (d) {
    case 0: { return 0.375; }
    case 1: { return 0.25; }
    default: { return 0.0625; }
  }
}

fn gaussWeight(d: i32) -> f32 {
  switch (d) {
    case 0: { return 0.25; }
    case 1: { return 0.125; }
    default: { return 0.0625; }
  }
}

fn computeFilteredVariance(id: vec2<i32>, res: vec2<i32>) -> f32 {
  var sumV: f32 = 0.0;
  var sumW: f32 = 0.0;
  for (var dy: i32 = -1; dy <= 1; dy++) {
    for (var dx: i32 = -1; dx <= 1; dx++) {
      let p = clamp(id + vec2<i32>(dx, dy), vec2<i32>(0), res - vec2<i32>(1));
      let v = textureLoad(inColorVar, p, 0).a;
      let w = gaussWeight(abs(dx) + abs(dy));
      sumV += v * w;
      sumW += w;
    }
  }
  return max(1e-5, sumV / max(sumW, 1e-5));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let res = vec2<i32>(i32(u.params.x), i32(u.params.y));
  let id = vec2<i32>(i32(gid.x), i32(gid.y));
  if (id.x >= res.x || id.y >= res.y) {
    return;
  }

  let stepSize = max(1, u.ints.x);
  let strength = u.params.z;
  let isFinalPass = u.params.w > 0.5;

  let center = textureLoad(inColorVar, id, 0);
  let nd0 = textureLoad(normalDepthTex, id, 0);
  let ar0 = textureLoad(albedoRoughTex, id, 0);

  let n0 = nd0.xyz;
  let d0 = nd0.w;
  let r0 = clamp(ar0.a, 0.02, 1.0);
  let isSky = d0 >= 900.0;
  let coc = select(0.0, u.dof.x * abs(d0 - u.dof.y) / max(0.25, d0), !isSky && u.dof.x > 1e-4);
  let dofBlend = smoothstep(0.004, 0.03, coc);

  let gVar = computeFilteredVariance(id, res);
  let phiC = max(0.04, strength * (0.12 + 1.35 * sqrt(gVar)) / pow(f32(stepSize), 0.55));
  let nPhi = mix(mix(0.05, 0.18, smoothstep(0.05, 0.65, r0)), 0.85, dofBlend);
  let dPhi = mix(0.25, 0.90, dofBlend) * max(1.0, d0);
  let aPhi = mix(0.22, 2.5, dofBlend);

  var sumColor = vec3<f32>(0.0);
  var sumVar: f32 = 0.0;
  var sumW: f32 = 0.0;

  for (var dy: i32 = -2; dy <= 2; dy++) {
    for (var dx: i32 = -2; dx <= 2; dx++) {
      let p = clamp(id + vec2<i32>(dx, dy) * stepSize, vec2<i32>(0), res - vec2<i32>(1));
      var tap = center;
      if (dx != 0 || dy != 0) {
        tap = textureLoad(inColorVar, p, 0);
      }
      let nd1 = textureLoad(normalDepthTex, p, 0);
      let ar1 = textureLoad(albedoRoughTex, p, 0);

      let cDiff = center.rgb - tap.rgb;
      let cDistSq = dot(cDiff, cDiff) / 3.0;
      let wC = exp(-cDistSq / (phiC * phiC + 1e-5));

      let nDiff = n0 - nd1.xyz;
      let wN = exp(-dot(nDiff, nDiff) / nPhi);

      let dDiff = abs(d0 - nd1.w);
      let wD = exp(-(dDiff * dDiff) / (dPhi * dPhi + 1e-5));

      let rDiff = abs(r0 - clamp(ar1.a, 0.02, 1.0));
      let wR = exp(-(rDiff * rDiff) / 0.12);

      let aDiff = ar0.rgb - ar1.rgb;
      let wA = exp(-dot(aDiff, aDiff) / aPhi);

      let kW = atrousKernel(abs(dx)) * atrousKernel(abs(dy));
      let weight = kW * wC * wN * wD * wR * wA;

      sumColor += tap.rgb * weight;
      sumVar += tap.a * weight * weight;
      sumW += weight;
    }
  }

  let invW = 1.0 / max(sumW, 1e-5);
  let filtered = sumColor * invW;
  let nextVar = sumVar * invW * invW;

  if (isFinalPass) {
    let baseDenom = max(ar0.rgb, vec3<f32>(0.12));
    let denom = select(mix(baseDenom, vec3<f32>(1.0), dofBlend), vec3<f32>(1.0), isSky);
    textureStore(outColorVar, id, vec4<f32>(filtered * denom, 1.0));
  } else {
    textureStore(outColorVar, id, vec4<f32>(filtered, nextVar));
  }
}
`;

export const BLOOM_EXTRACT_WGSL = /* wgsl */ `
struct BloomExtractUniforms {
  params: vec4<f32>, // x: srcW, y: srcH, z: dstW, w: dstH
  thresh: vec4<f32>, // x: bloomThreshold, yzw: 0
};

@group(0) @binding(0) var<uniform> u: BloomExtractUniforms;
@group(0) @binding(1) var srcColorTex: texture_2d<f32>;
@group(0) @binding(2) var outBloom: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let srcRes = vec2<i32>(i32(u.params.x), i32(u.params.y));
  let dstRes = vec2<i32>(i32(u.params.z), i32(u.params.w));
  let id = vec2<i32>(i32(gid.x), i32(gid.y));
  if (id.x >= dstRes.x || id.y >= dstRes.y) {
    return;
  }

  let baseCoord = vec2<i32>(
    i32((f32(id.x) + 0.5) / f32(dstRes.x) * f32(srcRes.x)),
    i32((f32(id.y) + 0.5) / f32(dstRes.y) * f32(srcRes.y))
  );
  let threshold = u.thresh.x;

  var max1: f32 = 0.0;
  var max2: f32 = 0.0;
  for (var dy: i32 = -1; dy <= 1; dy++) {
    for (var dx: i32 = -1; dx <= 1; dx++) {
      let sc = clamp(baseCoord + vec2<i32>(dx, dy), vec2<i32>(0), srcRes - vec2<i32>(1));
      let s = max(textureLoad(srcColorTex, sc, 0).rgb, vec3<f32>(0.0));
      let l = max(s.r, max(s.g, s.b));
      if (l > max1) {
        max2 = max1;
        max1 = l;
      } else if (l > max2) {
        max2 = l;
      }
    }
  }

  let spikeTrigger = max(threshold * 1.15, max2 * 2.1);
  let outlierCap = max(threshold * 0.9, max2 * 1.5);
  var avgColor = vec3<f32>(0.0);
  for (var dy: i32 = -1; dy <= 1; dy++) {
    for (var dx: i32 = -1; dx <= 1; dx++) {
      let sc = clamp(baseCoord + vec2<i32>(dx, dy), vec2<i32>(0), srcRes - vec2<i32>(1));
      var s = max(textureLoad(srcColorTex, sc, 0).rgb, vec3<f32>(0.0));
      let l = max(s.r, max(s.g, s.b));
      if (l > spikeTrigger) {
        s *= outlierCap / max(l, 1e-4);
      }
      avgColor += s;
    }
  }
  let c = avgColor / 9.0;

  let brightness = max(c.r, max(c.g, c.b));
  let knee = threshold * 0.5 + 1e-4;
  var soft = clamp(brightness - threshold + knee, 0.0, 2.0 * knee);
  soft = (soft * soft) / (4.0 * knee);
  let contrib = max(soft, brightness - threshold) / max(brightness, 1e-4);
  var bloom = c * max(0.0, contrib);
  let bloomPeak = max(bloom.r, max(bloom.g, bloom.b));
  if (bloomPeak > 8.0) {
    bloom *= 8.0 / bloomPeak;
  }
  textureStore(outBloom, id, vec4<f32>(bloom, 1.0));
}
`;

export const BLOOM_BLUR_WGSL = /* wgsl */ `
struct BloomBlurUniforms {
  params: vec4<f32>,   // x: activeWidth, y: activeHeight, z: stepUVX, w: stepUVY
  uvBounds: vec4<f32>, // x: uvScaleX, y: uvScaleY, z: maxU, w: maxV
};

@group(0) @binding(0) var<uniform> u: BloomBlurUniforms;
@group(0) @binding(1) var srcTex: texture_2d<f32>;
@group(0) @binding(2) var srcSampler: sampler;
@group(0) @binding(3) var outTex: texture_storage_2d<rgba16float, write>;

fn bloomWeight(i: i32) -> f32 {
  switch (i) {
    case 0: { return 0.227027; }
    case 1: { return 0.1945946; }
    case 2: { return 0.1216216; }
    case 3: { return 0.054054; }
    default: { return 0.016216; }
  }
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let res = vec2<i32>(i32(u.params.x), i32(u.params.y));
  let id = vec2<i32>(i32(gid.x), i32(gid.y));
  if (id.x >= res.x || id.y >= res.y) {
    return;
  }

  let maxUV = u.uvBounds.zw;
  let uv = clamp(((vec2<f32>(id) + vec2<f32>(0.5)) / vec2<f32>(res)) * u.uvBounds.xy, vec2<f32>(0.0), maxUV);
  let stepUV = u.params.zw;

  var result = textureSampleLevel(srcTex, srcSampler, uv, 0.0).rgb * bloomWeight(0);
  for (var i: i32 = 1; i < 5; i++) {
    let off = stepUV * f32(i);
    let w = bloomWeight(i);
    result += textureSampleLevel(srcTex, srcSampler, clamp(uv + off, vec2<f32>(0.0), maxUV), 0.0).rgb * w;
    result += textureSampleLevel(srcTex, srcSampler, clamp(uv - off, vec2<f32>(0.0), maxUV), 0.0).rgb * w;
  }
  textureStore(outTex, id, vec4<f32>(result, 1.0));
}
`;

export const DISPLAY_WGSL = /* wgsl */ `
struct DisplayUniforms {
  grading0: vec4<f32>, // x: noiseFloor, y: exposure, z: bloomIntensity, w: contrast
  grading1: vec4<f32>, // x: saturation, y: temperature, z: vignette, w: chromaticAberration
  lensRes: vec4<f32>,  // x: lensDistortion, y: texW, z: texH, w: isSrgbTarget (0 or 1)
  ints: vec4<i32>,     // x: viewType, y: toneMapper, z: bloomEnabled, w: 0
  bloomUv: vec4<f32>,  // x: uvScaleX, y: uvScaleY, z: maxU, w: maxV
};

@group(0) @binding(0) var<uniform> u: DisplayUniforms;
@group(0) @binding(1) var colorTex: texture_2d<f32>;
@group(0) @binding(2) var momentsTex: texture_2d<f32>;
@group(0) @binding(3) var normalTex: texture_2d<f32>;
@group(0) @binding(4) var albedoTex: texture_2d<f32>;
@group(0) @binding(5) var bloomTex: texture_2d<f32>;
@group(0) @binding(6) var bloomSampler: sampler;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vsMain(@builtin(vertex_index) vid: u32) -> VSOut {
  var p = vec2<f32>(-1.0, 3.0);
  switch (vid) {
    case 0u: { p = vec2<f32>(-1.0, -1.0); }
    case 1u: { p = vec2<f32>( 3.0, -1.0); }
    default: { p = vec2<f32>(-1.0,  3.0); }
  }
  var out: VSOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  // Flip Y so uv.y = 0 maps to top row of compute output textures
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

fn loadBilinearColor(uv: vec2<f32>) -> vec4<f32> {
  let dims = vec2<i32>(i32(u.lensRes.y), i32(u.lensRes.z));
  let maxCoord = dims - vec2<i32>(1);
  let f = uv * vec2<f32>(dims) - vec2<f32>(0.5);
  let p0 = vec2<i32>(floor(f));
  let frac = clamp(f - vec2<f32>(p0), vec2<f32>(0.0), vec2<f32>(1.0));
  let c00 = textureLoad(colorTex, clamp(p0, vec2<i32>(0), maxCoord), 0);
  let c10 = textureLoad(colorTex, clamp(p0 + vec2<i32>(1, 0), vec2<i32>(0), maxCoord), 0);
  let c01 = textureLoad(colorTex, clamp(p0 + vec2<i32>(0, 1), vec2<i32>(0), maxCoord), 0);
  let c11 = textureLoad(colorTex, clamp(p0 + vec2<i32>(1, 1), vec2<i32>(0), maxCoord), 0);
  return mix(mix(c00, c10, frac.x), mix(c01, c11, frac.x), frac.y);
}

fn toneMapACES(x: vec3<f32>) -> vec3<f32> {
  let a: f32 = 2.51;
  let b: f32 = 0.03;
  let c: f32 = 2.43;
  let d: f32 = 0.59;
  let e: f32 = 0.14;
  return clamp((x * (a * x + vec3<f32>(b))) / (x * (c * x + vec3<f32>(d)) + vec3<f32>(e)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn toneMapAgX(x: vec3<f32>) -> vec3<f32> {
  let agxIn = mat3x3<f32>(
    vec3<f32>(0.84247906, 0.04232824, 0.04237565),
    vec3<f32>(0.07843360, 0.87846864, 0.07843360),
    vec3<f32>(0.07922375, 0.07916613, 0.87914297)
  );
  let agxOut = mat3x3<f32>(
    vec3<f32>( 1.19687900, -0.05289685, -0.05297163),
    vec3<f32>(-0.09802088,  1.15190313, -0.09804345),
    vec3<f32>(-0.09902974, -0.09896118,  1.15107367)
  );
  var v = max(agxIn * x, vec3<f32>(1e-6));
  v = clamp((log2(v) + vec3<f32>(12.47393)) / 16.5, vec3<f32>(0.0), vec3<f32>(1.0));
  let v2 = v * v;
  let v4 = v2 * v2;
  let poly = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - vec3<f32>(0.00232);
  return clamp(agxOut * poly, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn toneMapReinhard(x: vec3<f32>) -> vec3<f32> {
  let lum = dot(x, vec3<f32>(0.2126, 0.7152, 0.0722));
  let mappedLum = lum / (1.0 + lum);
  return clamp(x * (mappedLum / max(lum, 1e-5)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn heatmap(v: f32) -> vec3<f32> {
  let t = clamp(v, 0.0, 1.0);
  let c0 = vec3<f32>(0.06, 0.10, 0.25);
  let c1 = vec3<f32>(0.10, 0.65, 0.78);
  let c2 = vec3<f32>(0.95, 0.85, 0.18);
  let c3 = vec3<f32>(0.98, 0.22, 0.12);
  if (t < 0.33) { return mix(c0, c1, t / 0.33); }
  if (t < 0.66) { return mix(c1, c2, (t - 0.33) / 0.33); }
  return mix(c2, c3, (t - 0.66) / 0.34);
}

@fragment
fn fsMain(in: VSOut) -> @location(0) vec4<f32> {
  let dims = vec2<i32>(i32(u.lensRes.y), i32(u.lensRes.z));
  let pix = clamp(vec2<i32>(in.uv * vec2<f32>(dims)), vec2<i32>(0), dims - vec2<i32>(1));
  let viewType = u.ints.x;

  var outputColor = vec3<f32>(0.0);

  if (viewType == 0) {
    let centered = in.uv * 2.0 - vec2<f32>(1.0);
    let r2 = dot(centered, centered);
    let warpedCenter = centered * (1.0 + u.lensRes.x * r2);
    let baseUV = clamp(warpedCenter * 0.5 + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));

    var hdr: vec3<f32>;
    if (u.grading1.w > 0.001) {
      let caOffset = centered * (u.grading1.w * 0.009 * sqrt(max(0.0, r2)));
      let hdrR = max(loadBilinearColor(clamp(baseUV + caOffset, vec2<f32>(0.0), vec2<f32>(1.0))).r, 0.0);
      let hdrG = max(loadBilinearColor(baseUV).g, 0.0);
      let hdrB = max(loadBilinearColor(clamp(baseUV - caOffset, vec2<f32>(0.0), vec2<f32>(1.0))).b, 0.0);
      hdr = vec3<f32>(hdrR, hdrG, hdrB);
    } else {
      hdr = max(loadBilinearColor(baseUV).rgb, vec3<f32>(0.0));
    }

    if (u.ints.z == 1 && u.grading0.z > 0.001) {
      let bloomUV = clamp(baseUV * u.bloomUv.xy, vec2<f32>(0.0), u.bloomUv.zw);
      hdr += max(textureSampleLevel(bloomTex, bloomSampler, bloomUV, 0.0).rgb, vec3<f32>(0.0)) * u.grading0.z;
    }

    let temp = u.grading1.y;
    let wb = vec3<f32>(
      1.0 + max(0.0, temp) * 0.28 - max(0.0, -temp) * 0.18,
      1.0 + temp * 0.04,
      1.0 + max(0.0, -temp) * 0.32 - max(0.0, temp) * 0.22
    );
    hdr *= wb * exp2(u.grading0.y);

    let tmIdx = u.ints.y;
    var mapped: vec3<f32>;
    if (tmIdx == 1) {
      mapped = toneMapAgX(hdr);
    } else if (tmIdx == 2) {
      mapped = toneMapReinhard(hdr);
    } else {
      mapped = toneMapACES(hdr);
    }

    mapped = clamp((mapped - vec3<f32>(0.18)) * u.grading0.w + vec3<f32>(0.18), vec3<f32>(0.0), vec3<f32>(1.0));
    let luma = dot(mapped, vec3<f32>(0.2126, 0.7152, 0.0722));
    mapped = clamp(mix(vec3<f32>(luma), mapped, u.grading1.x), vec3<f32>(0.0), vec3<f32>(1.0));

    if (u.grading1.z > 0.001) {
      let vig = 1.0 - u.grading1.z * smoothstep(0.45, 1.45, length(centered));
      mapped *= clamp(vig, 0.15, 1.0);
    }

    outputColor = pow(max(mapped, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
  } else if (viewType == 1) {
    let moments = textureLoad(momentsTex, pix, 0);
    let relNoise = moments.a / max(0.005, u.grading0.x * 4.0);
    outputColor = heatmap(relNoise);
  } else if (viewType == 2) {
    let moments = textureLoad(momentsTex, pix, 0);
    outputColor = vec3<f32>(moments.b);
  } else if (viewType == 3) {
    let norm = textureLoad(normalTex, pix, 0);
    outputColor = norm.rgb * 0.5 + vec3<f32>(0.5);
  } else {
    let alb = textureLoad(albedoTex, pix, 0);
    outputColor = pow(clamp(alb.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
  }

  return vec4<f32>(outputColor, 1.0);
}
`;

export const RESTIR_TEMPORAL_WGSL = /* wgsl */ `
${WGSL_COMMON_TYPES}

@group(0) @binding(0) var<uniform> u: TracerUniforms;
@group(0) @binding(1) var<storage, read> gbuffer: array<RestirGBufPixel>;
@group(0) @binding(2) var<storage, read> prevReservoirs: array<Reservoir>;
@group(0) @binding(3) var<storage, read_write> outReservoirs: array<Reservoir>;
@group(0) @binding(4) var prevNormalDepth: texture_2d<f32>;

@group(1) @binding(0) var<storage, read> vertNormals: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read> triangles: array<vec4<i32>>;
@group(1) @binding(2) var<storage, read> primitives: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read> matLights: array<vec4<f32>>;
@group(1) @binding(4) var<storage, read> nodes: array<vec4<f32>>;

@group(2) @binding(0) var envTex: texture_2d<f32>;
@group(2) @binding(1) var envSampler: sampler;
@group(2) @binding(2) var envCdfTex: texture_2d<f32>;

${WGSL_COMMON_FETCH_AND_NEE}

fn zeroReservoir() -> Reservoir {
  var r: Reservoir;
  r.posOrDirKind = vec4<f32>(0.0);
  r.normalSrcPdf = vec4<f32>(0.0);
  r.emitFocus = vec4<f32>(0.0);
  r.stats = vec4<f32>(0.0);
  return r;
}

fn updateReservoir(
  r: ptr<function, Reservoir>,
  cand: Reservoir,
  wi: f32,
  rndU: f32
) {
  (*r).stats.x += wi;
  if (wi > 0.0 && rndU * (*r).stats.x < wi) {
    (*r).posOrDirKind = cand.posOrDirKind;
    (*r).normalSrcPdf = cand.normalSrcPdf;
    (*r).emitFocus = cand.emitFocus;
    (*r).stats.w = cand.stats.w;
  }
}

fn sampleEnvCandidate(
  info: NEEInfo,
  envRnd: vec2<f32>,
  seed: ptr<function, u32>,
  candOut: ptr<function, Reservoir>
) -> f32 {
  if (u.envParams.y <= 1e-4) {
    return 0.0;
  }
  let envPreset = u.ints1.y;
  let sunDir = u.sunDirIntensity.xyz;
  let sunIntensity = u.sunDirIntensity.w;
  let envIntensity = u.envParams.y;
  let skyTurbidity = u.envParams.w;

  var L = vec3<f32>(0.0, 1.0, 0.0);
  var envRad = vec3<f32>(0.0);
  var envPdfSA: f32 = 0.0;

  if (envPreset == 4 && sunDir.y >= -0.02) {
    let cosTheta = mix(SUN_COS_MAX, 1.0, envRnd.x);
    let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    let phi = 2.0 * PI * envRnd.y;

    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(sunDir.z) < 0.999);
    let tanS = normalize(cross(up, sunDir));
    let bitS = cross(sunDir, tanS);
    L = normalize(tanS * (sinTheta * cos(phi)) + bitS * (sinTheta * sin(phi)) + sunDir * cosTheta);
    envRad = nishitaSunTransmittance(L, skyTurbidity) * (8.5 * sunIntensity * envIntensity / SUN_OMEGA);
    envPdfSA = 1.0 / SUN_OMEGA;
  } else if (envPreset == 5 && u.ints1.z == 1) {
    let rRow = envRnd.x;
    var loY: i32 = 0;
    var hiY: i32 = 127;
    for (var it: i32 = 0; it < 7; it++) {
      let mid = (loY + hiY) >> 1u;
      let cdfY = textureLoad(envCdfTex, vec2<i32>(mid, 128), 0).r;
      if (cdfY < rRow) { loY = mid + 1; } else { hiY = mid; }
    }
    let row = clamp(loY, 0, 127);

    let rCol = envRnd.y;
    var loX: i32 = 0;
    var hiX: i32 = 255;
    for (var it: i32 = 0; it < 8; it++) {
      let mid = (loX + hiX) >> 1u;
      let cdfX = textureLoad(envCdfTex, vec2<i32>(mid, row), 0).r;
      if (cdfX < rCol) { loX = mid + 1; } else { hiX = mid; }
    }
    let col = clamp(loX, 0, 255);

    let euv = vec2<f32>(
      (f32(col) + rand(seed)) / 256.0,
      (f32(row) + rand(seed)) / 128.0
    );
    L = equirectUVToDir(euv);
    let pCell = textureLoad(envCdfTex, vec2<i32>(col, row), 0).g;
    let sinTheta = max(1e-4, sin(clamp(euv.y, 0.0005, 0.9995) * PI));
    envPdfSA = (pCell * 256.0 * 128.0) / (2.0 * PI * PI * sinTheta);
    if (envPdfSA < 1e-7) { return 0.0; }
    envRad = textureSampleLevel(envTex, envSampler, euv, 0.0).rgb * envIntensity;
  } else {
    return 0.0;
  }

  var cand = zeroReservoir();
  cand.posOrDirKind = vec4<f32>(L, 2.0);
  cand.normalSrcPdf = vec4<f32>(vec3<f32>(0.0), envPdfSA);
  cand.emitFocus = vec4<f32>(envRad, 0.0);

  let ev = evalReservoirUnshadowed(info, cand);
  cand.stats.w = ev.targetPdf;
  *candOut = cand;
  return select(0.0, ev.targetPdf / max(1e-7, envPdfSA), ev.targetPdf > 1e-7);
}

fn sampleAreaCandidate(
  info: NEEInfo,
  areaRnd: vec2<f32>,
  seed: ptr<function, u32>,
  candOut: ptr<function, Reservoir>
) -> f32 {
  let lightEntryIdx = sampleLightIndex(seed);
  let lightEntry = fetchLight(lightEntryIdx);
  let triIdx = i32(round(lightEntry.x));
  let lightPdfArea = max(1e-7, lightEntry.w);
  let lTri = fetchTriangle(triIdx);
  let lMat = fetchMaterial(lTri.materialID);

  var lightPos: vec3<f32>;
  var lightN: vec3<f32>;
  if (lTri.primType > 0) {
    let pRes = samplePrimitiveLightPoint(lTri.primType, lTri.vertexIndices.x, info.pos, areaRnd, seed);
    lightPos = pRes.lightPos;
    lightN = pRes.lightN;
  } else {
    let lv0 = fetchVertex(lTri.vertexIndices.x);
    let lv1 = fetchVertex(lTri.vertexIndices.y);
    let lv2 = fetchVertex(lTri.vertexIndices.z);
    lightPos = sampleTrianglePoint2D(lv0, lv1, lv2, areaRnd);

    let ln0 = fetchNormal(lTri.vertexIndices.x);
    let ln1 = fetchNormal(lTri.vertexIndices.y);
    let ln2 = fetchNormal(lTri.vertexIndices.z);
    let avgLN = ln0 + ln1 + ln2;
    lightN = normalize(cross(lv1 - lv0, lv2 - lv0));
    if (dot(lightN, avgLN) < 0.0) { lightN = -lightN; }
  }

  let baseEmit = lMat.albedo * lMat.emissionIntensity * (lMat.focusPower + 1.0);
  var cand = zeroReservoir();
  cand.posOrDirKind = vec4<f32>(lightPos, 1.0);
  cand.normalSrcPdf = vec4<f32>(lightN, lightPdfArea);
  cand.emitFocus = vec4<f32>(baseEmit, lMat.focusPower);

  let ev = evalReservoirUnshadowed(info, cand);
  cand.stats.w = ev.targetPdf;
  *candOut = cand;
  return select(0.0, (0.25 * ev.targetPdf) / lightPdfArea, ev.targetPdf > 1e-7);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let width = i32(u.resAndPlane.x);
  let height = i32(u.resAndPlane.y);
  let id = vec2<i32>(i32(gid.x), i32(gid.y));
  if (id.x >= width || id.y >= height) {
    return;
  }

  let pixIdx = u32(id.y * width + id.x);
  let g = gbuffer[pixIdx];
  let flags = bitcast<u32>(g.indirectAndFlags.w);
  let isReSTIRSurface = (flags & 1u) != 0u;
  let tracedThisFrame = (flags & 2u) != 0u;
  let reprojectMode = (flags & 4u) != 0u;

  if (!tracedThisFrame || !isReSTIRSurface) {
    outReservoirs[pixIdx] = zeroReservoir();
    return;
  }

  let info = unpackRestirGBuf(g);
  let frameID = u.ints0.x;
  let globalSampleCount = u.ints0.y;
  let pxHash = triple32(u32(id.x) ^ triple32(u32(id.y)));
  var seed = triple32(pxHash ^ triple32(u32(globalSampleCount + 7)) ^ triple32(u32(frameID + 13)) ^ 0x9e3779b9u);

  var curRes = zeroReservoir();

  if (u.ints2.x > 0 && u.lightFogA.x > 1e-6) {
    for (var c: i32 = 0; c < 4; c++) {
      var cand: Reservoir;
      let aRnd = vec2<f32>(rand(&seed), rand(&seed));
      let wi = sampleAreaCandidate(info, aRnd, &seed, &cand);
      updateReservoir(&curRes, cand, wi, rand(&seed));
    }
  }

  var envCand: Reservoir;
  let eRnd = vec2<f32>(rand(&seed), rand(&seed));
  let wiEnv = sampleEnvCandidate(info, eRnd, &seed, &envCand);
  updateReservoir(&curRes, envCand, wiEnv, rand(&seed));

  curRes.stats.y = 1.0;
  let chosenKind = i32(round(curRes.posOrDirKind.w));
  if (chosenKind > 0 && curRes.stats.w > 1e-7 && curRes.stats.x > 0.0) {
    let evCur = evalReservoirUnshadowed(info, curRes);
    let trCur = evalReservoirTransmittance(info.pos, info.geomN, curRes, evCur);
    if (max(trCur.r, max(trCur.g, trCur.b)) < 1e-4) {
      curRes.posOrDirKind.w = 0.0;
      curRes.stats.z = 0.0;
      curRes.stats.w = 0.0;
    } else {
      curRes.stats.z = curRes.stats.x / curRes.stats.w;
    }
  } else {
    curRes.posOrDirKind.w = 0.0;
    curRes.stats.z = 0.0;
    curRes.stats.w = 0.0;
  }

  // Temporal reuse
  var hasPrevCoord = false;
  var prevCoord = id;
  if (reprojectMode) {
    let rel = info.pos - u.prevCamPosFlag.xyz;
    let prevZ = dot(rel, u.prevCamFwdPlaneX.xyz);
    if (prevZ > 0.02) {
      let prevX = dot(rel, u.prevCamRightPlaneY.xyz) / prevZ;
      let prevY = dot(rel, u.prevCamUpPad.xyz) / prevZ;
      let prevNDC = vec2<f32>(
        prevX / max(1e-4, u.prevCamFwdPlaneX.w * 0.5),
        prevY / max(1e-4, u.prevCamRightPlaneY.w * 0.5)
      );
      let prevUV = vec2<f32>(prevNDC.x * 0.5 + 0.5, 0.5 - prevNDC.y * 0.5);
      if (prevUV.x >= 0.0 && prevUV.x <= 1.0 && prevUV.y >= 0.0 && prevUV.y <= 1.0) {
        let candPrev = clamp(vec2<i32>(floor(prevUV * vec2<f32>(f32(width), f32(height)))), vec2<i32>(0), vec2<i32>(width - 1, height - 1));
        let prevND = textureLoad(prevNormalDepth, candPrev, 0);
        let expectedPrevDist = length(rel);
        if (prevND.w < 900.0 && dot(info.shadeN, prevND.xyz) > 0.85 && abs(expectedPrevDist - prevND.w) < 0.12 * max(1.0, prevND.w)) {
          prevCoord = candPrev;
          hasPrevCoord = true;
        }
      }
    }
  } else if (globalSampleCount > 0) {
    hasPrevCoord = true;
  }

  if (!hasPrevCoord) {
    outReservoirs[pixIdx] = curRes;
    return;
  }

  let prevRes = prevReservoirs[u32(prevCoord.y * width + prevCoord.x)];
  if (prevRes.stats.y <= 0.0) {
    outReservoirs[pixIdx] = curRes;
    return;
  }

  let mPrev = min(prevRes.stats.y, select(12.0, 20.0, reprojectMode));
  var comb = zeroReservoir();
  var totalM = curRes.stats.y;

  let wCur = curRes.stats.y * curRes.stats.w * curRes.stats.z;
  updateReservoir(&comb, curRes, wCur, rand(&seed));

  let prevKind = i32(round(prevRes.posOrDirKind.w));
  if (prevKind > 0 && prevRes.stats.w > 1e-7 && prevRes.stats.z > 0.0) {
    let evPrev = evalReservoirUnshadowed(info, prevRes);
    var tPdfPrev = 0.0;
    if (evPrev.targetPdf > 1e-7) {
      let trPrev = evalReservoirTransmittance(info.pos, info.geomN, prevRes, evPrev);
      if (max(trPrev.r, max(trPrev.g, trPrev.b)) >= 1e-4) {
        tPdfPrev = evPrev.targetPdf;
      }
    }
    var pCand = prevRes;
    pCand.stats.w = tPdfPrev;
    let wPrev = mPrev * tPdfPrev * prevRes.stats.z;
    updateReservoir(&comb, pCand, wPrev, rand(&seed));
    totalM += mPrev;
  } else {
    totalM += mPrev;
  }

  comb.stats.y = totalM;
  if (i32(round(comb.posOrDirKind.w)) > 0 && comb.stats.w > 1e-7 && comb.stats.x > 0.0) {
    comb.stats.z = comb.stats.x / max(1e-12, totalM * comb.stats.w);
  } else {
    comb.posOrDirKind.w = 0.0;
    comb.stats.z = 0.0;
    comb.stats.w = 0.0;
  }

  outReservoirs[pixIdx] = comb;
}
`;

export const RESTIR_SPATIAL_WGSL = /* wgsl */ `
${WGSL_COMMON_TYPES}

@group(0) @binding(0) var<uniform> u: TracerUniforms;
@group(0) @binding(1) var<storage, read> gbuffer: array<RestirGBufPixel>;
@group(0) @binding(2) var<storage, read> srcReservoirs: array<Reservoir>;
@group(0) @binding(3) var<storage, read_write> dstReservoirs: array<Reservoir>;
@group(0) @binding(4) var prevAccum: texture_2d<f32>;
@group(0) @binding(5) var prevMoments: texture_2d<f32>;
@group(0) @binding(6) var prevNormalDepth: texture_2d<f32>;
@group(0) @binding(7) var outAccum: texture_storage_2d<rgba32float, write>;
@group(0) @binding(8) var outMoments: texture_storage_2d<rgba32float, write>;

@group(1) @binding(0) var<storage, read> vertNormals: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read> triangles: array<vec4<i32>>;
@group(1) @binding(2) var<storage, read> primitives: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read> matLights: array<vec4<f32>>;
@group(1) @binding(4) var<storage, read> nodes: array<vec4<f32>>;

${WGSL_COMMON_FETCH_AND_NEE}

fn zeroReservoir() -> Reservoir {
  var r: Reservoir;
  r.posOrDirKind = vec4<f32>(0.0);
  r.normalSrcPdf = vec4<f32>(0.0);
  r.emitFocus = vec4<f32>(0.0);
  r.stats = vec4<f32>(0.0);
  return r;
}

fn accumulateAndStore(
  id: vec2<i32>,
  newColor: vec3<f32>,
  firstNormal: vec3<f32>,
  firstDepth: f32,
  pinholeDir: vec3<f32>,
  sampleP: f32,
  reprojectMode: bool,
  pAccum: vec4<f32>,
  pMoments: vec4<f32>
) {
  let N0 = select(pAccum.a, 0.0, reprojectMode);
  var newAverageColor = pAccum.rgb;
  var N = N0;
  var newMoments = pMoments.rg;
  var latestNoise = pMoments.a;

  if (reprojectMode) {
    let isSky = firstDepth >= 900.0;
    let worldPos = u.camPosFocus.xyz + pinholeDir * firstDepth;
    let rel = select(worldPos - u.prevCamPosFlag.xyz, pinholeDir, isSky);
    let prevZ = dot(rel, u.prevCamFwdPlaneX.xyz);

    var reprojSum = vec3<f32>(0.0);
    var reprojMomSum = vec2<f32>(0.0);
    var reprojHistSum: f32 = 0.0;
    var reprojW: f32 = 0.0;

    if (prevZ > 0.02) {
      let prevX = dot(rel, u.prevCamRightPlaneY.xyz) / prevZ;
      let prevY = dot(rel, u.prevCamUpPad.xyz) / prevZ;
      let prevNDC = vec2<f32>(
        prevX / max(1e-4, u.prevCamFwdPlaneX.w * 0.5),
        prevY / max(1e-4, u.prevCamRightPlaneY.w * 0.5)
      );
      let prevUV = vec2<f32>(prevNDC.x * 0.5 + 0.5, 0.5 - prevNDC.y * 0.5);
      if (prevUV.x >= 0.0 && prevUV.x <= 1.0 && prevUV.y >= 0.0 && prevUV.y <= 1.0) {
        let prevRes = vec2<i32>(i32(u.resAndPlane.x), i32(u.resAndPlane.y));
        let prevF = prevUV * vec2<f32>(prevRes) - vec2<f32>(0.5);
        let p0 = vec2<i32>(floor(prevF));
        let frac = clamp(prevF - vec2<f32>(p0), vec2<f32>(0.0), vec2<f32>(1.0));
        let expectedPrevDist = select(length(rel), 1e4, isSky);

        for (var oy: i32 = 0; oy <= 1; oy++) {
          let wy = select(frac.y, 1.0 - frac.y, oy == 0);
          for (var ox: i32 = 0; ox <= 1; ox++) {
            let wx = select(frac.x, 1.0 - frac.x, ox == 0);
            let tp = clamp(p0 + vec2<i32>(ox, oy), vec2<i32>(0), prevRes - vec2<i32>(1));
            let tapC = textureLoad(prevAccum, tp, 0);
            let tapOk = tapC.a >= 0.5 &&
              (tapC.r >= -1e30 && tapC.r <= 1e30) &&
              (tapC.g >= -1e30 && tapC.g <= 1e30) &&
              (tapC.b >= -1e30 && tapC.b <= 1e30);
            if (!tapOk) { continue; }
            let tapND = textureLoad(prevNormalDepth, tp, 0);
            let tapM = textureLoad(prevMoments, tp, 0);

            var valid = false;
            if (isSky) {
              valid = tapND.w >= 900.0;
            } else if (tapND.w < 900.0) {
              let nMatch = dot(firstNormal, tapND.xyz);
              let dMatch = abs(expectedPrevDist - tapND.w);
              valid = (nMatch > 0.78) && (dMatch < 0.14 * max(1.0, tapND.w));
            }

            if (valid) {
              let w = wx * wy;
              reprojSum += tapC.rgb * w;
              reprojMomSum += (tapM.rg / max(1.0, tapC.a)) * w;
              reprojHistSum += tapC.a * w;
              reprojW += w;
            }
          }
        }
      }
    }

    if (reprojW > 0.05) {
      let histColor = reprojSum / reprojW;
      let histMoments = reprojMomSum / reprojW;
      let histLen = min(14.0, (reprojHistSum / reprojW) + 1.0);
      let alpha = max(select(0.20, 0.35, isSky), 1.0 / histLen);
      newAverageColor = mix(histColor, newColor, alpha);
      N = histLen;
      let lum = luminance(newColor);
      let avgMoments = mix(histMoments, vec2<f32>(lum, lum * lum), alpha);
      newMoments = avgMoments * N;
    } else {
      newAverageColor = newColor;
      N = 1.0;
      let lum = luminance(newColor);
      newMoments = vec2<f32>(lum, lum * lum);
    }
    latestNoise = 0.0;
  } else {
    N = N0 + 1.0;
    newAverageColor = (pAccum.rgb * N0 + newColor) / max(1.0, N);

    let lum = luminance(newColor);
    newMoments.x = pMoments.x + lum;
    newMoments.y = pMoments.y + (lum * lum);

    let sigma = getNoise(newMoments, N);
    let mean = newMoments.x / max(1.0, N);
    latestNoise = (sigma / sqrt(max(1.0, N))) / (mean + EPSILON);
  }

  textureStore(outAccum, id, vec4<f32>(newAverageColor, N));
  textureStore(outMoments, id, vec4<f32>(newMoments.x, newMoments.y, sampleP, latestNoise));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let width = i32(u.resAndPlane.x);
  let height = i32(u.resAndPlane.y);
  let id = vec2<i32>(i32(gid.x), i32(gid.y));
  if (id.x >= width || id.y >= height) {
    return;
  }

  let pixIdx = u32(id.y * width + id.x);
  let g = gbuffer[pixIdx];
  let flags = bitcast<u32>(g.indirectAndFlags.w);
  let isReSTIRSurface = (flags & 1u) != 0u;
  let tracedThisFrame = (flags & 2u) != 0u;
  let reprojectMode = (flags & 4u) != 0u;
  let sampleP = g.posAndSampleP.w;
  let globalSampleCount = u.ints0.y;
  let frameID = u.ints0.x;

  var pAccum = textureLoad(prevAccum, id, 0);
  var pMoments = textureLoad(prevMoments, id, 0);
  if (globalSampleCount == 0 && !reprojectMode) {
    pAccum = vec4<f32>(0.0);
    pMoments = vec4<f32>(0.0);
  }

  if (!tracedThisFrame) {
    dstReservoirs[pixIdx] = srcReservoirs[pixIdx];
    textureStore(outAccum, id, pAccum);
    textureStore(outMoments, id, vec4<f32>(pMoments.x, pMoments.y, sampleP, pMoments.a));
    return;
  }

  if (!isReSTIRSurface) {
    dstReservoirs[pixIdx] = zeroReservoir();
    let firstN = vec3<f32>(
      bitcast<f32>(g.shadeNAndGeomN.x),
      bitcast<f32>(g.shadeNAndGeomN.y),
      bitcast<f32>(g.shadeNAndGeomN.z)
    );
    let fd = bitcast<f32>(g.f0AndSheen.x);
    accumulateAndStore(
      id,
      g.indirectAndFlags.xyz,
      firstN,
      fd,
      g.posAndSampleP.xyz,
      sampleP,
      reprojectMode,
      pAccum,
      pMoments
    );
    return;
  }

  let info = unpackRestirGBuf(g);
  let qRes = srcReservoirs[pixIdx];
  let qDepth = length(info.pos - u.camPosFocus.xyz);

  let pxHash = triple32(u32(id.x) ^ triple32(u32(id.y)));
  var seed = triple32(pxHash ^ triple32(u32(globalSampleCount + 29)) ^ triple32(u32(frameID + 47)) ^ 0x85ebca6bu);

  let kCount = select(3, 2, reprojectMode);
  let radius = select(24.0, 14.0, reprojectMode);

  var nbrIndices = array<i32, 3>(0, 0, 0);
  var nValid: i32 = 0;
  var mNbrSum: f32 = 0.0;

  for (var k: i32 = 0; k < 3; k++) {
    if (k >= kCount) { break; }
    let angle = rand(&seed) * 2.0 * PI;
    let rad = sqrt(rand(&seed)) * radius + 1.0;
    let off = vec2<i32>(i32(round(cos(angle) * rad)), i32(round(sin(angle) * rad)));
    if (off.x == 0 && off.y == 0) { continue; }
    let nbId = id + off;
    if (nbId.x < 0 || nbId.x >= width || nbId.y < 0 || nbId.y >= height) { continue; }

    let nbPix = nbId.y * width + nbId.x;
    let nbG = gbuffer[u32(nbPix)];
    let nbFlags = bitcast<u32>(nbG.indirectAndFlags.w);
    if ((nbFlags & 1u) == 0u || (nbFlags & 2u) == 0u) { continue; }

    let nbRes = srcReservoirs[u32(nbPix)];
    if (nbRes.stats.y <= 0.0) { continue; }

    let nbInfo = unpackRestirGBuf(nbG);
    if (dot(info.shadeN, nbInfo.shadeN) <= 0.85) { continue; }
    let nbDepth = length(nbInfo.pos - u.camPosFocus.xyz);
    if (abs(qDepth - nbDepth) > 0.1 * max(1.0, qDepth)) { continue; }
    if (abs(info.roughness - nbInfo.roughness) > 0.25) { continue; }

    nbrIndices[nValid] = nbPix;
    mNbrSum += nbRes.stats.y;
    nValid++;
  }

  var outRes = qRes;
  if (nValid > 0 && mNbrSum > 0.0) {
    let mQ = max(1.0, qRes.stats.y);
    let qHas = (i32(round(qRes.posOrDirKind.w)) > 0) && (qRes.stats.w > 1e-7) && (qRes.stats.z > 0.0);

    var comb = zeroReservoir();
    var mQAccum: f32 = 0.0;

    for (var j: i32 = 0; j < 3; j++) {
      if (j >= nValid) { break; }
      let nbPix = u32(nbrIndices[j]);
      let nbG = gbuffer[nbPix];
      let nbInfo = unpackRestirGBuf(nbG);
      let nbRes = srcReservoirs[nbPix];
      let mJ = nbRes.stats.y;
      let alphaJ = mJ / mNbrSum;

      if (i32(round(nbRes.posOrDirKind.w)) > 0 && nbRes.stats.w > 1e-7 && nbRes.stats.z > 0.0) {
        let evQ_Yj = evalReservoirUnshadowed(info, nbRes);
        var pQ_Yj = 0.0;
        if (evQ_Yj.targetPdf > 1e-7) {
          let tr = evalReservoirTransmittance(info.pos, info.geomN, nbRes, evQ_Yj);
          if (max(tr.r, max(tr.g, tr.b)) >= 1e-4) {
            pQ_Yj = evQ_Yj.targetPdf;
          }
        }
        let pJ_Yj = nbRes.stats.w;
        let denomJ = mNbrSum * pJ_Yj + mQ * pQ_Yj;
        let mWeightJ = select(0.0, alphaJ * ((mNbrSum * pJ_Yj) / max(1e-12, denomJ)), denomJ > 1e-12);
        let wJ = mWeightJ * pQ_Yj * nbRes.stats.z;

        comb.stats.x += wJ;
        if (wJ > 0.0 && rand(&seed) * comb.stats.x < wJ) {
          comb.posOrDirKind = nbRes.posOrDirKind;
          comb.normalSrcPdf = nbRes.normalSrcPdf;
          comb.emitFocus = nbRes.emitFocus;
          comb.stats.w = pQ_Yj;
        }
      }

      if (qHas) {
        let evJ_Yq = evalReservoirUnshadowed(nbInfo, qRes);
        var pJ_Yq = 0.0;
        if (evJ_Yq.targetPdf > 1e-7) {
          let trQ = evalReservoirTransmittance(nbInfo.pos, nbInfo.geomN, qRes, evJ_Yq);
          if (max(trQ.r, max(trQ.g, trQ.b)) >= 1e-4) {
            pJ_Yq = evJ_Yq.targetPdf;
          }
        }
        let denomQ = mNbrSum * pJ_Yq + mQ * qRes.stats.w;
        mQAccum += select(0.0, alphaJ * ((mQ * qRes.stats.w) / max(1e-12, denomQ)), denomQ > 1e-12);
      }
    }

    if (qHas) {
      let wQ = mQAccum * qRes.stats.w * qRes.stats.z;
      comb.stats.x += wQ;
      if (wQ > 0.0 && rand(&seed) * comb.stats.x < wQ) {
        comb.posOrDirKind = qRes.posOrDirKind;
        comb.normalSrcPdf = qRes.normalSrcPdf;
        comb.emitFocus = qRes.emitFocus;
        comb.stats.w = qRes.stats.w;
      }
    }

    comb.stats.y = min(mQ + mNbrSum, select(32.0, 24.0, reprojectMode));
    if (i32(round(comb.posOrDirKind.w)) > 0 && comb.stats.w > 1e-7 && comb.stats.x > 0.0) {
      comb.stats.z = comb.stats.x / comb.stats.w;
    } else {
      comb.posOrDirKind.w = 0.0;
      comb.stats.z = 0.0;
      comb.stats.w = 0.0;
    }
    outRes = comb;
  }

  dstReservoirs[pixIdx] = outRes;

  var directColor = vec3<f32>(0.0);
  if (i32(round(outRes.posOrDirKind.w)) > 0 && outRes.stats.w > 1e-7 && outRes.stats.z > 0.0) {
    let evFinal = evalReservoirUnshadowed(info, outRes);
    let trFinal = evalReservoirTransmittance(info.pos, info.geomN, outRes, evFinal);
    directColor = clampFirefly(evFinal.unshadowedContrib * trFinal * outRes.stats.z, 16.0);
  }

  let newColor = g.indirectAndFlags.xyz + directColor;
  let camToHit = info.pos - u.camPosFocus.xyz;
  let hitDist = length(camToHit);
  let pinholeDir = camToHit / max(1e-5, hitDist);

  accumulateAndStore(
    id,
    newColor,
    info.shadeN,
    hitDist,
    pinholeDir,
    sampleP,
    reprojectMode,
    pAccum,
    pMoments
  );
}
`;

