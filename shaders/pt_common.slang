// Shared scene access, sampling and BSDF code. Every arm uses exactly this file.
#ifndef PT_COMMON_SLANG
#define PT_COMMON_SLANG
#ifndef TEX_WORLD
#define TEX_WORLD 0
#endif
static const float PI = 3.14159265359f;
static const float INV_PI = 0.31830988618f;

uint hashU(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}
struct Rng
{
    uint s;
    __init(uint2 px, uint frame, uint salt)
    {
        s = hashU(px.x ^ hashU(px.y ^ hashU(frame ^ hashU(salt * 0x9E3779B9u + 77u))));
    }
    [mutating] uint nextU()
    {
        uint o = s;
        s = s * 747796405u + 2891336453u;
        uint w = ((o >> ((o >> 28u) + 4u)) ^ o) * 277803737u;
        return (w >> 22u) ^ w;
    }[mutating] float next()
    {
        return float(nextU() >> 8) * 0x1p-24f;
    }
    [mutating] float2 next2()
    {
        float a = next();
        return float2(a, next());
    }
};
float lum(float3 c)
{
    return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}

struct Material
{
    float3 base;
    float rough;
    float3 base2;
    float metal;
    float spec;
    uint tex;
    float texScale;
    uint texId;
};
struct Light
{
    float3 p;
    float pmf;
    float3 u;
    float area;
    float3 v;
    float cdf;
    float3 n;
    float pad0;
    float3 Le;
    float nominal;
}; // point = p + a*u + b*v, one-sided

RaytracingAccelerationStructure gTlas;
StructuredBuffer<float3> gPos;
StructuredBuffer<float3> gNrm;
StructuredBuffer<float2> gUv;
StructuredBuffer<uint3> gIdx;
StructuredBuffer<uint> gTriMat;
StructuredBuffer<uint2> gInst; // per instance: first triangle in the shared index buffer, first material
StructuredBuffer<Material> gMats;
StructuredBuffer<Light> gLights;
#if SCENE_TEXTURES
Texture2DArray<float4> gTexBase; // base colour, sRGB already decoded
Texture2DArray<float4> gTexMr;   // g = roughness, b = metalness
SamplerState gSamp;
#endif
uniform uint gNumLights;    // per world
static uint gLightBase = 0; // first light of the current world (fleet mode sets this per thread)
uniform float3 gEnv;        // constant environment radiance

// Light groups. Radiance is linear in every lamp, so a cache may store each lamp's contribution at a fixed nominal
// strength and rescale it when read. kLightGroup -1: all lamps at their current strength. 0: the sky alone. i + 1: lamp
// i alone. Groups 0.. use nominal strength, also for lamps that are off.
static int kLightGroup = -1;
float lampPmf(uint i)
{
    return kLightGroup < 0 ? gLights[gLightBase + i].pmf : (int(i) + 1 == kLightGroup ? 1.f : 0.f);
}
float3 lampRadiance(uint i)
{
    Light l = gLights[gLightBase + i];
    return kLightGroup < 0 ? l.Le : float3(l.nominal);
}
float3 skyRadiance()
{
    return kLightGroup < 0 ? gEnv : float3(kLightGroup == 0 ? 1.f : 0.f);
}
float3 groupStrength(uint group)
{
    return group == 0 ? gEnv : gLights[gLightBase + group - 1].Le / gLights[gLightBase + group - 1].nominal;
}
uniform float gEps; // ray offset in scene units

struct Surf
{
    float3 p;
    float rough;
    float3 ng;
    float t;
    float3 n;
    uint mat;
    float3 kd;
    float alpha;
    float3 f0;
    uint lightHit;
    float3 po;
    uint inst;
}; // po, inst: object-space point and instance, for motion vectors
static const uint HIT_NONE = 0, HIT_SURF = 1, HIT_LIGHT = 2;

float3 procTex(Material m, float3 p, float3 n)
{
    float3 a = abs(n);
    float2 q = a.x > a.y && a.x > a.z ? p.zy : (a.y > a.z ? p.xz : p.xy);
    q *= m.texScale;
    if (m.tex == 1)
    {
        int2 c = int2(floor(q));
        return ((c.x + c.y) & 1) != 0 ? m.base : m.base2;
    }                                                           // checker
    if (m.tex == 2) return frac(q.x) < 0.5f ? m.base : m.base2; // stripes
    if (m.tex == 3)
    {
        float r = floor(q.y * 2);
        float2 b = float2(q.x + 0.5f * frac(r * 0.5f) * 2, q.y * 2);
        float2 f = frac(b); // bricks
        bool mortar = f.x < 0.04f || f.y < 0.08f;
        float h = float(hashU(uint(int(floor(b.x)) * 73856093) ^ uint(int(floor(b.y)) * 19349663)) & 255) / 255.f;
        return mortar ? m.base2 : m.base * (0.6f + 0.4f * h);
    }
    return m.base;
}

float lightHitT(uint i, float3 o, float3 d, float tmax)
{
    Light l = gLights[gLightBase + i];
    if (lampPmf(i) <= 0) return -1;
    float dn = dot(d, l.n);
    if (dn >= -1e-6f) return -1; // one-sided emitter, invisible from behind
    float t = dot(l.p - o, l.n) / dn;
    if (t <= gEps || t >= tmax) return -1;
    float3 q = o + t * d - l.p;
    float a = dot(q, l.u) / dot(l.u, l.u), b = dot(q, l.v) / dot(l.v, l.v);
    return (a >= 0 && a <= 1 && b >= 0 && b <= 1) ? t : -1;
}

uint traceRay(float3 o, float3 d, out Surf s)
{
    s = {};
    RayDesc r;
    r.Origin = o;
    r.Direction = d;
    r.TMin = 0;
    r.TMax = 1e6f;
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(gTlas, RAY_FLAG_NONE, 0xff, r);
    q.Proceed();
    bool hit = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    float t = hit ? q.CommittedRayT() : 1e6f;
    uint li = 0xffffffffu;
    for (uint i = 0; i < gNumLights; ++i)
    {
        float tl = lightHitT(i, o, d, t);
        if (tl > 0)
        {
            t = tl;
            li = i;
        }
    }
    s.t = t;
    if (li != 0xffffffffu)
    {
        s.lightHit = li;
        s.p = o + t * d;
        return HIT_LIGHT;
    }
    if (!hit) return HIT_NONE;
    uint prim = q.CommittedPrimitiveIndex();
    uint2 in2 = gInst[q.CommittedInstanceID()];
    prim += in2.x;
    float2 b = q.CommittedTriangleBarycentrics();
    uint3 ix = gIdx[prim];
    float3 p0 = gPos[ix.x], p1 = gPos[ix.y], p2 = gPos[ix.z];
    float3x4 M = q.CommittedObjectToWorld3x4(); // rotation, and scale only along box axes
    float3 po = p0 + b.x * (p1 - p0) + b.y * (p2 - p0);
    s.p = mul(M, float4(po, 1));
    s.po = po;
    s.inst = q.CommittedInstanceID();
    s.ng = normalize(cross(mul(M, float4(p1 - p0, 0)), mul(M, float4(p2 - p0, 0))));
    if (dot(s.ng, d) > 0) s.ng = -s.ng;
    float3 n = mul(M, float4(gNrm[ix.x] * (1 - b.x - b.y) + gNrm[ix.y] * b.x + gNrm[ix.z] * b.y, 0));
    s.n = dot(n, n) > 0.25f ? normalize(n) : s.ng;
    if (dot(s.n, s.ng) < 0) s.n = -s.n;
    if (dot(s.n, d) > -1e-3f) s.n = s.ng; // keep shading frames valid
    s.mat = gTriMat[prim] + in2.y;
    Material m = gMats[s.mat];
    float3 base = m.tex != 0 && m.tex < 100
                      ? procTex(m, TEX_WORLD ? s.p : po, TEX_WORLD ? s.ng : normalize(cross(p1 - p0, p2 - p0)))
                      : m.base;
    float rough = m.rough, metal = m.metal;
#if SCENE_TEXTURES
    if (m.tex == 100)
    {
        float2 uv = gUv[ix.x] * (1 - b.x - b.y) + gUv[ix.y] * b.x + gUv[ix.z] * b.y;
        base *= gTexBase.SampleLevel(gSamp, float3(uv, m.texId), TEX_LOD).rgb;
        float4 mr = gTexMr.SampleLevel(gSamp, float3(uv, m.texId), TEX_LOD);
        rough *= mr.g;
        metal *= mr.b;
    }
#endif
    s.rough = clamp(rough, 0.06f, 1.f);
    s.alpha = s.rough * s.rough;
    s.f0 = m.spec * lerp(float3(0.04f), base, metal);
    s.kd = base * (1 - metal) * (1 - 0.04f * m.spec);
    return HIT_SURF;
}

bool visible(float3 a, float3 ng, float3 b)
{
    float3 o = a + ng * gEps;
    float3 d = b - o;
    float len = length(d);
    RayDesc r;
    r.Origin = o;
    r.Direction = d / len;
    r.TMin = 0;
    r.TMax = len - 2 * gEps;
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
    q.TraceRayInline(gTlas, RAY_FLAG_NONE, 0xff, r);
    q.Proceed();
    return q.CommittedStatus() != COMMITTED_TRIANGLE_HIT;
}

void basis(float3 n, out float3 t, out float3 b)
{
    float s = n.z >= 0 ? 1.f : -1.f;
    float a = -1 / (s + n.z);
    float c = n.x * n.y * a;
    t = float3(1 + s * n.x * n.x * a, s * c, -s * n.x);
    b = float3(c, s + n.y * n.y * a, -n.y);
}
float3 fresnel(float3 f0, float c)
{
    float x = 1 - c;
    float x2 = x * x;
    return f0 + (max(f0.x, max(f0.y, f0.z)) > 0 ? (1 - f0) * (x2 * x2 * x) : 0);
}
float ggxD(float a, float nh)
{
    float a2 = a * a;
    float d = nh * nh * (a2 - 1) + 1;
    return a2 / (PI * d * d);
}
float ggxLambda(float a, float c)
{
    float c2 = c * c;
    return 0.5f * (sqrt(1 + a * a * (1 - c2) / max(c2, 1e-8f)) - 1);
}
float specProb(Surf s, float nv)
{
    float ls = lum(fresnel(s.f0, nv)), ld = lum(s.kd);
    return ls <= 0 ? 0 : (ld <= 0 ? 1 : clamp(ls / (ls + ld), 0.1f, 0.9f));
}

// f * cos and the pdf of the combined sampler
void bsdfEval(Surf s, float3 wo, float3 wi, out float3 fcos, out float pdf)
{
    fcos = 0;
    pdf = 0;
    float nl = dot(s.n, wi), nv = dot(s.n, wo);
    if (nl <= 0 || nv <= 0 || dot(s.ng, wi) <= 0) return;
    float ps = specProb(s, nv);
    fcos = s.kd * INV_PI * nl;
    pdf = (1 - ps) * nl * INV_PI;
    if (ps > 0)
    {
        float3 h = normalize(wo + wi);
        float nh = saturate(dot(s.n, h)), vh = saturate(dot(wo, h));
        float D = ggxD(s.alpha, nh), lv = ggxLambda(s.alpha, nv), ll = ggxLambda(s.alpha, nl);
        fcos += fresnel(s.f0, vh) * (D / (1 + lv + ll) / (4 * nv));
        pdf += ps * D / ((1 + lv) * 4 * nv);
    }
}
bool bsdfSample(Surf s, float3 wo, inout Rng r, out float3 wi, out float3 weight, out float pdf, out bool specLobe)
{
    float3 t, b;
    basis(s.n, t, b);
    float nv = dot(s.n, wo);
    float ps = specProb(s, nv);
    float pick = r.next();
    float2 u = r.next2();
    specLobe = pick < ps;
    if (specLobe)
    { // visible normals, spherical-cap form (Dupuy and Benyoub 2023)
        float3 v = float3(dot(wo, t), dot(wo, b), nv);
        float3 vs = normalize(float3(v.xy * s.alpha, v.z));
        float phi = 2 * PI * u.x;
        float z = (1 - u.y) * (1 + vs.z) - vs.z;
        float st = sqrt(saturate(1 - z * z));
        float3 hs = float3(st * cos(phi), st * sin(phi), z) + vs;
        float3 h = normalize(float3(hs.xy * s.alpha, max(hs.z, 1e-6f)));
        float3 l = reflect(-v, h);
        wi = l.x * t + l.y * b + l.z * s.n;
    }
    else
    {
        float rad = sqrt(u.x), phi = 2 * PI * u.y;
        wi = rad * cos(phi) * t + rad * sin(phi) * b + sqrt(max(0.f, 1 - u.x)) * s.n;
    }
    float3 f;
    bsdfEval(s, wo, wi, f, pdf);
    weight = pdf > 0 ? f / pdf : 0;
    return pdf > 0;
}

float lightPdfW(uint i, float3 o, float3 d, float t)
{
    Light l = gLights[gLightBase + i];
    return lampPmf(i) / l.area * t * t / max(-dot(d, l.n), 1e-6f);
}
#if NO_NEE // validation only: BSDF sampling alone must give the same mean
float misW(float a, float b)
{
    return 1;
}
#else
float misW(float a, float b)
{
    return a * a / (a * a + b * b);
}
#endif

// One light sample with MIS against BSDF sampling. Returns reflected radiance towards wo.
float3 sampleDirect(Surf s, float3 wo, inout Rng r)
{
    if (gNumLights == 0) return 0;
#if NO_NEE
    return 0;
#endif
    float x = r.next();
    uint i = 0;
    while (i + 1 < gNumLights && x >= gLights[gLightBase + i].cdf) ++i;
    if (kLightGroup == 0) return 0;
    if (kLightGroup > 0) i = uint(kLightGroup - 1);
    Light l = gLights[gLightBase + i];
    if (lampPmf(i) <= 0) return 0;
    float2 u = r.next2();
    float3 q = l.p + u.x * l.u + u.y * l.v;
    float3 d = q - s.p;
    float d2 = dot(d, d);
    float dist = sqrt(d2);
    d /= dist;
    float cl = -dot(d, l.n);
    if (cl <= 0) return 0;
    float3 f;
    float pb;
    bsdfEval(s, wo, d, f, pb);
    if (pb <= 0) return 0;
    float pl = lampPmf(i) / l.area * d2 / cl;
    if (!visible(s.p, s.ng, q)) return 0;
    return f * lampRadiance(i) * (misW(pl, pb) / pl);
}

// Complete direct light at a vertex: a light sample and a BSDF sample combined with MIS. Lamps are analytic, so the
// BSDF sample costs a ray only when its direction really meets a lamp.
float3 directLight(Surf s, float3 wo, inout Rng r)
{
    float3 L = sampleDirect(s, wo, r);
    float3 wi, w;
    float pdf;
    bool spec;
    if (!bsdfSample(s, wo, r, wi, w, pdf, spec)) return L;
    float3 o = s.p + s.ng * gEps;
    float t = 1e6f;
    uint li = 0xffffffffu;
    for (uint i = 0; i < gNumLights; ++i)
    {
        float tl = lightHitT(i, o, wi, t);
        if (tl > 0)
        {
            t = tl;
            li = i;
        }
    }
    if (li == 0xffffffffu || !visible(s.p, s.ng, o + t * wi)) return L;
    return L + w * lampRadiance(li) * misW(pdf, lightPdfW(li, s.p, wi, t));
}
#endif
