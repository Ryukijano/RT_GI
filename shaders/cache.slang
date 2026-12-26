// One cache interface for every arm: ARM = 0 none, 1 SHaRC (official headers), 2 neural.
//   cacheCell(p)               size of the cache's own smallest resolvable cell at p
//   cacheQuery(s, wo, rng, L)  outgoing reflected radiance at surface s towards wo; false if unavailable
#ifndef CACHE_SLANG
#define CACHE_SLANG
#include "pt_common.slang"

// Factor removed before storing and restored after lookup; same formula as RTXPT 1.9 and the RTXGI sample.
float3 demodFactor(Surf s)
{
    float3 favg = s.f0 + (1 - s.f0) * 0.047619f;
    return max(s.kd, 0.05f) + max(s.f0, 0.02f) * lum(favg);
}

#if ARM == 1
#include "SharcCommon.h"
RWStructuredBuffer<uint64_t> gShHash;
RWStructuredBuffer<SharcAccumulationData> gShAccum;
RWStructuredBuffer<SharcPackedData> gShResolved;
uniform uint gShCapacity;
uniform float gShScale;
uniform float gShLevelBias;
uniform float3 gShCam;
uniform float gShRadianceScale;
static float3 gShOffset = 0; // fleet: moves the keys of a world after each reset, so old entries can no longer match

HashGridParameters shGrid()
{
    HashGridParameters g;
    g.cameraPosition = gShCam + gShOffset;
    g.logarithmBase = SHARC_GRID_LOGARITHM_BASE;
    g.sceneScale = gShScale;
    g.levelBias = gShLevelBias;
    return g;
}
SharcParameters shParams()
{
    SharcParameters p;
    p.hashGridParameters = shGrid();
    p.hashGridData.capacity = gShCapacity;
    p.hashGridData.hashEntriesBuffer = gShHash;
    p.radianceScale = gShRadianceScale;
    p.accumulationBuffer = gShAccum;
    p.resolvedBuffer = gShResolved;
    return p;
}
SharcHitData shHit(Surf s, float3 wo)
{
    SharcHitData h;
    h.positionWorld = s.p + gShOffset;
    h.normalWorld = s.ng;
#if SHARC_ENABLE_SH_ENCODING
    h.radianceDirectionWorld = wo;
    h.radianceDirectionWeight = 0;
#endif
#if SHARC_MATERIAL_DEMODULATION
    h.materialDemodulation = demodFactor(s);
#endif
#if SHARC_SEPARATE_EMISSIVE
    h.emissive = 0;
#endif
    return h;
}
uniform float gShJitter; // lookup position is moved by up to half a voxel times this, which trades blockiness for noise
bool cacheIndirect(Surf s, float3 wo, inout Rng r, out float3 L)
{
    L = 0;
    float3 t, b;
    basis(s.ng, t, b);
    float2 u = (r.next2() - 0.5f) * gShJitter * cacheCell(s.p);
    Surf q = s;
    q.p += u.x * t + u.y * b;
    if (SharcGetCachedRadiance(shParams(), shHit(q, wo), L, false)) return true;
    return SharcGetCachedRadiance(shParams(), shHit(s, wo), L, false);
}
float cacheCell(float3 p)
{
    HashGridParameters g = shGrid();
    return HashGridGetVoxelSize(HashGridGetLevel(p + gShOffset, g), g);
}
#if LIGHT_GROUPS
// Groups share one table; a large shift of the key position keeps them apart.
float3 groupOffset(int group)
{
    return float3(0, 256.f * float(group), 0);
}
bool cacheQuery(Surf s, float3 wo, inout Rng r, out float3 L)
{
    L = 0;
    for (uint group = 0; group < LIGHT_GROUPS; ++group)
    {
        float3 strength = groupStrength(group);
        if (all(strength <= 0)) continue;
        gShOffset = groupOffset(int(group));
        float3 one;
        if (!SharcGetCachedRadiance(shParams(), shHit(s, wo), one, false))
        {
            gShOffset = 0;
            return false;
        }
        L += strength * one;
    }
    gShOffset = 0;
    return true;
}
#else
bool cacheQuery(Surf s, float3 wo, inout Rng r, out float3 L)
{
    L = 0;
    return SharcGetCachedRadiance(shParams(), shHit(s, wo), L, false);
}
#endif

#elif ARM == 2
#include "neural.slang"
float cacheCell(float3 p)
{
    return gNnCell;
}
bool cacheQuery(Surf s, float3 wo, inout Rng r, out float3 L)
{
    L = nnRadiance(s, wo, r, gNnFeatQ, gNnNetQ);
    return true;
}
#elif ARM >= 3
#include "memory.slang"
#else
bool cacheIndirect(Surf s, float3 wo, inout Rng r, out float3 L)
{
    L = 0;
    return false;
}
float cacheCell(float3 p)
{
    return 0;
}
bool cacheQuery(Surf s, float3 wo, inout Rng r, out float3 L)
{
    L = 0;
    return false;
}
#endif

// Ray cone footprint rule of RTXPT 1.9 (PathTracerHelpers.hlsli: uniform-cap angle of the scatter pdf, growth 0.3).
struct Cone
{
    float width, angle;
    [mutating] void scatter(float pdf)
    {
        angle = min(angle + 0.6f * acos(max(-1.f, 1 - 1 / (max(pdf, 1e-6f) * 2 * PI))), 2 * PI);
    }[mutating] void advance(float t)
    {
        width += angle * t;
    }
};
uniform float gConeThreshold; // cone width must exceed this many cells before the path may end in the cache
bool cacheEligible(Surf s, Cone c)
{
    float cell = cacheCell(s.p);
    return s.t > cell * 1.7320508f && c.width > cell * gConeThreshold;
}
#endif
