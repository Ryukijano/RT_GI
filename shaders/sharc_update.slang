// SHaRC update and resolve, following RTXPT 1.9 / the RTXGI sample with the unmodified SDK headers.
#if FLEET
#define TEX_WORLD 1
#endif
#include "cache.slang"
uniform uint2 gRes;
uniform uint2 gTiles;
uniform uint gTile;
uniform uint gFrame;
uniform uint gSeed;
uniform uint gUpdBounce;
uniform float gShMinRough;
uniform float gShFirefly;
uniform uint gShAccumFrames;
uniform uint gShStale;
uniform uint gShResponsiveFrames;
uniform float3 gShCamPrev;
uniform uint gShMovingLight;
uniform float3 gCamPos;
uniform float3 gCamR;
uniform float3 gCamU;
uniform float3 gCamF;
float3 clampL(float3 L)
{
    float l = max(L.x, max(L.y, L.z));
    return gShFirefly > 0 && l > gShFirefly ? L * (gShFirefly / l) : L;
}
#if SHARC_ENABLE_RESPONSIVE_LIGHTING
#define RESP(x) , (x)
#else
#define RESP(x)
#endif

// SH_INDIRECT 1: an entry holds only light that bounced at least once more; its own direct light travels as the
// "emissive" term, which SHaRC passes on to earlier vertices without storing it.
#if SHARC_UPDATE
void updatePath(float3 o, float3 d, inout Rng rng)
{
    SharcParameters p = shParams();
    SharcState st;
    SharcInit(st);
    Surf s;
    Surf prev = {};
    float pdf = 0;
    for (uint b = 0; b <= gUpdBounce; ++b)
    {
        uint h = traceRay(o, d, s);
        if (h == HIT_NONE)
        {
            SharcUpdateMiss(p, st, skyRadiance() RESP(gShMovingLight > 0));
            break;
        }
        if (h == HIT_LIGHT)
        {
#if !SH_INDIRECT // otherwise directLight() of the vertex before has already counted it
            if (b > 0)
                SharcUpdateMiss(p, st,
                                clampL(lampRadiance(s.lightHit) * misW(pdf, lightPdfW(s.lightHit, prev.p, d, s.t)))
                                    RESP(s.lightHit >= gNumLights - gShMovingLight));
#endif
            break;
        }
        float3 wo = -d;
        SharcHitData hd = shHit(s, wo);
        if (any(s.f0 > 0))
        {
            s.rough = max(s.rough, gShMinRough);
            s.alpha = s.rough * s.rough;
        }
#if SH_INDIRECT
        float3 Ld = 0;
        hd.emissive = clampL(directLight(s, wo, rng));
#else
        float3 Ld = clampL(sampleDirect(s, wo, rng));
#endif
        if (!SharcUpdateHit(p, st, hd, Ld, rng.next() RESP(gShMovingLight > 0))) break;
        float3 wi, w;
        bool spec;
        if (!bsdfSample(s, wo, rng, wi, w, pdf, spec)) break;
        SharcSetRadianceDirectionWeight(st, spec ? saturate(1 - s.rough * s.rough) : 0.f);
        SharcSetThroughput(st, w);
        prev = s;
        o = s.p + s.ng * gEps;
        d = wi;
    }
}
#if FLEET
struct World
{
    float3 origin;
    float side;
    float3 epoch;
    float exposure;
};
struct Cam
{
    float3 p;
    float pad;
    float3 r;
    float pad1;
    float3 u;
    float pad2;
    float3 f;
    float pad3;
};
StructuredBuffer<World> gWorlds;
StructuredBuffer<Cam> gCams;
[shader("compute")][numthreads(8, 4, 1)] void sharc_update(uint3 tid : SV_DispatchThreadID)
{
    if (any(tid.xy >= gTiles)) return;
    uint w = tid.z;
    gLightBase = w * gNumLights;
    gShOffset = gWorlds[w].epoch;
    Cam c = gCams[w];
    Rng rng = Rng(uint2(tid.y * gTiles.x + tid.x, w), gFrame, gSeed ^ 0x5bd1e995u);
    float2 px = (float2(tid.xy) + rng.next2()) * gTile;
    if (any(px >= float2(gRes))) return;
    float2 q = px / float2(gRes) * 2 - 1;
    updatePath(c.p, normalize(c.f + q.x * c.r - q.y * c.u), rng);
}
#else
[shader("compute")][numthreads(8, 4, 1)] void sharc_update(uint3 tid : SV_DispatchThreadID)
{
    if (any(tid.xy >= gTiles)) return;
    Rng rng = Rng(tid.xy, gFrame, gSeed ^ 0x5bd1e995u);
    float2 px = (float2(tid.xy) + rng.next2()) * gTile;
    if (any(px >= float2(gRes))) return;
#if LIGHT_GROUPS // every path feeds one group, chosen in a fixed rotation so all groups get equal work
    kLightGroup = int((tid.x + 2 * tid.y + gFrame) % LIGHT_GROUPS);
    gShOffset = groupOffset(kLightGroup);
#endif
    float2 q = px / float2(gRes) * 2 - 1;
    updatePath(gCamPos, normalize(gCamF + q.x * gCamR - q.y * gCamU), rng);
}
#endif
#endif

[shader("compute")][numthreads(256, 1, 1)] void sharc_resolve(uint3 tid : SV_DispatchThreadID)
{
    SharcResolveParameters r;
    r.cameraPositionPrev = gShCamPrev;
    r.accumulationFrameNum = gShAccumFrames;
    r.responsiveFrameNum = gShResponsiveFrames;
    r.staleFrameNumMax = gShStale;
    r.frameIndex = gFrame;
    SharcResolveEntry(tid.x, shParams(), r);
}
