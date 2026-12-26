// Fleet renderer: one dispatch draws every robot camera. Thread z is the world.
//   MODE 0  gather: trace one bounce, then read the cache at the second hit (how caches are normally used)
//   MODE 1  primary: light samples at the visible surface plus the cache's indirect light at that same surface; no
//   bounce rays at all
#define TEX_WORLD 1
#include "paths.slang"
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
uniform uint2 gRes;
uniform uint gW;
uniform uint gFrame;
uniform uint gSeed;
uniform float gSpp;
uniform uint gFirstPerson; // instance slots >= gFirstPerson in a world belong to the person
uniform uint gInstPerWorld;
RWStructuredBuffer<float4> gOutD;
RWStructuredBuffer<float4> gOutI;
RWStructuredBuffer<Atomic<uint>> gSeen; // pixels per world that show the person directly

Cam enterWorld(uint w)
{
    gLightBase = w * gNumLights;
    Cam c = gCams[w];
#if ARM == 1
    gShOffset = gWorlds[w].epoch;
#elif ARM >= 3
    memEnter(w, gWorlds[w].origin, gWorlds[w].side);
#endif
    return c;
}
float3 camRay(Cam c, float2 px)
{
    float2 q = px / float2(gRes) * 2 - 1;
    return normalize(c.f + q.x * c.r - q.y * c.u);
}
#if MODE == 1
float3 directOnly(Surf s, float3 wo, uint n, inout Rng rng)
{
    float3 D = 0;
    for (uint i = 0; i < n; ++i) D += directLight(s, wo, rng);
    return D / float(n);
}
#endif

[shader("compute")][numthreads(8, 8, 1)] void fleet_render(uint3 tid : SV_DispatchThreadID)
{
    if (any(tid.xy >= gRes)) return;
    uint w = tid.z;
    Cam c = enterWorld(w);
    uint pix = (w * gRes.y + tid.y) * gRes.x + tid.x;
    Rng rng = Rng(uint2(pix, w), gFrame, gSeed);
    float3 d0 = camRay(c, float2(tid.xy) + 0.5f);
    Surf s1;
    uint h = traceRay(c.p, d0, s1);
    float3 D = 0, I = 0;
    float bounces = 0, hd = 0;
    uint spp = uint(gSpp);
    if (gSpp > float(spp) && rng.next() < gSpp - float(spp)) ++spp;
    if (h == HIT_LIGHT)
        D = gLights[gLightBase + s1.lightHit].Le;
    else if (h == HIT_SURF)
    {
        if (s1.inst - w * gInstPerWorld >= gFirstPerson) gSeen[w].add(1);
#if MODE == 1
        D = directOnly(s1, -d0, spp, rng);
        float3 L;
        if (cacheIndirect(s1, -d0, rng, L))
            I = L;
        else
        {
            float3 Dx = 0;
            gather(s1, d0, 1, rng, Dx, I, bounces, hd);
        }
#elif MODE == 2 // direct light only: what a renderer without bounces shows
        for (uint i = 0; i < spp; ++i) D += directLight(s1, -d0, rng);
        D /= float(spp);
#else
        gather(s1, d0, spp, rng, D, I, bounces, hd);
        float inv = 1.f / float(max(spp, 1));
        D *= inv;
        I *= inv;
        bounces *= inv;
#endif
    }
#if ACCUMULATE
    gOutD[pix] += float4(D, 1);
    gOutI[pix] += float4(I, bounces);
#else
    gOutD[pix] = float4(D, 1);
    gOutI[pix] = float4(I, bounces);
#endif
}
