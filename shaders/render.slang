// Main render pass. The primary ray goes through the pixel centre, so the reference and every arm see the same
// surfaces.
#include "paths.slang"
uniform uint2 gRes;
uniform uint gFrame;
uniform uint gSeed;
uniform float gSpp; // may be fractional: rounded up or down at random per pixel
uniform float3 gCamPos;
uniform float3 gCamR;
uniform float3 gCamU;
uniform float3 gCamF;             // R and U are scaled by tan(fov/2)
uniform float2 gJitter;           // sub-pixel offset of the primary ray, for temporal upscalers
uniform float gCacheView;         // 1 = show the cache at the primary hit
RWStructuredBuffer<float4> gOutD; // direct + emission + environment seen directly or by the first scatter
RWStructuredBuffer<float4> gOutI; // everything that needs at least one more bounce; w = mean traced bounces
#if WRITE_AOV
RWStructuredBuffer<float4> gAovA;     // diffuse albedo, view depth
RWStructuredBuffer<float4> gAovN;     // world normal, roughness
RWStructuredBuffer<float4> gAovS;     // specular F0, hit distance of the first scatter
RWStructuredBuffer<float4> gAovP;     // world position, hit type
RWStructuredBuffer<float4> gAovQ;     // where the same surface point was one frame earlier
StructuredBuffer<float3x4> gPrevPose; // object-to-world of every instance one frame earlier
#endif

float3 cameraRay(float2 px)
{
    float2 q = px / float2(gRes) * 2 - 1;
    return normalize(gCamF + q.x * gCamR - q.y * gCamU);
}

[shader("compute")][numthreads(8, 8, 1)] void render_main(uint3 tid : SV_DispatchThreadID)
{
    if (any(tid.xy >= gRes)) return;
    Rng rng = Rng(tid.xy, gFrame, gSeed);
    uint pix = tid.y * gRes.x + tid.x;
    float3 d0 = cameraRay(float2(tid.xy) + 0.5f + gJitter);
    Surf s1;
    uint h = traceRay(gCamPos, d0, s1);
    float3 D = 0, I = 0;
    float bounces = 0, hitDist = 0;
    uint spp = uint(gSpp);
    if (gSpp > float(spp) && rng.next() < gSpp - float(spp)) ++spp;
    if (h == HIT_NONE)
        D = gEnv;
    else if (h == HIT_LIGHT)
        D = gLights[gLightBase + s1.lightHit].Le;
#if ARM != 0
    else if (gCacheView > 0.5f)
    {
        float3 L;
        if (cacheQuery(s1, -d0, rng, L)) I = L;
    }
#endif
    else
        gather(s1, d0, spp, rng, D, I, bounces, hitDist);
    float inv = 1.f / float(max(spp, 1));
    if (h == HIT_SURF && gCacheView < 0.5f)
    {
        D *= inv;
        I *= inv;
        bounces *= inv;
        hitDist *= inv;
    }
#if ACCUMULATE
    gOutD[pix] += float4(D, 1);
    gOutI[pix] += float4(I, bounces);
#else
    gOutD[pix] = float4(D, 1);
    gOutI[pix] = float4(I, bounces);
#endif
#if WRITE_AOV
    gAovA[pix] = float4(h == HIT_SURF ? s1.kd : float3(0), h == HIT_NONE ? 0 : dot(s1.p - gCamPos, gCamF));
    gAovN[pix] = float4(h == HIT_SURF ? s1.n : -d0, h == HIT_SURF ? s1.rough : 1);
    gAovS[pix] = float4(h == HIT_SURF ? s1.f0 : float3(0), hitDist);
    gAovP[pix] = float4(h == HIT_NONE ? gCamPos + d0 * 1e3f : s1.p, float(h));
    gAovQ[pix] = float4(h == HIT_SURF ? mul(gPrevPose[s1.inst], float4(s1.po, 1)) : gAovP[pix].xyz, 0);
#endif
}
