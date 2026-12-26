// Turns traced paths into training samples. For every world, gR paths start at random pixels; the first NV surface hits
// become records. Target = indirect light only: radiance leaving the vertex towards the previous one that bounced at
// least once more. Unbiased (Russian roulette, no cache).
#define TEX_WORLD 1
#include "pt_common.slang"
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
struct Rec
{
    float3 p;
    float world;
    float3 n;
    float rough;
    float3 wo;
    float vertex;
    float3 kd;
    float weight;
    float3 f0;
    float pad0;
    float3 y;
    float pad1;
}; // canonical frame, 24 floats
StructuredBuffer<World> gWorlds;
StructuredBuffer<Cam> gCams;
uniform uint2 gRes;
uniform uint gW;
uniform uint gFrame;
uniform uint gSeed;
uniform uint gR;
uniform uint gMaxB;
uniform uint gGrid;
RWStructuredBuffer<Rec> gRec;
float3 canon(float3 v, float side)
{
    return float3(v.x * side, v.y, v.z);
}

[shader("compute")][numthreads(64, 1, 1)] void make_records(uint3 tid : SV_DispatchThreadID)
{
    uint w = tid.y, r = tid.x;
    if (r >= gR) return;
    gLightBase = w * gNumLights;
    World W = gWorlds[w];
    Cam c = gCams[w];
    Rng rng = Rng(uint2(r, w), gFrame, gSeed);
    float2 px = gGrid != 0 ? float2(r % gRes.x, r / gRes.x) + 0.5f : rng.next2() * float2(gRes);
    float2 q = px / float2(gRes) * 2 - 1;
    float3 d = normalize(c.f + q.x * c.r - q.y * c.u), o = c.p;
    Rec v[NV];
    float3 th[NV], acc[NV];
    uint n = 0;
    [ForceUnroll] for (int i = 0; i < NV; ++i)
    {
        v[i] = {};
        acc[i] = 0;
        th[i] = 1;
    }
    Surf s;
    for (uint b = 0; b <= gMaxB; ++b)
    {
        if (traceRay(o, d, s) != HIT_SURF) break;
        float3 wo = -d;
        if (b > 0)
        {
            float3 Ld = directLight(s, wo, rng);
            for (uint i = 0; i < min(n, NV); ++i) acc[i] += th[i] * Ld;
        }
        if (b < NV)
        {
            Rec x;
            x.p = canon(s.p - W.origin, W.side);
            x.world = float(w);
            x.n = canon(s.n, W.side);
            x.rough = s.rough;
            x.wo = canon(wo, W.side);
            x.vertex = float(b);
            x.kd = s.kd;
            x.weight = 1;
            x.f0 = s.f0;
            x.pad0 = 0;
            x.y = 0;
            x.pad1 = 0;
            v[b] = x;
            ++n;
        }
        float3 wi, f;
        float pdf;
        bool spec;
        if (!bsdfSample(s, wo, rng, wi, f, pdf, spec)) break;
        for (uint i = 0; i < min(n, NV); ++i) th[i] *= f;
        if (b >= 3)
        {
            float p = min(0.95f, max(f.x, max(f.y, f.z)));
            if (rng.next() >= p) break;
            for (uint i = 0; i < min(n, NV); ++i) th[i] /= p;
        }
        o = s.p + s.ng * gEps;
        d = wi;
    }
    [ForceUnroll] for (uint i = 0; i < NV; ++i)
    {
        v[i].y = acc[i];
        gRec[(w * gR + r) * NV + i] = v[i];
    }
}
