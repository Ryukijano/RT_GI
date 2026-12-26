// Fused context tracer for the memory arm: trace the same unbiased records as records.slang,
// but evaluate point features and residuals while they are still in registers. This avoids
// writing and rereading one 96-byte record for every context vertex; the math and RNG stream are unchanged.
#ifndef MEMORY_TRACE_SLANG
#define MEMORY_TRACE_SLANG
#define TEX_WORLD 1
#include "pt_common.slang"

// memory.slang uses this only in memRadiance, which this kernel does not call.
float3 demodFactor(Surf s)
{
    float3 fa = s.f0 + (1 - s.f0) / 21;
    return max(s.kd, float3(0.05f)) + max(s.f0, float3(0.02f)) * lum(fa);
}
#include "memory.slang"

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
};
StructuredBuffer<World> gWorlds;
StructuredBuffer<Cam> gCams;
uniform uint2 gRes;
uniform uint gW;
uniform uint gFrame;
uniform uint gSeed;
uniform uint gR;
uniform uint gMaxB;
uniform uint gGrid;
StructuredBuffer<float> gMemW0;
StructuredBuffer<float> gMemScale;
RWStructuredBuffer<float> gMemStat;

float3 canon(float3 v, float side)
{
    return float3(v.x * side, v.y, v.z);
}
float3 memDemodValues(float3 kd, float3 f0)
{
    float3 fa = f0 + (1 - f0) / 21;
    return max(kd, float3(0.05f, 0.05f, 0.05f)) + max(f0, float3(0.02f, 0.02f, 0.02f)) * lum(fa);
}

[shader("compute")][numthreads(64, 1, 1)] void memory_trace(uint3 tid : SV_DispatchThreadID)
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

    memEnter(w, float3(0, 0, 0), 1.0f);
    uint total = gW * gR * NV;
    [ForceUnroll] for (uint i = 0; i < NV; ++i)
    {
        uint idx = (w * gR + r) * NV + i;
        uint pb = idx * NN_OUT;
        uint rb = total * NN_OUT + idx * 3;
        if (v[i].weight <= 0)
        {
            [ForceUnroll] for (int j = 0; j < NN_OUT; ++j) gMemStat[pb + j] = 0;
            gMemStat[rb + 0] = 0;
            gMemStat[rb + 1] = 0;
            gMemStat[rb + 2] = 0;
            continue;
        }
        v[i].y = acc[i];
        CoopVec<half, NN_OUT> phi = memPhiValues(v[i].p, v[i].n, v[i].wo, v[i].rough, v[i].f0);
        float3 y = v[i].y / (memDemodValues(v[i].kd, v[i].f0) * gMemScale[w]);
        float3 res;
        uint wb = w * 3 * NN_OUT;
        [ForceUnroll] for (int c = 0; c < 3; ++c)
        {
            float pred = 0;
            [ForceUnroll] for (int j = 0; j < NN_OUT; ++j) pred += gMemW0[wb + c * NN_OUT + j] * float(phi[j]);
            res[c] = y[c] - pred;
        }
        [ForceUnroll] for (int j = 0; j < NN_OUT; ++j) gMemStat[pb + j] = float(phi[j]);
        gMemStat[rb + 0] = res.x;
        gMemStat[rb + 1] = res.y;
        gMemStat[rb + 2] = res.z;
    }
}
#endif
