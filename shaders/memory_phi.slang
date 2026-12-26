// Evaluate context point features and residuals. The remaining sufficient-statistic reduction is
// two small batched multiplications in PyTorch; measurements showed feature/target evaluation dominated.
#ifndef MEMORY_PHI_SLANG
#define MEMORY_PHI_SLANG
#include "pt_common.slang"

// memory.slang uses this only in memRadiance, which this kernel does not call. Keep the exact
// cache.slang definition here so including memory.slang remains type-correct.
float3 demodFactor(Surf s)
{
    float3 fa = s.f0 + (1 - s.f0) / 21;
    return max(s.kd, float3(0.05f)) + max(s.f0, float3(0.02f)) * lum(fa);
}
#include "memory.slang"

// The record is padded to 24 floats. Declaring the exact layout avoids depending on shader padding rules.
struct Rec24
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
StructuredBuffer<Rec24> gMemRec;
StructuredBuffer<float> gMemW0;     // rooms x 3 x NN_OUT, unscaled room branch matrix
StructuredBuffer<float> gMemScale;  // one room scale per room
RWStructuredBuffer<float> gMemStat; // all phi (N x NN_OUT), then all residuals (N x 3)
uniform uint gMemTotal;

float3 memDemodValues(float3 kd, float3 f0)
{
    float3 fa = f0 + (1 - f0) / 21;
    return max(kd, float3(0.05f, 0.05f, 0.05f)) + max(f0, float3(0.02f, 0.02f, 0.02f)) * lum(fa);
}

[numthreads(64, 1, 1)] void memory_phi(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x >= gMemTotal) return;
    Rec24 r = gMemRec[tid.x];
    uint room = uint(r.world + 0.5f);
    memEnter(room, float3(0, 0, 0), 1.0f);
    CoopVec<half, NN_OUT> phi = memPhiValues(r.p, r.n, r.wo, r.rough, r.f0);

    float3 y = r.y / (memDemodValues(r.kd, r.f0) * gMemScale[room]);
    float3 res;
    uint wb = room * 3 * NN_OUT;
    [ForceUnroll] for (int c = 0; c < 3; ++c)
    {
        float pred = 0;
        [ForceUnroll] for (int j = 0; j < NN_OUT; ++j) pred += gMemW0[wb + c * NN_OUT + j] * float(phi[j]);
        res[c] = y[c] - pred;
    }

    float valid = r.weight > 0 ? 1.0f : 0.0f;
    uint pb = tid.x * NN_OUT;
    [ForceUnroll] for (int j = 0; j < NN_OUT; ++j) gMemStat[pb + j] = float(phi[j]) * valid;
    uint rb = gMemTotal * NN_OUT + tid.x * 3;
    gMemStat[rb + 0] = res.x * valid;
    gMemStat[rb + 1] = res.y * valid;
    gMemStat[rb + 2] = res.z * valid;
}
#endif
