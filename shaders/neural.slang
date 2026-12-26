// NRC-style cache: multi-resolution hash encoding + small fp16 MLP, trained while rendering.
// Defines: NN_L levels, NN_FV half4 vectors per entry (F = 4*NN_FV features), NN_LOG2T log2 entries per level,
//          NN_STOCH 1 = one randomly chosen corner per level, 0 = 8-corner trilinear, NN_NHASH 1 = normal octant in the
//          key, NN_OUTACT 0 = linear, 1 = exp(y) - 1, NN_DEMOD 1 = predict radiance / demodFactor
#ifndef NEURAL_SLANG
#define NEURAL_SLANG
#include "pt_common.slang"
#include "mlp.slang"
#define NN_F (4 * NN_FV)
#define NN_T (1u << NN_LOG2T)
#define NN_AUX 16
#if NN_STOCH
#define NN_C 1
#else
#define NN_C 8
#endif
float3 demodFactor(Surf s);

StructuredBuffer<half4> gNnFeatQ; // features and weights used for display
ByteAddressBuffer gNnNetQ;
uniform float gNnCell;     // footprint unit for the termination rule
uniform float gNnCoarse;   // cell size of level 0 (m)
uniform float gNnRatio;    // cell size ratio between levels, < 1
uniform float gNnExposure; // radiance is multiplied by this before it meets fp16

struct NNIn
{
    float3 p;
    float3 n;
    float3 wo;
    float rough;
    float3 kd;
    float3 f0;
};
struct NNEnc
{
    CoopVec<half, NN_IN> x;
    uint idx[NN_L * NN_C];
    half wt[NN_L * NN_C];
};

uint nnMix(uint h, uint k)
{
    h ^= k * 0xcc9e2d51u;
    h = ((h << 13) | (h >> 19)) * 5u + 0xe6546b64u;
    return h;
}
uint nnSlot(int3 c, uint l, uint nb)
{
    uint h = nnMix(nnMix(nnMix(l * 0x9E3779B9u + nb * 0x85ebca6bu + 1u, uint(c.x)), uint(c.y)), uint(c.z));
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    return (h & (NN_T - 1)) + l * NN_T;
}

NNEnc nnEncode(NNIn q, float3 u, StructuredBuffer<half4> feat)
{
    NNEnc e;
    uint nb = 0;
#if NN_NHASH
    nb = (q.n.x > 1e-3f ? 1u : 0u) | (q.n.y > 1e-3f ? 2u : 0u) | (q.n.z > 1e-3f ? 4u : 0u);
#endif
    float cell = gNnCoarse;
    [ForceUnroll] for (uint l = 0; l < NN_L; ++l)
    {
        float3 g = q.p / cell + 0.5f * l;
        float3 fl = floor(g);
        int3 b = int3(fl);
        float3 f = g - fl;
        half4 acc[NN_FV];
        [ForceUnroll] for (int k = 0; k < NN_FV; ++k) acc[k] = 0;
#if NN_STOCH
        float3 ul = frac(u + float3(0.754877666f, 0.569840291f, 0.438579f) * l);
        uint s = nnSlot(b + int3(ul.x < f.x ? 1 : 0, ul.y < f.y ? 1 : 0, ul.z < f.z ? 1 : 0), l, nb);
        e.idx[l] = s;
        e.wt[l] = 1;
        [ForceUnroll] for (int k = 0; k < NN_FV; ++k) acc[k] = feat[s * NN_FV + k];
#else
        [ForceUnroll] for (uint c = 0; c < 8; ++c)
        {
            int3 o = int3(c & 1, (c >> 1) & 1, c >> 2);
            float3 w3 = lerp(1 - f, f, float3(o));
            half w = half(w3.x * w3.y * w3.z);
            uint s = nnSlot(b + o, l, nb);
            e.idx[l * 8 + c] = s;
            e.wt[l * 8 + c] = w;
            [ForceUnroll] for (int k = 0; k < NN_FV; ++k) acc[k] += w * feat[s * NN_FV + k];
        }
#endif
        [ForceUnroll] for (int k = 0; k < NN_FV; ++k)[ForceUnroll] for (int j = 0; j < 4; ++j)
            e.x[l * NN_F + k * 4 + j] = acc[k][j];
        cell *= gNnRatio;
    }
    const uint a = NN_L * NN_F;
    float3 rd = reflect(-q.wo, q.n);
    float sm = 1 - q.rough;
    [ForceUnroll] for (int j = 0; j < 3; ++j)
    {
        e.x[a + j] = half(q.n[j]);
        e.x[a + 3 + j] = half(q.wo[j]);
        e.x[a + 6 + j] = half(rd[j] * sm);
        e.x[a + 9 + j] = half(q.kd[j]);
        e.x[a + 12 + j] = half(q.f0[j]);
    }
    e.x[a + 15] = half(q.rough);
    return e;
}
#if NN_OUTACT == 1
float3 nnOut(CoopVec<half, 3> y)
{
    return exp(min(float3(y[0], y[1], y[2]), 10.f)) - 1;
}
float3 nnOutGrad(CoopVec<half, 3> y)
{
    return exp(min(float3(y[0], y[1], y[2]), 10.f));
}
#else
float3 nnOut(CoopVec<half, 3> y)
{
    return float3(y[0], y[1], y[2]);
}
float3 nnOutGrad(CoopVec<half, 3> y)
{
    return 1;
}
#endif

NNIn nnInput(Surf s, float3 wo)
{
    NNIn q;
    q.p = s.p;
    q.n = s.n;
    q.wo = wo;
    q.rough = s.rough;
    q.kd = s.kd;
    q.f0 = s.f0;
    return q;
}
float3 nnDemod(float3 kd, float3 f0)
{
#if NN_DEMOD
    float3 favg = f0 + (1 - f0) * 0.047619f;
    return max(kd, 0.05f) + max(f0, 0.02f) * lum(favg);
#else
    return 1;
#endif
}
float3 nnRadiance(Surf s, float3 wo, inout Rng r, StructuredBuffer<half4> feat, ByteAddressBuffer net)
{
    NNIn q = nnInput(s, wo);
    float3 u = float3(r.next2(), r.next());
    NNEnc e = nnEncode(q, u, feat);
    return max(nnOut(nnForward(e.x, net)), 0) * nnDemod(q.kd, q.f0) / gNnExposure;
}
#endif
