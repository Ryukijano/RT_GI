// Training paths, gradient accumulation and optimisers for the neural arm.
#include "cache.slang"
uniform uint2 gRes;
uniform uint2 gTiles;
uniform uint gTile;
uniform uint gFrame;
uniform uint gSeed;
uniform uint gUpdBounce;
uniform float3 gCamPos;
uniform float3 gCamR;
uniform float3 gCamU;
uniform float3 gCamF;
uniform uint gNnRecCap;
uniform uint gNnVerts;
uniform float gNnUnbiased;
uniform float gNnPrimary;
uniform float gNnMinRough;
uniform float gNnFirefly;
uniform uint gNnBatch;
uniform uint gNnStep;
uniform uint gNnSteps;
uniform float gNnLossScale;
uniform float gNnLossEps;
uniform float gNnGradClip;
uniform float gNnLrFeat;
uniform float gNnLrNet;
uniform float gNnB1;
uniform float gNnB2;
uniform float gNnEma;
uniform uint gNnIter;
struct Rec
{
    float3 p;
    uint n;
    uint wo;
    uint kdr;
    uint f0;
    uint target;
};
RWStructuredBuffer<Rec> gNnRec;
RWStructuredBuffer<Atomic<uint>> gNnRecN;
StructuredBuffer<half4> gNnFeatT;
ByteAddressBuffer gNnNetT; // current (trained) values
RWStructuredBuffer<half4> gNnFeatTW;
RWStructuredBuffer<half4> gNnFeatQW; // write views
RWStructuredBuffer<float4> gNnFeatF;
RWStructuredBuffer<float4> gNnFeatM;
RWStructuredBuffer<float4> gNnFeatV;
RWStructuredBuffer<uint> gNnFeatN;
RWStructuredBuffer<Atomic<float>> gNnFeatG;
RWByteAddressBuffer gNnNetG;
RWByteAddressBuffer gNnNetTW;
RWByteAddressBuffer gNnNetQW;
RWStructuredBuffer<float> gNnNetF;
RWStructuredBuffer<float> gNnNetM;
RWStructuredBuffer<float> gNnNetV;
RWStructuredBuffer<float> gNnNetE;
RWStructuredBuffer<Atomic<float>> gNnLoss;

uint packOct(float3 n)
{
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    float2 e = n.z >= 0 ? n.xy : (1 - abs(n.yx)) * float2(n.x >= 0 ? 1 : -1, n.y >= 0 ? 1 : -1);
    uint2 q = uint2(round(saturate(e * 0.5f + 0.5f) * 65535));
    return q.x | (q.y << 16);
}
float3 unpackOct(uint v)
{
    float2 e = float2(v & 0xffff, v >> 16) / 65535.f * 2 - 1;
    float3 n = float3(e, 1 - abs(e.x) - abs(e.y));
    if (n.z < 0) n.xy = (1 - abs(n.yx)) * float2(n.x >= 0 ? 1 : -1, n.y >= 0 ? 1 : -1);
    return normalize(n);
}
uint pack8(float4 v)
{
    uint4 q = uint4(round(saturate(v) * 255));
    return q.x | (q.y << 8) | (q.z << 16) | (q.w << 24);
}
float4 unpack8(uint v)
{
    return float4(v & 255, (v >> 8) & 255, (v >> 16) & 255, v >> 24) / 255.f;
}
uint packE5(float3 c)
{
    c = clamp(c, 0, 65408.f);
    float m = max(c.x, max(c.y, c.z));
    if (m < 1e-6f) return 0;
    int ex = max(-16, int(floor(log2(m)))) + 16;
    float d = exp2(float(ex - 24));
    if (int(floor(m / d + 0.5f)) == 512)
    {
        d *= 2;
        ++ex;
    }
    uint3 q = uint3(floor(c / d + 0.5f));
    return q.x | (q.y << 9) | (q.z << 18) | (uint(ex) << 27);
}
float3 unpackE5(uint v)
{
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(int(v >> 27) - 24));
}

struct PV
{
    Surf s;
    float3 wo;
    float3 Ld;
    float3 w;
};
[shader("compute")][numthreads(8, 4, 1)] void nn_update(uint3 tid : SV_DispatchThreadID)
{
    if (any(tid.xy >= gTiles)) return;
    Rng rng = Rng(tid.xy, gFrame, gSeed ^ 0x5bd1e995u);
    float2 px = (float2(tid.xy) + rng.next2()) * gTile;
    if (any(px >= float2(gRes))) return;
    float2 q = px / float2(gRes) * 2 - 1;
    float3 d = normalize(gCamF + q.x * gCamR - q.y * gCamU);
    Surf s;
    if (traceRay(gCamPos, d, s) != HIT_SURF) return;
    float3 wo = -d;
    bool isLong = rng.next() < gNnUnbiased;
    bool first = rng.next() < gNnPrimary;
    uint maxV = isLong ? NN_MAXV : gNnVerts;
    PV v[NN_MAXV];
    uint nv = 0;
    float3 tail = 0;
    for (uint b = 0; b <= gUpdBounce; ++b)
    {
        bool rec = b > 0 || first;
        if (rec)
        {
            v[nv].s = s;
            v[nv].wo = wo;
            Surf t = s;
            if (any(t.f0 > 0))
            {
                t.rough = max(t.rough, gNnMinRough);
                t.alpha = t.rough * t.rough;
            }
            s = t;
            v[nv].Ld = sampleDirect(s, wo, rng);
        }
        float3 wi, w;
        float pdf;
        bool spec;
        bool ok = bsdfSample(s, wo, rng, wi, w, pdf, spec);
        if (rec)
        {
            v[nv].w = ok ? w : 0;
            ++nv;
        }
        if (!ok) break;
        Surf sn;
        uint h = traceRay(s.p + s.ng * gEps, wi, sn);
        if (h == HIT_NONE)
        {
            tail = gEnv;
            break;
        }
        if (h == HIT_LIGHT)
        {
            tail = gLights[gLightBase + sn.lightHit].Le * misW(pdf, lightPdfW(sn.lightHit, s.p, wi, sn.t));
            break;
        }
        s = sn;
        wo = -wi;
        if (nv >= maxV)
        {
            tail = nnRadiance(s, wo, rng, gNnFeatT, gNnNetT);
            break;
        }
    }
    if (nv == 0) return;
    uint at = gNnRecN[0].add(nv);
    if (at + nv > gNnRecCap) return;
    float3 L = tail;
    for (int i = int(nv) - 1; i >= 0; --i)
    {
        L = v[i].Ld + v[i].w * L;
        float m = max(L.x, max(L.y, L.z));
        float3 T = gNnFirefly > 0 && m > gNnFirefly ? L * (gNnFirefly / m) : L;
        Surf a = v[i].s;
        Rec r;
        r.p = a.p;
        r.n = packOct(a.n);
        r.wo = packOct(v[i].wo);
        r.kdr = pack8(float4(a.kd, a.rough));
        r.f0 = pack8(float4(a.f0, 0));
        r.target = packE5(T * gNnExposure);
        gNnRec[at + uint(i)] = r;
    }
}

    [shader("compute")][numthreads(64, 1, 1)] void nn_train(uint3 tid : SV_DispatchThreadID)
{
    uint cnt = min(gNnRecN[0].load(), gNnRecCap);
    if (cnt == 0 || tid.x >= gNnBatch) return;
    Rng rng = Rng(uint2(tid.x, gNnStep), gFrame, gSeed ^ 0x1b873593u);
    uint k = min(uint(rng.next() * cnt), cnt - 1);
    Rec r = gNnRec[k];
    NNIn q;
    q.p = r.p;
    q.n = unpackOct(r.n);
    q.wo = unpackOct(r.wo);
    float4 kr = unpack8(r.kdr);
    q.kd = kr.xyz;
    q.rough = kr.w;
    q.f0 = unpack8(r.f0).xyz;
    float3 T = unpackE5(r.target) / nnDemod(q.kd, q.f0);
    NNEnc e = nnEncode(q, float3(rng.next2(), rng.next()), gNnFeatT);
    NNTape tape;
    let y = nnForwardTape(e.x, gNnNetT, tape);
    float3 o = nnOut(y);
    float3 den = max(o, 0) + gNnLossEps;
    float3 dl = 2 * (o - T) / (den * den);
    if (gNnGradClip > 0) dl = clamp(dl, -gNnGradClip / den, gNnGradClip / den);
    float3 g = dl * nnOutGrad(y) * (gNnLossScale / float(gNnBatch));
    if (any(isnan(g)) || any(isinf(g))) return;
    CoopVec<half, 3> go;
    go[0] = half(g.x);
    go[1] = half(g.y);
    go[2] = half(g.z);
    let gx = nnBackward(e.x, tape, go, gNnNetT, gNnNetG);
    [ForceUnroll] for (int l = 0; l < NN_L; ++l)[ForceUnroll] for (int c = 0; c < NN_C; ++c)
    {
        uint s = e.idx[l * NN_C + c];
        float w = e.wt[l * NN_C + c];
        [ForceUnroll] for (int f = 0; f < NN_F; ++f)
        {
            float v = float(gx[l * NN_F + f]) * w;
            if (v != 0) gNnFeatG[s * NN_F + f].add(v);
        }
    }
#if NN_LOG_LOSS
    if ((tid.x & 15) == 0)
    {
        float3 z = (o - T) / den;
        gNnLoss[0].add(dot(z, z) / 3);
        gNnLoss[1].add(1);
    }
#endif
}

[shader("compute")][numthreads(256, 1, 1)] void
nn_opt_feat(uint3 tid : SV_DispatchThreadID) // lazy Adam: only entries that received a gradient move
{
    uint s = tid.x;
    if (s >= NN_L * NN_T) return;
    float4 g[NN_FV];
    bool any1 = false;
    [ForceUnroll] for (int k = 0; k < NN_FV; ++k)
    {
        uint a = (s * NN_FV + k) * 4;
        g[k] = float4(gNnFeatG[a].load(), gNnFeatG[a + 1].load(), gNnFeatG[a + 2].load(), gNnFeatG[a + 3].load());
        any1 = any1 || any(g[k] != 0);
    }
    if (!any1) return;
    uint n = gNnFeatN[s] + 1;
    gNnFeatN[s] = min(n, 100000u);
    float c1 = 1 / (1 - pow(gNnB1, float(n))), c2 = 1 / (1 - pow(gNnB2, float(n)));
    [ForceUnroll] for (int k = 0; k < NN_FV; ++k)
    {
        uint i = s * NN_FV + k, a = i * 4;
        [ForceUnroll] for (uint j = 0; j < 4; ++j) gNnFeatG[a + j].store(0.f);
        float4 gg = g[k] / gNnLossScale;
        float4 m = lerp(gg, gNnFeatM[i], gNnB1), v = lerp(gg * gg, gNnFeatV[i], gNnB2);
        gNnFeatM[i] = m;
        gNnFeatV[i] = v;
        float4 p = clamp(gNnFeatF[i] - gNnLrFeat * m * c1 / (sqrt(v * c2) + 1e-12f), -100.f, 100.f);
        gNnFeatF[i] = p;
        gNnFeatTW[i] = half4(p);
    }
}

    [shader("compute")][numthreads(64, 1, 1)] void nn_opt_net(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x;
    if (i >= NN_NPARAM) return;
    float g = float(gNnNetG.Load<half>(i * 2)) / gNnLossScale;
    if (isnan(g) || isinf(g)) g = 0;
    gNnNetG.Store<half>(i * 2, 0.0h);
    float c1 = 1 / (1 - pow(gNnB1, float(gNnIter))), c2 = 1 / (1 - pow(gNnB2, float(gNnIter)));
    float m = lerp(g, gNnNetM[i], gNnB1), v = lerp(g * g, gNnNetV[i], gNnB2);
    gNnNetM[i] = m;
    gNnNetV[i] = v;
    float p = gNnNetF[i] - gNnLrNet * m * c1 / (sqrt(v * c2) + 1e-12f);
    gNnNetF[i] = p;
    gNnNetTW.Store<half>(i * 2, half(p));
}

[shader("compute")][numthreads(64, 1, 1)] void nn_ema_net(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x;
    if (i >= NN_NPARAM) return;
    float e = lerp(gNnNetF[i], gNnNetE[i], gNnIter <= gNnSteps ? 0 : gNnEma);
    gNnNetE[i] = e;
    gNnNetQW.Store<half>(i * 2, half(e));
}[shader("compute")][numthreads(1, 1, 1)] void nn_begin()
{
    gNnRecN[0].store(0u);
}
