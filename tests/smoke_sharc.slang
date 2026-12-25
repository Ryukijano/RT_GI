// Smoke test: unmodified SHaRC 1.8.3 headers through Slang -> SPIR-V.
#include "SharcCommon.h"

RWStructuredBuffer<uint64_t> gHash;
RWStructuredBuffer<SharcAccumulationData> gAccum;
RWStructuredBuffer<SharcPackedData> gResolved;
RWStructuredBuffer<float4> gOut;
uniform uint gCapacity;
uniform uint gFrame;

SharcParameters params()
{
    SharcParameters p;
    p.hashGridParameters.cameraPosition = float3(0, 0, 5);
    p.hashGridParameters.logarithmBase = SHARC_GRID_LOGARITHM_BASE;
    p.hashGridParameters.sceneScale = 35.0f;
    p.hashGridParameters.levelBias = SHARC_GRID_LEVEL_BIAS;
    p.hashGridData.capacity = gCapacity;
    p.hashGridData.hashEntriesBuffer = gHash;
    p.radianceScale = 1e3f;
    p.accumulationBuffer = gAccum;
    p.resolvedBuffer = gResolved;
    return p;
}

SharcHitData hit(uint i)
{
    SharcHitData h;
    h.positionWorld = float3((i % 64) * 0.1f, (i / 64) * 0.1f, 0.0f);
    h.normalWorld = float3(0, 0, 1);
#if SHARC_ENABLE_SH_ENCODING
    h.radianceDirectionWorld = float3(0, 0, 1);
    h.radianceDirectionWeight = 0.0f;
#endif
#if SHARC_MATERIAL_DEMODULATION
    h.materialDemodulation = float3(0.5f, 0.5f, 0.5f);
#endif
#if SHARC_SEPARATE_EMISSIVE
    h.emissive = float3(0, 0, 0);
#endif
    return h;
}

float3 truth(uint i) { return float3(0.25f + (i % 64) * 0.01f, 1.0f, 2.0f + (i / 64) * 0.05f); }

#if SHARC_UPDATE
[shader("compute")]
[numthreads(64, 1, 1)]
void update_main(uint3 tid : SV_DispatchThreadID)
{
    SharcState s;
    SharcInit(s);
    // Two-vertex path: vertex 0 sees vertex 1 (radiance L1) through throughput 0.5, plus its own direct light.
    SharcUpdateHit(params(), s, hit(tid.x), truth(tid.x) * 0.5f, 1.0f
#if SHARC_ENABLE_RESPONSIVE_LIGHTING
        , false
#endif
    );
    SharcSetThroughput(s, float3(0.5f, 0.5f, 0.5f));
    SharcUpdateMiss(params(), s, truth(tid.x)
#if SHARC_ENABLE_RESPONSIVE_LIGHTING
        , false
#endif
    );
}
#endif

[shader("compute")]
[numthreads(256, 1, 1)]
void resolve_main(uint3 tid : SV_DispatchThreadID)
{
    SharcResolveParameters r;
    r.cameraPositionPrev = float3(0, 0, 5);
    r.accumulationFrameNum = 10;
    r.responsiveFrameNum = 2;
    r.staleFrameNumMax = 64;
    r.frameIndex = gFrame;
    SharcResolveEntry(tid.x, params(), r);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void query_main(uint3 tid : SV_DispatchThreadID)
{
    float3 L = float3(-1, -1, -1);
    bool ok = SharcGetCachedRadiance(params(), hit(tid.x), L, false);
    gOut[tid.x] = float4(L - truth(tid.x), ok ? 1.0f : 0.0f);
}
