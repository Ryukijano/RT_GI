// Per-room light memory query. The host trains nothing here: it uploads a room matrix already corrected by the ridge
// solve. ARM >= 3 uses this file through cache.slang. The feature order is a line-by-line port of
// rtgi/learn/model.py::point_features.
#ifndef MEMORY_SLANG
#define MEMORY_SLANG
#include "mlp.slang"

StructuredBuffer<float> gState;
uniform uint gStateN;
ByteAddressBuffer gMemNet;
StructuredBuffer<float> gMemW; // rooms x 3 x NN_OUT, row major, already multiplied by scale(state)

static const uint S_W1 = 0, S_W2 = 1, S_H = 2, S_FR = 3, S_WALL = 4, S_FLOOR = 7, S_CEIL = 10, S_LAMP = 13,
                  S_PERSON = 41;
static uint gMemRoom;
static float3 gMemOrigin;
static float gMemSide;

void memEnter(uint w, float3 origin, float side)
{
    gMemRoom = w;
    gMemOrigin = origin;
    gMemSide = side;
}
float memState(uint i)
{
    return gState[gMemRoom * gStateN + i];
}
float3 memCanon(float3 v)
{
    return float3(v.x * gMemSide, v.y, v.z);
}

CoopVec<half, NN_OUT> memPhiValues(float3 p, float3 n, float3 wo, float rough, float3 f0)
{
    float w1 = memState(S_W1) + 1.0f;
    float w2 = memState(S_W2) + 1.0f;
    float h = memState(S_H) + 2.7f;
    float x0 = p.x, y0 = p.y, z0 = p.z;
    float3 q = float3(x0 / w1, 2.0f * y0 / h - 1.0f, z0 / w2 / 2.0f + 0.5f);
    float2 a = float2((x0 - w1) / 5.0f, z0 / 5.0f);
    float3 rd = 2.0f * dot(wo, n) * n - wo;

    float f[NN_IN];
    uint o = 0;
    f[o++] = clamp(q.x, -4.0f, 6.0f) / 2.0f;
    f[o++] = clamp(q.y, -4.0f, 6.0f) / 2.0f;
    f[o++] = clamp(q.z, -4.0f, 6.0f) / 2.0f;
    f[o++] = a.x;
    f[o++] = a.y;
    f[o++] = n.x;
    f[o++] = n.y;
    f[o++] = n.z;
    f[o++] = wo.x;
    f[o++] = wo.y;
    f[o++] = wo.z;
    f[o++] = rough;
    f[o++] = f0.x;
    f[o++] = f0.y;
    f[o++] = f0.z;
    f[o++] = rd.x * (1.0f - rough);
    f[o++] = rd.y * (1.0f - rough);
    f[o++] = rd.z * (1.0f - rough);

    float u[5];
    u[0] = q.x / 2.0f;
    u[1] = q.y / 2.0f;
    u[2] = a.x;
    u[3] = a.y;
    u[4] = q.z / 2.0f;
    [ForceUnroll] for (int k = 0; k < 3; ++k)
    {
        float m = exp2(float(k));
        [ForceUnroll] for (int j = 0; j < 5; ++j) f[o++] = sin(PI * m * u[j]);
        [ForceUnroll] for (int j = 0; j < 5; ++j) f[o++] = cos(PI * m * u[j]);
    }

    float on = memState(S_PERSON);
    float dx = x0 - memState(S_PERSON + 1) * 5.0f;
    float dz = z0 - memState(S_PERSON + 2) * 5.0f;
    float d2 = dx * dx + dz * dz;
    f[o++] = on * exp(-d2 * 4.0f);
    f[o++] = on * exp(-d2 * 1.0f);
    f[o++] = on * exp(-d2 * 0.25f);
    f[o++] = on * exp(-d2 * 0.06f);
    f[o++] = on * dx * exp(-d2 * 0.5f);
    f[o++] = on * dz * exp(-d2 * 0.5f);

    CoopVec<half, NN_IN> x;
    [ForceUnroll] for (int i = 0; i < NN_IN; ++i) x[i] = half(f[i]);
    return nnForward(x, gMemNet);
}

float3 memRadiance(Surf s, float3 woWorld)
{
    float3 p = memCanon(s.p - gMemOrigin);
    float3 n = memCanon(s.n);
    float3 wo = memCanon(woWorld);
    CoopVec<half, NN_OUT> phi = memPhiValues(p, n, wo, s.rough, s.f0);
    uint base = gMemRoom * 3 * NN_OUT;
    float3 L = float3(0, 0, 0);
    [ForceUnroll] for (int c = 0; c < 3; ++c)
    {
        float acc = 0;
        [ForceUnroll] for (int j = 0; j < NN_OUT; ++j) acc += gMemW[base + c * NN_OUT + j] * float(phi[j]);
        L[c] = acc;
    }
    return max(L, float3(0, 0, 0)) * demodFactor(s);
}

float cacheCell(float3 p)
{
    return 0.0f;
}
bool cacheQuery(Surf s, float3 wo, inout Rng r, out float3 L)
{
    L = memRadiance(s, wo);
    return true;
}
bool cacheIndirect(Surf s, float3 wo, inout Rng r, out float3 L)
{
    L = memRadiance(s, wo);
    return true;
}
#endif
