// The path loop shared by the single-camera and the fleet renderer.
#ifndef PATHS_SLANG
#define PATHS_SLANG
#include "cache.slang"
uniform uint gMaxBounce; // indirect bounces traced when the cache cannot answer
#ifndef RR_START
#define RR_START 3
#endif
// Adds `spp` samples starting at the primary surface s1 seen along d0. D: direct light and lamps met by the first
// scatter. I: the rest.
void gather(Surf s1, float3 d0, uint spp, inout Rng rng, inout float3 D, inout float3 I, inout float bounces,
            inout float hitDist)
{
    for (uint i = 0; i < spp; ++i)
    {
        Surf s = s1;
        float3 wo = -d0, thr = 1;
        Cone cone = {0, 0};
        D += sampleDirect(s, wo, rng);
        for (uint b = 1; b <= gMaxBounce; ++b)
        {
            float3 wi, w;
            float pdf;
            bool spec;
            if (!bsdfSample(s, wo, rng, wi, w, pdf, spec)) break;
            thr *= w;
            Surf sn;
            uint hn = traceRay(s.p + s.ng * gEps, wi, sn);
            bounces += 1;
            if (b == 1) hitDist += min(sn.t, 1e3f);
            if (hn == HIT_NONE)
            {
                if (b == 1)
                    D += thr * gEnv;
                else
                    I += thr * gEnv;
                break;
            }
            if (hn == HIT_LIGHT)
            {
                float3 e =
                    thr * gLights[gLightBase + sn.lightHit].Le * misW(pdf, lightPdfW(sn.lightHit, s.p, wi, sn.t));
                if (b == 1)
                    D += e;
                else
                    I += e;
                break;
            }
            wo = -wi;
            cone.scatter(pdf);
            cone.advance(sn.t);
#if ARM != 0
            float3 Lc;
            if (cacheEligible(sn, cone) && cacheQuery(sn, wo, rng, Lc))
            {
                I += thr * Lc;
                break;
            }
#endif
            I += thr * sampleDirect(sn, wo, rng);
            if (b >= RR_START)
            {
                float p = min(0.95f, max(thr.x, max(thr.y, thr.z)));
                if (rng.next() >= p) break;
                thr /= p;
            }
            s = sn;
        }
    }
}
#endif
