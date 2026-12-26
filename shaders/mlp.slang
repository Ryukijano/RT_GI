// Small fp16 MLP on cooperative vectors with a hand-written backward pass.
// Sizes come from defines so every permutation is fully specialised:
//   NN_IN, NN_W (hidden width), NN_H (number of hidden layers, >= 1), NN_OUT
// Layer i has its matrix at NN_MOFF(i) and its bias at NN_BOFF(i) in one byte buffer (host computes the offsets).
#ifndef MLP_SLANG
#define MLP_SLANG
#ifndef NN_LAYOUT
#define NN_LAYOUT CoopVecMatrixLayout::TrainingOptimal
#endif
#ifndef NN_GRAD_TYPE
#define NN_GRAD_TYPE CoopVecComponentType::Float16
#endif
#define NN_LEAK 0.01h
static const uint kLayerOffsets[2 * (NN_H + 1)] = {NN_OFFSETS}; // {matrix0, bias0, matrix1, bias1, ...}
static const uint kGradOffsets[2 * (NN_H + 1)] = {NN_GRAD_OFFSETS};
#define NN_MOFF(i) kLayerOffsets[2 * (i)]
#define NN_BOFF(i) kLayerOffsets[2 * (i) + 1]

CoopVec<half, M> nnLinear<let M : int, let K : int>(CoopVec<half, K> x, ByteAddressBuffer w, uint layer)
{
    return coopVecMatMulAdd<half, M>(x, CoopVecComponentType::Float16, w, NN_MOFF(layer), CoopVecComponentType::Float16,
                                     w, NN_BOFF(layer), CoopVecComponentType::Float16, NN_LAYOUT, false, 0);
}
CoopVec<half, K> nnLinearT<let M : int, let K : int>(CoopVec<half, M> g, ByteAddressBuffer w, uint layer)
{
    return coopVecMatMul<half, K>(g, CoopVecComponentType::Float16, w, NN_MOFF(layer), CoopVecComponentType::Float16,
                                  NN_LAYOUT, true, 0);
}
CoopVec<half, K> nnAct<let K : int>(CoopVec<half, K> x)
{
    let z = CoopVec<half, K>(0.0h);
    return max(x, z) + min(x, z) * CoopVec<half, K>(NN_LEAK);
}
CoopVec<half, K> nnActGrad<let K : int>(CoopVec<half, K> x, CoopVec<half, K> g) // x is the pre-activation value
{
    CoopVec<half, K> r = g;
    [ForceUnroll] for (int i = 0; i < K; ++i) r[i] = x[i] > 0.0h ? g[i] : g[i] * NN_LEAK;
    return r;
}

CoopVec<half, NN_OUT> nnForward(CoopVec<half, NN_IN> x, ByteAddressBuffer w)
{
    CoopVec<half, NN_W> h = nnAct(nnLinear<NN_W, NN_IN>(x, w, 0));
    [ForceUnroll] for (int l = 1; l < NN_H; ++l) h = nnAct(nnLinear<NN_W, NN_W>(h, w, l));
    return nnLinear<NN_OUT, NN_W>(h, w, NN_H);
}

struct NNTape
{
    CoopVec<half, NN_W> pre[NN_H];
};

CoopVec<half, NN_OUT> nnForwardTape(CoopVec<half, NN_IN> x, ByteAddressBuffer w, out NNTape t)
{
    t.pre[0] = nnLinear<NN_W, NN_IN>(x, w, 0);
    [ForceUnroll] for (int l = 1; l < NN_H; ++l) t.pre[l] = nnLinear<NN_W, NN_W>(nnAct(t.pre[l - 1]), w, l);
    return nnLinear<NN_OUT, NN_W>(nnAct(t.pre[NN_H - 1]), w, NN_H);
}

void nnAccum<let M : int, let K : int>(CoopVec<half, M> g, CoopVec<half, K> x, RWByteAddressBuffer dw, uint layer)
{
    coopVecOuterProductAccumulate(g, x, dw, kGradOffsets[2 * layer], 0, CoopVecMatrixLayout::TrainingOptimal,
                                  NN_GRAD_TYPE);
    coopVecReduceSumAccumulate(g, dw, kGradOffsets[2 * layer + 1]);
}

// Accumulates parameter gradients into dw and returns the gradient with respect to the input.
CoopVec<half, NN_IN> nnBackward(CoopVec<half, NN_IN> x, NNTape t, CoopVec<half, NN_OUT> g, ByteAddressBuffer w,
                                RWByteAddressBuffer dw)
{
    nnAccum<NN_OUT, NN_W>(g, nnAct(t.pre[NN_H - 1]), dw, NN_H);
    CoopVec<half, NN_W> gh = nnActGrad(t.pre[NN_H - 1], nnLinearT<NN_OUT, NN_W>(g, w, NN_H));
    [ForceUnroll] for (int l = NN_H - 1; l >= 1; --l)
    {
        nnAccum<NN_W, NN_W>(gh, nnAct(t.pre[l - 1]), dw, l);
        gh = nnActGrad(t.pre[l - 1], nnLinearT<NN_W, NN_W>(gh, w, l));
    }
    nnAccum<NN_W, NN_IN>(gh, x, dw, 0);
    return nnLinearT<NN_W, NN_IN>(gh, w, 0);
}
#endif
