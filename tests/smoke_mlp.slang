#include "mlp.slang"
ByteAddressBuffer gW;
RWByteAddressBuffer gG;
StructuredBuffer<half> gX;      // N x NN_IN
StructuredBuffer<half> gGOut;   // N x NN_OUT, gradient of the loss at the output
RWStructuredBuffer<float> gY;   // N x NN_OUT
RWStructuredBuffer<float> gGX;  // N x NN_IN
[shader("compute")] [numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    CoopVec<half, NN_IN> x; CoopVec<half, NN_OUT> g;
    for (int i = 0; i < NN_IN; ++i) x[i] = gX[tid.x * NN_IN + i];
    for (int i = 0; i < NN_OUT; ++i) g[i] = gGOut[tid.x * NN_OUT + i];
    NNTape t;
    let y = nnForwardTape(x, gW, t);
    let gx = nnBackward(x, t, g, gW, gG);
    for (int i = 0; i < NN_OUT; ++i) gY[tid.x * NN_OUT + i] = float(y[i]);
    for (int i = 0; i < NN_IN; ++i) gGX[tid.x * NN_IN + i] = float(gx[i]);
}
[shader("compute")] [numthreads(64, 1, 1)]
void infer(uint3 tid : SV_DispatchThreadID)
{
    CoopVec<half, NN_IN> x;
    for (int i = 0; i < NN_IN; ++i) x[i] = gX[(tid.x & 16383) * NN_IN + i];
    let y = nnForward(x, gW);
    if (y[0] == 12345.0h) gY[0] = 1;    // keep the work alive without storing
}
