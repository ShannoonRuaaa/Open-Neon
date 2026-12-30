// Gemma 4 full-history adapter, one sequence. CUDA SM120.
// block_sum and inv_rms adapted from jesdga95/basalt, cf348b6,
// src/models/gemma4/kernels/glue.cu. See BASALT-LICENSE (MIT).
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace {
constexpr int D = 2816, T = 256, N = 61, B = 128;
float *bank, *queries, *scores, *invr;
float strength[N];
__constant__ float bias[N*N], gain[N];
int site, rows;
bool pending, valid;

__device__ float block_sum(float v) {
    __shared__ float part[T / 32], total;
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < T / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

// Copy each captured vector once and cache its inverse RMS across all future reads.
__global__ void capture(float *dst, float *norm, const float *src) {
    int b = blockIdx.x, off = b*D;
    float ss = 0;
    for (int j = threadIdx.x; j < D; j += T) {
        float v = src[off+j];
        dst[off+j] = v;
        ss += v*v;
    }
    float r = 1.f / sqrtf(block_sum(ss)/D + 1.e-6f);
    if (!threadIdx.x) norm[b] = r;
}

__global__ void score(float *logits, const float *history, const float *norm, const float *q) {
    int b = blockIdx.x, d = blockIdx.y;
    int row = d*B+b;
    float s = 0.f;
    for (int j = threadIdx.x; j < D; j += T)
        s += (history[row*D+j]*norm[row])*q[j];
    s = block_sum(s);
    if (!threadIdx.x) logits[b*N+d] = s + bias[(gridDim.y-1)*N+d];
}

__global__ void mix(float *out, const float *history, const float *logits, int count, float blend) {
    int b = blockIdx.x;
    __shared__ float w[N];
    if (!threadIdx.x) {
        float mx = -INFINITY, sum = 0;
        for (int i=0; i<count; ++i) mx = fmaxf(mx, logits[b*N+i]);
        for (int i=0; i<count; ++i) sum += w[i] = expf(logits[b*N+i]-mx);
        for (int i=0; i<count; ++i) w[i] *= gain[count-1]/sum;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < D; j += T) {
        float v=0;
        for (int i=0; i<count; ++i) v += w[i]*history[(i*B+b)*D+j];
        float &x = out[b*D+j];
        x += blend*(v-x);
    }
}
bool ok(cudaError_t e) {
    if (e == cudaSuccess) return true;
    fprintf(stderr, "Open-Neon CUDA: %s\n", cudaGetErrorString(e));
    return false;
}
}

extern "C" bool gpu_setup(float *q, float blend, float *prior, float *scale) {
    cudaDeviceProp prop{};
    if (!ok(cudaGetDeviceProperties(&prop, 0)) || prop.major != 12 || prop.minor != 0 ||
        !std::isfinite(blend) || blend < 0 || blend > 1) return false;
    if (!bank) {
        if (!ok(cudaMalloc(&bank, N*B*D*sizeof(float))) ||
            !ok(cudaMalloc(&queries, N*D*sizeof(float))) ||
            !ok(cudaMalloc(&scores, B*N*sizeof(float))) ||
            !ok(cudaMalloc(&invr, B*N*sizeof(float)))) return false;
    }
    for (int i=1; i<N; ++i) strength[i] = blend;
    return ok(cudaMemcpyToSymbol(bias, prior, N*N*sizeof(float))) &&
           ok(cudaMemcpyToSymbol(gain, scale, N*sizeof(float))) &&
           ok(cudaMemcpy(queries, q, N*D*sizeof(float), cudaMemcpyHostToDevice));
}

extern "C" bool gpu_adaptive(const float *values, int count) {
    if (count != N-1 || !values) return false;
    for (int i=0; i<count; ++i) {
        if (!std::isfinite(values[i]) || values[i]<0 || values[i]>1) return false;
    }
    for (int i=1; i<N; ++i) strength[i] = values[i-1];
    return true;
}

extern "C" void gpu_reset() { valid = true; site = -1; pending = false; }
extern "C" bool gpu_complete() { return valid && site == 60 && !pending; }

// Compare the device read to PyTorch on identical frozen states, before any
// downstream expert routing can amplify a rounding difference.
extern "C" bool check_reads(float *history, float *native, int n) {
    if (!bank || n < 1 || n > B) return false;
    float *tmp = nullptr;
    size_t bytes = n*D*sizeof(float);
    if (!ok(cudaMalloc(&tmp, bytes))) return false;
    bool pass = true;
    for (int i=0; i<N && pass; ++i) {
        pass = ok(cudaMemcpy(tmp, history+i*n*D, bytes, cudaMemcpyHostToDevice));
        if (!pass) break;
        capture<<<n,T>>>(bank+i*B*D, invr+i*B, tmp);
        if (!i) continue;
        float *dst = native+(i-1)*n*D;
        pass = ok(cudaMemcpy(tmp, dst, bytes, cudaMemcpyHostToDevice));
        if (!pass) break;
        score<<<dim3(n,i+1),T>>>(scores, bank, invr, queries+i*D);
        mix<<<n,T>>>(tmp, bank, scores, i+1, strength[i]);
        pass = ok(cudaMemcpy(dst, tmp, bytes, cudaMemcpyDeviceToHost));
    }
    cudaFree(tmp);
    return pass;
}

extern "C" bool gpu_visit(const char *name, float *data, int n, bool device) {
    valid = false;
    if (n < 1 || n > B) return false;
    if (site == -1) {
        if (strcmp(name, "inp_scaled")) return false;
        rows = n;
        site = 0;
    } else {
        if (n != rows || site >= 60 || !device) return false;
        char expected[64];
        const char *prefix = pending ? (site%2 ? "l_out" : "attn_out")
                                     : (site%2 ? "ffn_post_norm" : "attn_post_norm");
        snprintf(expected, sizeof(expected), "%s-%d", prefix, site/2);
        if (strcmp(name, expected) && !(pending && site==59 && !strcmp(name,"h_nextn"))) return false;
        if (pending) {
            pending = false;
            ++site;
            score<<<dim3(rows,site+1),T>>>(scores, bank, invr, queries+site*D);
            mix<<<rows,T>>>(data, bank, scores, site+1, strength[site]);
            return valid = ok(cudaDeviceSynchronize());
        }
        pending = true;
    }
    int offset = (site + int(pending))*B;
    if (!device) {
        if (!ok(cudaMemcpy(bank, data, n*D*sizeof(float), cudaMemcpyHostToDevice))) return false;
        data = bank;
    }
    capture<<<rows,T>>>(bank+offset*D, invr+offset, data);
    return valid = ok(cudaDeviceSynchronize());
}
