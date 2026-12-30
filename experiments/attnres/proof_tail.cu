// Optional rank-eight residual update on the final Gemma hidden state.
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>

namespace {
constexpr int D=2816, R=8, B=128, T=256;
float *down=nullptr,*up=nullptr;
float saved[B*D];
int captured=0;
bool recording=false,enabled=false;

__global__ void tail(float *data,const float *a,const float *b) {
    float *row=data+blockIdx.x*D;
    __shared__ float tmp[T];
    __shared__ float code[R];
    for(int k=0;k<R;k++) {
        float sum=0;
        for(int j=threadIdx.x;j<D;j+=T) sum+=row[j]*a[k*D+j];
        tmp[threadIdx.x]=sum;
        __syncthreads();
        for(int stride=T/2;stride>0;stride/=2) {
            if(threadIdx.x<stride) tmp[threadIdx.x]+=tmp[threadIdx.x+stride];
            __syncthreads();
        }
        if(!threadIdx.x) code[k]=tmp[0];
        __syncthreads();
    }
    for(int j=threadIdx.x;j<D;j+=T) {
        float sum=0;
        for(int k=0;k<R;k++) sum+=code[k]*b[k*D+j];
        row[j]+=sum;
    }
}
}
extern "C" void proof_record(bool value) { recording=value; captured=0; }
extern "C" bool proof_upload(const float *a,const float *b) {
    enabled=false;
    if(!a || !b) return true;
    for(int j=0;j<R*D;j++) if(!std::isfinite(a[j]) || !std::isfinite(b[j])) return false;
    size_t n=sizeof(float)*R*D;
    if(!down && cudaMalloc(&down,n)!=cudaSuccess) return false;
    if(!up && cudaMalloc(&up,n)!=cudaSuccess) return false;
    if(cudaMemcpy(down,a,n,cudaMemcpyHostToDevice)!=cudaSuccess ||
       cudaMemcpy(up,b,n,cudaMemcpyHostToDevice)!=cudaSuccess) return false;
    enabled=true;
    return true;
}
extern "C" bool proof_apply(float *data,int n) {
    if(n<1 || n>B) return false;
    if(enabled) {
        tail<<<n,T>>>(data,down,up);
        if(cudaDeviceSynchronize()!=cudaSuccess) return false;
    }
    if(recording) {
        if(cudaMemcpy(saved,data,n*D*sizeof(float),cudaMemcpyDeviceToHost)!=cudaSuccess) return false;
        captured=n;
    }
    return true;
}
extern "C" const float *proof_read(int n) {
    if(n!=captured || n<=0 || !recording) return nullptr;
    captured=0;
    return saved;
}
