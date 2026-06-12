#ifndef UTILS_CUDA_H
#define UTILS_CUDA_H

#include <cuda_runtime.h>

// -----------------------------------------------------------------------------
// 在 __CUDA_ARCH__ >= 300 时，把旧的无锁版 __shfl* 映射到带 sync 的新接口
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 300)
  #define SHFL_MASK           0xFFFFFFFFu
  #define __shfl_down(var,offset)   __shfl_down_sync(SHFL_MASK, var, offset, warpSize)
  #define __shfl_up(var,offset)     __shfl_up_sync  (SHFL_MASK, var, offset, warpSize)
  #define __shfl_xor(var,mask)      __shfl_xor_sync (SHFL_MASK, var, mask,   warpSize)
  #define __shfl(var,lane)          __shfl_sync     (SHFL_MASK, var, lane,   warpSize)
#endif
// -----------------------------------------------------------------------------

#include "common_cuda.h"

// -------------------------------------
// Timer
// -------------------------------------
struct anonymouslib_timer {
    cudaEvent_t start_event, stop_event;
    void start() {
        cudaEventCreate(&start_event);
        cudaEventCreate(&stop_event);
        cudaEventRecord(start_event, 0);
        cudaDeviceSynchronize();
    }
    float stop() {
        cudaEventRecord(stop_event, 0);
        cudaEventSynchronize(stop_event);
        float elapsedTime;
        cudaEventElapsedTime(&elapsedTime, start_event, stop_event);
        return elapsedTime;
    }
};

// -------------------------------------
// Binary search right boundary
// -------------------------------------
template<typename iT>
__inline__ __device__
iT binary_search_right_boundary_kernel(const iT *d_row_pointer,
                                       const iT  key_input,
                                       const iT  size)
{
    iT start = 0, stop = size - 1, median, key_median;
    while (stop >= start) {
        median = (stop + start) / 2;
    #if __CUDA_ARCH__ >= 500
        key_median = __ldg(&d_row_pointer[median]);
    #else
        key_median = d_row_pointer[median];
    #endif
        if (key_input >= key_median) start = median + 1;
        else                         stop  = median - 1;
    }
    return start;
}

// -------------------------------------
// Simple warp‐wide sum (32 lanes)
// -------------------------------------
template<typename T>
__inline__ __device__
void sum_32(volatile T *s_sum, const int local_id)
{
    s_sum[local_id]     += s_sum[local_id + 16];
    s_sum[local_id]     += s_sum[local_id + 8];
    s_sum[local_id]     += s_sum[local_id + 4];
    s_sum[local_id]     += s_sum[local_id + 2];
    s_sum[local_id]     += s_sum[local_id + 1];
}

// -------------------------------------
// Custom double‐shuffle for __CUDA_ARCH__<300
// -------------------------------------
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 300)

__device__ __forceinline__
double __shfl_down(double var, unsigned int srcLane, int width=32)
{
    int2 a = *reinterpret_cast<int2*>(&var);
    a.x = __shfl_down(a.x, srcLane);
    a.y = __shfl_down(a.y, srcLane);
    return *reinterpret_cast<double*>(&a);
}

__device__ __forceinline__
double __shfl_up(double var, unsigned int srcLane, int width=32)
{
    int2 a = *reinterpret_cast<int2*>(&var);
    a.x = __shfl_up(a.x, srcLane);
    a.y = __shfl_up(a.y, srcLane);
    return *reinterpret_cast<double*>(&a);
}

__device__ __forceinline__
double __shfl_xor(double var, int srcLane, int width=32)
{
    int2 a = *reinterpret_cast<int2*>(&var);
    a.x = __shfl_xor(a.x, srcLane);
    a.y = __shfl_xor(a.y, srcLane);
    return *reinterpret_cast<double*>(&a);
}

#endif // __CUDA_ARCH__<300

// -------------------------------------
// Warp‐shuffle sum (32 lanes) 泛型版本
// -------------------------------------
template<typename vT>
__forceinline__ __device__
vT sum_32_shfl(vT sum)
{
    #pragma unroll
    for (int mask = ANONYMOUSLIB_CSR5_OMEGA/2; mask > 0; mask >>= 1)
        sum += __shfl_xor(sum, mask);
    return sum;
}

// -------------------------------------
// Exclusive scan using a single thread
// -------------------------------------
template<typename T>
__inline__ __device__
void scan_single(volatile T *s_scan, const int local_id, const int l)
{
    if (local_id == 0) {
        T old_val = s_scan[0];
        s_scan[0] = 0;
        for (int i = 1; i < l; ++i) {
            T new_val = s_scan[i];
            s_scan[i] = old_val + s_scan[i-1];
            old_val = new_val;
        }
    }
}

// -------------------------------------
// Exclusive scan (Blelloch) on 32 elements
// -------------------------------------
template<typename T>
__inline__ __device__
void scan_32(volatile T *s_scan, const int local_id)
{
    int ai, bi;
    const int baseai = 2*local_id + 1;
    const int basebi = baseai + 1;
    T temp;
    if (local_id < 16) { ai = baseai - 1; bi = basebi - 1; s_scan[bi] += s_scan[ai]; }
    if (local_id < 8 ) { ai = 2*baseai - 1; bi = 2*basebi - 1; s_scan[bi] += s_scan[ai]; }
    if (local_id < 4 ) { ai = 4*baseai - 1; bi = 4*basebi - 1; s_scan[bi] += s_scan[ai]; }
    if (local_id < 2 ) { ai = 8*baseai - 1; bi = 8*basebi - 1; s_scan[bi] += s_scan[ai]; }
    if (local_id == 0) { s_scan[31] = s_scan[15]; s_scan[15] = 0; }
    if (local_id < 2 ) { ai = 8*baseai - 1; bi = 8*basebi - 1; temp = s_scan[ai]; s_scan[ai] = s_scan[bi]; s_scan[bi] += temp; }
    if (local_id < 4 ) { ai = 4*baseai - 1; bi = 4*basebi - 1; temp = s_scan[ai]; s_scan[ai] = s_scan[bi]; s_scan[bi] += temp; }
    if (local_id < 8 ) { ai = 2*baseai - 1; bi = 2*basebi - 1; temp = s_scan[ai]; s_scan[ai] = s_scan[bi]; s_scan[bi] += temp; }
    if (local_id < 16) { ai = baseai - 1;   bi = basebi - 1;   temp = s_scan[ai]; s_scan[ai] = s_scan[bi]; s_scan[bi] += temp; }
}

// -------------------------------------
// Inclusive scan on 32 elements via warp‐shuffle
// -------------------------------------
template<typename T>
__forceinline__ __device__
T scan_32_shfl(T x, const int local_id)
{
    #pragma unroll
    for (int offset = 1; offset < ANONYMOUSLIB_CSR5_OMEGA; offset <<= 1) {
        T y = __shfl_up(x, offset);
        if (local_id >= offset) x += y;
    }
    return x;
}

// -------------------------------------
// Overload: one‐argument scan_32_shfl, inferring lane from threadIdx
// -------------------------------------
template<typename T>
__forceinline__ __device__
T scan_32_shfl(T x)
{
    const int local_id = threadIdx.x & (warpSize - 1);
    return scan_32_shfl<T>(x, local_id);
}

// -------------------------------------
// Exclusive scan +1 on 32 elements shared‐memory
// -------------------------------------
template<typename T>
__inline__ __device__
void scan_32_plus1(volatile T *s_scan, const int local_id)
{
    int ai, bi;
    const int baseai = 2*local_id + 1;
    const int basebi = baseai + 1;
    T temp;
    if (local_id < 16) { ai = baseai - 1; bi = basebi - 1; s_scan[bi] += s_scan[ai]; }
    if (local_id < 8 ) { ai = 2*baseai - 1; bi = 2*basebi - 1; s_scan[bi] += s_scan[ai]; }
    if (local_id < 4 ) { ai = 4*baseai - 1; bi = 4*basebi - 1; s_scan[bi] += s_scan[ai]; }
    if (local_id < 2 ) { ai = 8*baseai - 1; bi = 8*basebi - 1; s_scan[bi] += s_scan[ai]; }
    if (local_id == 0){ s_scan[32] = s_scan[31] + s_scan[15]; s_scan[31] = s_scan[15]; s_scan[15] = 0; }
    if (local_id < 2 ) { ai = 8*baseai - 1; bi = 8*basebi - 1; temp = s_scan[ai]; s_scan[ai] = s_scan[bi]; s_scan[bi] += temp; }
    if (local_id < 4 ) { ai = 4*baseai - 1; bi = 4*basebi - 1; temp = s_scan[ai]; s_scan[ai] = s_scan[bi]; s_scan[bi] += temp; }
    if (local_id < 8 ) { ai = 2*baseai - 1; bi = 2*basebi - 1; temp = s_scan[ai]; s_scan[ai] = s_scan[bi]; s_scan[bi] += temp; }
    if (local_id < 16) { ai = baseai - 1;   bi = basebi - 1;   temp = s_scan[ai]; s_scan[ai] = s_scan[bi]; s_scan[bi] += temp; }
}

// -------------------------------------
// 3‐stage scan +1 via warp‐shuffle + shared‐memory
// -------------------------------------
template<typename T>
__inline__ __device__
T scan_plus1_shfl(volatile T *s_scan,
                  const int     local_id,
                  T             r_in,
                  const int     seg_num)
{
    const int lane_id = local_id % ANONYMOUSLIB_THREAD_BUNCH;
    const int seg_id  = local_id / ANONYMOUSLIB_THREAD_BUNCH;
    // stage1: lane‐bunch scan
    T r_scan = scan_32_shfl(r_in, lane_id);
    if (lane_id == ANONYMOUSLIB_THREAD_BUNCH - 1)
        s_scan[seg_id] = r_scan;
    r_scan = __shfl_up(r_scan, 1);
    r_scan = lane_id ? r_scan : 0;
    __syncthreads();
    // stage2: bunch‐sum scan
    T carry = (seg_id == 0 ? 0 : s_scan[seg_id]);
    __syncthreads();
    // stage3: propagate
    return r_scan + carry;
}

// -------------------------------------
// Exclusive scan +1 on 256 elements
// -------------------------------------
template<typename T>
__inline__ __device__
void scan_256_plus1(volatile T *s_scan)
{
    int ai, bi;
    int baseai = 1 + 2 * threadIdx.x;
    int basebi = baseai + 1;
    T temp;
    if (threadIdx.x < 128) { ai = baseai - 1; bi = basebi - 1; s_scan[bi] += s_scan[ai]; }
    __syncthreads();
    if (threadIdx.x < 64 ) { ai = 2*baseai - 1; bi = 2*basebi - 1; s_scan[bi] += s_scan[ai]; }
    __syncthreads();
    if (threadIdx.x < 32 ) { ai = 4*baseai - 1; bi = 4*basebi - 1; s_scan[bi] += s_scan[ai]; }
    __syncthreads();
    if (threadIdx.x < 16 ) { ai = 8*baseai - 1; bi = 8*basebi - 1; s_scan[bi] += s_scan[ai]; }
    if (threadIdx.x < 8  ) { ai = 16*baseai - 1; bi = 16*basebi - 1; s_scan[bi] += s_scan[ai]; }
    if (threadIdx.x < 4  ) { ai = 32*baseai - 1; bi = 32*basebi - 1; s_scan[bi] += s_scan[ai]; }
    if (threadIdx.x < 2  ) { ai = 64*baseai - 1; bi = 64*basebi - 1; s_scan[bi] += s_scan[ai]; }
    if (threadIdx.x == 0 ) {
        s_scan[255] += s_scan[127];
        s_scan[256] = s_scan[255];
        s_scan[255] = 0;
        temp = s_scan[127];
        s_scan[127] = 0;
        s_scan[255] += temp;
    }
    if (threadIdx.x < 2  ) { ai = 64*baseai - 1; bi = 64*basebi - 1; temp = s_scan[ai]; s_scan[ai] = s_scan[bi]; s_scan[bi] += temp; }
    if (threadIdx.x < 4  ) { ai = 32*baseai - 1; bi = 32*basebi - 1; temp = s_scan[ai]; s_scan[ai] = s_scan[bi]; s_scan[bi] += temp; }
    if (threadIdx.x < 8  ) { ai = 16*baseai - 1; bi = 16*basebi - 1; temp = s_scan[ai]; s_scan[ai] = s_scan[bi]; s_scan[bi] += temp; }
    if (threadIdx.x < 16 ) { ai = 8*baseai - 1;  bi = 8*basebi - 1;  temp = s_scan[ai]; s_scan[ai] = s_scan[bi]; s_scan[bi] += temp; }
    if (threadIdx.x < 32 ) { ai = 4*baseai - 1;  bi = 4*basebi - 1;  temp = s_scan[ai]; s_scan[ai] = s_scan[bi]; s_scan[bi] += temp; }
    __syncthreads();
    if (threadIdx.x < 64 ) { ai = 2*baseai - 1;  bi = 2*basebi - 1;  temp = s_scan[ai]; s_scan[ai] = s_scan[bi]; s_scan[bi] += temp; }
    __syncthreads();
    if (threadIdx.x < 128) { ai = baseai - 1;     bi = basebi - 1;     temp = s_scan[ai]; s_scan[ai] = s_scan[bi]; s_scan[bi] += temp; }
}

// -------------------------------------
// 从 texture 读取 x（float / double）
// -------------------------------------
template<typename iT>
__forceinline__ __device__
void fetch_x(cudaTextureObject_t d_x_tex, const iT i, float  *x)
{
    *x = tex1Dfetch<float >(d_x_tex, i);
}

template<typename iT>
__forceinline__ __device__
void fetch_x(cudaTextureObject_t d_x_tex, const iT i, double *x)
{
    int2 tmp = tex1Dfetch<int2>(d_x_tex, i);
    *x = __hiloint2double(tmp.y, tmp.x);
}

// -----------------------------------------------------------------------------
// 自定义 atomicAdd(double) 仅在 __CUDA_ARCH__<600
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 600)

__forceinline__ __device__
static double atomicAdd(double *addr, double val)
{
    unsigned long long *ptr = (unsigned long long*)addr;
    unsigned long long  old = *ptr, assumed;
    do {
        assumed = old;
        double sum = __longlong_as_double(assumed) + val;
        old = atomicCAS(ptr, assumed, __double_as_longlong(sum));
    } while (assumed != old);
    return __longlong_as_double(old);
}

#endif // __CUDA_ARCH__<600
// -----------------------------------------------------------------------------

// -------------------------------------
// Warm‐up kernel
// -------------------------------------
__global__
void warmup_kernel(int *d_scan)
{
    volatile __shared__ int s_scan[ANONYMOUSLIB_CSR5_OMEGA];
    s_scan[threadIdx.x] = 1;
    scan_32<int>(s_scan, threadIdx.x);
    if (blockIdx.x == 0)
        d_scan[threadIdx.x] = s_scan[threadIdx.x];
}

#endif // UTILS_CUDA_H
