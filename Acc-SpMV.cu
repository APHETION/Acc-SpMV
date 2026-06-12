#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include "mmio.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <climits>
#include <iostream>
#include <fstream>
#include <string>
#include <vector>

#include "anonymouslib_cuda.h"

#ifndef MAT_VAL_TYPE
#define MAT_VAL_TYPE double
#endif

static constexpr int ACC_SPMV_THRESHOLD = 1000000;

static constexpr int TILE_WIDTH = 32;

static constexpr int WARMUP_ITERS = 4200;
static constexpr int TIMED_ITERS  = 1000;


#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__       \
                      << ": " << cudaGetErrorString(err) << std::endl;         \
            std::abort();                                                      \
        }                                                                      \
    } while (0)


static bool readMatrixMarket(const std::string& filename,
                             int& m, int& n, int& nnz,
                             std::vector<int>&    cooRow,
                             std::vector<int>&    cooCol,
                             std::vector<double>& cooVal)
{
    FILE* f = fopen(filename.c_str(), "r");
    if (!f) {
        std::cerr << "Error: cannot open file " << filename << "\n";
        return false;
    }

    MM_typecode matcode;
    if (mm_read_banner(f, &matcode) != 0) {
        std::cerr << "Error: cannot parse Matrix Market banner\n";
        fclose(f);
        return false;
    }
    if (!mm_is_coordinate(matcode)) {
        std::cerr << "Error: only coordinate format is supported\n";
        fclose(f);
        return false;
    }

    const bool isPattern   = mm_is_pattern(matcode);
    const bool isReal      = mm_is_real(matcode);
    const bool isInteger   = mm_is_integer(matcode);
    const bool isComplex   = mm_is_complex(matcode);
    const bool isSymmetric = mm_is_symmetric(matcode) || mm_is_hermitian(matcode);
    const bool isSkew      = mm_is_skew(matcode);
    const bool doMirror    = isSymmetric || isSkew;

    int nnzReported;
    if (mm_read_mtx_crd_size(f, &m, &n, &nnzReported) != 0) {
        std::cerr << "Error: cannot read matrix dimensions\n";
        fclose(f);
        return false;
    }

    std::vector<int>    tmpR(nnzReported), tmpC(nnzReported);
    std::vector<double> tmpV(nnzReported);

    for (int k = 0; k < nnzReported; ++k) {
        int i, j;
        double v = 0.0;
        if (isReal) {
            if (fscanf(f, "%d %d %lg\n", &i, &j, &v) != 3) {
                std::cerr << "Error: malformed real entry at line " << k << "\n";
                fclose(f); return false;
            }
        } else if (isComplex) {
            double re, im;
            if (fscanf(f, "%d %d %lg %lg\n", &i, &j, &re, &im) != 4) {
                std::cerr << "Error: malformed complex entry at line " << k << "\n";
                fclose(f); return false;
            }
            v = re;
        } else if (isInteger) {
            int iv;
            if (fscanf(f, "%d %d %d\n", &i, &j, &iv) != 3) {
                std::cerr << "Error: malformed integer entry at line " << k << "\n";
                fclose(f); return false;
            }
            v = static_cast<double>(iv);
        } else if (isPattern) {
            if (fscanf(f, "%d %d\n", &i, &j) != 2) {
                std::cerr << "Error: malformed pattern entry at line " << k << "\n";
                fclose(f); return false;
            }
            v = 1.0;
        } else {
            std::cerr << "Error: unsupported field type\n";
            fclose(f);
            return false;
        }
        tmpR[k] = i - 1;
        tmpC[k] = j - 1;
        tmpV[k] = v;
    }
    fclose(f);

    std::vector<int>    rows, cols;
    std::vector<double> vals;
    rows.reserve(nnzReported * (doMirror ? 2 : 1));
    cols.reserve(nnzReported * (doMirror ? 2 : 1));
    vals.reserve(nnzReported * (doMirror ? 2 : 1));

    for (int k = 0; k < nnzReported; ++k) {
        rows.push_back(tmpR[k]);
        cols.push_back(tmpC[k]);
        vals.push_back(tmpV[k]);

        if (doMirror && tmpR[k] != tmpC[k]) {
            double vm = isSkew ? -tmpV[k] : tmpV[k];
            rows.push_back(tmpC[k]);
            cols.push_back(tmpR[k]);
            vals.push_back(vm);
        }
    }

    cooRow = std::move(rows);
    cooCol = std::move(cols);
    cooVal = std::move(vals);
    nnz    = static_cast<int>(cooRow.size());
    return true;
}

static bool readTileFile(const std::string& filename, std::vector<int>& tileNum)
{
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: cannot open tile file: " << filename << "\n";
        return false;
    }

    int value;
    while (file >> value) {
        tileNum.push_back(value);
    }
    file.close();
    return true;
}

static bool readVectorFile(const std::string& filename,
                           const std::vector<double>& x,
                           std::vector<double>& x_new)
{
    x_new.resize(x.size());
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: cannot open vector file: " << filename << "\n";
        return false;
    }

    double value;
    int i = 0;
    while (file >> value) {
        x_new[i] = x[static_cast<int>(value)];
        i++;
    }
    file.close();
    return true;
}


static void convertCOOtoCSR(int m, int n, int nnz,
                             const std::vector<int>&    cooR,
                             const std::vector<int>&    cooC,
                             const std::vector<double>& cooV,
                             std::vector<int>&    rowPtr,
                             std::vector<int>&    colIdx,
                             std::vector<double>& vals)
{
    rowPtr.assign(m + 1, 0);
    for (int k = 0; k < nnz; ++k) rowPtr[cooR[k] + 1]++;
    for (int i = 1; i <= m; ++i) rowPtr[i] += rowPtr[i - 1];

    colIdx.resize(nnz);
    vals.resize(nnz);
    std::vector<int> next(rowPtr);
    for (int k = 0; k < nnz; ++k) {
        int r = cooR[k];
        int d = next[r]++;
        colIdx[d] = cooC[k];
        vals[d]   = cooV[k];
    }
}

__device__ __forceinline__ double loadF64_cs(const double* addr)
{
    double r;
    asm volatile("ld.global.cs.f64 %0, [%1];" : "=d"(r) : "l"(addr));
    return r;
}

__device__ __forceinline__ double loadF64_ca(const double* addr)
{
    double r;
    asm volatile("ld.global.ca.f64 %0, [%1];" : "=d"(r) : "l"(addr));
    return r;
}

__device__ __forceinline__ int loadI32_cs(const int* addr)
{
    int r;
    asm volatile("ld.global.cs.s32 %0, [%1];" : "=r"(r) : "l"(addr));
    return r;
}

__device__ __inline__ int warpMaxDuplicateFrequency(int row_id)
{
    const unsigned mask = __activemask();

    int freq = 0;
    for (int i = 0; i < TILE_WIDTH; ++i)
        freq += (row_id == __shfl_sync(mask, row_id, i));

    const unsigned groupMask = __match_any_sync(mask, row_id);
    const int leader = __ffs(groupMask) - 1;
    freq = ((threadIdx.x & 31) == leader && freq > 1) ? freq : 0;

    for (int off = 16; off > 0; off >>= 1)
        freq += __shfl_down_sync(mask, freq, off);
    return __shfl_sync(mask, freq, 0);
}


__global__ void accSpmvPreprocessKernel(
    const int* __restrict__ rowInd,
    const int* __restrict__ tileNum,
    int                  numTiles,
    const int* __restrict__ tilePtr,
    int*                 bitmask,
    int*                 format, 
    int*                 count) 
{
    const int tid     = blockIdx.x * blockDim.x + threadIdx.x;
    const int tileId  = tid >> 5;
    const int laneId  = threadIdx.x & 31;

    if (tileId >= numTiles) return;

    const int tileLen = tileNum[tileId];
    if (laneId < tileLen) {
        const int start   = tilePtr[tileId];
        const int idx     = start + laneId;
        const int rowIdx  = rowInd[idx];

        const unsigned mask   = __match_any_sync(__activemask(), static_cast<unsigned long long>(rowIdx));
        const int      leader = __ffs(mask) - 1;
        int grpCount = (laneId == leader) ? __popc(mask) : 0;
        grpCount = __shfl_sync(mask, grpCount, leader);

        bitmask[idx] = mask;
        count[idx]   = grpCount;

        const int maxFreq = warpMaxDuplicateFrequency(rowIdx);
        if (laneId == 0) {
            if (maxFreq > 20)
                format[tileId] = (grpCount == tileLen) ? 2 : 1;
            else
                format[tileId] = 0;
        }
    }
    __syncwarp();
}

__global__ void accSpmvKernel(
    const int*    __restrict__ tileNum,
    int                      numTiles,
    const int*    __restrict__ tilePtr,
    const int*    __restrict__ format,
    int                      numRows,
    double                    alpha,
    const int*    __restrict__ rowInd,
    const int*    __restrict__ tileColIdx,
    const double* __restrict__ values,
    const double* __restrict__ x,
    double*                   y,
    const int*    __restrict__ bitmask,
    const int*    __restrict__ count)
{
    const int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const int laneId = threadIdx.x & 31;
    const int tileId = tid >> 5;
    if (tileId >= numTiles) return;

    const int fmt       = loadI32_cs(format    + tileId);
    const int tileLen   = loadI32_cs(tileNum   + tileId);
    const int start     = loadI32_cs(tilePtr   + tileId);
    const int colBase   = loadI32_cs(tileColIdx + tileId);

    switch (fmt) {

    case 0: {
        if (laneId >= tileLen) break;
        const int    idx    = start + laneId;
        const int    row    = loadI32_cs(rowInd + idx);
        const double xVal   = loadF64_ca(x + colBase + laneId);
        const double matVal = loadF64_cs(values + idx);
        atomicAdd(&y[row], matVal * xVal);
    } break;

    case 1: {
        if (laneId >= tileLen) break;
        const int    idx     = start + laneId;
        const int    row     = loadI32_cs(rowInd  + idx);
        const int    mask    = loadI32_cs(bitmask + idx);
        const int    leader  = __ffs(mask) - 1;
        const double xVal    = loadF64_ca(x + colBase + laneId);
        const double matVal  = loadF64_cs(values + idx);
        double       val     = matVal * xVal;

        unsigned tail = static_cast<unsigned>(mask) >> (laneId + 1);
        int offsets[5];
        int nOff = 0;
        for (int bit = 1; bit < 17 && nOff < 5; ++bit) {
            if (bit == 1 || bit == 2 || bit == 4 || bit == 8 || bit == 16) {
                offsets[nOff++] = __ffs(tail);
            }
            tail &= (tail - 1);
        }

        for (int n = 4; n >= 0; --n) {
            double tmp = __shfl_down_sync(0xFFFFFFFF, val, offsets[n]);
            if (offsets[n] != 0 && laneId + offsets[n] < TILE_WIDTH)
                val += tmp;
        }

        if (laneId == leader)
            atomicAdd(&y[row], val);
    } break;

    case 2: {
        if (laneId >= tileLen) break;
        const int    idx    = start + laneId;
        const double xVal   = loadF64_ca(x + colBase + laneId);
        const double matVal = loadF64_cs(values + idx);
        const int    row    = loadI32_cs(rowInd + idx);
        double       val    = matVal * xVal;

        for (int off = 16; off > 0; off >>= 1) {
            double tmp = __shfl_down_sync(0xFFFFFFFF, val, off);
            if (laneId + off < tileLen) val += tmp;
        }

        if (laneId == 0)
            atomicAdd(&y[row], val);
    } break;
    }
}

static void runAccSpmv(int m, int n, int nnz,
                       const std::vector<int>&    cooR,
                       const std::vector<int>&    cooC,
                       const std::vector<double>& cooV,
                       const std::string& tileFile,
                       const std::string& vectorFile)
{
    std::vector<int> h_tileNum;
    if (!readTileFile(tileFile, h_tileNum)) {
        std::cerr << "Error: failed to read tile file\n";
        return;
    }

    const int numTiles = static_cast<int>(h_tileNum.size());
    if (numTiles == 0) {
        std::cerr << "Error: tile file is empty\n";
        return;
    }

    std::vector<int> h_tilePtr(numTiles + 1, 0);
    for (int i = 0; i < numTiles; ++i)
        h_tilePtr[i + 1] = h_tilePtr[i] + h_tileNum[i];

    const int totalNNZ = h_tilePtr[numTiles];
    if (totalNNZ != nnz) {
        std::cerr << "Error: tile total (" << totalNNZ << ") != matrix nnz (" << nnz << ")\n";
        return;
    }

    std::vector<int> h_tileCol(numTiles);
    for (int i = 0; i < numTiles; ++i)
        h_tileCol[i] = cooC[h_tilePtr[i]];

    std::vector<double> x(n);
    for (int i = 0; i < n; ++i) x[i] = static_cast<double>(i) + 1.0;

    if (!vectorFile.empty()) {
        std::vector<double> x_perm;
        if (!readVectorFile(vectorFile, x, x_perm)) {
            std::cerr << "Error: failed to read vector file\n";
            return;
        }
        x = std::move(x_perm);
    }

    int    *dRowInd, *dTileCol, *dBitmask, *dTileNum, *dTilePtr, *dFormat, *dCount;
    double *dValues, *dX, *dY;
    std::vector<int> initBitmask(totalNNZ, 1);

    CUDA_CHECK(cudaMalloc(&dRowInd,  sizeof(int)    * totalNNZ));
    CUDA_CHECK(cudaMalloc(&dTileCol, sizeof(int)    * numTiles));
    CUDA_CHECK(cudaMalloc(&dValues,  sizeof(double) * totalNNZ));
    CUDA_CHECK(cudaMalloc(&dX,       sizeof(double) * n));
    CUDA_CHECK(cudaMalloc(&dY,       sizeof(double) * m));
    CUDA_CHECK(cudaMalloc(&dBitmask, sizeof(int)    * totalNNZ));
    CUDA_CHECK(cudaMalloc(&dTileNum, sizeof(int)    * numTiles));
    CUDA_CHECK(cudaMalloc(&dTilePtr, sizeof(int)    * (numTiles + 1)));
    CUDA_CHECK(cudaMalloc(&dFormat,  sizeof(int)    * numTiles));
    CUDA_CHECK(cudaMalloc(&dCount,   sizeof(int)    * totalNNZ));

    CUDA_CHECK(cudaMemcpy(dRowInd,  cooR.data(),          sizeof(int) * totalNNZ,          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dTileCol, h_tileCol.data(),     sizeof(int) * numTiles,          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dValues,  cooV.data(),         sizeof(double) * totalNNZ,       cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dX,       x.data(),             sizeof(double) * n,              cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dBitmask, initBitmask.data(),   sizeof(int) * totalNNZ,          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dTileNum, h_tileNum.data(),     sizeof(int) * numTiles,          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dTilePtr, h_tilePtr.data(),     sizeof(int) * (numTiles + 1),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dY,      0, sizeof(double) * m));
    CUDA_CHECK(cudaMemset(dFormat, 0, sizeof(int) * numTiles));
    CUDA_CHECK(cudaMemset(dCount,  0, sizeof(int) * totalNNZ));

    const int tpb       = 256;
    const int numBlocks = (numTiles + tpb / TILE_WIDTH - 1) / (tpb / TILE_WIDTH);

    accSpmvPreprocessKernel<<<numBlocks, tpb>>>(
        dRowInd, dTileNum, numTiles, dTilePtr, dBitmask, dFormat, dCount);
    CUDA_CHECK(cudaDeviceSynchronize());

    accSpmvKernel<<<numBlocks, tpb>>>(
        dTileNum, numTiles, dTilePtr, dFormat, m, 1.0,
        dRowInd, dTileCol, dValues, dX, dY, dBitmask, dCount);
    CUDA_CHECK(cudaDeviceSynchronize());

    for (int i = 0; i < WARMUP_ITERS; ++i) {
        CUDA_CHECK(cudaMemset(dY, 0, sizeof(double) * m));
        accSpmvKernel<<<numBlocks, tpb>>>(
            dTileNum, numTiles, dTilePtr, dFormat, m, 1.0,
            dRowInd, dTileCol, dValues, dX, dY, dBitmask, dCount);
    }
    CUDA_CHECK(cudaMemset(dY, 0, sizeof(double) * m));
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t evStart, evStop;
    CUDA_CHECK(cudaEventCreate(&evStart));
    CUDA_CHECK(cudaEventCreate(&evStop));
    CUDA_CHECK(cudaEventRecord(evStart));

    for (int i = 0; i < TIMED_ITERS; ++i) {
        accSpmvKernel<<<numBlocks, tpb>>>(
            dTileNum, numTiles, dTilePtr, dFormat, m, 1.0,
            dRowInd, dTileCol, dValues, dX, dY, dBitmask, dCount);
    }

    CUDA_CHECK(cudaEventRecord(evStop));
    CUDA_CHECK(cudaEventSynchronize(evStop));

    float elapsedMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsedMs, evStart, evStop));

    std::vector<double> yHost(m);
    CUDA_CHECK(cudaMemcpy(yHost.data(), dY, sizeof(double) * m, cudaMemcpyDeviceToHost));

    std::cout << "elapsed=" << elapsedMs / 1000.0 << std::endl;

    // --- 7. Cleanup ---
    CUDA_CHECK(cudaFree(dRowInd));  CUDA_CHECK(cudaFree(dTileCol));
    CUDA_CHECK(cudaFree(dValues));  CUDA_CHECK(cudaFree(dX));
    CUDA_CHECK(cudaFree(dY));       CUDA_CHECK(cudaFree(dBitmask));
    CUDA_CHECK(cudaFree(dTileNum)); CUDA_CHECK(cudaFree(dTilePtr));
    CUDA_CHECK(cudaFree(dFormat));  CUDA_CHECK(cudaFree(dCount));
    CUDA_CHECK(cudaEventDestroy(evStart));
    CUDA_CHECK(cudaEventDestroy(evStop));
}

static void runCsr5(int m, int n, int nnz,
                    const std::vector<int>&    cooR,
                    const std::vector<int>&    cooC,
                    const std::vector<double>& cooV)
{
    std::vector<int>    rowPtr, colIdx;
    std::vector<double> csrVals;
    convertCOOtoCSR(m, n, nnz, cooR, cooC, cooV, rowPtr, colIdx, csrVals);

    int    *dRowPtr, *dColIdx;
    double *dVals, *dX, *dY;

    CUDA_CHECK(cudaMalloc(&dRowPtr, sizeof(int)    * (m + 1)));
    CUDA_CHECK(cudaMalloc(&dColIdx, sizeof(int)    * nnz));
    CUDA_CHECK(cudaMalloc(&dVals,   sizeof(double) * nnz));
    CUDA_CHECK(cudaMalloc(&dX,      sizeof(double) * n));
    CUDA_CHECK(cudaMalloc(&dY,      sizeof(double) * m));

    CUDA_CHECK(cudaMemcpy(dRowPtr, rowPtr.data(), sizeof(int) * (m + 1), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dColIdx, colIdx.data(), sizeof(int) * nnz,     cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dVals,   csrVals.data(), sizeof(double) * nnz,  cudaMemcpyHostToDevice));

    std::vector<double> xHost(n);
    for (int i = 0; i < n; ++i) xHost[i] = static_cast<double>(i) + 1.0;
    CUDA_CHECK(cudaMemcpy(dX, xHost.data(), sizeof(double) * n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dY, 0, sizeof(double) * m));

    anonymouslibHandle<int, unsigned int, double> A(m, n);
    A.inputCSR(nnz, dRowPtr, dColIdx, dVals);
    A.setX(dX);
    A.setSigma(ANONYMOUSLIB_AUTO_TUNED_SIGMA);

    int err = A.asCSR5();
    if (err != ANONYMOUSLIB_SUCCESS) {
        std::cerr << "Error: CSR5 conversion failed (code " << err << ")\n";
        A.destroy();
        CUDA_CHECK(cudaFree(dRowPtr)); CUDA_CHECK(cudaFree(dColIdx));
        CUDA_CHECK(cudaFree(dVals));   CUDA_CHECK(cudaFree(dX));
        CUDA_CHECK(cudaFree(dY));
        return;
    }

    A.spmv(1.0, dY);
    CUDA_CHECK(cudaDeviceSynchronize());

    for (int i = 0; i < WARMUP_ITERS; ++i) {
        CUDA_CHECK(cudaMemset(dY, 0, sizeof(double) * m));
        A.spmv(1.0, dY);
    }
    CUDA_CHECK(cudaMemset(dY, 0, sizeof(double) * m));
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t evStart, evStop;
    CUDA_CHECK(cudaEventCreate(&evStart));
    CUDA_CHECK(cudaEventCreate(&evStop));
    CUDA_CHECK(cudaEventRecord(evStart));

    for (int i = 0; i < TIMED_ITERS; ++i) {
        CUDA_CHECK(cudaMemset(dY, 0, sizeof(double) * m));
        A.spmv(1.0, dY);
    }

    CUDA_CHECK(cudaEventRecord(evStop));
    CUDA_CHECK(cudaEventSynchronize(evStop));

    float elapsedMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsedMs, evStart, evStop));

    std::vector<double> yHost(m);
    CUDA_CHECK(cudaMemcpy(yHost.data(), dY, sizeof(double) * m, cudaMemcpyDeviceToHost));

    std::cout << "elapsed=" << elapsedMs / 1000.0 << std::endl;

    A.destroy();
    CUDA_CHECK(cudaFree(dRowPtr)); CUDA_CHECK(cudaFree(dColIdx));
    CUDA_CHECK(cudaFree(dVals));   CUDA_CHECK(cudaFree(dX));
    CUDA_CHECK(cudaFree(dY));
    CUDA_CHECK(cudaEventDestroy(evStart));
    CUDA_CHECK(cudaEventDestroy(evStop));
}

int main(int argc, char* argv[])
{
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <input.mtx> [tile-info.txt] [vector.txt]\n";
        std::cerr << "  Acc-SpMV (nnz <= 1,000,000): requires tile-info and vector files\n";
        std::cerr << "  CSR5 (nnz > 1,000,000): no extra files required\n";
        return 1;
    }

    int m, n, nnz;
    std::vector<int>    cooR, cooC;
    std::vector<double> cooV;
    if (!readMatrixMarket(argv[1], m, n, nnz, cooR, cooC, cooV)) {
        std::cerr << "Error: failed to read " << argv[1] << "\n";
        return 1;
    }
    if (nnz == 0) {
        std::cerr << "Error: matrix has no non-zero entries\n";
        return 1;
    }

    if (nnz <= ACC_SPMV_THRESHOLD) {
        if (argc < 4) {
            std::cerr << "Error: Acc-SpMV path (nnz=" << nnz << " <= 1,000,000) requires tile and vector files\n";
            std::cerr << "Usage: " << argv[0] << " <input.mtx> <tile-info.txt> <vector.txt>\n";
            return 1;
        }
        runAccSpmv(m, n, nnz, cooR, cooC, cooV, argv[2], argv[3]);
    } else {
        runCsr5(m, n, nnz, cooR, cooC, cooV);
    }

    return 0;
}
