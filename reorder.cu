#include <cuda_runtime.h>
#include <device_functions.h>   
#include <thrust/device_ptr.h>
#include <thrust/fill.h>
#include <cub/cub.cuh>
#include <vector>
#include <algorithm>
#include <numeric>
#include <chrono>
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <cstdint>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <tuple>
#include <iomanip>
#include <climits>
#include <sys/stat.h>

#include "mmio.h"


#define CUDA_CHECK(call) do {                                              \
  cudaError_t err = call;                                                  \
  if (err != cudaSuccess) {                                                \
    std::cerr << "CUDA error: " << cudaGetErrorString(err)                 \
              << " at " << __FILE__ << ":" << __LINE__ << std::endl;       \
    std::abort();                                                          \
  }                                                                        \
} while(0)


__global__
void buildBitmapKernel(
    const int* __restrict__ d_colPtr,
    const int* __restrict__ d_rowInd,
    uint32_t*  __restrict__ d_bitmap,
    size_t        m_words
) {
    int col = blockIdx.x;
    int start = d_colPtr[col], end = d_colPtr[col+1];
    size_t base = (size_t)col * (size_t)m_words;

    for (int idx = start + threadIdx.x; idx < end; idx += blockDim.x) {
        int row = d_rowInd[idx];
        int word = row >> 5;
        int bit  = row & 31;
        atomicOr(&d_bitmap[base + word], 1u << bit);
    }
}
__global__
void computeDistFromPivotKernel(
    const uint32_t* __restrict__ d_bitmap,
    const int*      __restrict__ d_groupNNZ,
    int*            __restrict__ d_curDist,
    int             pivot,
    int             k,
    size_t          m_words
) {
    size_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;
    size_t totalWords = (size_t)k * m_words;

    if (pivot < 0 || pivot >= k) return;

    size_t pivot_base = (size_t)pivot * m_words;
    int    nnz_piv    = d_groupNNZ[pivot];

    for (size_t j = tid; j < (size_t)k; j += stride) {
        if (j >= (size_t)k) break;
        size_t j_base = j * m_words;
        if (pivot_base + m_words > totalWords ||
            j_base     + m_words > totalWords) {
            d_curDist[j] = INT_MAX;
            continue;
        }
        if ((int)j == pivot) {
            d_curDist[j] = INT_MAX;
            continue;
        }
        int common = 0;
        for (size_t w = 0; w < m_words; ++w) {
            common += __popc(d_bitmap[pivot_base + w]
                          & d_bitmap[j_base     + w]);
        }
        d_curDist[j] = nnz_piv + d_groupNNZ[j] - 2 * common;
    }
}


__global__
void computeAllPairsKernel(
    const uint32_t* __restrict__ d_bitmap,
    const int*      __restrict__ d_groupNNZ,
    int*            __restrict__ d_dist,
    int             k,
    size_t             m_words
) {
    long long pairIdx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long totalPairs = (long long)k * (k - 1) / 2;
    if (pairIdx >= totalPairs) return;
    int rem = pairIdx;
    int i = 0;
    for (; i < k-1; ++i) {
        int rowCount = k - 1 - i;
        if (rem < rowCount) break;
        rem -= rowCount;
    }
    int j = i + 1 + rem;
    const uint32_t* bi = d_bitmap + (size_t)i * m_words;
    const uint32_t* bj = d_bitmap + (size_t)j * m_words;
    int common = 0;
    for (int w = 0; w < m_words; ++w) {
        common += __popc(bi[w] & bj[w]);
    }
    int nnzA = d_groupNNZ[i];
    int nnzB = d_groupNNZ[j];
    d_dist[pairIdx] = nnzA + nnzB - 2 * common;
}


__global__
void updateMinDistKernel(
    const int*    __restrict__ d_colPtr,
    const int*    __restrict__ d_rowInd,
    const int*    __restrict__ d_groupCols,
    int*          __restrict__ d_minDist,
    const char*   __restrict__ d_used,
    int           curPos,
    int           k
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= k || j == curPos || d_used[j]) return;

    int ci = d_groupCols[curPos];
    int cj = d_groupCols[j];

    int si = d_colPtr[ci], ei = d_colPtr[ci+1];
    int sj = d_colPtr[cj], ej = d_colPtr[cj+1];

    int pi = si, pj = sj, cnt = 0;
    while (pi < ei && pj < ej) {
        int ri = d_rowInd[pi], rj = d_rowInd[pj];
        if (ri == rj) { ++cnt; ++pi; ++pj; }
        else if (ri < rj) ++pi;
        else ++pj;
    }
    int dist = (ei - si) + (ej - sj) - 2 * cnt;
    atomicMin(&d_minDist[j], dist);
}


__global__
void initUsedAndOrder(char* d_used, int* d_orderIdx, int idx) {
    d_used[idx] = 1;
    d_orderIdx[0] = idx;
}


__global__
void updateUsedAndOrder(char* d_used, int* d_orderIdx, int idx, int t) {
    d_used[idx]           = 1;
    d_orderIdx[t] = idx;
}

void greedy_cpu(const int* h_dist, int k, std::vector<int>& order) {
    order.resize(k);
    std::vector<char> used(k, 0);
    order[0] = 0; used[0] = 1;
    for (int t = 1; t < k; ++t) {
        int best = -1, bestD = INT_MAX;
        int cur = order[t-1];
        for (int j = 0; j < k; ++j) {
            if (used[j]) continue;
            long long idx = (cur < j)
                ? (long long)cur * k - (long long)(cur * (cur+1))/2 + (j - cur - 1)
                : (long long)j   * k - (long long)(j   * (j+1))/2 + (cur - j - 1);
            int d = h_dist[idx];
            if (d < bestD) {
                bestD = d;
                best  = j;
            }
        }
        order[t] = best;
        used[best] = 1;
    }
}



bool readMatrixMarket(const std::string& filename,
                      int& m, int& n, int& nnz,
                      std::vector<int>& cooRow,
                      std::vector<int>& cooCol,
                      std::vector<double>& cooVal)
{

    FILE* f = fopen(filename.c_str(), "r");
    if (!f) return false;

    MM_typecode matcode;
    if (mm_read_banner(f, &matcode) != 0) {
        std::cerr << "Error: failed to parse Matrix Market banner\n";
        fclose(f);
        return false;
    }

    if (!mm_is_coordinate(matcode)) {
        std::cerr << "Error: only coordinate (sparse triplet) format is supported\n";
        fclose(f);
        return false;
    }


    bool isPattern = mm_is_pattern(matcode);
    bool isReal    = mm_is_real(matcode);
    bool isInteger = mm_is_integer(matcode);
    bool isComplex = mm_is_complex(matcode);


    bool isSymmetric   = mm_is_symmetric(matcode);
    bool isHermitian   = mm_is_hermitian(matcode);
    bool isSkew        = mm_is_skew(matcode);
    bool doMirror      = (isSymmetric || isHermitian || isSkew);


    int nnz0;
    if (mm_read_mtx_crd_size(f, &m, &n, &nnz0) != 0) {
        std::cerr << "Error: failed to read matrix dimensions\n";
        fclose(f);
        return false;
    }


    std::vector<int>  tmpRow(nnz0), tmpCol(nnz0);
    std::vector<double> tmpVal(nnz0);

    for (int k = 0; k < nnz0; ++k) {
        int i, j; 
        double v = 0.0;

        if (isReal) {
            if (fscanf(f, "%d %d %lg\n", &i, &j, &v) != 3) {
                std::cerr << "Error: malformed entry (real)\n"; fclose(f); return false;
            }
        }
        else if (isComplex) {
            double re, im;
            if (fscanf(f, "%d %d %lg %lg\n", &i, &j, &re, &im) != 4) {
                std::cerr << "Error: malformed entry (complex)\n"; fclose(f); return false;
            }
            v = re;  
        }
        else if (isInteger) {
            // integer: i j intvalue
            int iv;
            if (fscanf(f, "%d %d %d\n", &i, &j, &iv) != 3) {
                std::cerr << "Error: malformed entry (integer)\n"; fclose(f); return false;
            }
            v = static_cast<double>(iv);
        }
        else if (isPattern) {
            // pattern: i j
            if (fscanf(f, "%d %d\n", &i, &j) != 2) {
                std::cerr << "Error: malformed entry (pattern)\n"; fclose(f); return false;
            }
            v = 1.0;
        }
        else {
            std::cerr << "Error: unknown data type\n";
            fclose(f); 
            return false;
        }

        tmpRow[k] = i - 1;
        tmpCol[k] = j - 1;
        tmpVal[k] = v;
    }
    fclose(f);

    std::vector<int>  rows, cols;
    std::vector<double> vals;
    rows.reserve( nnz0 * (doMirror ? 2 : 1) );
    cols.reserve( nnz0 * (doMirror ? 2 : 1) );
    vals.reserve( nnz0 * (doMirror ? 2 : 1) );

    for (int k = 0; k < nnz0; ++k) {
        int r = tmpRow[k], c = tmpCol[k];
        double v = tmpVal[k];

        rows.push_back(r);
        cols.push_back(c);
        vals.push_back(v);

        if (doMirror && r != c) {
            double vm = v;
            if (isSkew) vm = -vm;

            rows.push_back(c);
            cols.push_back(r);
            vals.push_back(vm);
        }
    }

    cooRow = std::move(rows);
    cooCol = std::move(cols);
    cooVal = std::move(vals);
    nnz    = static_cast<int>(cooRow.size());

    return true;
}

void convertCOOtoCSC(int m,int n,int nnz,
                     const std::vector<int>& cooRow,
                     const std::vector<int>& cooCol,
                     const std::vector<double>& cooVal,
                     std::vector<int>& colPtr,
                     std::vector<int>& rowInd,
                     std::vector<double>& vals)
{
    colPtr.assign(n+1,0);
    for(int c:cooCol) colPtr[c+1]++;
    for(int i=1;i<=n;++i) colPtr[i]+=colPtr[i-1];
    rowInd.resize(nnz);
    vals .resize(nnz);
    std::vector<int> next=colPtr;
    for(int i=0;i<nnz;++i){
        int c=cooCol[i], d=next[c]++;
        rowInd[d]=cooRow[i];
        vals   [d]=cooVal[i];
    }
}

struct Entry { int row, col; double val; };

static void sort_matrix_by_dense_row_major(std::vector<Entry>& E){
    std::sort(E.begin(), E.end(),
        [](auto &a, auto &b){
            if (a.row != b.row) return a.row < b.row;
            return a.col < b.col;
        });
}

static std::vector<std::vector<Entry>> get_slice(const std::vector<Entry>& ent){
    std::vector<std::vector<Entry>> S;
    if (ent.empty()) return S;
    std::vector<Entry> cur{ ent[0] };
    for (size_t i = 1; i < ent.size(); ++i) {
        auto &e = ent[i], &p = ent[i-1];
        if (e.row == p.row && e.col == p.col+1 && cur.size() < 32) {
            cur.push_back(e);
        } else {
            S.push_back(cur);
            cur.clear();
            cur.push_back(e);
        }
    }
    S.push_back(cur);
    return S;
}

static std::vector<std::vector<Entry>>
hash_process_mostrow(const std::vector<std::vector<Entry>>& slices,
                     int max_len = 32)
{
    auto data = slices;
    std::sort(data.begin(), data.end(),
        [](auto &A, auto &B){
            int a0 = A.front().col, b0 = B.front().col;
            if (a0 != b0) return a0 < b0;
            return A.size() > B.size();
        });
    std::vector<std::vector<Entry>> warp_array;
    std::vector<int> rem_cap;
    std::vector<std::unordered_set<int>> warp_rows;
    std::unordered_map<int,std::unordered_set<int>> row2w, ends;
    for (auto &item : data) {
        int len = (int)item.size();
        int sc  = item.front().col, ec = item.back().col, pc = sc - 1;
        std::unordered_set<int> rows;
        for (auto &e : item) rows.insert(e.row);
        std::vector<int> feasible;
        auto eit = ends.find(pc);
        if (eit != ends.end()) {
            for (int cid : eit->second)
                if (rem_cap[cid] >= len)
                    feasible.push_back(cid);
        }
        int chosen = -1;
        if (!feasible.empty()) {
            std::unordered_map<int,int> overlap;
            for (int r : rows) {
                auto rit = row2w.find(r);
                if (rit == row2w.end()) continue;
                for (int cid : rit->second)
                    if (std::find(feasible.begin(), feasible.end(), cid) != feasible.end())
                        overlap[cid]++;
            }
            if (!overlap.empty()) {
                int bestCnt = -1, bestCid = -1;
                for (auto &kv : overlap) {
                    if (kv.second > bestCnt ||
                       (kv.second == bestCnt && (bestCid < 0 || kv.first < bestCid))) {
                        bestCnt = kv.second;
                        bestCid = kv.first;
                    }
                }
                chosen = bestCid;
            } else {
                chosen = *std::min_element(feasible.begin(), feasible.end());
            }
        }
        if (chosen >= 0) {
            auto &W = warp_array[chosen];
            W.insert(W.end(), item.begin(), item.end());
            rem_cap[chosen] -= len;
            for (int r : rows)
                if (warp_rows[chosen].insert(r).second)
                    row2w[r].insert(chosen);
            ends[pc].erase(chosen);
            if (ends[pc].empty()) ends.erase(pc);
            ends[ec].insert(chosen);
        } else {
            int cid = (int)warp_array.size();
            warp_array.push_back(item);
            rem_cap.push_back(max_len - len);
            warp_rows.emplace_back(rows);
            for (int r : rows) row2w[r].insert(cid);
            ends[ec].insert(cid);
        }
    }
    return warp_array;
}


int main(int argc, char* argv[]){
    printf("--------------- start ---------------\n");
    using Clock = std::chrono::steady_clock;
    auto t_start = Clock::now();

    if (argc < 2 || argc > 3) {
        std::cerr << "Usage: " << argv[0] << " input.mtx [output_dir]\n";
        std::cerr << "  input.mtx   : Matrix Market file path\n";
        std::cerr << "  output_dir  : output directory (default: current directory)\n";
        return 1;
    }
    std::string mtxFile = argv[1];
    std::string outDir  = (argc == 3) ? argv[2] : ".";


    struct stat st;
    if (stat(outDir.c_str(), &st) == 0) {
        if (!S_ISDIR(st.st_mode)) {
            std::cerr << "Error: output path '" << outDir << "' exists but is not a directory.\n";
            return 1;
        }
    } else {
        std::string cmd = "mkdir -p " + outDir;
        if (system(cmd.c_str()) != 0) {
            std::cerr << "Error: failed to create output directory '" << outDir << "'.\n";
            return 1;
        }
    }

    std::string matrixName = mtxFile;
    size_t lastSlash = matrixName.find_last_of('/');
    if (lastSlash != std::string::npos)
        matrixName = matrixName.substr(lastSlash + 1);
    if (matrixName.size() > 4 && matrixName.substr(matrixName.size() - 4) == ".mtx")
        matrixName = matrixName.substr(0, matrixName.size() - 4);

    std::string outSubDir = outDir + "/" + matrixName;
    {
        std::string cmd = "mkdir -p " + outSubDir;
        if (system(cmd.c_str()) != 0) {
            std::cerr << "Error: failed to create output directory '" << outSubDir << "'.\n";
            return 1;
        }
    }
    printf("--------------- read mtx ---------------\n");
    int m, n, nnz;
    std::vector<int> cooR, cooC;
    std::vector<double> cooV;
    if (!readMatrixMarket(mtxFile, m, n, nnz, cooR, cooC, cooV)) {
        std::cerr << "Failed to read " << mtxFile << "\n";
        return 1;
    }
    printf("--------------- coo->csc ---------------\n");
    std::vector<int>    h_colPtr, h_rowInd;
    std::vector<double> h_vals;
    convertCOOtoCSC(m, n, nnz, cooR, cooC, cooV,
                    h_colPtr, h_rowInd, h_vals);

    std::vector<int> h_colNNZ(n);
    for (int c = 0; c < n; ++c)
        h_colNNZ[c] = h_colPtr[c+1] - h_colPtr[c];

    CUDA_CHECK(cudaSetDevice(0));
    int *d_colPtr = nullptr, *d_rowInd = nullptr;
    size_t colPtrBytes = sizeof(int) * (n + 1);
    size_t rowIndBytes = sizeof(int) * h_rowInd.size();
    CUDA_CHECK(cudaMalloc(&d_colPtr, colPtrBytes));
    CUDA_CHECK(cudaMalloc(&d_rowInd, rowIndBytes));
    CUDA_CHECK(cudaMemcpy(d_colPtr, h_colPtr.data(),
                          colPtrBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rowInd, h_rowInd.data(),
                          rowIndBytes, cudaMemcpyHostToDevice));

    std::map<int, std::vector<int>> nnz2cols;
    for (int c = 0; c < n; ++c) {
        int cnt = h_colPtr[c+1] - h_colPtr[c];
        nnz2cols[cnt].push_back(c);
    }
    struct Group { std::vector<int> cols; int offset; };
    std::vector<Group> allGroups;
    allGroups.reserve(nnz2cols.size());
    int runningOffset = 0;
    for (auto &kv : nnz2cols) {
        Group g;
        g.cols   = std::move(kv.second);
        g.offset = runningOffset;
        runningOffset += (int)g.cols.size();
        allGroups.push_back(std::move(g));
    }

    const size_t SAFE_BYTES = 20ULL * 1024 * 1024 * 1024;

    std::vector<int> finalPerm(n, -1);
    for (size_t gi = 0; gi < allGroups.size(); ++gi) {
        const Group &g = allGroups[gi];
        int k = (int)g.cols.size();
        int off = g.offset;

        // std::cout << "[Group " << gi+1 << "/" << allGroups.size()
        //           << "] k=" << k << "\n";

        if (k <= 2) {
            for (int t = 0; t < k; ++t)
                finalPerm[off + t] = g.cols[t];
        } else {
            size_t m_words = ((size_t)m + 31) / 32;
            size_t bitmapBytes = (size_t)k * m_words * sizeof(uint32_t);
            long long pairs = (long long)k*(k-1)/2;
            size_t distBytes = (size_t)pairs * sizeof(int);
            // std::cout << "  bitmapBytes=" << (bitmapBytes >> 30) 
            //   << " GiB, distBytes=" << (distBytes >> 30) << " GiB\n";

            if (bitmapBytes + distBytes <= SAFE_BYTES) {
                std::vector<int> h_groupNNZ(k);
                for (int i = 0; i < k; ++i)
                    h_groupNNZ[i] = h_colNNZ[g.cols[i]];
                int *d_groupNNZ = nullptr;
                CUDA_CHECK(cudaMalloc(&d_groupNNZ, sizeof(int)*k));
                CUDA_CHECK(cudaMemcpy(d_groupNNZ, h_groupNNZ.data(),
                                      sizeof(int)*k, cudaMemcpyHostToDevice));

                uint32_t *d_bitmap = nullptr;
                CUDA_CHECK(cudaMalloc(&d_bitmap, bitmapBytes));
                CUDA_CHECK(cudaMemset(d_bitmap, 0, bitmapBytes));

                {
                    dim3 blocks(k), threads(256);
                    buildBitmapKernel<<<blocks, threads>>>(
                        d_colPtr, d_rowInd,
                        d_bitmap, m_words
                    );
                    CUDA_CHECK(cudaDeviceSynchronize());
                }

                int *d_dist = nullptr;
                CUDA_CHECK(cudaMalloc(&d_dist, distBytes));

                {
                    int threads = 256;
                    int blocks  = (pairs + threads - 1) / threads;
                    computeAllPairsKernel<<<blocks,threads>>>(
                        d_bitmap, d_groupNNZ,
                        d_dist, k, m_words
                    );
                    CUDA_CHECK(cudaDeviceSynchronize());
                }

                std::vector<int> h_dist(pairs);
                CUDA_CHECK(cudaMemcpy(
                  h_dist.data(), d_dist,
                  pairs * sizeof(int),
                  cudaMemcpyDeviceToHost
                ));
                std::vector<int> permIdx;
                greedy_cpu(h_dist.data(), k, permIdx);
                for (int t = 0; t < k; ++t)
                    finalPerm[off + t] = g.cols[ permIdx[t] ];

                CUDA_CHECK(cudaFree(d_groupNNZ));
                CUDA_CHECK(cudaFree(d_bitmap));
                CUDA_CHECK(cudaFree(d_dist));
            }
            else if (bitmapBytes <= SAFE_BYTES) {
                printf("use full bitmap + streaming curDist\n");

                uint32_t *d_bitmap = nullptr;
                CUDA_CHECK(cudaMalloc(&d_bitmap, bitmapBytes));
                CUDA_CHECK(cudaMemset(d_bitmap, 0, bitmapBytes));
                {
                    dim3 buildBlocks(k), buildThreads(256);
                    buildBitmapKernel<<<buildBlocks, buildThreads>>>(d_colPtr, d_rowInd, d_bitmap, m_words);
                    CUDA_CHECK(cudaDeviceSynchronize());
                }

                std::vector<int> h_groupNNZ(k);
                for (int i = 0; i < k; ++i) h_groupNNZ[i] = h_colNNZ[g.cols[i]];
                int *d_groupNNZ = nullptr;
                CUDA_CHECK(cudaMalloc(&d_groupNNZ, sizeof(int)*k));
                CUDA_CHECK(cudaMemcpy(d_groupNNZ, h_groupNNZ.data(), sizeof(int)*k, cudaMemcpyHostToDevice));

                int *d_curDist = nullptr;
                CUDA_CHECK(cudaMalloc(&d_curDist, (size_t)k * sizeof(int)));

                cub::KeyValuePair<int,int>* d_bestPair = nullptr;
                CUDA_CHECK(cudaMalloc(&d_bestPair, sizeof(cub::KeyValuePair<int,int>)));

                size_t tempStorageBytes = 0;
                cub::DeviceReduce::ArgMin(
                    /*d_temp_storage=*/ nullptr,
                    /*temp_storage_bytes=*/ tempStorageBytes,
                    /*d_in=*/           d_curDist,
                    /*d_out=*/          d_bestPair,
                    /*num_items=*/      k
                );
                void* d_tempStorage = nullptr;
                CUDA_CHECK(cudaMalloc(&d_tempStorage, tempStorageBytes));

                std::vector<char> h_used(k, 0);
                std::vector<int>  h_order(k);
                h_used[0]  = 1;
                h_order[0] = 0;

                const int threadsPerBlock = 256;
                const int blocksPerGrid   = (k + threadsPerBlock - 1) / threadsPerBlock;

                for (int t = 1; t < k; ++t) {
                //     std::cout << "[Group " << gi+1 << "/" << allGroups.size()
                //   << "] k=" << k << " t=" << t << "\n";
                    int pivot = h_order[t - 1];

                    computeDistFromPivotKernel<<<blocksPerGrid, threadsPerBlock>>>(
                        d_bitmap, d_groupNNZ, d_curDist,
                        pivot, k, m_words
                    );
                    CUDA_CHECK(cudaDeviceSynchronize());

                    const int INF = INT_MAX;
                    for (int j = 0; j < k; ++j) {
                        if (h_used[j]) {
                            CUDA_CHECK(cudaMemcpy(d_curDist + j, &INF, sizeof(int), cudaMemcpyHostToDevice));
                        }
                    }

                    cub::DeviceReduce::ArgMin(
                        d_tempStorage, tempStorageBytes,
                        d_curDist, d_bestPair, k
                    );
                    CUDA_CHECK(cudaDeviceSynchronize());

                    cub::KeyValuePair<int,int> h_best;
                    CUDA_CHECK(cudaMemcpy(&h_best, d_bestPair,
                                        sizeof(h_best), cudaMemcpyDeviceToHost));
                    int best = h_best.value;

                    h_order[t] = best;
                    h_used[best] = 1;
                }

                for (int t = 0; t < k; ++t) {
                    finalPerm[off + t] = g.cols[h_order[t]];
                }

                CUDA_CHECK(cudaFree(d_bitmap));
                CUDA_CHECK(cudaFree(d_groupNNZ));
                CUDA_CHECK(cudaFree(d_curDist));
                CUDA_CHECK(cudaFree(d_bestPair));
                CUDA_CHECK(cudaFree(d_tempStorage));
            }


            else {
                printf("use pivot update (all on GPU)\n");
                int *d_groupCols = nullptr, *d_minDist = nullptr;
                char *d_used     = nullptr;
                int  *d_orderIdx = nullptr;
                CUDA_CHECK(cudaMalloc(&d_groupCols, sizeof(int) * k));
                CUDA_CHECK(cudaMemcpy(d_groupCols, g.cols.data(),
                                    sizeof(int) * k, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMalloc(&d_minDist,  sizeof(int) * k));
                CUDA_CHECK(cudaMemset(d_minDist, 0x7f, sizeof(int) * k));
                CUDA_CHECK(cudaMalloc(&d_used,     sizeof(char) * k));
                CUDA_CHECK(cudaMemset(d_used, 0,    sizeof(char) * k));
                CUDA_CHECK(cudaMalloc(&d_orderIdx, sizeof(int) * k));

                initUsedAndOrder<<<1,1>>>(d_used, d_orderIdx, 0);
                CUDA_CHECK(cudaDeviceSynchronize());

                void*                        d_tempStorage   = nullptr;
                size_t                      tempStorageBytes = 0;
                cub::KeyValuePair<int,int>* d_bestPair      = nullptr;
                cub::DeviceReduce::ArgMin(
                /*d_temp_storage=*/ nullptr, 
                /*temp_storage_bytes=*/ tempStorageBytes,
                /*d_in=*/           d_minDist,
                /*d_out=*/          d_bestPair,
                /*num_items=*/      k
                );
                CUDA_CHECK(cudaMalloc(&d_tempStorage,   tempStorageBytes));
                CUDA_CHECK(cudaMalloc(&d_bestPair,      sizeof(*d_bestPair)));

                int threads = 256;
                int blocks  = (k + threads - 1) / threads;
                for (int t = 1; t < k; ++t) {
                //     std::cout << "[Group " << gi+1 << "/" << allGroups.size()
                //   << "] k=" << k << " t=" << t << "\n";
                    updateMinDistKernel<<<blocks,threads>>>(
                        d_colPtr, d_rowInd,
                        d_groupCols, d_minDist,
                        d_used, t-1, k
                    );
                    CUDA_CHECK(cudaDeviceSynchronize());

                    cub::DeviceReduce::ArgMin(
                    d_tempStorage, tempStorageBytes,
                    d_minDist, d_bestPair, k
                    );
                    CUDA_CHECK(cudaDeviceSynchronize());

                    cub::KeyValuePair<int,int> h_best;
                    CUDA_CHECK(cudaMemcpy(
                    &h_best, d_bestPair,
                    sizeof(h_best), cudaMemcpyDeviceToHost
                    ));
                    int best = h_best.value;

                    updateUsedAndOrder<<<1,1>>>(d_used, d_orderIdx, best, t);
                    CUDA_CHECK(cudaDeviceSynchronize());
                }

                std::vector<int> h_orderIdx(k);
                CUDA_CHECK(cudaMemcpy(
                h_orderIdx.data(), d_orderIdx,
                sizeof(int) * k, cudaMemcpyDeviceToHost
                ));
                for (int t = 0; t < k; ++t)
                    finalPerm[off + t] = g.cols[h_orderIdx[t]];

                CUDA_CHECK(cudaFree(d_groupCols));
                CUDA_CHECK(cudaFree(d_minDist));
                CUDA_CHECK(cudaFree(d_used));
                CUDA_CHECK(cudaFree(d_orderIdx));
                CUDA_CHECK(cudaFree(d_tempStorage));
                CUDA_CHECK(cudaFree(d_bestPair));
            }
        }
    }

    std::vector<int> newColPtr(n+1), newRowInd(nnz);
    std::vector<double> newVals(nnz);
    newColPtr[0] = 0;
    for (int c = 0; c < n; ++c) {
        int oc = finalPerm[c];
        int a = h_colPtr[oc], b = h_colPtr[oc+1];
        int cnt = b - a;
        newColPtr[c+1] = newColPtr[c] + cnt;
        for (int i = 0; i < cnt; ++i) {
            newRowInd[newColPtr[c] + i] = h_rowInd[a + i];
            newVals  [newColPtr[c] + i] = h_vals  [a + i];
        }
    }
    std::vector<Entry> entries; entries.reserve(nnz);
    for (int c = 0; c < n; ++c) {
        for (int idx = newColPtr[c]; idx < newColPtr[c+1]; ++idx) {
            entries.push_back({ newRowInd[idx], c, newVals[idx] });
        }
    }
    sort_matrix_by_dense_row_major(entries);
    auto slices = get_slice(entries);
    auto warps  = hash_process_mostrow(slices);

    std::string base = outSubDir + "/" + matrixName;
    std::ofstream fMat(base + ".mtx"),
                  fTile(base + "-tile-info.txt"),
                  fPerm(base + "-vector.txt");
    fMat << "%%MatrixMarket matrix coordinate real general\n"
         << m << " " << n << " " << nnz << "\n";
    for (auto &grp : warps) {
        fTile << grp.size() << "\n";
        for (auto &e : grp) {
            fMat << e.row+1 << " " << e.col+1 << " "
                 << std::setprecision(15) << e.val << "\n";
        }
    }
    for (int i = 0; i < n; ++i) fPerm << finalPerm[i] << "\n";

    CUDA_CHECK(cudaFree(d_colPtr));
    CUDA_CHECK(cudaFree(d_rowInd));

    auto t_end = Clock::now();
    double ms = std::chrono::duration<double,std::milli>(t_end - t_start).count();
    std::cout << "Time (w/o I/O): " << ms << " ms\n";

    return 0;
}
