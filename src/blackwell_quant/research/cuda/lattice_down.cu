// Standalone specialization of Nunchaku v1.0.2's NVFP4 activation quantizer.
// Both symbols consume the wheel's existing packed rank-down factor and produce
// the wheel's packed activation, FP8 scales, and native FP32 rank activation.
#include "gemm_base.cuh"

namespace nunchaku::kernels {
struct PixArtLatticeBF16 : GEMMConfig_W4A4_BF16 {};
}

#include "gemm_w4a4.cuh"

#include <climits>
#include <cstdint>

namespace {
using namespace nunchaku::kernels;
template<class Config>
using Quantizer = typename GEMM_W4A4<Config>::template quantize_w4a4_fuse_lora_kernel<false, true>;

using Plain = Quantizer<GEMMConfig_W4A4_BF16>;
using Lattice = Quantizer<PixArtLatticeBF16>;
static_assert(GEMMConfig_W4A4_BF16::BLOCK_N == 128 && GEMMConfig_W4A4_BF16::BLOCK_M == 256);
static_assert(Plain::SHMEM_SIZE == Lattice::SHMEM_SIZE && Plain::SHMEM_SIZE <= 48 * 1024);

template<class Config, class Func>
cudaError_t launch(Func kernel, const void *input, void *output, void *oscales,
                   const void *down, float *act, const void *smooth,
                   int m, int k, int padded_m, int padded_k, cudaStream_t stream) {
    using Gemm = GEMM_W4A4<Config>;
    using Q = Quantizer<Config>;
    typename Q::Arguments args{
        .input = static_cast<const typename Gemm::half_t *>(input),
        .smooth_factor = static_cast<const typename Gemm::packed_wscale_t *>(smooth),
        .output = static_cast<typename Gemm::packed_act_t *>(output),
        .oscales = static_cast<typename Q::oscales_t *>(oscales),
        .lora_wgt_down = static_cast<const typename Gemm::packed_fpsum_t *>(down),
        .lora_act = act, .lora_rank = 32,
        .M = padded_m, .N = padded_k, .actualM = m, .actualN = k, .alwaysfalse = false
    };
    dim3 grid(padded_m / Gemm::BLOCK_M, padded_k / Gemm::BLOCK_N);
    kernel<<<grid, Gemm::NUM_WARPS * Gemm::WARP_SIZE, Q::SHMEM_SIZE, stream>>>(args);
    return cudaGetLastError();
}

bool aligned(const void *ptr, uintptr_t alignment) {
    return ptr && reinterpret_cast<uintptr_t>(ptr) % alignment == 0;
}
}

// Distinct kernel symbols permit profiling and static inspection of both paths.
extern "C" __global__ void bw_rank32_plain(Plain::Arguments args) { Plain{}(args); }
extern "C" __global__ void bw_rank32_lattice(Lattice::Arguments args) { Lattice{}(args); }

extern "C" __attribute__((visibility("default")))
int bw_lattice_down(const void *input, void *output, void *oscales, const void *down,
                    float *act, const void *smooth, int m, int k, int padded_m,
                    int padded_k, int lattice_mode, cudaStream_t stream) {
    // The original input loader moves four BF16 values at a time. All internal
    // stride products in these pinned headers use int arithmetic.
    if (m <= 0 || k <= 0 || k % 4 || padded_m <= 0 || padded_k <= 0 ||
        padded_m % 256 || padded_k % 128 || padded_m < m || padded_m - m >= 256 ||
        padded_k < k || padded_k - k >= 128 || padded_k / 128 > 65535 ||
        int64_t(padded_m) * padded_k > INT_MAX || int64_t(padded_m) * 32 > INT_MAX ||
        !aligned(input, 8) || !aligned(output, 16) || !aligned(oscales, 4) ||
        !aligned(down, 16) || !aligned(act, 4) || (smooth && !aligned(smooth, 8)) ||
        (lattice_mode != 0 && lattice_mode != 1)) {
        return cudaErrorInvalidValue;
    }
    auto err = cudaMemsetAsync(act, 0, size_t(padded_m) * 32 * sizeof(float), stream);
    if (err != cudaSuccess) return err;
    if (lattice_mode)
        return launch<nunchaku::kernels::PixArtLatticeBF16>(bw_rank32_lattice, input, output, oscales,
               down, act, smooth, m, k, padded_m, padded_k, stream);
    return launch<nunchaku::kernels::GEMMConfig_W4A4_BF16>(bw_rank32_plain, input, output, oscales,
           down, act, smooth, m, k, padded_m, padded_k, stream);
}
