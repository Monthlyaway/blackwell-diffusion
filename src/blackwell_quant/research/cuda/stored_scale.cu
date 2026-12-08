// Two native activation encoders on the same SM120a layout and unmodified rank32 branch.
#include "gemm_base.cuh"

namespace nunchaku::kernels {
struct StoredScaleBF16 : GEMMConfig_W4A4_BF16 {};
}

// In a temporary build tree the quantizer header selects only StoredScaleBF16 at the two
// sites described in build_pixart_stored_scale.py. Both configs share the vanilla lora.cuh.
#include "gemm_w4a4.cuh"
#include <climits>
#include <cstdint>

namespace {
using namespace nunchaku::kernels;
template<class Config>
using Encoder = typename GEMM_W4A4<Config>::template quantize_w4a4_fuse_lora_kernel<false, true>;
using Control = Encoder<GEMMConfig_W4A4_BF16>;
using Recode = Encoder<StoredScaleBF16>;
static_assert(GEMMConfig_W4A4_BF16::BLOCK_N == 128 && GEMMConfig_W4A4_BF16::BLOCK_M == 256);
static_assert(Control::SHMEM_SIZE == Recode::SHMEM_SIZE && Recode::SHMEM_SIZE <= 48 * 1024);
}

extern "C" __global__ void bw_scale_control(Control::Arguments args) { Control{}(args); }
extern "C" __global__ void bw_scale_recode(Recode::Arguments args) { Recode{}(args); }

namespace {
template<class Config>
typename Encoder<Config>::Arguments arguments(const void *x, void *q, void *scales,
             const void *down, float *rank, const void *smooth, int m, int k, int pm, int pk) {
    using G = GEMM_W4A4<Config>;
    return {.input=static_cast<const typename G::half_t *>(x),
            .smooth_factor=static_cast<const typename G::packed_wscale_t *>(smooth),
            .output=static_cast<typename G::packed_act_t *>(q),
            .oscales=static_cast<typename Encoder<Config>::oscales_t *>(scales),
            .lora_wgt_down=static_cast<const typename G::packed_fpsum_t *>(down),
            .lora_act=rank, .lora_rank=32, .M=pm, .N=pk, .actualM=m, .actualN=k, .alwaysfalse=false};
}
bool aligned(const void *ptr, uintptr_t alignment) {
    return ptr && reinterpret_cast<uintptr_t>(ptr) % alignment == 0;
}
}

extern "C" __attribute__((visibility("default")))
int bw_stored_scale(const void *x, void *q, void *scales, const void *down, float *rank,
                    const void *smooth, int m, int k, int pm, int pk, int recode, cudaStream_t stream) {
    using namespace nunchaku::kernels;
    if (m<=0 || k<=0 || k%4 || pm<=0 || pk<=0 || pm%256 || pk%128 ||
        pm<m || pm-m>=256 || pk<k || pk-k>=128 || pk/128>65535 ||
        int64_t(pm)*pk>INT_MAX || int64_t(pm)*32>INT_MAX || (recode!=0 && recode!=1) ||
        !aligned(x,8) || !aligned(q,16) || !aligned(scales,4) || !aligned(down,16) ||
        !aligned(rank,4) || (smooth && !aligned(smooth,8))) return cudaErrorInvalidValue;
    const auto status=cudaMemsetAsync(rank,0,size_t(pm)*32*sizeof(float),stream);
    if (status!=cudaSuccess) return status;
    const dim3 grid(pm/256,pk/128);
    constexpr int threads=GEMMConfig_W4A4_BF16::NUM_WARPS * GEMMConfig_W4A4_BF16::WARP_SIZE;
    if (recode) {
        bw_scale_recode<<<grid,threads,Recode::SHMEM_SIZE,stream>>>(
            arguments<StoredScaleBF16>(x,q,scales,down,rank,smooth,m,k,pm,pk));
    } else {
        bw_scale_control<<<grid,threads,Control::SHMEM_SIZE,stream>>>(
            arguments<GEMMConfig_W4A4_BF16>(x,q,scales,down,rank,smooth,m,k,pm,pk));
    }
    return cudaGetLastError();
}
