// tests/models/qwen4exp/kernels/hc_fused_parity.cpp - hc_fused_read against the kernels it replaces (fused_gr_read_multi on the 8-bit
// copies, then the MMVF router GEMV and the native top-10), with real geometry and random inputs.  The fused read
// has its own reduction order and fast exponentials, so against those kernels each output must agree within
// kRelTol of its largest value and pick the same experts; against itself it must be bitwise: repeated launches,
// every window width, reversed token order and overlapped launches (--stress).  A read that counts its progress
// against one that does not, its q8_1 rows against a CPU quantizer.  Then the time of both with the weights hot in L2
// and cold (L2 overwritten before every read).
//
//     build/hc_fused_parity [iters] [T min] [T max] [--tol] [--check-only] [--stress N]
//
// --tol prints every case's differences against the plain kernels, not only the failing ones.
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <array>
#include <chrono>
#include <string>
#include <vector>

namespace K = basalt::kernels;


// the fused read's largest deviation from the plain kernels, relative to the output's largest value
constexpr double kRelTol = 2e-6;

static uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    // hc_fused_parity [ITERS [T_LO [T_HI]]] [--tol] [--stamp-reps N] [--block T:K,...]
    std::vector<std::string> pos;
    bool tol = false;
    int stamp_reps = 1;
    bool check_only = false;   // --check-only: stop after the output checks (for the sanitizers)
    int rot = 0, rotpad = 0, stress = 0;   // --rot N: the timing and stamp runs cycle through N weight sets (every read starts with its matrices out of L2)
    std::string block_list = "2:4,2:100,2:165,6:4,6:100,8:169";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--a3b") basalt::models::qwen4exp::active_shape_index_ref() = basalt::models::qwen4exp::kA3bShape;
        else if (a == "--tol") tol = true;
        else if (a == "--stamp-reps" && i + 1 < argc) stamp_reps = std::max(1, std::atoi(argv[++i]));
        else if (a == "--rot" && i + 1 < argc) rot = std::max(0, std::atoi(argv[++i]));
        else if (a == "--rotpad" && i + 1 < argc) rotpad = std::atoi(argv[++i]);
        else if (a == "--stress" && i + 1 < argc) stress = std::atoi(argv[++i]);
        else if (a == "--check-only") check_only = true;
        else if (a == "--block" && i + 1 < argc) block_list = argv[++i];
        else pos.push_back(a);
    }
    const int iters = pos.size() > 0 ? std::atoi(pos[0].c_str()) : 200;
    const int t_lo = pos.size() > 1 ? std::atoi(pos[1].c_str()) : 1, t_hi = pos.size() > 2 ? std::atoi(pos[2].c_str()) : 8;
    if (!K::hc_fused_supported()) {
        std::printf("hc_fused_parity: the fused read does not run on this device\n");
        return 1;
    }
    K::fused_gr_check();
    const auto& shape = basalt::models::qwen4exp::active_shape();
    const bool a3b = shape == basalt::models::qwen4exp::kA3b;
    const int N = shape.embd, HC = 4, D = N * HC, LR = shape.lr, NE = a3b ? 256 : 512, KT = a3b ? 8 : 10, TM = 64;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto fill = [&](std::vector<float>& v, float sc) { for (auto& x : v) x = sc * nd(rng); };
    std::vector<float> R((size_t) TM * D), bo((size_t) TM * N), inj((size_t) TM * HC), wn(D);
    fill(R, 1.0f); fill(bo, 0.5f); fill(inj, 1.0f); fill(wn, 0.3f);
    for (auto& x : wn) x += 1.0f;
    std::vector<uint16_t> wd((size_t) LR * D), wu((size_t) D * LR), wi((size_t) HC * D), wr((size_t) NE * N);
    for (auto& x : wd) x = bf16(0.02f * nd(rng));
    for (auto& x : wu) x = bf16(0.05f * nd(rng));
    for (auto& x : wi) x = bf16(0.02f * nd(rng));
    for (auto& x : wr) x = bf16(0.05f * nd(rng));
    // a few exact ties in the router rows: two experts with the same weights
    std::memcpy(wr.data() + (size_t) 77 * N, wr.data() + (size_t) (a3b ? 200 : 300) * N, (size_t) N * 2);

    struct Out {
        float *R, *xn, *lo, *rs, *io, *mix, *logits, *w;
        int32_t* ids;
    };
    auto alloc_out = [&](Out& o) {
        cudaMalloc((void**) &o.R, (size_t) TM * D * 4);
        cudaMalloc((void**) &o.xn, (size_t) TM * D * 4);
        cudaMalloc((void**) &o.lo, (size_t) TM * LR * 4);
        cudaMalloc((void**) &o.rs, (size_t) TM * HC * 4);
        cudaMalloc((void**) &o.io, (size_t) TM * HC * 4);
        cudaMalloc((void**) &o.mix, (size_t) TM * N * 4);
        cudaMalloc((void**) &o.logits, (size_t) TM * NE * 4);
        cudaMalloc((void**) &o.w, (size_t) TM * KT * 4);
        cudaMalloc((void**) &o.ids, (size_t) TM * KT * 4);
    };
    Out o[2];
    alloc_out(o[0]);
    alloc_out(o[1]);
    float *dbo, *dinj, *dwn;
    uint16_t *dwd, *dwu, *dwi, *dwr;
    cudaMalloc((void**) &dbo, bo.size() * 4);
    cudaMalloc((void**) &dinj, inj.size() * 4);
    cudaMalloc((void**) &dwn, wn.size() * 4);
    cudaMalloc((void**) &dwd, wd.size() * 2);
    cudaMalloc((void**) &dwu, wu.size() * 2);
    cudaMalloc((void**) &dwi, wi.size() * 2);
    cudaMalloc((void**) &dwr, wr.size() * 2);
    cudaMemcpy(dbo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dinj, inj.data(), inj.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwn, wn.data(), wn.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwd, wd.data(), wd.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwu, wu.data(), wu.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwi, wi.data(), wi.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwr, wr.data(), wr.size() * 2, cudaMemcpyHostToDevice);
    const bool q8 = K::hc8_enabled();
    if (q8) {
        K::hc8_prepare(dwd, LR, D);
        K::hc8_prepare(dwu, D, LR);
        K::hc8_prepare(dwi, HC, D);
    }
    const size_t evict_bytes = (size_t) 192 << 20;
    void* devict = nullptr;
    if (cudaMalloc(&devict, evict_bytes) != cudaSuccess) {
        std::printf("hc_fused_parity: no room for the L2 eviction buffer\n");
        return 1;
    }
    float* dRbak = nullptr;   // R and bo rewritten after the eviction: in the decode they come from the previous kernel
    cudaMalloc((void**) &dRbak, R.size() * 4);
    cudaMemcpy(dRbak, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
    cudaStream_t s;
    cudaStreamCreate(&s);
    // w_norm too: the previous read prefetches it (HcFusedArgs::pf) in the decode
    float* dwnbak = nullptr;
    cudaMalloc((void**) &dwnbak, wn.size() * 4);
    cudaMemcpy(dwnbak, wn.data(), wn.size() * 4, cudaMemcpyHostToDevice);
    auto evict = [&](int f, int i) {
        cudaMemsetAsync(devict, i & 0xff, evict_bytes, s);
        cudaMemcpyAsync(o[f].R, dRbak, R.size() * 4, cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(dbo, dRbak, bo.size() * 4, cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(dwn, dwnbak, wn.size() * 4, cudaMemcpyDeviceToDevice, s);
    };
    struct WSet {
        uint16_t *wd, *wu, *wi, *wr;
    };
    std::vector<WSet> ws;
    int wcur = -1;   // >= 0: f = 1 reads this weight set
    for (int i = 0; i < rot; ++i) {
        WSet w{};
        if (rotpad > 0) {   // address space between the sets: every read starts on pages its predecessors did not touch
            void* pad = nullptr;
            cudaMalloc(&pad, (size_t) rotpad << 20);
        }
        cudaMalloc((void**) &w.wd, wd.size() * 2);
        cudaMalloc((void**) &w.wu, wu.size() * 2);
        cudaMalloc((void**) &w.wi, wi.size() * 2);
        cudaMalloc((void**) &w.wr, wr.size() * 2);
        cudaMemcpy(w.wd, wd.data(), wd.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(w.wu, wu.data(), wu.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(w.wi, wi.data(), wi.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(w.wr, wr.data(), wr.size() * 2, cudaMemcpyHostToDevice);
        if (q8) {
            K::hc8_prepare(w.wd, LR, D);
            K::hc8_prepare(w.wu, D, LR);
            K::hc8_prepare(w.wi, HC, D);
        }
        ws.push_back(w);
    }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    // f = 0: the reference kernels; f = 1: the fused read
    auto run = [&](int f, int T, bool apply, bool inject, bool router) {
        Out& x = o[f];

        K::PdlScope ps(true);
        if (f == 0) {
            K::FusedGrArgs a[TM];
            for (int t = 0; t < T; ++t) {
                a[t].R = x.R + (size_t) t * D; a[t].R_out = x.R + (size_t) t * D; a[t].apply = apply;
                a[t].bo_prev = dbo + (size_t) t * N; a[t].inj_prev = dinj + (size_t) t * HC;
                a[t].w_norm = dwn; a[t].w_down = dwd; a[t].w_up = dwu; a[t].w_inject = inject ? dwi : nullptr;
                a[t].lo = x.lo + (size_t) t * LR; a[t].rs = x.rs + (size_t) t * HC;
                a[t].inject_out = x.io + (size_t) t * HC; a[t].mixed = x.mix + (size_t) t * N;
            }
            K::fused_gr_read_multi(a, T, x.xn, s);
            if (router) {
                K::bf16_gemv_fp32_mmvf_multi(x.mix, N, dwr, x.logits, NE, N, NE, T, s);
                K::native_router_multi(x.logits, x.ids, x.w, T, NE, KT, s);
            }
        } else {
            K::HcFusedArgs a;
            const WSet w = wcur >= 0 ? ws[wcur] : WSet{dwd, dwu, dwi, dwr};
            a.T = T; a.n_embd = N; a.R = x.R; a.R_out = x.R; a.apply = apply; a.bo_prev = dbo; a.inj_prev = dinj;
            a.w_norm = dwn; a.w_down = w.wd; a.w_up = w.wu; a.w_inject = inject ? w.wi : nullptr;
            a.lo = x.lo; a.rs = x.rs; a.inject_out = x.io; a.mixed = x.mix; a.xn = x.xn;
            if (router) { a.w_router = w.wr; a.logits = x.logits; a.ids = x.ids; a.weights = x.w; }
            K::hc_fused_read(a, s);
        }
    };
    auto reset = [&](int f) {
        Out& x = o[f];
        cudaMemcpy(x.R, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
        cudaMemset(x.lo, 0xff, (size_t) TM * LR * 4);
        cudaMemset(x.rs, 0xff, (size_t) TM * HC * 4);
        cudaMemset(x.io, 0xff, (size_t) TM * HC * 4);
        cudaMemset(x.mix, 0xff, (size_t) TM * N * 4);
        cudaMemset(x.logits, 0xff, (size_t) TM * NE * 4);
        cudaMemset(x.w, 0xff, (size_t) TM * KT * 4);
        cudaMemset(x.ids, 0xff, (size_t) TM * KT * 4);
    };
    auto fetch = [&](int f, int T) {
        Out& x = o[f];
        std::vector<float> v((size_t) T * (D + LR + HC + HC + N + NE + KT + KT));
        float* p = v.data();
        cudaMemcpy(p, x.R, (size_t) T * D * 4, cudaMemcpyDeviceToHost); p += (size_t) T * D;
        cudaMemcpy(p, x.lo, (size_t) T * LR * 4, cudaMemcpyDeviceToHost); p += (size_t) T * LR;
        cudaMemcpy(p, x.rs, (size_t) T * HC * 4, cudaMemcpyDeviceToHost); p += (size_t) T * HC;
        cudaMemcpy(p, x.io, (size_t) T * HC * 4, cudaMemcpyDeviceToHost); p += (size_t) T * HC;
        cudaMemcpy(p, x.mix, (size_t) T * N * 4, cudaMemcpyDeviceToHost); p += (size_t) T * N;
        cudaMemcpy(p, x.logits, (size_t) T * NE * 4, cudaMemcpyDeviceToHost); p += (size_t) T * NE;
        cudaMemcpy(p, x.w, (size_t) T * KT * 4, cudaMemcpyDeviceToHost); p += (size_t) T * KT;
        cudaMemcpy(p, x.ids, (size_t) T * KT * 4, cudaMemcpyDeviceToHost);
        return v;
    };
    static const char* const part_name[8] = {"R", "lo", "rs", "inject", "mixed", "logits", "weights", "ids"};
    auto part_of = [&](size_t i, int T) {
        const size_t sz[8] = {(size_t) T * D, (size_t) T * LR, (size_t) T * HC, (size_t) T * HC, (size_t) T * N,
                              (size_t) T * NE, (size_t) T * KT, (size_t) T * KT};
        for (int k = 0; k < 8; ++k) {
            if (i < sz[k]) return k;
            i -= sz[k];
        }
        return 7;
    };

    // Directly compare the wide read with the same rows submitted as separate <=8-row reads.
    {
        const size_t qb = (size_t) TM * (N / 32) * 36;
        void *dxq = nullptr, *dxq_sh = nullptr;
        float *tap = nullptr, *gate = nullptr;
        cudaMalloc(&dxq, qb);
        cudaMalloc(&dxq_sh, qb);
        cudaMalloc((void**) &tap, (size_t) TM * N * sizeof(float));
        cudaMalloc((void**) &gate, (size_t) TM * sizeof(float));
        auto read = [&](int f, int first, int width, bool inject, bool router, bool apply) {
            Out& x = o[f];
            K::HcFusedArgs a;
            a.T = width; a.n_embd = N; a.apply = apply;
            a.R = x.R + first * D; a.R_out = x.R + first * D;
            a.bo_prev = dbo + first * N; a.inj_prev = dinj + first * HC;
            a.w_norm = dwn; a.w_down = dwd; a.w_up = dwu; a.w_inject = inject ? dwi : nullptr;
            a.lo = x.lo + first * LR; a.rs = x.rs + first * HC; a.inject_out = x.io + first * HC;
            a.mixed = x.mix + first * N; a.xn = x.xn + first * D; a.mixed_tap = tap + first * N;
            a.xq = static_cast<char*>(dxq) + (size_t) first * (N / 32) * 36;
            if (router) {
                a.w_router = dwr; a.w_gate_sh = dwr; a.gate_sh = gate + first;
                a.logits = x.logits + first * NE; a.ids = x.ids + first * KT; a.weights = x.w + first * KT;
                a.xq_sh = static_cast<char*>(dxq_sh) + (size_t) first * (N / 32) * 36;
            }
            K::hc_fused_read(a, s);
        };
        int bad = 0;
        for (const int width : {9, 15, 16, 23, 31, 32, 63, 64}) {
            for (int mode = 0; mode < 3; ++mode) {
                for (const bool apply : {false, true}) {
                    std::vector<std::vector<float>> outputs(2);
                    std::vector<std::vector<char>> bytes(2);
                    for (int f = 0; f < 2; ++f) {
                        reset(f);
                        const size_t tap_bytes = (size_t) TM * N * sizeof(float), gate_bytes = (size_t) TM * sizeof(float);
                        cudaMemsetAsync(dxq, 0xee, qb, s);
                        cudaMemsetAsync(dxq_sh, 0xee, qb, s);
                        cudaMemsetAsync(tap, 0xff, tap_bytes, s);
                        cudaMemsetAsync(gate, 0xff, gate_bytes, s);
                        {
                            K::PdlScope ps(true);
                            if (f == 0) {
                                for (int first = 0; first < width; first += 8)
                                    read(f, first, std::min(8, width - first), mode != 2, mode == 1, apply);
                            } else {
                                read(f, 0, width, mode != 2, mode == 1, apply);
                            }
                        }
                        if (auto err = cudaStreamSynchronize(s); err != cudaSuccess) {
                            std::printf("wide HC T=%d mode=%d apply=%d arm=%d failed: %s\n",
                                        width, mode, apply, f, cudaGetErrorString(err));
                            return 1;
                        }
                        outputs[f] = fetch(f, TM);
                        auto& v = bytes[f];
                        v.resize(2 * qb + tap_bytes + gate_bytes);
                        cudaMemcpy(v.data(), dxq, qb, cudaMemcpyDeviceToHost);
                        cudaMemcpy(v.data() + qb, dxq_sh, qb, cudaMemcpyDeviceToHost);
                        cudaMemcpy(v.data() + 2 * qb, tap, tap_bytes, cudaMemcpyDeviceToHost);
                        cudaMemcpy(v.data() + 2 * qb + tap_bytes, gate, gate_bytes, cudaMemcpyDeviceToHost);
                    }
                    const bool matches = !std::memcmp(outputs[0].data(), outputs[1].data(),
                                                      outputs[0].size() * sizeof(float)) && bytes[0] == bytes[1];
                    std::printf("wide HC T=%d mode=%d apply=%d: %s\n", width, mode, apply, matches ? "exact" : "FAIL");
                    if (!matches) ++bad;
                }
            }
        }
        std::printf("wide HC: %d / 48 output comparisons differ\n", bad);
        return bad != 0;
    }

}
