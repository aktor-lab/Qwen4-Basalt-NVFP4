# Neon Kernel Dossier: `k_mid` (basalt · `sm_121a` · `NVIDIA GB10 DGX Spark 121 GiB`)

## 1. Execution Contract (1-Hypothesis Turn + Strict Split)
- **Repo / Target:** `halfbeak` · `/home/lasse/orca/workspaces/basalt-qwen4/halfbeak/src/models/qwen4exp/kernels/mid_chain.cu` (lines 94-514)
- **Recommended Dispatch:** `--agent antigravity --model gemini-4-neon --effort high` — Novel sm_120/sm_121 authoring or deep ncu stall diagnosis requires Neon High.
- **Strict Neon Scope:** Diagnose stalls / edit target kernel (`.cu`/`.cuh`/`.zig`) OR author a parameterized template / 2-3 orthogonal variants. Leave CMake/CLI/`--exp` plumbing, CAS staging, queue cards, and parameter sweeps to scripts or `claude-opus-5-5 --effort medium`.
- **Single-Hypothesis Rule:** Test ONE structural hypothesis (or one parameterized template for `kernel_autotune.py`) per session using the 1-command eval wrapper below. Do not load build trees, logs, or traces.
- **Scoped Goal:** Align ssm_out FP32 reduction order between mid_chain (solo) and dense_tc (batch) across all SM counts (48-188 SMs) and fix ple_win_conv_dev in-place history write + stale slots_running_ so solo and batch are bit-identical with zero c=1/c=8 regression

## 2. SOL Roofline Pre-Gate & 2-Attempt Stop
- **Gate Status:** `PASS_UNMEASURED` (`passed=True`) — Pre-gate passed: sufficient roofline headroom or step share for one bounded Neon hypothesis.
- **Roofline / Step Share:** max_SOL=`None`% | headroom=`None`% | step_share=`None`% | failed_structural=`0/2`
- **Warning:** No ncu SOL% or step_share_pct supplied; attach profile metrics when available to validate headroom.

## 3. Pre-Digested `ptxas` Table
- No matching `ptxas -v` entries supplied.

## 4. NCU SOL & Top-5 Warp Stalls
- No `ncu` CSV or `profile_card.json` supplied.

## 5. One-Command Build + Tier-0 + Parity + Microbench Wrapper
```sh
python3 ~/qwen4/tools/kernel_eval_wrap.py --kernel-filter k_mid --build-cmd "<build_cmd>" --parity-cmd "<parity_cmd>" --bench-cmd "<bench_cmd>"
```
Outputs **5 compact JSON lines** (`build`, `tier0`, `parity`, `bench`, `verdict`); inspect logs only if `verdict.ok == false`.

## 6. Compact World-Model (Tried Hypotheses)
- None recorded yet (`failed_structural_attempts=0/2`).

## 7. Archive Verdicts (`decisions.jsonl`)
- **[CONDITIONAL]** `basalt-gb10-spark4-item182-optbot163-rc1-9c51e137-fixes-bc37bcf3` (spark-gb10): Maxrio9/basalt-lab rebase/qwen4-rc1-main-9c51e137-fixes (bc37bcf38ce8a475da4291585d6e05addabc9920, sm_121a CAS aa2b3f47) vs RC1... -> Plain c=1 -2.89% (+0.434 ms/tok, +14.5 us/GDN layer, sep=True), Plain c=4 -0.13%, Plain c=8 +0.53%; DFlash2 c=1 -1.93% (E2E -1.... | Rule: Cherry-pick #1333 (2D strided QsaKvGroup copy) and #1328 (steady low-RAM admission) independently with zero decode penalty; hold #849 off the GB10 speed defa...
- **[REJECT]** `basalt-5060ti-16gb-item233-optbot189-slot0-cma-20031013-reject` (brain0-rtx5060ti): Maxrio9/basalt-lab rebase/qwen4-rc1-slot0-cma-fixes 20031013d03097fde405d85559640d06bfeb8912 (22d2323f verify-window M-RoPE, ba... -> Cold H0 decode c1 +4.78%, c4 +2.99%, c8 -5.73% (orders -7.1/-6.0/-3.7%); warm c1 +9.36% (med +0.60%), c4 +0.12% (med -3.77%), c... | Rule: Do not judge host-RAM/THP/CMA patches on a 16 GB mmap-expert S128 box whose baseline still has readahead stall storms: confirm the target host has CMA/pinned...
- **[REJECT]** `basalt-5060ti-16gb-optbot53-c4-det-dm-tail-9876d94a-reject` (brain0-rtx5060ti): Maxrio9/basalt-lab fix/qwen4-1263-16gb-batch-c4-determinism 9876d94a979bcdd6813e82a9be7c7c91a5a21712 (parent e5a59abf; pins non... -> Arm A passes 90/90; Arm B S128 batch c=4 --spec 0 host A/A FAILS at 362/512 (vs 392/512 on parent e5a59abf). Stopped immediatel... | Rule: When debugging 16 GB c=4 batch nondeterminism on the #1263 base, run batch_s0_host_AA at 128 slots first and fail closed immediately on any mismatch. Pinning...
- **[KEEP]** `basalt-gb10-spark1-item178-neon-strike1-c1-decode-fusion-62efa29d` (spark-gb10): Maxrio9/basalt-lab neon/sm120-c1-decode-fusion (62efa29daa75f19cee7ca64c5e4896ee6bc0cf24, sm_121a CAS af003978): hc_fused_read ... -> DF2 c=1 decode 0.00% (ms/win -0.40 ms / -1.6%, masked by A2 acceptance 2.69 vs 2.57 tok/win), Plain c=1 decode +1.73% (-0.25 ms... | Rule: Launch-count and PDL fusions that win +4-6% at c=1 on discrete sm_120 cards scale down to ~1-2% on GB10 sm_121, because per-window DRAM time is ~2x longer th...

## 8. Caller Signatures
- No external launch callers detected.

## 9. Target Kernel Source
```cpp
// TM: the window's rows, or (TM > RXT) their bound, the rows then read from p.T
template <int TM, int FQ, int FZ, int FO, bool ST>
__global__ void __launch_bounds__(CT, 1) k_mid(const __grid_constant__ MP p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const int T = TM <= RXT ? TM : p.T;
#define STP(cond, pt) do { if constexpr (ST) { if (cond) stamp_at(p, b, pt); } } while (0)
    extern __shared__ __align__(128) char sm_dyn[];
    char* sm = sm_dyn;
    MPerm& P = *reinterpret_cast<MPerm*>(sm + OFF_PERM);
    RecS& RS_ = *reinterpret_cast<RecS*>(sm + OFF_REC);
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, G = gridDim.x;
    unsigned tk = 0;
    if (tid == 0) tk = atomicInc(&p.cnt[2 * NCTR], (unsigned) (G - 1));   // arrival ticket; wraps, never cleared
    if (tid == 0) {
        for (int s = 0; s < P_SLOTS; ++s) mbar_init(&P.slot[s], 1);
        mbar_init(&P.ofull, 1); mbar_init(&P.oxbar, 1); mbar_init(&P.rbar, 1);
    }
    {   // the layer's arguments: one batch of independent loads, issued before any bulk copy
        constexpr int NR = (int) (sizeof(DecRecArgs) / 4);
        static_assert(NR <= CT, "argument batch");
        int v = 0;
        if (tid < NR) v = reinterpret_cast<const int*>(&p.rec)[tid];
        for (int i = tid; i < 512; i += CT) P.grid[i] = iq3s_grid[i];
        if (tid < NR) reinterpret_cast<int*>(&P.ra)[tid] = v;
        if (tid == 0) { P.geo = p.geo; P.lwq = p.wq; P.lwz = p.wz; P.lwo = p.wo; P.lyq = static_cast<const uint8_t*>(p.rec.yq); P.lbo = p.bo; }
    }
    if (tid == 0) P.vb = (int) (tk % (unsigned) G);
    __syncthreads();
    const int b = P.vb;
    STP(tid == 0, ST_ENTRY);
    unsigned PH = 0;   // mbarrier parities (PB_*)
    unsigned* c = p.cnt + (size_t) p.par * NCTR;
    // the full-size grid keeps its tuned split; a smaller one (fewer SMs) deals the tiles round-robin, puts the rec heads on
    // the last min(heads, G) CTAs (a CTA takes several heads when there are fewer) and gives a CTA several out tiles
    const bool full = MID_TUNED && G == R_CTA0 + R_HV;
    const PSplit ps = full ? p_split(b, G, -3) : p_split(b, G, G == R_CTA0 + R_HV ? MID_SPLIT : -1);
    const int mine = ps.n;
    const int rec_n = G < R_HV ? G : R_HV, rec0 = G - rec_n;
    const bool rec_role = b >= rec0;
    const int n_heads = rec_role ? (R_HV - (b - rec0) + rec_n - 1) / rec_n : 0;
    constexpr int O_TILES = O_NOUT / 16;
    const int n_out = b < O_TILES ? (O_TILES - b + G - 1) / G : 0;
    const bool out_role = n_out > 0;
    // the weights do not depend on the first read: the CTA's first pair tiles and the rec head's state and conv history
    // are requested before the grid dependency wait
    if (tid == 0) { pfence(); for (int k = 0; k < P.geo.ns && k < mine; ++k) m_fill(p, P, ps, k, sm); }
    if (rec_role && tid == 96) {
        const int head = b - rec0, qh = head % R_HK, qk = S * R_HK;
        const float* st0 = p.rec.state;
        const float* hist = st0 + (size_t) S * R_HV * S;
        pf_l2(st0 + (size_t) head * S * S, (size_t) S * S * 4);
        pf_l2(hist + (size_t) qh * S * 3, (size_t) S * 3 * 4);
        pf_l2(hist + (size_t) (qk + qh * S) * 3, (size_t) S * 3 * 4);
        pf_l2(hist + (size_t) (2 * qk + head * S) * 3, (size_t) S * 3 * 4);
    }
    // the out tile `ot` (16 rows) into the tile region; the next one is prefetched to L2
    auto out_req = [&](int ot) {
        pfence();
        STP(true, ST_OUT_REQ0);
        mbar_expect_tx(&P.ofull, 16 * P.geo.orb);
        for (int r = 0; r < 16; ++r) bulk_w2s(sm + r * P.geo.ors, P.lwo + (size_t) (ot * 16 + r) * P.geo.orow, P.geo.orb, &P.ofull);
        if constexpr (FO == 8) for (int r = 0; r < 16; ++r) pf_l2(P.lwo + (size_t) (ot * 16 + r) * P.geo.orow + P.geo.orb, P.geo.orow - P.geo.orb);   // the row tails
        if (ot + G < O_TILES) pf_l2(P.lwo + (size_t) ((ot + G) * 16) * P.geo.orow, (size_t) 16 * P.geo.orow);
        STP(true, ST_OUT_REQ1);
    };
    pdl_wait();
    STP(tid == 0, ST_WAIT);
    if (b == 0 && tid == 0) for (int k = 0; k < NCTR; ++k) p.cnt[(1 - p.par) * NCTR + k] = 0;   // the set the next launch uses
    pdl_launch_dependents();
    // ======== pair
    {
        const int gi = wp >> 3, lw = wp & 7, ltid = tid & 255, g = lane >> 2, t = lane & 3;
        const int hb = lw & 3, n = hb & 1, nchunk = P_NIN / 512, nb32 = P_NIN / 32;
        float* gred = reinterpret_cast<float*>(sm + OFF_PRED) + gi * 1024;
        XFrag xs[3];
#pragma unroll
        for (int j = 0; j < 3; ++j)
            if (mine > 0 && (lw >> 2) + 2 * j < nchunk) pair_xfrag_cg(xs[j], (lw >> 2) + 2 * j, hb, g, t, p.xq, nb32, T);
        // the rec heads' alpha/beta (job = head * 2T + 2t + beta), dealt over the CTAs of the second group
        auto ab_jobs = [&]() {
            const int j0 = full ? (b - Q3_0) * 8 : b * 8, js = full ? 320 : G * 8;
            for (int j = j0 + lw; j < R_HV * 2 * T; j += js) {
                const int head = j / (2 * T), r = j % (2 * T);
                const float v = ab_one_g(P.ra, head, r & 1, r >> 1, lane);
                if (lane == 0) p.abv[head * 2 * XT + r] = v;
            }
            barn(2 + gi, 256);
        };
        const bool no_qkv = gi >= mine || ps.tile(gi) >= P_NTQ;   // no qkv tile in this group
        if (!full && gi == 1 && no_qkv) ab_jobs();
        if (ltid == 0 && no_qkv) { STP(true, ST_PAIR_REL + gi); redrel(&c[C_PAIR]); }
        for (int k = gi; k < mine; k += 2) {
            const int ns = P.geo.ns, slot = k % ns;
            const uint8_t* s; int by, ty, no, row0; float* y;
            m_tile(p, P, ps.tile(k), s, by, ty, y, no, row0);
            mwait(&P.slot[slot], ((PH >> (PB_SLOT + slot)) ^ (unsigned) (k / ns)) & 1u);   // slot uses before tile k: k / ns
            const uint8_t* sl = reinterpret_cast<const uint8_t*>(sm) + (size_t) slot * P.geo.slotb;
            const int row_bytes = (P_NIN / 256) * sb_bytes(ty);
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            by_tq_tz<FQ, FZ>(ty, P.geo.tq, [&](auto TY) { pair_terms_xr<decltype(TY)::value>(acc, sl + g * row_bytes, sl + (g + 8) * row_bytes, lw, hb, n, t, nchunk, xs, P.grid); });
            float* rw = gred + lw * 16 * kMaxCols;
            rw[g * kMaxCols + 2 * t] = acc[0];
            rw[g * kMaxCols + 2 * t + 1] = acc[1];
            rw[(g + 8) * kMaxCols + 2 * t] = acc[2];
            rw[(g + 8) * kMaxCols + 2 * t + 1] = acc[3];
            barn(2 + gi, 256);
            STP(ltid == 0, ST_TILE0 + k);
            const bool qrel = ps.tile(k) < P_NTQ && (k + 2 >= mine || ps.tile(k + 2) >= P_NTQ);   // this group's last qkv tile
            if (ltid == 0 && k + ns < mine && !qrel) { pfence(); m_fill(p, P, ps, k + ns, sm); }   // the slot's next tile
            if (ltid < 16 * kMaxCols) {
                const int row = ltid / kMaxCols, col = ltid % kMaxCols;
                if (col < T) {
                    const float* rr2 = gred + row * kMaxCols + col;
                    constexpr int WS = 16 * kMaxCols;
                    const float v = ((rr2[0] + rr2[4 * WS]) + (rr2[WS] + rr2[5 * WS])) + ((rr2[2 * WS] + rr2[6 * WS]) + (rr2[3 * WS] + rr2[7 * WS]));
                    y[(size_t) col * no + row0 + row] = v;
                }
            }
            barn(2 + gi, 256);
            if (gi == 1 && (full ? (b >= Q3_0 && b < Q3_0 + 40 && k == 1) : qrel)) ab_jobs();
            if (ltid == 0 && qrel) { STP(true, ST_PAIR_REL + gi); redrel(&c[C_PAIR]); }
            if (ltid == 0 && k + ns < mine && qrel) { pfence(); m_fill(p, P, ps, k + ns, sm); }   // after the release
        }
        if (ltid == 0) { STP(true, ST_PZ_REL + gi); redrel(&c[C_PZ]); }
        // every slot's uses by both groups
        for (int k = 0; k < mine; ++k) PH ^= 1u << (PB_SLOT + k % P.geo.ns);
        cbar();
        STP(tid == 0, ST_PAIR_END);
    }
    if (p.pair_only != 0) return;
    // ======== out tile into smem (the pair's ring is free; rec lives above it)
    if (out_role && !rec_role && tid == 32) out_req(b);
    // ======== rec (the heads over the last CTAs; rec_rank's code with RecS)
    for (int hi = 0; hi < n_heads; ++hi) {
        const DecRecArgs& a = P.ra;
        const int head = b - rec0 + hi * rec_n, rank = tid / 128, ltid = tid % 128, rg = ltid / 32, bid = 8 + rank, col = rank * 32 + lane;
        const int qh = head % a.h_k, qk = S * a.h_k, value_dim = S * a.h_v, Cc = a.C;
        const int cq = qh * S + ltid, ck = qk + qh * S + ltid, cv = 2 * qk + head * S + col;
        float wq[4], wk[4], wv[4], hq[3], hk[3], hv[3];
        {
            const float* hist = a.state + (size_t) S * a.h_v * S;
#pragma unroll
            for (int j = 0; j < 4; ++j) { wq[j] = __ldg(a.conv_w + cq * 4 + j); wk[j] = __ldg(a.conv_w + ck * 4 + j); wv[j] = __ldg(a.conv_w + cv * 4 + j); }
#pragma unroll
            for (int j = 0; j < 3; ++j) { hq[j] = hist[cq * 3 + j]; hk[j] = hist[ck * 3 + j]; hv[j] = hist[cv * 3 + j]; }
        }
        const float gam = __ldg(a.gamma + col);
        if (tid == 0) spin_ge(&c[C_PAIR], (unsigned) (2 * G));
        cbar();
        STP(tid == 0, ST_R_PAIR);
        if (rg == 0 && lane < 2 * T) {   // every rank's copy of the head's alpha/beta (computed in the pair phase)
            const float v = __uint_as_float(ldca32(p.abv + head * 2 * XT + lane));
            ((lane & 1) ? RS_.b[rank] : RS_.g[rank])[lane >> 1] = v;
        }
        float xq[TM], xk[TM], xv[TM], zz[TM];
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            xq[t] = t < T ? a.qkv[(size_t) t * Cc + cq] : 0.0f;
            xk[t] = t < T ? a.qkv[(size_t) t * Cc + ck] : 0.0f;
// ... [61 lines omitted for <15 KB dossier budget]
```
