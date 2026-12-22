#include "batch_engine.h"
#include "engine_cuda.h"
#include "cuda_port_monitor.h"
#include "cuda_nf2ff.h"
#include "engine_ext_cuda_exc.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <cmath>

// ── Phase-1 fused kernels (identical-size, no extensions) ────────────────────

__global__ void update_voltages_batch_kernel(BatchState bs)
{
    // Each block handles one tile of one sim.
    BlockTask t = bs.block_map[blockIdx.x];
    BatchSimSlot s = bs.sims[t.sim_idx];
    if (!s.active) return;

    const uint32_t k = t.tile_x * 32 + threadIdx.x;
    const uint32_t j = t.tile_y * 4 + threadIdx.y;
    const uint32_t i = t.tile_z * 2 + threadIdx.z;
    if (i >= s.Nx || j >= s.Ny || k >= s.Nz) return;

    const size_t Njk  = (size_t)s.Ny * s.Nz;
    const size_t idx  = (size_t)i * Njk + (size_t)j * s.Nz + k;

    const int si = (i > 0) ? 1 : 0;
    const int sj = (j > 0) ? 1 : 0;
    const int sk = (k > 0) ? 1 : 0;

    // Neighbour indices for current components.
    // curr[n] is a flat array; offsets within component n:
    //   (i,j,k)        -> idx
    //   (i,j-sj,k)     -> idx - sj * s.Nz
    //   (i,j,k-sk)     -> idx - sk
    const size_t off_y = (size_t)sj * s.Nz;
    const size_t off_z = sk;

    // Ex update: curl Hy,Hz around x-edge
    s.volt[0][idx] = __ldg(&s.vv[0][idx]) * s.volt[0][idx]
        + __ldg(&s.vi[0][idx]) * (
              s.curr[2][idx]
            - s.curr[2][idx - off_y]
            - s.curr[1][idx]
            + s.curr[1][idx - off_z]);

    // Ey update: curl Hx,Hz around y-edge
    s.volt[1][idx] = __ldg(&s.vv[1][idx]) * s.volt[1][idx]
        + __ldg(&s.vi[1][idx]) * (
              s.curr[0][idx]
            - s.curr[0][idx - off_z]
            - s.curr[2][idx]
            + s.curr[2][idx - (size_t)si * Njk]);

    // Ez update: curl Hx,Hy around z-edge
    s.volt[2][idx] = __ldg(&s.vv[2][idx]) * s.volt[2][idx]
        + __ldg(&s.vi[2][idx]) * (
              s.curr[1][idx]
            - s.curr[1][idx - (size_t)si * Njk]
            - s.curr[0][idx]
            + s.curr[0][idx - off_y]);
}

__global__ void update_currents_batch_kernel(BatchState bs)
{
    BlockTask t = bs.block_map[blockIdx.x];
    BatchSimSlot s = bs.sims[t.sim_idx];
    if (!s.active) return;

    const uint32_t k = t.tile_x * 32 + threadIdx.x;
    const uint32_t j = t.tile_y * 4 + threadIdx.y;
    const uint32_t i = t.tile_z * 2 + threadIdx.z;
    // current update: [0, Nx-1) x [0, Ny-1) x [0, Nz-1)
    if (i >= s.Nx - 1 || j >= s.Ny - 1 || k >= s.Nz - 1) return;

    const size_t Njk  = (size_t)s.Ny * s.Nz;
    const size_t idx  = (size_t)i * Njk + (size_t)j * s.Nz + k;

    // Hx update: curl Ey,Ez around x-face
    s.curr[0][idx] = __ldg(&s.ii[0][idx]) * s.curr[0][idx]
        + __ldg(&s.iv[0][idx]) * (
              s.volt[2][idx]
            - s.volt[2][idx + s.Nz]
            - s.volt[1][idx]
            + s.volt[1][idx + 1]);

    // Hy update: curl Ex,Ez around y-face
    s.curr[1][idx] = __ldg(&s.ii[1][idx]) * s.curr[1][idx]
        + __ldg(&s.iv[1][idx]) * (
              s.volt[0][idx]
            - s.volt[0][idx + 1]
            - s.volt[2][idx]
            + s.volt[2][idx + Njk]);

    // Hz update: curl Ex,Ey around z-face
    //   dEx/dy -> volt[0][i, j+1, k] - volt[0][i, j, k]   => idx + Nz
    //   dEy/dx -> volt[1][i+1, j, k] - volt[1][i, j, k]   => idx + Njk
    s.curr[2][idx] = __ldg(&s.ii[2][idx]) * s.curr[2][idx]
        + __ldg(&s.iv[2][idx]) * (
              s.volt[1][idx]
            - s.volt[1][idx + Njk]
            - s.volt[0][idx]
            + s.volt[0][idx + s.Nz]);
}

// ── BatchStateHost helpers ───────────────────────────────────────────────────

BatchStateHost::BatchStateHost(uint32_t num_sims)
{
    dev.num_sims = num_sims;
    dev.total_blocks = 0;

    CUDA_CHECK(cudaMalloc(&dev.sims, num_sims * sizeof(BatchSimSlot)));
    CUDA_CHECK(cudaMallocHost(&host_slots, num_sims * sizeof(BatchSimSlot)));
    memset(host_slots, 0, num_sims * sizeof(BatchSimSlot));

    peak_energy.assign(num_sims, 0.0f);
    last_energy.assign(num_sims, 0.0f);
    peak_step.assign(num_sims, 0u);
    converged_step.assign(num_sims, 0u);
    last_check_ts.assign(num_sims, 0u);
    min_stop_ts.assign(num_sims, 0u);
    converged.assign(num_sims, false);
    thresholds.assign(num_sims, 1e-5f);

    CUDA_CHECK(cudaMalloc(&d_per_sim_energy, num_sims * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(&h_per_sim_energy_pinned, num_sims * sizeof(float)));
    CUDA_CHECK(cudaEventCreateWithFlags(&energy_evt, cudaEventDisableTiming));
}

BatchStateHost::~BatchStateHost()
{
    destroy_graph();
    if (dev.sims)          { cudaFree(dev.sims); dev.sims = nullptr; }
    if (dev.block_map)     { cudaFree(dev.block_map); dev.block_map = nullptr; }
    if (host_slots)        { cudaFreeHost(host_slots); host_slots = nullptr; }
    if (host_block_map)    { cudaFreeHost(host_block_map); host_block_map = nullptr; }
    if (d_per_sim_energy)  { cudaFree(d_per_sim_energy); d_per_sim_energy = nullptr; }
    if (h_per_sim_energy_pinned) { cudaFreeHost(h_per_sim_energy_pinned); h_per_sim_energy_pinned = nullptr; }
    if (energy_evt)        { cudaEventDestroy(energy_evt); energy_evt = nullptr; }
    if (port_batch_dev.sims)        { cudaFree(port_batch_dev.sims); port_batch_dev.sims = nullptr; }
    if (port_batch_host_pinned)     { cudaFreeHost(port_batch_host_pinned); port_batch_host_pinned = nullptr; }
}

void BatchStateHost::invalidate_graph()
{
    graph_dirty = true;
}

void BatchStateHost::destroy_graph()
{
    if (graph_A_exec) { cudaGraphExecDestroy(graph_A_exec); graph_A_exec = nullptr; }
    if (graph_C_exec) { cudaGraphExecDestroy(graph_C_exec); graph_C_exec = nullptr; }
    if (graph_A)      { cudaGraphDestroy(graph_A); graph_A = nullptr; }
    if (graph_C)      { cudaGraphDestroy(graph_C); graph_C = nullptr; }
    graph_dirty = true;
}

void BatchStateHost::print_timing_summary() const
{
    if (!timing_enabled) return;
    fprintf(stderr,
        "[fused-batch timing] sims=%u steps=%u chunks=%u "
        "wall=%.2fms gpu=%.2fms host=%.2fms energy=%.2fms capture=%.2fms "
        "graph_launches=%u captures=%u fallback_steps=%u\n",
        dev.num_sims, n_steps_executed, n_chunks,
        t_total_ms, t_chunks_gpu_ms, t_host_overhead_ms,
        t_energy_reduce_ms, t_capture_ms,
        n_graph_launches, n_graph_captures, n_fallback_steps);
}

void BatchStateHost::alloc_block_map(uint32_t total_blocks)
{
    if (total_blocks <= block_map_capacity) {
        dev.total_blocks = total_blocks;
        return;
    }
    if (dev.block_map) {
        cudaFree(dev.block_map);
        dev.block_map = nullptr;
    }
    if (host_block_map) {
        cudaFreeHost(host_block_map);
        host_block_map = nullptr;
    }
    block_map_capacity = total_blocks;
    dev.total_blocks = total_blocks;
    CUDA_CHECK(cudaMalloc(&dev.block_map, total_blocks * sizeof(BlockTask)));
    CUDA_CHECK(cudaMallocHost(&host_block_map, total_blocks * sizeof(BlockTask)));
}

void BatchStateHost::upload_slots_async(cudaStream_t stream)
{
    CUDA_CHECK(cudaMemcpyAsync(dev.sims, host_slots,
                               dev.num_sims * sizeof(BatchSimSlot),
                               cudaMemcpyHostToDevice, stream));
}

void BatchStateHost::upload_block_map_async(cudaStream_t stream)
{
    CUDA_CHECK(cudaMemcpyAsync(dev.block_map, host_block_map,
                               dev.total_blocks * sizeof(BlockTask),
                               cudaMemcpyHostToDevice, stream));
}

void BatchStateHost::set_all_active()
{
    for (uint32_t s = 0; s < dev.num_sims; ++s)
        host_slots[s].active = 1;
}

// ── Block-map builders ───────────────────────────────────────────────────────

void build_block_map_uniform(BatchStateHost& bsh,
                             uint32_t Nx, uint32_t Ny, uint32_t Nz,
                             cudaStream_t stream)
{
    uint32_t num_sims = bsh.dev.num_sims;
    uint32_t bx = (Nz + 31) / 32;
    uint32_t by = (Ny + 3) / 4;
    uint32_t bz = (Nx + 1) / 2;
    uint32_t blocks_per_sim = bx * by * bz;
    uint32_t total = blocks_per_sim * num_sims;

    bsh.alloc_block_map(total);

    uint32_t idx = 0;
    for (uint32_t s = 0; s < num_sims; ++s)
    {
        for (uint32_t tz = 0; tz < bz; ++tz)
            for (uint32_t ty = 0; ty < by; ++ty)
                for (uint32_t tx = 0; tx < bx; ++tx)
                {
                    bsh.host_block_map[idx++] = BlockTask{s, tx, ty, tz};
                }
    }
    bsh.upload_block_map_async(stream);
}

void build_block_map_ragged(BatchStateHost& bsh, cudaStream_t stream)
{
    uint32_t num_sims = bsh.dev.num_sims;
    uint32_t total = 0;
    for (uint32_t s = 0; s < num_sims; ++s)
    {
        if (!bsh.host_slots[s].active) continue;
        uint32_t bx = (bsh.host_slots[s].Nz + 31) / 32;
        uint32_t by = (bsh.host_slots[s].Ny + 3) / 4;
        uint32_t bz = (bsh.host_slots[s].Nx + 1) / 2;
        total += bx * by * bz;
    }

    bsh.alloc_block_map(total);

    uint32_t idx = 0;
    for (uint32_t s = 0; s < num_sims; ++s)
    {
        if (!bsh.host_slots[s].active) continue;
        uint32_t Nx = bsh.host_slots[s].Nx;
        uint32_t Ny = bsh.host_slots[s].Ny;
        uint32_t Nz = bsh.host_slots[s].Nz;
        uint32_t bx = (Nz + 31) / 32;
        uint32_t by = (Ny + 3) / 4;
        uint32_t bz = (Nx + 1) / 2;
        for (uint32_t tz = 0; tz < bz; ++tz)
            for (uint32_t ty = 0; ty < by; ++ty)
                for (uint32_t tx = 0; tx < bx; ++tx)
                {
                    bsh.host_block_map[idx++] = BlockTask{s, tx, ty, tz};
                }
    }
    bsh.upload_block_map_async(stream);
}

// ── Launch wrappers ───────────────────────────────────────────────────────────

void launch_update_voltages_batch(const BatchState& bs, cudaStream_t stream)
{
    dim3 block(32, 4, 2);
    update_voltages_batch_kernel<<<bs.total_blocks, block, 0, stream>>>(bs);
}

void launch_update_currents_batch(const BatchState& bs, cudaStream_t stream)
{
    dim3 block(32, 4, 2);
    update_currents_batch_kernel<<<bs.total_blocks, block, 0, stream>>>(bs);
}

// ── Batched port-record kernel ───────────────────────────────────────────────
//
// Replaces the per-engine `port_monitor->Record()` loop (which launches ~5
// kernels per engine per timestep) with a single launch that walks every
// active sim's port geometry and writes one V + one I sample to that sim's
// own time-series buffer.
//
// Grid layout: one block per (sim, V|I) pair → 2 * num_sims blocks.
// Each block has one warp doing a stride-loop over its sim's edges, then
// a shuffle reduction, then a single store to dst_ts[sample_idx].

__global__ void port_record_batch_kernel(BatchPortState bps)
{
    const uint32_t job = blockIdx.x;
    if (job >= bps.num_sims * 2u) return;

    const uint32_t sim_idx  = job >> 1;
    const uint32_t is_curr  = job & 1u;
    const BatchPortSlot s   = bps.sims[sim_idx];
    if (!s.active) {
        if (threadIdx.x == 0) {
            float* dst = is_curr ? s.d_curr_ts : s.d_volt_ts;
            if (dst) dst[bps.sample_idx] = 0.0f;
        }
        return;
    }

    const unsigned int* edges = is_curr ? s.d_curr_edges : s.d_volt_pos;
    const uint32_t      n     = is_curr ? s.n_curr       : s.n_volt;
    const float*        field = is_curr ? s.curr_field   : s.volt_field;
    float*              dst   = is_curr ? s.d_curr_ts    : s.d_volt_ts;

    if (n == 0 || dst == nullptr) {
        if (threadIdx.x == 0 && dst) dst[bps.sample_idx] = 0.0f;
        return;
    }

    const size_t Njk  = (size_t)s.Ny * s.Nz;
    const size_t Nijk = (size_t)s.Nx * Njk;

    float local = 0.0f;
    for (uint32_t t = threadIdx.x; t < n; t += blockDim.x) {
        unsigned int i    = edges[5 * t + 0];
        unsigned int j    = edges[5 * t + 1];
        unsigned int k    = edges[5 * t + 2];
        unsigned int comp = edges[5 * t + 3];
        float sign = (edges[5 * t + 4] == 1u) ? 1.0f : -1.0f;
        size_t flat = (size_t)comp * Nijk + (size_t)i * Njk + (size_t)j * s.Nz + k;
        local += sign * field[flat];
    }

    // Warp shuffle reduction.  Block size is one warp, so no inter-warp combine.
    unsigned int mask = 0xFFFFFFFFU;
    for (int off = warpSize / 2; off > 0; off /= 2)
        local += __shfl_down_sync(mask, local, off);

    if (threadIdx.x == 0)
        dst[bps.sample_idx] = local;
}

void launch_port_record_batch(const BatchPortState& bps, cudaStream_t stream)
{
    if (bps.num_sims == 0) return;
    // 32 threads (one warp) per (sim, V|I).  Port geometries are tiny (~10–50
    // edges), so a single warp is more than enough; using more threads just
    // wastes them on early-return.
    dim3 block(32);
    dim3 grid(bps.num_sims * 2u);
    port_record_batch_kernel<<<grid, block, 0, stream>>>(bps);
}

// ── Energy reduction kernel (Phase 4) ────────────────────────────────────────

__global__ void energy_reduce_batch_kernel(BatchState bs, float* out_per_sim)
{
    // One block per sim.
    uint32_t sim_idx = blockIdx.x;
    if (sim_idx >= bs.num_sims) return;
    BatchSimSlot s = bs.sims[sim_idx];
    if (!s.active) {
        if (threadIdx.x == 0) out_per_sim[sim_idx] = 0.0f;
        return;
    }

    const uint32_t Mx = (s.Nx > 0) ? (s.Nx - 1) : 0;
    const uint32_t My = (s.Ny > 0) ? (s.Ny - 1) : 0;
    const uint32_t Mz = (s.Nz > 0) ? (s.Nz - 1) : 0;
    const size_t Njk  = (size_t)s.Ny * s.Nz;
    const size_t total_rows = (size_t)Mx * My;

    float local_sum = 0.0f;
    for (size_t row = 0; row < total_rows; ++row)
    {
        uint32_t x = (uint32_t)(row / My);
        uint32_t y = (uint32_t)(row - (size_t)x * My);
        size_t base = (size_t)x * Njk + (size_t)y * s.Nz;
        for (uint32_t z = threadIdx.x; z < Mz; z += blockDim.x)
        {
            size_t rem = base + z;
            #pragma unroll
            for (int n = 0; n < 3; ++n) {
                float e = s.volt[n][rem];
                float h = s.curr[n][rem];
                local_sum += 8.854187817e-12f * e * e + 1.2566370614e-6f * h * h;
            }
        }
    }

    // Warp shuffle reduction within block
    unsigned int mask = 0xFFFFFFFFU;
    for (int offset = warpSize / 2; offset > 0; offset /= 2)
        local_sum += __shfl_down_sync(mask, local_sum, offset);

    __shared__ float block_sum;
    if (threadIdx.x == 0) block_sum = 0.0f;
    __syncthreads();

    if (threadIdx.x % warpSize == 0)
        atomicAdd(&block_sum, local_sum);
    __syncthreads();

    if (threadIdx.x == 0)
        out_per_sim[sim_idx] = block_sum;
}

void launch_energy_reduce_batch(const BatchState& bs,
                                float* d_out,
                                cudaStream_t stream)
{
    uint32_t grid = bs.num_sims; // one block per sim
    uint32_t block = 256;
    energy_reduce_batch_kernel<<<grid, block, 0, stream>>>(bs, d_out);
}

// ── Host-side active-flag update ─────────────────────────────────────────────

bool update_active_flags_host(BatchStateHost& bsh, unsigned int current_ts)
{
    bool any_change = false;
    bsh.all_converged = true;
    for (uint32_t s = 0; s < bsh.dev.num_sims; ++s)
    {
        if (bsh.converged[s]) continue;
        bsh.all_converged = false;

        float energy = bsh.h_per_sim_energy_pinned[s];
        bsh.last_energy[s] = energy;

        if (energy > bsh.peak_energy[s])
        {
            bsh.peak_energy[s] = energy;
            bsh.peak_step[s] = current_ts;
            continue;
        }

        if (bsh.peak_energy[s] > 0.0f &&
            current_ts >= bsh.min_stop_ts[s] &&
            current_ts > bsh.peak_step[s] + 100 &&
            energy / bsh.peak_energy[s] < bsh.thresholds[s])
        {
            bsh.converged[s] = true;
            bsh.converged_step[s] = current_ts;
            bsh.host_slots[s].active = 0;
            any_change = true;
            // std::cerr << "[BatchStateHost] sim " << s << " converged at step " << current_ts << "\n";
        }
    }
    return any_change;
}

// ── Main time-stepping driver ────────────────────────────────────────────────

bool run_batch_fused(BatchStateHost& bsh, uint32_t nsteps, cudaStream_t stream)
{
    // Ensure slots and block_map are on device before launching.
    bsh.upload_slots_async(stream);
    // If block_map hasn't been uploaded yet, caller should have done it.
    // We upload here to be safe (extra memcpy is harmless if already up-to-date).
    if (bsh.host_block_map)
        bsh.upload_block_map_async(stream);

    uint32_t check_interval = 100;
    for (uint32_t s0 = 0; s0 < nsteps; s0 += check_interval)
    {
        uint32_t this_chunk = std::min(check_interval, nsteps - s0);
        for (uint32_t i = 0; i < this_chunk; ++i)
        {
            launch_update_voltages_batch(bsh.dev, stream);
            launch_update_currents_batch(bsh.dev, stream);
        }

        // Phase-4 energy check (batch-wide sync)
        launch_energy_reduce_batch(bsh.dev, bsh.d_per_sim_energy, stream);
        CUDA_CHECK(cudaMemcpyAsync(bsh.h_per_sim_energy_pinned,
                                   bsh.d_per_sim_energy,
                                   bsh.dev.num_sims * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaEventRecord(bsh.energy_evt, stream));
        CUDA_CHECK(cudaEventSynchronize(bsh.energy_evt));

        bool any_change = update_active_flags_host(bsh, s0 + this_chunk);
        if (any_change)
        {
            // Copy updated active flags to device
            for (uint32_t s = 0; s < bsh.dev.num_sims; ++s)
            {
                if (!bsh.converged[s]) continue;
                CUDA_CHECK(cudaMemcpyAsync(&bsh.dev.sims[s].active,
                                           &bsh.host_slots[s].active,
                                           sizeof(uint8_t),
                                           cudaMemcpyHostToDevice, stream));
            }

            // Optional block-map compaction: rebuild if >=25% inactive blocks
            // Count inactive blocks in current host_block_map
            uint32_t inactive_blocks = 0;
            for (uint32_t b = 0; b < bsh.dev.total_blocks; ++b)
            {
                uint32_t sim_idx = bsh.host_block_map[b].sim_idx;
                if (sim_idx < bsh.dev.num_sims && !bsh.host_slots[sim_idx].active)
                    ++inactive_blocks;
            }
            if (bsh.dev.total_blocks > 0 &&
                inactive_blocks >= bsh.dev.total_blocks / 4)
            {
                build_block_map_ragged(bsh, stream);
            }
        }

        if (bsh.all_converged)
            break;
    }

    // Update numTS on host side
    for (uint32_t s = 0; s < bsh.dev.num_sims; ++s)
    {
        // The actual number of steps run may be less if early-stopped.
        // For now, set to the requested nsteps ( caller can override from converged info)
        bsh.host_slots[s].numTS = nsteps;
    }

    return true;
}

// ── Per-step helpers split around the excitation calls ───────────────────────
//
// One fused timestep is a six-segment dance:
//
//   (A) PreV (PML/Mur pre)  +  Yee V  +  PostV (PML/Mur post)  +  non-exc Apply2Voltages
//   (B) Excitation Apply2Voltages    [reads numTS literally]
//   (C) PreC (PML pre)  +  Yee H  +  PostC (PML post)  +  non-exc Apply2Current
//   (D) Excitation Apply2Current     [reads numTS literally]
//
// Segments (A) and (C) are numTS-independent, so we stream-capture them once
// into two CUDA graphs and replay every step.  Segments (B) and (D) launch
// kernels whose arg list embeds numTS, so we issue them as normal async
// launches between graph replays.  Port monitor and NF2FF likewise stay
// outside the graphs because they advance host-side counters that drive
// memcpy destinations.
//
// Extensions are visited via the public GetExtensionCount/GetExtension API
// (inherited from openEMS Engine).
static inline bool
is_excitation_ext(Engine_Extension* ext)
{
    return dynamic_cast<Engine_Ext_CUDA_Exc*>(ext) != nullptr;
}

// Segment (A): everything that touches the E-field except excitation.
static inline void
run_step_pre_excitation(BatchStateHost& bsh,
                        const std::vector<Engine_CUDA*>& engines,
                        cudaStream_t stream)
{
    for (size_t idx = 0; idx < engines.size(); ++idx) {
        if (bsh.converged[idx]) continue;
        engines[idx]->DoPreVoltageUpdates();
    }
    launch_update_voltages_batch(bsh.dev, stream);
    for (size_t idx = 0; idx < engines.size(); ++idx) {
        if (bsh.converged[idx]) continue;
        engines[idx]->DoPostVoltageUpdates();
        for (size_t e = 0, ne = engines[idx]->GetExtensionCount(); e < ne; ++e) {
            auto* ext = engines[idx]->GetExtension(e);
            if (is_excitation_ext(ext)) continue;
            ext->Apply2Voltages();
        }
    }
}

// Segment (C): everything that touches the H-field except excitation.
static inline void
run_step_post_excitation(BatchStateHost& bsh,
                         const std::vector<Engine_CUDA*>& engines,
                         cudaStream_t stream)
{
    for (size_t idx = 0; idx < engines.size(); ++idx) {
        if (bsh.converged[idx]) continue;
        engines[idx]->DoPreCurrentUpdates();
    }
    launch_update_currents_batch(bsh.dev, stream);
    for (size_t idx = 0; idx < engines.size(); ++idx) {
        if (bsh.converged[idx]) continue;
        engines[idx]->DoPostCurrentUpdates();
        for (size_t e = 0, ne = engines[idx]->GetExtensionCount(); e < ne; ++e) {
            auto* ext = engines[idx]->GetExtension(e);
            if (is_excitation_ext(ext)) continue;
            ext->Apply2Current();
        }
    }
}

// Apply only the excitation extension(s) for one timestep.  Caller is
// responsible for ensuring numTS on each engine is set correctly first.
static inline void
apply_excitation_only(BatchStateHost& bsh,
                      const std::vector<Engine_CUDA*>& engines,
                      bool voltages_phase)
{
    for (size_t idx = 0; idx < engines.size(); ++idx) {
        if (bsh.converged[idx]) continue;
        for (size_t e = 0, ne = engines[idx]->GetExtensionCount(); e < ne; ++e) {
            auto* exc = dynamic_cast<Engine_Ext_CUDA_Exc*>(engines[idx]->GetExtension(e));
            if (!exc) continue;
            if (voltages_phase) exc->Apply2Voltages();
            else                exc->Apply2Current();
        }
    }
}

// ── Build the batched port monitor descriptor ─────────────────────────────────
//
// We can fuse port recording across sims only if every engine uses the same
// record_interval (so all port monitors fire on the same timesteps).  Flatten
// every port monitor from every engine into one device slot table.
static bool build_batch_port_monitor(BatchStateHost& bsh,
                                     const std::vector<Engine_CUDA*>& engines,
                                     uint32_t expected_interval)
{
    bsh.port_batch_valid = false;
    bsh.port_batch_monitors.clear();
    bsh.port_batch_sim_indices.clear();

    if (engines.empty()) return false;

    for (uint32_t sim_idx = 0; sim_idx < engines.size(); ++sim_idx) {
        auto* eng = engines[sim_idx];
        const auto& monitors = eng->GetPortMonitors();
        if (monitors.empty()) return false;
        if (eng->GetPortInterval() != expected_interval) return false;
        for (auto* pm : monitors) {
            if (!pm) return false;
            bsh.port_batch_monitors.push_back(pm);
            bsh.port_batch_sim_indices.push_back(sim_idx);
        }
    }

    const uint32_t n = static_cast<uint32_t>(bsh.port_batch_monitors.size());
    if (n == 0) return false;
    if (!bsh.port_batch_dev.sims) {
        if (cudaMalloc(&bsh.port_batch_dev.sims, n * sizeof(BatchPortSlot)) != cudaSuccess)
            return false;
    }
    if (!bsh.port_batch_host_pinned) {
        if (cudaMallocHost(&bsh.port_batch_host_pinned, n * sizeof(BatchPortSlot)) != cudaSuccess)
            return false;
    }
    bsh.port_batch_dev.num_sims  = n;
    bsh.port_batch_dev.sample_idx = 0;

    for (uint32_t i = 0; i < n; ++i) {
        auto* pm  = bsh.port_batch_monitors[i];
        uint32_t sim_idx = bsh.port_batch_sim_indices[i];
        auto* eng = engines[sim_idx];
        BatchPortSlot& slot = bsh.port_batch_host_pinned[i];
        slot.d_volt_pos   = pm->GetVoltPos();
        slot.d_curr_edges = pm->GetCurrEdges();
        slot.volt_field   = eng->GetVoltDevPtr();
        slot.curr_field   = eng->GetCurrDevPtr();
        slot.d_volt_ts    = pm->GetVoltTSDev();
        slot.d_curr_ts    = pm->GetCurrTSDev();
        slot.n_volt       = pm->GetNVolt();
        slot.n_curr       = pm->GetNCurr();
        slot.Nx = eng->GetNx();
        slot.Ny = eng->GetNy();
        slot.Nz = eng->GetNz();
        slot.active = bsh.converged[sim_idx] ? 0 : 1;
    }

    bsh.port_batch_valid = true;
    return true;
}

// ── Extended driver with per-sim extensions and port recording ─────────────────

bool run_batch_fused_engines(BatchStateHost& bsh,
                             const std::vector<Engine_CUDA*>& engines,
                             uint32_t nsteps, cudaStream_t stream)
{
    using clk = std::chrono::steady_clock;
    auto t_run_start = clk::now();

    // Read environment toggles once.  OPENEMS_CUDA_TIMING=1 enables the
    // per-chunk wall + GPU timers.  OPENEMS_CUDA_GRAPH=0 disables CUDA Graph
    // capture (handy for A/B benchmarks).
    {
        const char* env_t = std::getenv("OPENEMS_CUDA_TIMING");
        const char* env_g = std::getenv("OPENEMS_CUDA_GRAPH");
        bsh.timing_enabled = env_t && env_t[0] && env_t[0] != '0';
        if (env_g && env_g[0] == '0') bsh.graph_enabled = false;
    }

    bsh.upload_slots_async(stream);
    if (bsh.host_block_map)
        bsh.upload_block_map_async(stream);
    cudaStreamSynchronize(stream);

    // Pre-grow port monitor buffers so recording never enters cudaMalloc inside
    // the timestep loop.  Worst-case sample count is nsteps (record_interval=1).
    for (auto* eng : engines) {
        for (auto* pm : eng->GetPortMonitors())
            pm->PrepareForCapture(static_cast<size_t>(nsteps));
    }

    // Try to build a fused port monitor.  Only succeeds when every engine has
    // at least one port monitor and all port intervals match.  If any criteria
    // fail we fall back to the per-engine/per-port Record() loop.
    const uint32_t common_interval = engines.empty() ? 0u : engines[0]->GetPortInterval();
    bool batched_port = build_batch_port_monitor(bsh, engines, common_interval);
    if (batched_port) {
        cudaMemcpyAsync(bsh.port_batch_dev.sims,
                        bsh.port_batch_host_pinned,
                        bsh.port_batch_dev.num_sims * sizeof(BatchPortSlot),
                        cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);
    }

    // Per-chunk GPU timer (cudaEvent based).  Only created when timing on.
    cudaEvent_t evt_chunk_start = nullptr, evt_chunk_end = nullptr;
    cudaEvent_t evt_energy_start = nullptr, evt_energy_end = nullptr;
    if (bsh.timing_enabled) {
        cudaEventCreate(&evt_chunk_start);
        cudaEventCreate(&evt_chunk_end);
        cudaEventCreate(&evt_energy_start);
        cudaEventCreate(&evt_energy_end);
    }

    const uint32_t check_interval = 100;
    for (uint32_t s0 = 0; s0 < nsteps; s0 += check_interval)
    {
        const uint32_t this_chunk = std::min(check_interval, nsteps - s0);

        // ── Inner loop: graph-replay path, with manual exc/port outside ──────
        if (bsh.timing_enabled) cudaEventRecord(evt_chunk_start, stream);

        // (Re)capture both halves of the per-step graph if dirty.
        bool can_use_graph = bsh.graph_enabled;
        if (can_use_graph && bsh.graph_dirty) {
            auto t_cap0 = clk::now();
            bsh.destroy_graph();

            auto capture = [&](cudaGraph_t& g, cudaGraphExec_t& exec,
                               auto&& body) -> cudaError_t {
                cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
                if (err != cudaSuccess) return err;
                body();
                err = cudaStreamEndCapture(stream, &g);
                if (err != cudaSuccess) return err;
                return cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0);
            };

            cudaError_t err =
                capture(bsh.graph_A, bsh.graph_A_exec,
                        [&]{ run_step_pre_excitation(bsh, engines, stream); });
            if (err == cudaSuccess) {
                err = capture(bsh.graph_C, bsh.graph_C_exec,
                              [&]{ run_step_post_excitation(bsh, engines, stream); });
            }

            if (err != cudaSuccess) {
                fprintf(stderr, "[fused-batch] graph capture failed (%s); "
                                "falling back to plain launches for this chunk\n",
                                cudaGetErrorString(err));
                bsh.destroy_graph();
                can_use_graph = false;
            } else {
                bsh.graph_dirty = false;
                bsh.n_graph_captures += 2;
            }

            if (bsh.timing_enabled) {
                auto t_cap1 = clk::now();
                bsh.t_capture_ms +=
                    std::chrono::duration<double, std::milli>(t_cap1 - t_cap0).count();
            }
        }

        for (uint32_t i = 0; i < this_chunk; ++i)
        {
            // Segment A: PreV + Yee V + PostV + non-exc Apply2Voltages
            if (can_use_graph && bsh.graph_A_exec) {
                cudaGraphLaunch(bsh.graph_A_exec, stream);
                ++bsh.n_graph_launches;
            } else {
                run_step_pre_excitation(bsh, engines, stream);
                ++bsh.n_fallback_steps;
            }

            // Segment B: excitation Apply2Voltages (numTS embedded → manual).
            // Excitation reads numTS BEFORE we bump it — this matches the
            // original control flow where Engine_CUDA::Apply2Voltages() is
            // invoked before SetNumberOfTimesteps(numTS+1).
            apply_excitation_only(bsh, engines, /*voltages_phase=*/true);

            // Segment C: PreC + Yee H + PostC + non-exc Apply2Current.
            if (can_use_graph && bsh.graph_C_exec) {
                cudaGraphLaunch(bsh.graph_C_exec, stream);
                ++bsh.n_graph_launches;
            } else {
                run_step_post_excitation(bsh, engines, stream);
            }

            // Segment D: excitation Apply2Current (also reads pre-bump numTS).
            apply_excitation_only(bsh, engines, /*voltages_phase=*/false);

            // Now bump numTS so port_monitor records under the new step number.
            for (size_t idx = 0; idx < engines.size(); ++idx) {
                if (bsh.converged[idx]) continue;
                unsigned int ts = engines[idx]->GetNumberOfTimesteps() + 1;
                engines[idx]->SetNumberOfTimesteps(ts);
            }

            // Port monitor: one batched kernel for all sims when possible,
            // otherwise the per-engine fallback.  NF2FF still loops per engine
            // (its workload is per-sim and runs at coarser intervals).
            if (batched_port && (engines[0]->GetNumberOfTimesteps() % common_interval == 0)) {
                launch_port_record_batch(bsh.port_batch_dev, stream);
                ++bsh.port_batch_dev.sample_idx;
                // Match per-engine semantics: only converged sims should stop
                // advancing.  Active sims advance one sample.
                for (size_t idx = 0; idx < bsh.port_batch_monitors.size(); ++idx) {
                    uint32_t sim_idx = bsh.port_batch_sim_indices[idx];
                    if (bsh.converged[sim_idx]) continue;
                    bsh.port_batch_monitors[idx]->AdvanceSampleCount(1);
                }
            } else if (!batched_port) {
                for (size_t idx = 0; idx < engines.size(); ++idx) {
                    if (bsh.converged[idx]) continue;
                    unsigned int ts = engines[idx]->GetNumberOfTimesteps();
                    if (ts % engines[idx]->GetPortInterval() == 0) {
                        for (auto* pm : engines[idx]->GetPortMonitors())
                            pm->Record(ts);
                    }
                }
            }
            for (size_t idx = 0; idx < engines.size(); ++idx) {
                if (bsh.converged[idx]) continue;
                unsigned int ts = engines[idx]->GetNumberOfTimesteps();
                if (engines[idx]->GetNF2FF() && (ts % engines[idx]->GetNF2FFInterval() == 0))
                    engines[idx]->GetNF2FF()->AccumulateFields(ts);
            }
        }

        if (bsh.timing_enabled) {
            cudaEventRecord(evt_chunk_end, stream);
            cudaEventSynchronize(evt_chunk_end);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, evt_chunk_start, evt_chunk_end);
            bsh.t_chunks_gpu_ms += ms;
        }

        // ── Energy reduction + early-stop check ─────────────────────────────
        if (bsh.timing_enabled) cudaEventRecord(evt_energy_start, stream);
        launch_energy_reduce_batch(bsh.dev, bsh.d_per_sim_energy, stream);
        CUDA_CHECK(cudaMemcpyAsync(bsh.h_per_sim_energy_pinned,
                                   bsh.d_per_sim_energy,
                                   bsh.dev.num_sims * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        if (bsh.timing_enabled) cudaEventRecord(evt_energy_end, stream);
        CUDA_CHECK(cudaEventRecord(bsh.energy_evt, stream));
        CUDA_CHECK(cudaEventSynchronize(bsh.energy_evt));
        if (bsh.timing_enabled) {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, evt_energy_start, evt_energy_end);
            bsh.t_energy_reduce_ms += ms;
        }

        auto t_host0 = clk::now();
        bool any_change = update_active_flags_host(bsh, s0 + this_chunk);
        if (any_change)
        {
            for (uint32_t s = 0; s < bsh.dev.num_sims; ++s)
            {
                if (!bsh.converged[s]) continue;
                CUDA_CHECK(cudaMemcpyAsync(&bsh.dev.sims[s].active,
                                           &bsh.host_slots[s].active,
                                           sizeof(uint8_t),
                                           cudaMemcpyHostToDevice, stream));
            }
            if (batched_port) {
                for (uint32_t p = 0; p < bsh.port_batch_dev.num_sims; ++p) {
                    uint32_t sim_idx = bsh.port_batch_sim_indices[p];
                    bsh.port_batch_host_pinned[p].active = bsh.host_slots[sim_idx].active;
                }
                CUDA_CHECK(cudaMemcpyAsync(bsh.port_batch_dev.sims,
                                           bsh.port_batch_host_pinned,
                                           bsh.port_batch_dev.num_sims * sizeof(BatchPortSlot),
                                           cudaMemcpyHostToDevice, stream));
            }
            uint32_t inactive_blocks = 0;
            for (uint32_t b = 0; b < bsh.dev.total_blocks; ++b)
            {
                uint32_t sim_idx = bsh.host_block_map[b].sim_idx;
                if (sim_idx < bsh.dev.num_sims && !bsh.host_slots[sim_idx].active)
                    ++inactive_blocks;
            }
            if (bsh.dev.total_blocks > 0 &&
                inactive_blocks >= bsh.dev.total_blocks / 4)
            {
                build_block_map_ragged(bsh, stream);
                // Only invalidate when block_map actually changed (total_blocks
                // affects grid dim). Active-flag changes alone are read dynamically.
                bsh.invalidate_graph();
            }
        }
        auto t_host1 = clk::now();
        if (bsh.timing_enabled) {
            bsh.t_host_overhead_ms +=
                std::chrono::duration<double, std::milli>(t_host1 - t_host0).count();
        }
        ++bsh.n_chunks;
        bsh.n_steps_executed += this_chunk;

        if (bsh.all_converged)
            break;
    }

    cudaStreamSynchronize(stream);

    if (bsh.timing_enabled) {
        cudaEventDestroy(evt_chunk_start);
        cudaEventDestroy(evt_chunk_end);
        cudaEventDestroy(evt_energy_start);
        cudaEventDestroy(evt_energy_end);
        auto t_run_end = clk::now();
        bsh.t_total_ms +=
            std::chrono::duration<double, std::milli>(t_run_end - t_run_start).count();
        bsh.print_timing_summary();
    }

    return true;
}
