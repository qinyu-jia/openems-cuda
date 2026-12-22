#include "cuda_port_monitor.h"
#include "engine_cuda.h"

#include <algorithm>
#include <cstring>
#include <iostream>

// ── CUDA kernel ──────────────────────────────────────────────────────────────

// Sum field values at specified positions with specified signs.
// pos_buf layout: [n][5] = {i, j, k, comp, sign}
// sign: 1 = +1, 0 = -1
__global__ void port_integral_kernel(
    const float* __restrict__ field,
    const unsigned int* __restrict__ pos_buf,
    unsigned int n_entries,
    uint32_t Nx, uint32_t Ny, uint32_t Nz,
    float* __restrict__ out_sum)
{
    const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_entries) return;

    unsigned int i   = pos_buf[5 * tid + 0];
    unsigned int j   = pos_buf[5 * tid + 1];
    unsigned int k   = pos_buf[5 * tid + 2];
    unsigned int comp = pos_buf[5 * tid + 3];
    float sign = (pos_buf[5 * tid + 4] == 1) ? 1.0f : -1.0f;

    const size_t Njk  = (size_t)Ny * Nz;
    const size_t Nijk = (size_t)Nx * Njk;
    size_t flat = (size_t)comp * Nijk + (size_t)i * Njk + (size_t)j * Nz + k;

    atomicAdd(out_sum, sign * field[flat]);
}

// ── CUDAPortMonitor implementation ───────────────────────────────────────────

CUDAPortMonitor::CUDAPortMonitor(Engine_CUDA* eng,
                                 const unsigned int start[3],
                                 const unsigned int stop[3],
                                 unsigned int port_dir,
                                 float volt_weight,
                                 float curr_weight,
                                 const unsigned int curr_start[3],
                                 const unsigned int curr_stop[3])
    : m_eng(eng), m_stream(eng->GetStream()), m_port_dir(port_dir),
      m_volt_weight(volt_weight), m_curr_weight(curr_weight)
{
    for (int d = 0; d < 3; ++d)
    {
        m_start[d] = start[d];
        m_stop[d] = stop[d];
    }

    BuildGeometry(curr_start, curr_stop);
    GrowBuffers(1024);

    // Persistent device scratch for async reductions
    cudaMalloc(&d_v_sum, sizeof(float));
    cudaMalloc(&d_c_sum, sizeof(float));
}

CUDAPortMonitor::~CUDAPortMonitor()
{
    cudaFree(d_volt_ts);
    cudaFree(d_curr_ts);
    cudaFree(d_v_sum);
    cudaFree(d_c_sum);
    cudaFree(d_volt_pos);
    cudaFree(d_curr_edges);
}

void CUDAPortMonitor::BuildGeometry(const unsigned int curr_start[3],
                                     const unsigned int curr_stop[3])
{
    // ── Voltage geometry ──────────────────────────────────────────────────
    // Voltage = line integral of E along port direction.
    // For port_dir=0 (x): sum Ex from x=start[0] to x=stop[0]-1
    // (same logic as Engine_Interface_FDTD::CalcVoltageIntegral)
    std::vector<unsigned int> volt_entries;
    auto add_volt = [&](unsigned int i, unsigned int j, unsigned int k, unsigned int comp) {
        volt_entries.push_back(i);
        volt_entries.push_back(j);
        volt_entries.push_back(k);
        volt_entries.push_back(comp);
        volt_entries.push_back(1u); // sign +1
    };

    // Voltage: line integral along port direction only.
    // For cross-section directions, fix at start coordinate.
    for (unsigned int i = m_start[0]; i <= m_stop[0]; ++i)
        for (unsigned int j = m_start[1]; j <= m_stop[1]; ++j)
            for (unsigned int k = m_start[2]; k <= m_stop[2]; ++k)
            {
                // Only include cells where the E-field component exists
                // along the port direction. For a line port, we sum along
                // the line; for a 3D box, we sum all line segments.
                // Match openEMS: iterate only directions where start < stop.
                bool include = false;
                if (m_port_dir == 0 && i < m_stop[0]) include = true;
                if (m_port_dir == 1 && j < m_stop[1]) include = true;
                if (m_port_dir == 2 && k < m_stop[2]) include = true;
                if (include)
                    add_volt(i, j, k, m_port_dir);
            }

    m_n_volt = volt_entries.size() / 5;
    if (m_n_volt > 0)
    {
        cudaMalloc(&d_volt_pos, volt_entries.size() * sizeof(unsigned int));
        cudaMemcpy(d_volt_pos, volt_entries.data(), volt_entries.size() * sizeof(unsigned int), cudaMemcpyHostToDevice);
    }

    // ── Current geometry ──────────────────────────────────────────────────
    // Current = surface integral of J = loop integral of H around the
    // cross-section (Ampère's law).
    //
    // If curr_start/stop are provided (from the openEMS current probe),
    // use them directly — they define the exact loop openEMS uses.
    // Otherwise, build a 1-cell loop around the voltage start (fallback
    // for line ports where the current probe wasn't found).

    std::vector<unsigned int> curr_entries;
    auto add_curr = [&](unsigned int i, unsigned int j, unsigned int k, unsigned int comp, int sign) {
        curr_entries.push_back(i);
        curr_entries.push_back(j);
        curr_entries.push_back(k);
        curr_entries.push_back(comp);
        curr_entries.push_back(sign == 1 ? 1u : 0u);
    };

    unsigned int cs[3], ce[3];
    bool has_curr_geom = (curr_start != nullptr && curr_stop != nullptr);
    if (has_curr_geom)
    {
        for (int d = 0; d < 3; ++d)
        {
            cs[d] = curr_start[d];
            ce[d] = curr_stop[d];
        }
    }
    else
    {
        for (int d = 0; d < 3; ++d)
        {
            cs[d] = m_start[d];
            ce[d] = m_stop[d];
        }
    }

    switch (m_port_dir)
    {
    case 0: // x-port: integrate over y-z plane at x = constant
        {
            unsigned int x0 = has_curr_geom ? cs[0] : ((cs[0] > 0) ? cs[0] - 1 : cs[0]);
            unsigned int x1 = has_curr_geom ? ce[0] : cs[0];
            unsigned int y0 = cs[1];
            unsigned int y1 = ce[1];
            unsigned int z0 = cs[2];
            unsigned int z1 = ce[2];
            // +y current along z = z0, from y = y0+1 to y1
            for (unsigned int j = y0 + 1; j <= y1; ++j)
                add_curr(x1, j, z0, 1, +1);
            // +z current along y = y1, from z = z0+1 to z1
            for (unsigned int k = z0 + 1; k <= z1; ++k)
                add_curr(x1, y1, k, 2, +1);
            // -y current along z = z1, from y = y0+1 to y1
            for (unsigned int j = y0 + 1; j <= y1; ++j)
                add_curr(x0, j, z1, 1, -1);
            // -z current along y = y0, from z = z0+1 to z1
            for (unsigned int k = z0 + 1; k <= z1; ++k)
                add_curr(x0, y0, k, 2, -1);
        }
        break;

    case 1: // y-port: integrate over x-z plane at y = constant
        {
            unsigned int y0 = has_curr_geom ? cs[1] : ((cs[1] > 0) ? cs[1] - 1 : cs[1]);
            unsigned int y1 = has_curr_geom ? ce[1] : cs[1];
            unsigned int x0 = cs[0];
            unsigned int x1 = ce[0];
            unsigned int z0 = cs[2];
            unsigned int z1 = ce[2];
            // +z current along x = x0, from z = z0+1 to z1
            for (unsigned int k = z0 + 1; k <= z1; ++k)
                add_curr(x0, y1, k, 2, +1);
            // +x current along z = z1, from x = x0+1 to x1
            for (unsigned int i = x0 + 1; i <= x1; ++i)
                add_curr(i, y1, z1, 0, +1);
            // -z current along x = x1, from z = z0+1 to z1
            for (unsigned int k = z0 + 1; k <= z1; ++k)
                add_curr(x1, y0, k, 2, -1);
            // -x current along z = z0, from x = x0+1 to x1
            for (unsigned int i = x0 + 1; i <= x1; ++i)
                add_curr(i, y0, z0, 0, -1);
        }
        break;

    case 2: // z-port: integrate over x-y plane at z = constant
        {
            unsigned int z0 = has_curr_geom ? cs[2] : ((cs[2] > 0) ? cs[2] - 1 : cs[2]);
            unsigned int z1 = has_curr_geom ? ce[2] : cs[2];
            unsigned int x0 = cs[0];
            unsigned int x1 = ce[0];
            unsigned int y0 = cs[1];
            unsigned int y1 = ce[1];
            // +x current along y = y0, from x = x0+1 to x1
            for (unsigned int i = x0 + 1; i <= x1; ++i)
                add_curr(i, y0, z1, 0, +1);
            // +y current along x = x1, from y = y0+1 to y1
            for (unsigned int j = y0 + 1; j <= y1; ++j)
                add_curr(x1, j, z1, 1, +1);
            // -x current along y = y1, from x = x0+1 to x1
            for (unsigned int i = x0 + 1; i <= x1; ++i)
                add_curr(i, y1, z0, 0, -1);
            // -y current along x = x0, from y = y0+1 to y1
            for (unsigned int j = y0 + 1; j <= y1; ++j)
                add_curr(x0, j, z0, 1, -1);
        }
        break;
    }

    m_n_curr = curr_entries.size() / 5;
    if (m_n_curr > 0)
    {
        cudaMalloc(&d_curr_edges, curr_entries.size() * sizeof(unsigned int));
        cudaMemcpy(d_curr_edges, curr_entries.data(), curr_entries.size() * sizeof(unsigned int), cudaMemcpyHostToDevice);
    }

}

void CUDAPortMonitor::GrowBuffers(size_t needed)
{
    if (needed <= m_capacity) return;

    size_t new_cap = std::max(needed, m_capacity * 2);
    if (new_cap < 1024) new_cap = 1024;

    float* new_v = nullptr;
    float* new_c = nullptr;
    cudaMalloc(&new_v, new_cap * sizeof(float));
    cudaMalloc(&new_c, new_cap * sizeof(float));

    if (m_num_samples > 0)
    {
        cudaMemcpyAsync(new_v, d_volt_ts, m_num_samples * sizeof(float), cudaMemcpyDeviceToDevice, m_stream);
        cudaMemcpyAsync(new_c, d_curr_ts, m_num_samples * sizeof(float), cudaMemcpyDeviceToDevice, m_stream);
    }

    cudaFree(d_volt_ts);
    cudaFree(d_curr_ts);
    d_volt_ts = new_v;
    d_curr_ts = new_c;
    m_capacity = new_cap;
}

void CUDAPortMonitor::PrepareForCapture(size_t max_samples)
{
    // Eager exact-size allocation — avoids any cudaMalloc/cudaFree path inside
    // the captured Record() so the monitor is safe to call during stream capture.
    GrowBuffers(max_samples);
}

void CUDAPortMonitor::Record(unsigned int numTS)
{
    (void)numTS;
    if (m_n_volt == 0 && m_n_curr == 0) return;

    GrowBuffers(m_num_samples + 1);

    uint32_t Nx = m_eng->GetNx();
    uint32_t Ny = m_eng->GetNy();
    uint32_t Nz = m_eng->GetNz();

    unsigned int block_size = 256;
    cudaMemsetAsync(d_v_sum, 0, sizeof(float), m_stream);
    cudaMemsetAsync(d_c_sum, 0, sizeof(float), m_stream);

    if (m_n_volt > 0)
    {
        unsigned int n_blocks = (m_n_volt + block_size - 1) / block_size;
        port_integral_kernel<<<n_blocks, block_size, 0, m_stream>>>(
            m_eng->GetVoltDevPtr(), d_volt_pos, m_n_volt, Nx, Ny, Nz, d_v_sum);
    }

    if (m_n_curr > 0)
    {
        unsigned int n_blocks = (m_n_curr + block_size - 1) / block_size;
        port_integral_kernel<<<n_blocks, block_size, 0, m_stream>>>(
            m_eng->GetCurrDevPtr(), d_curr_edges, m_n_curr, Nx, Ny, Nz, d_c_sum);
    }

    cudaMemcpyAsync(d_volt_ts + m_num_samples, d_v_sum, sizeof(float), cudaMemcpyDeviceToDevice, m_stream);
    cudaMemcpyAsync(d_curr_ts + m_num_samples, d_c_sum, sizeof(float), cudaMemcpyDeviceToDevice, m_stream);
    // NO cudaStreamSynchronize here — caller must sync before FetchTimeSeries()

    ++m_num_samples;
}

// ── Fused multi-port kernels ─────────────────────────────────────────────────
// One init kernel zeroes 2·n_ports floats at the current step, then one
// fused kernel atomicAdds every (port, V/C) entry into the right slot.
// 2 launches per timestep total — vs 6·n_ports for the per-port path.

__global__ void port_record_init_kernel(
    float** __restrict__ v_ptrs,
    float** __restrict__ c_ptrs,
    int n_ports,
    size_t step)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_ports) return;
    v_ptrs[p][step] = 0.0f;
    c_ptrs[p][step] = 0.0f;
}

__global__ void port_record_fused_kernel(
    const float* __restrict__ volt,
    const float* __restrict__ curr,
    const unsigned int* __restrict__ entries,
    size_t n_entries,
    uint32_t Nx, uint32_t Ny, uint32_t Nz,
    float** __restrict__ v_ptrs,
    float** __restrict__ c_ptrs,
    size_t step)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_entries) return;

    unsigned int i        = entries[6*tid + 0];
    unsigned int j        = entries[6*tid + 1];
    unsigned int k        = entries[6*tid + 2];
    unsigned int comp     = entries[6*tid + 3];
    unsigned int sign_pos = entries[6*tid + 4];   // 1=+1, 0=-1
    unsigned int packed   = entries[6*tid + 5];
    unsigned int port_idx = packed & 0xFFFFu;
    unsigned int is_curr  = (packed >> 16) & 1u;

    const size_t Njk  = (size_t)Ny * Nz;
    const size_t Nijk = (size_t)Nx * Njk;
    size_t flat = (size_t)comp * Nijk + (size_t)i * Njk + (size_t)j * (size_t)Nz + k;

    const float val  = is_curr ? curr[flat] : volt[flat];
    const float sign = (sign_pos == 1u) ? 1.0f : -1.0f;
    float* tgt = is_curr ? c_ptrs[port_idx] : v_ptrs[port_idx];
    atomicAdd(tgt + step, sign * val);
}

FusedMultiPortMonitor::FusedMultiPortMonitor(
    Engine_CUDA* eng,
    const std::vector<CUDAPortMonitor*>& monitors,
    size_t expected_steps)
    : m_eng(eng), m_stream(eng->GetStream()), m_monitors(monitors)
{
    m_n_ports = (int)monitors.size();
    if (m_n_ports == 0) return;

    // Pre-grow each per-port time-series buffer so writes never realloc.
    for (auto* pm : m_monitors)
        pm->PrepareForCapture(expected_steps);

    // Build concatenated entries by reading back each port's geometry.
    std::vector<unsigned int> all;
    for (int p = 0; p < m_n_ports; ++p)
    {
        CUDAPortMonitor* pm = m_monitors[p];

        // Voltage entries (4 uints each in d_volt_pos: i, j, k, comp, sign).
        // d_volt_pos layout from BuildGeometry(): {i, j, k, comp, sign} per entry.
        unsigned int n_v = pm->GetNVolt();
        if (n_v > 0)
        {
            std::vector<unsigned int> v(5 * n_v);
            cudaMemcpy(v.data(), pm->GetVoltPos(), v.size() * sizeof(unsigned int),
                       cudaMemcpyDeviceToHost);
            for (unsigned int e = 0; e < n_v; ++e)
            {
                all.push_back(v[5*e + 0]);
                all.push_back(v[5*e + 1]);
                all.push_back(v[5*e + 2]);
                all.push_back(v[5*e + 3]);
                all.push_back(v[5*e + 4]);
                all.push_back((unsigned int)p);          // field_type=0 (volt)
            }
        }
        unsigned int n_c = pm->GetNCurr();
        if (n_c > 0)
        {
            std::vector<unsigned int> c(5 * n_c);
            cudaMemcpy(c.data(), pm->GetCurrEdges(), c.size() * sizeof(unsigned int),
                       cudaMemcpyDeviceToHost);
            for (unsigned int e = 0; e < n_c; ++e)
            {
                all.push_back(c[5*e + 0]);
                all.push_back(c[5*e + 1]);
                all.push_back(c[5*e + 2]);
                all.push_back(c[5*e + 3]);
                all.push_back(c[5*e + 4]);
                all.push_back((unsigned int)p | (1u << 16));  // field_type=1 (curr)
            }
        }
    }
    m_n_entries = all.size() / 6;
    if (m_n_entries > 0)
    {
        cudaMalloc(&d_entries, all.size() * sizeof(unsigned int));
        cudaMemcpy(d_entries, all.data(), all.size() * sizeof(unsigned int),
                   cudaMemcpyHostToDevice);
    }

    // Pointer tables (small).
    std::vector<float*> v_ptrs(m_n_ports), c_ptrs(m_n_ports);
    for (int p = 0; p < m_n_ports; ++p)
    {
        v_ptrs[p] = m_monitors[p]->GetVoltTSDev();
        c_ptrs[p] = m_monitors[p]->GetCurrTSDev();
    }
    cudaMalloc(&d_v_ts_ptrs, m_n_ports * sizeof(float*));
    cudaMalloc(&d_c_ts_ptrs, m_n_ports * sizeof(float*));
    cudaMemcpy(d_v_ts_ptrs, v_ptrs.data(), m_n_ports * sizeof(float*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_c_ts_ptrs, c_ptrs.data(), m_n_ports * sizeof(float*), cudaMemcpyHostToDevice);
}

FusedMultiPortMonitor::~FusedMultiPortMonitor()
{
    cudaFree(d_entries);
    cudaFree(d_v_ts_ptrs);
    cudaFree(d_c_ts_ptrs);
}

__global__ void port_record_single_d_kernel(
    const float*        __restrict__ volt,
    const float*        __restrict__ curr,
    const unsigned int* __restrict__ entries,
    size_t n_entries,
    uint32_t Nx, uint32_t Ny, uint32_t Nz,
    float* __restrict__ v_ts,
    float* __restrict__ c_ts,
    const uint32_t* d_step,
    uint32_t* d_bump_after)
{
    const size_t Njk  = (size_t)Ny * Nz;
    const size_t Nijk = (size_t)Nx * Njk;
    float lv = 0.0f;
    float lc = 0.0f;
    for (size_t tid = threadIdx.x; tid < n_entries; tid += blockDim.x)
    {
        unsigned int i        = entries[6 * tid + 0];
        unsigned int j        = entries[6 * tid + 1];
        unsigned int k        = entries[6 * tid + 2];
        unsigned int comp     = entries[6 * tid + 3];
        unsigned int sign_pos = entries[6 * tid + 4];
        unsigned int is_curr  = (entries[6 * tid + 5] >> 16) & 1u;
        size_t flat = (size_t)comp * Nijk + (size_t)i * Njk + (size_t)j * (size_t)Nz + k;
        float sign = (sign_pos == 1u) ? 1.0f : -1.0f;
        if (is_curr) lc += sign * curr[flat];
        else         lv += sign * volt[flat];
    }
    unsigned int mask = 0xFFFFFFFFU;
    for (int off = warpSize / 2; off > 0; off /= 2) {
        lv += __shfl_down_sync(mask, lv, off);
        lc += __shfl_down_sync(mask, lc, off);
    }
    __shared__ float sv[8];
    __shared__ float sc[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    if (lane == 0) { sv[warp] = lv; sc[warp] = lc; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tv = 0.0f, tc = 0.0f;
        for (int w = 0; w < nwarps; ++w) { tv += sv[w]; tc += sc[w]; }
        uint32_t step = *d_step;
        v_ts[step] = tv;
        c_ts[step] = tc;
        if (d_bump_after) *d_bump_after = step + 1u;
    }
}

__global__ void port_record_init_d_kernel(
    float** __restrict__ v_ptrs,
    float** __restrict__ c_ptrs,
    int n_ports,
    const uint32_t* __restrict__ d_step)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_ports) return;
    uint32_t step = *d_step;
    v_ptrs[p][step] = 0.0f;
    c_ptrs[p][step] = 0.0f;
}

__global__ void port_record_fused_d_kernel(
    const float* __restrict__ volt,
    const float* __restrict__ curr,
    const unsigned int* __restrict__ entries,
    size_t n_entries,
    uint32_t Nx, uint32_t Ny, uint32_t Nz,
    float** __restrict__ v_ptrs,
    float** __restrict__ c_ptrs,
    const uint32_t* __restrict__ d_step)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_entries) return;

    unsigned int i        = entries[6*tid + 0];
    unsigned int j        = entries[6*tid + 1];
    unsigned int k        = entries[6*tid + 2];
    unsigned int comp     = entries[6*tid + 3];
    unsigned int sign_pos = entries[6*tid + 4];
    unsigned int packed   = entries[6*tid + 5];
    unsigned int port_idx = packed & 0xFFFFu;
    unsigned int is_curr  = (packed >> 16) & 1u;

    const size_t Njk  = (size_t)Ny * Nz;
    const size_t Nijk = (size_t)Nx * Njk;
    size_t flat = (size_t)comp * Nijk + (size_t)i * Njk + (size_t)j * (size_t)Nz + k;

    const float val  = is_curr ? curr[flat] : volt[flat];
    const float sign = (sign_pos == 1u) ? 1.0f : -1.0f;
    float* tgt = is_curr ? c_ptrs[port_idx] : v_ptrs[port_idx];
    atomicAdd(tgt + (*d_step), sign * val);
}

__global__ void bump_counter_kernel(uint32_t* d_counter)
{
    *d_counter += 1u;
}

void FusedMultiPortMonitor::RecordDevice(const uint32_t* d_step, uint32_t* d_bump_after)
{
    if (m_n_ports == 0) return;

    if (m_n_ports == 1)
    {
        unsigned int block = (m_n_entries <= 32) ? 32u : (m_n_entries <= 128 ? 128u : 256u);
        port_record_single_d_kernel<<<1, block, 0, m_stream>>>(
            m_eng->GetVoltDevPtr(), m_eng->GetCurrDevPtr(),
            d_entries, m_n_entries,
            m_eng->GetNx(), m_eng->GetNy(), m_eng->GetNz(),
            m_monitors[0]->GetVoltTSDev(),
            m_monitors[0]->GetCurrTSDev(),
            d_step, d_bump_after);
        return;
    }

    {
        unsigned int b = (m_n_ports < 256) ? (unsigned int)m_n_ports : 256u;
        unsigned int g = (unsigned int)((m_n_ports + b - 1) / b);
        port_record_init_d_kernel<<<g, b, 0, m_stream>>>(
            d_v_ts_ptrs, d_c_ts_ptrs, m_n_ports, d_step);
    }
    if (m_n_entries > 0)
    {
        unsigned int block = 256;
        unsigned int grid  = (unsigned int)((m_n_entries + block - 1) / block);
        port_record_fused_d_kernel<<<grid, block, 0, m_stream>>>(
            m_eng->GetVoltDevPtr(), m_eng->GetCurrDevPtr(),
            d_entries, m_n_entries,
            m_eng->GetNx(), m_eng->GetNy(), m_eng->GetNz(),
            d_v_ts_ptrs, d_c_ts_ptrs, d_step);
    }
    if (d_bump_after)
        bump_counter_kernel<<<1, 1, 0, m_stream>>>(d_bump_after);
}

void FusedMultiPortMonitor::AdvanceStepHost(size_t n)
{
    m_step += n;
    for (auto* pm : m_monitors)
        pm->AdvanceSampleCount(n);
}

void FusedMultiPortMonitor::Record(unsigned int /*numTS*/)
{
    if (m_n_ports == 0) return;

    {
        unsigned int b = (m_n_ports < 256) ? (unsigned int)m_n_ports : 256u;
        unsigned int g = (unsigned int)((m_n_ports + b - 1) / b);
        port_record_init_kernel<<<g, b, 0, m_stream>>>(
            d_v_ts_ptrs, d_c_ts_ptrs, m_n_ports, m_step);
    }
    if (m_n_entries > 0)
    {
        unsigned int block = 256;
        unsigned int grid  = (unsigned int)((m_n_entries + block - 1) / block);
        port_record_fused_kernel<<<grid, block, 0, m_stream>>>(
            m_eng->GetVoltDevPtr(), m_eng->GetCurrDevPtr(),
            d_entries, m_n_entries,
            m_eng->GetNx(), m_eng->GetNy(), m_eng->GetNz(),
            d_v_ts_ptrs, d_c_ts_ptrs, m_step);
    }
    ++m_step;
    for (auto* pm : m_monitors)
        pm->AdvanceSampleCount(1);
}

std::pair<std::vector<float>, std::vector<float>> CUDAPortMonitor::FetchTimeSeries()
{
    std::vector<float> volt(m_num_samples);
    std::vector<float> curr(m_num_samples);

    if (m_num_samples > 0)
    {
        // Ensure all async Record() calls have completed
        cudaStreamSynchronize(m_stream);
        cudaMemcpy(volt.data(), d_volt_ts, m_num_samples * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(curr.data(), d_curr_ts, m_num_samples * sizeof(float), cudaMemcpyDeviceToHost);
        for (auto& v : volt) v *= m_volt_weight;
        for (auto& c : curr) c *= m_curr_weight;
    }

    return {std::move(volt), std::move(curr)};
}
