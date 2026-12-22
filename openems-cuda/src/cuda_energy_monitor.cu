#include "cuda_energy_monitor.h"
#include "engine_cuda.h"
#include "tools/constants.h"

#include <iostream>
#include <cmath>

// ── Energy reduction kernel ──────────────────────────────────────────────────
//
// Computes sum of E² + H² over all cells.  Each thread handles multiple
// elements via grid-stride loop for full occupancy.

__global__ void energy_reduction_kernel(
    const float* __restrict__ volt,   // [3][Nx][Ny][Nz]
    const float* __restrict__ curr,   // [3][Nx][Ny][Nz]
    uint32_t Nx, uint32_t Ny, uint32_t Nz,
    float* __restrict__ out_sum)
{
    const uint32_t Mx = (Nx > 0) ? (Nx - 1) : 0;
    const uint32_t My = (Ny > 0) ? (Ny - 1) : 0;
    const uint32_t Mz = (Nz > 0) ? (Nz - 1) : 0;
    const size_t Njk  = (size_t)Ny * Nz;
    const size_t Nijk = (size_t)Nx * Njk;
    const size_t total_rows = (size_t)Mx * My;

    float local_sum = 0.0f;
    for (size_t row = blockIdx.x; row < total_rows; row += gridDim.x)
    {
        uint32_t x = (uint32_t)(row / My);
        uint32_t y = (uint32_t)(row - (size_t)x * My);
        size_t base = (size_t)x * Njk + (size_t)y * Nz;
        for (uint32_t z = threadIdx.x; z < Mz; z += blockDim.x)
        {
            size_t p = base + z;
            #pragma unroll
            for (int n = 0; n < 3; ++n) {
                float e = volt[p];
                float h = curr[p];
                local_sum += __EPS0__ * e * e + __MUE0__ * h * h;
                p += Nijk;
            }
        }
    }

    // Warp shuffle reduction
    unsigned int mask = 0xFFFFFFFFU;
    for (int offset = warpSize / 2; offset > 0; offset /= 2)
        local_sum += __shfl_down_sync(mask, local_sum, offset);

    __shared__ float warp_sums[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = local_sum;
    __syncthreads();

    if (threadIdx.x == 0) {
        float bsum = 0.0f;
        int nwarps = blockDim.x >> 5;
        for (int w = 0; w < nwarps; ++w) bsum += warp_sums[w];
        atomicAdd(out_sum, bsum);
    }
}

// ── CUDAEnergyMonitor implementation ─────────────────────────────────────────

CUDAEnergyMonitor::CUDAEnergyMonitor(Engine_CUDA* eng, float threshold_db,
                                     unsigned int check_interval)
    : m_eng(eng), m_stream(eng->GetStream()),
      m_threshold(std::pow(10.0f, threshold_db / 10.0f)),
      m_check_interval(check_interval)
{
    cudaMalloc(&d_energy_sum, sizeof(float));
    // No persistent field buffer needed — we read directly from field arrays
}

CUDAEnergyMonitor::~CUDAEnergyMonitor()
{
    cudaFree(d_energy_sum);
    cudaFree(d_field_buf);
}

void CUDAEnergyMonitor::Reset()
{
    m_peak_energy = 0.0f;
    m_last_energy = 0.0f;
    m_converged = false;
    m_converged_step = 0;
    m_last_check_ts = 0;
    m_peak_step = 0;
}

void CUDAEnergyMonitor::ComputeEnergy()
{
    uint32_t Nx = m_eng->GetNx();
    uint32_t Ny = m_eng->GetNy();
    uint32_t Nz = m_eng->GetNz();

    cudaMemsetAsync(d_energy_sum, 0, sizeof(float), m_stream);

    // Launch with enough blocks for full occupancy on row-based kernel
    int block_size = 64;
    uint32_t Mx = (Nx > 0) ? (Nx - 1) : 0;
    uint32_t My = (Ny > 0) ? (Ny - 1) : 0;
    int total_rows = (int)((size_t)Mx * My);
    int grid_size = (total_rows > 0) ? std::min(total_rows, 256) : 1;

    energy_reduction_kernel<<<grid_size, block_size, 0, m_stream>>>(
        m_eng->GetVoltDevPtr(), m_eng->GetCurrDevPtr(),
        Nx, Ny, Nz, d_energy_sum);

}

bool CUDAEnergyMonitor::CheckConvergence(unsigned int current_ts)
{
    if (m_converged) return true;
    if (current_ts < m_last_check_ts + m_check_interval) return false;
    m_last_check_ts = current_ts;

    ComputeEnergy();

    // Copy result to CPU (synchronous on stream)
    float energy = 0.0f;
    cudaMemcpyAsync(&energy, d_energy_sum, sizeof(float),
                    cudaMemcpyDeviceToHost, m_stream);
    cudaStreamSynchronize(m_stream);

    m_last_energy = energy;

    // If energy is still increasing, update the peak and do NOT converge.
    // This prevents premature convergence before the excitation pulse
    // has fully entered the domain.
    if (energy > m_peak_energy)
    {
        m_peak_energy = energy;
        m_peak_step = current_ts;
        return false;
    }

    if (current_ts < m_min_stop_ts)
        return false;

    // Only allow convergence if:
    // 1. We have a non-zero peak energy
    // 2. The energy has been decreasing for at least one check interval
    //    after the peak (so we don't catch a local minimum before the peak)
    // 3. The current energy is below the threshold fraction of the peak
    if (m_peak_energy > 0.0f &&
        current_ts > m_peak_step + m_check_interval &&
        energy / m_peak_energy < m_threshold)
    {
        m_converged = true;
        m_converged_step = current_ts;
        return true;
    }

    return false;
}
