#include "engine_ext_cuda_exc.h"
#include "engine_cuda.h"

#include "FDTD/extensions/operator_ext_excitation.h"
#include "FDTD/excitation.h"

#include <cstring>
#include <stdexcept>

// ── Excitation CUDA kernels ───────────────────────────────────────────────────

// Replicate the index computation from engine_ext_excitation.cpp:
//   exc_pos = numTS - delay
//   exc_pos *= (exc_pos > 0)
//   exc_pos %= period          (period = numTS+1 when non-periodic → no wrap)
//   exc_pos *= (exc_pos < length)
//
// field[cell] += amplitude * signal[exc_pos]
//
// One thread per source cell.

__global__ void excitation_voltage_kernel(
    float*                volt,
    const float*          signal,
    const unsigned int*   idx0,
    const unsigned int*   idx1,
    const unsigned int*   idx2,
    const unsigned short* dir,
    const float*          amp,
    const unsigned int*   delay,
    unsigned int          count,
    unsigned int          length,
    int                   period,
    int                   numTS,
    uint32_t Nx, uint32_t Ny, uint32_t Nz)
{
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    int exc_pos = numTS - (int)delay[tid];
    exc_pos *= (exc_pos > 0);
    exc_pos %= period;
    exc_pos *= (exc_pos < (int)length);

    unsigned int n = dir[tid];
    unsigned int i = idx0[tid], j = idx1[tid], k = idx2[tid];
    size_t flat = (size_t)n * Nx * Ny * Nz
                + (size_t)i * Ny * Nz
                + (size_t)j * Nz + k;

    volt[flat] += amp[tid] * signal[exc_pos];
}

__global__ void excitation_current_kernel(
    float*                curr,
    const float*          signal,
    const unsigned int*   idx0,
    const unsigned int*   idx1,
    const unsigned int*   idx2,
    const unsigned short* dir,
    const float*          amp,
    const unsigned int*   delay,
    unsigned int          count,
    unsigned int          length,
    int                   period,
    int                   numTS,
    uint32_t Nx, uint32_t Ny, uint32_t Nz)
{
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    int exc_pos = numTS - (int)delay[tid];
    exc_pos *= (exc_pos > 0);
    exc_pos %= period;
    exc_pos *= (exc_pos < (int)length);

    unsigned int n = dir[tid];
    unsigned int i = idx0[tid], j = idx1[tid], k = idx2[tid];
    size_t flat = (size_t)n * Nx * Ny * Nz
                + (size_t)i * Ny * Nz
                + (size_t)j * Nz + k;

    curr[flat] += amp[tid] * signal[exc_pos];
}

__global__ void excitation_field_device_ts_kernel(
    float*                __restrict__ field,
    const float*          __restrict__ signal,
    const unsigned int*   __restrict__ idx0,
    const unsigned int*   __restrict__ idx1,
    const unsigned int*   __restrict__ idx2,
    const unsigned short* __restrict__ dir,
    const float*          __restrict__ amp,
    const unsigned int*   __restrict__ delay,
    unsigned int          count,
    unsigned int          length,
    int                   period_cfg,
    const uint32_t*       __restrict__ d_numTS,
    uint32_t Nx, uint32_t Ny, uint32_t Nz)
{
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    int numTS = (int)(*d_numTS);
    int p = (period_cfg > 0) ? period_cfg : (numTS + 1);
    int exc_pos = numTS - (int)delay[tid];
    exc_pos *= (exc_pos > 0);
    exc_pos %= p;
    exc_pos *= (exc_pos < (int)length);

    unsigned int n = dir[tid];
    unsigned int i = idx0[tid], j = idx1[tid], k = idx2[tid];
    size_t flat = (size_t)n * Nx * Ny * Nz
                + (size_t)i * Ny * Nz
                + (size_t)j * Nz + k;

    field[flat] += amp[tid] * signal[exc_pos];
}

// ── Helper ────────────────────────────────────────────────────────────────────

template <typename T>
T* Engine_Ext_CUDA_Exc::upload_array(const T* src, size_t n)
{
    if (!src || n == 0) return nullptr;
    T* d_ptr;
    cudaMalloc(&d_ptr, n * sizeof(T));
    cudaMemcpy(d_ptr, src, n * sizeof(T), cudaMemcpyHostToDevice);
    return d_ptr;
}

// ── Constructor ───────────────────────────────────────────────────────────────

Engine_Ext_CUDA_Exc::Engine_Ext_CUDA_Exc(
    Operator_Ext_Excitation* op_exc, Engine_CUDA* eng_cuda)
    : Engine_Extension(op_exc),
      m_Op_Exc(op_exc),
      m_EngCUDA(eng_cuda)
{
    m_Priority = ENG_EXT_PRIO_EXCITATION;
    m_stream   = eng_cuda->GetStream();

    m_Nx = eng_cuda->GetNx();
    m_Ny = eng_cuda->GetNy();
    m_Nz = eng_cuda->GetNz();

    Excitation* exc = op_exc->m_Exc;
    m_sig_length = exc->GetLength();

    // Compute period: mirrors engine_ext_excitation.cpp
    if (exc->GetSignalPeriod() > 0)
        m_period = (int)(exc->GetSignalPeriod() / exc->GetTimestep());
    else
        m_period = 0;   // sentinel; Apply2Voltages uses numTS+1 when 0

    // Upload the full signal arrays (once for the whole simulation)
    cudaMalloc(&d_volt_signal, m_sig_length * sizeof(float));
    cudaMemcpy(d_volt_signal, exc->GetVoltageSignal(),
               m_sig_length * sizeof(float), cudaMemcpyHostToDevice);

    cudaMalloc(&d_curr_signal, m_sig_length * sizeof(float));
    cudaMemcpy(d_curr_signal, exc->GetCurrentSignal(),
               m_sig_length * sizeof(float), cudaMemcpyHostToDevice);

    // Upload per-source arrays for voltage excitation
    m_volt_count = op_exc->Volt_Count;
    if (m_volt_count > 0)
    {
        d_volt_idx0  = upload_array(op_exc->Volt_index[0], m_volt_count);
        d_volt_idx1  = upload_array(op_exc->Volt_index[1], m_volt_count);
        d_volt_idx2  = upload_array(op_exc->Volt_index[2], m_volt_count);
        d_volt_dir   = upload_array(op_exc->Volt_dir,      m_volt_count);
        d_volt_amp   = upload_array(op_exc->Volt_amp,      m_volt_count);
        d_volt_delay = upload_array(op_exc->Volt_delay,    m_volt_count);
    }

    // Upload per-source arrays for current excitation
    m_curr_count = op_exc->Curr_Count;
    if (m_curr_count > 0)
    {
        d_curr_idx0  = upload_array(op_exc->Curr_index[0], m_curr_count);
        d_curr_idx1  = upload_array(op_exc->Curr_index[1], m_curr_count);
        d_curr_idx2  = upload_array(op_exc->Curr_index[2], m_curr_count);
        d_curr_dir   = upload_array(op_exc->Curr_dir,      m_curr_count);
        d_curr_amp   = upload_array(op_exc->Curr_amp,      m_curr_count);
        d_curr_delay = upload_array(op_exc->Curr_delay,    m_curr_count);
    }
}

Engine_Ext_CUDA_Exc::~Engine_Ext_CUDA_Exc()
{
    auto free_if = [](void* p) { if (p) cudaFree(p); };
    free_if(d_volt_signal); free_if(d_curr_signal);
    free_if(d_volt_idx0);   free_if(d_volt_idx1); free_if(d_volt_idx2);
    free_if(d_volt_dir);    free_if(d_volt_amp);  free_if(d_volt_delay);
    free_if(d_curr_idx0);   free_if(d_curr_idx1); free_if(d_curr_idx2);
    free_if(d_curr_dir);    free_if(d_curr_amp);  free_if(d_curr_delay);
}

// ── Apply2Voltages ────────────────────────────────────────────────────────────

void Engine_Ext_CUDA_Exc::Apply2Voltages()
{
    if (m_volt_count == 0) return;

    int numTS = (int)m_EngCUDA->GetNumberOfTimesteps();
    int p = (m_period > 0) ? m_period : (numTS + 1);  // non-periodic: no wrap

    dim3 block(256);
    dim3 grid((m_volt_count + 255) / 256);

    excitation_voltage_kernel<<<grid, block, 0, m_stream>>>(
        m_EngCUDA->GetVoltDevPtr(),
        d_volt_signal,
        d_volt_idx0, d_volt_idx1, d_volt_idx2,
        d_volt_dir, d_volt_amp, d_volt_delay,
        m_volt_count, m_sig_length, p, numTS,
        m_Nx, m_Ny, m_Nz);
}

// ── Apply2Current ─────────────────────────────────────────────────────────────

void Engine_Ext_CUDA_Exc::Apply2Current()
{
    if (m_curr_count == 0) return;

    int numTS = (int)m_EngCUDA->GetNumberOfTimesteps();
    int p = (m_period > 0) ? m_period : (numTS + 1);

    dim3 block(256);
    dim3 grid((m_curr_count + 255) / 256);

    excitation_current_kernel<<<grid, block, 0, m_stream>>>(
        m_EngCUDA->GetCurrDevPtr(),
        d_curr_signal,
        d_curr_idx0, d_curr_idx1, d_curr_idx2,
        d_curr_dir, d_curr_amp, d_curr_delay,
        m_curr_count, m_sig_length, p, numTS,
        m_Nx, m_Ny, m_Nz);
}

void Engine_Ext_CUDA_Exc::Apply2VoltagesDevice(const uint32_t* d_numTS)
{
    if (m_volt_count == 0) return;
    unsigned int b = (m_volt_count <= 32) ? 32u : (m_volt_count <= 64 ? 64u : 256u);
    dim3 block(b);
    dim3 grid((m_volt_count + b - 1) / b);
    excitation_field_device_ts_kernel<<<grid, block, 0, m_stream>>>(
        m_EngCUDA->GetVoltDevPtr(),
        d_volt_signal,
        d_volt_idx0, d_volt_idx1, d_volt_idx2,
        d_volt_dir, d_volt_amp, d_volt_delay,
        m_volt_count, m_sig_length, m_period, d_numTS,
        m_Nx, m_Ny, m_Nz);
}

void Engine_Ext_CUDA_Exc::Apply2CurrentDevice(const uint32_t* d_numTS)
{
    if (m_curr_count == 0) return;
    unsigned int b = (m_curr_count <= 32) ? 32u : (m_curr_count <= 64 ? 64u : 256u);
    dim3 block(b);
    dim3 grid((m_curr_count + b - 1) / b);
    excitation_field_device_ts_kernel<<<grid, block, 0, m_stream>>>(
        m_EngCUDA->GetCurrDevPtr(),
        d_curr_signal,
        d_curr_idx0, d_curr_idx1, d_curr_idx2,
        d_curr_dir, d_curr_amp, d_curr_delay,
        m_curr_count, m_sig_length, m_period, d_numTS,
        m_Nx, m_Ny, m_Nz);
}
