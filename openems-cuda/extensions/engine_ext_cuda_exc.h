#pragma once

#include <cuda_runtime.h>
#include "FDTD/extensions/engine_extension.h"
#include "cuda_array.cuh"

class Operator_Ext_Excitation;
class Engine_CUDA;

// GPU implementation of the excitation engine extension.
//
// Strategy:
//   - At init: upload the full time-signal (volt + curr) to GPU once.
//   - Each timestep: a tiny kernel writes signal[timestep] * amplitude
//     into the relevant field cells.  No CPU↔GPU sync during the loop.
//
// Handles soft excitation (adds to existing field value) for both
// voltage (E-field) and current (H-field) sources.
class Engine_Ext_CUDA_Exc : public Engine_Extension
{
public:
    Engine_Ext_CUDA_Exc(Operator_Ext_Excitation* op_exc, Engine_CUDA* eng_cuda);
    virtual ~Engine_Ext_CUDA_Exc();

    using Engine_Extension::Apply2Voltages;
    using Engine_Extension::Apply2Current;

    // Called each timestep after the Yee voltage update
    virtual void Apply2Voltages() override;

    // Called each timestep after the Yee current update
    virtual void Apply2Current() override;

    // Graph-capturable variants that read numTS from device memory.
    void Apply2VoltagesDevice(const uint32_t* d_numTS);
    void Apply2CurrentDevice(const uint32_t* d_numTS);

    virtual std::string GetExtensionName() const override
    { return "CUDA Excitation Extension"; }

    // Allow fused batch runner to redirect launches onto a shared stream.
    void SetStream(cudaStream_t s) { m_stream = s; }

private:
    Operator_Ext_Excitation* m_Op_Exc;
    Engine_CUDA*              m_EngCUDA;
    cudaStream_t              m_stream;

    // Signal arrays (full length, on GPU)
    float* d_volt_signal = nullptr;   // GetVoltageSignal() uploaded
    float* d_curr_signal = nullptr;   // GetCurrentSignal() uploaded
    unsigned int m_sig_length = 0;
    int          m_period     = 0;    // 0 → non-periodic

    // Per-source-cell arrays (on GPU)
    // Volt sources
    unsigned int  m_volt_count = 0;
    unsigned int* d_volt_idx0  = nullptr;   // x-index for each source
    unsigned int* d_volt_idx1  = nullptr;   // y-index
    unsigned int* d_volt_idx2  = nullptr;   // z-index
    unsigned short* d_volt_dir = nullptr;   // field component (0/1/2)
    float*          d_volt_amp = nullptr;   // amplitude scaling
    unsigned int*   d_volt_delay = nullptr; // timestep delay

    // Curr sources
    unsigned int  m_curr_count = 0;
    unsigned int* d_curr_idx0  = nullptr;
    unsigned int* d_curr_idx1  = nullptr;
    unsigned int* d_curr_idx2  = nullptr;
    unsigned short* d_curr_dir = nullptr;
    float*          d_curr_amp = nullptr;
    unsigned int*   d_curr_delay = nullptr;

    uint32_t m_Nx, m_Ny, m_Nz;

    template <typename T>
    static T* upload_array(const T* src, size_t n);
};
