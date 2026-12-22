#pragma once

#include <cuda_runtime.h>
#include "FDTD/extensions/engine_extension.h"
#include "FDTD/extensions/operator_ext_lumpedRLC.h"

class Engine_CUDA;

// GPU-native LumpedRLC extension.
// Keeps ADE history on the host (same as the CPU extension) and performs
// the field read/modify/write on the GPU via a single kernel.
class Engine_Ext_CUDA_LumpedRLC : public Engine_Extension
{
public:
    Engine_Ext_CUDA_LumpedRLC(Operator_Ext_LumpedRLC* op_ext, Engine_CUDA* eng_cuda);
    virtual ~Engine_Ext_CUDA_LumpedRLC();

    virtual void DoPreVoltageUpdates() override;
    virtual void Apply2Voltages()       override;

    // Allow fused batch runner to redirect launches onto a shared stream.
    void SetStream(cudaStream_t s) { m_stream = s; }
    unsigned int GetCount() const { return m_count; }

protected:
    Operator_Ext_LumpedRLC* m_Op_Ext_RLC;
    Engine_CUDA*            m_EngCUDA;
    cudaStream_t            m_stream;

    unsigned int m_count = 0;

    // CPU-side history (identical to Engine_Ext_LumpedRLC)
    FDTD_FLOAT** v_Vdn = nullptr;
    FDTD_FLOAT** v_Jn  = nullptr;
    FDTD_FLOAT*  v_Il  = nullptr;

    // Device coefficient arrays
    float* d_vv2 = nullptr;
    float* d_vj1 = nullptr;
    float* d_vj2 = nullptr;
    float* d_vvd = nullptr;
    float* d_ib0 = nullptr;
    float* d_b1  = nullptr;
    float* d_b2  = nullptr;
    float* d_i2v = nullptr;
    float* d_ilv = nullptr;

    // Device position arrays
    unsigned int*  d_pos[3] = {nullptr, nullptr, nullptr};
    int*           d_dir    = nullptr;

    // Device scratch for history values uploaded each timestep
    float* d_vdn2 = nullptr;
    float* d_jn1  = nullptr;
    float* d_jn2  = nullptr;
    float* d_il   = nullptr;

    // Device output scratch
    float* d_vdn0_out = nullptr;
    float* d_jn0_out  = nullptr;

    uint32_t m_Nx, m_Ny, m_Nz;
};
