#pragma once

#include <cuda_runtime.h>
#include <vector>

class Engine_CUDA;

// GPU-native energy monitor for early stopping.
// Computes total electromagnetic energy (E² + H²) on GPU periodically
// and signals convergence when energy drops below threshold * peak_energy.
class CUDAEnergyMonitor
{
public:
    // threshold_db: e.g. -50.0 means stop when energy < 1e-5 * peak
    // check_interval: check every N timesteps
    CUDAEnergyMonitor(Engine_CUDA* eng, float threshold_db = -50.0f,
                      unsigned int check_interval = 100);
    ~CUDAEnergyMonitor();

    // Call during time-stepping. Returns true if converged.
    // This launches a reduction kernel on the engine's stream.
    bool CheckConvergence(unsigned int current_ts);

    // Reset state for a new simulation.
    void Reset();

    // Whether the simulation has converged.
    bool HasConverged() const { return m_converged; }

    float GetPeakEnergy() const { return m_peak_energy; }
    float GetLastEnergy() const { return m_last_energy; }
    unsigned int GetConvergedStep() const { return m_converged_step; }

    // Allow fused batch runner to redirect launches onto a shared stream.
    void SetStream(cudaStream_t s) { m_stream = s; }

    float GetThreshold() const { return m_threshold; }
    unsigned int GetCheckInterval() const { return m_check_interval; }
    unsigned int GetMinStopTimestep() const { return m_min_stop_ts; }
    void SetMinStopTimestep(unsigned int ts) { m_min_stop_ts = ts; }

private:
    Engine_CUDA* m_eng;
    cudaStream_t m_stream;
    float        m_threshold;      // linear ratio (e.g. 1e-5)
    unsigned int m_check_interval;
    unsigned int m_min_stop_ts = 0;

    float  m_peak_energy = 0.0f;
    float  m_last_energy = 0.0f;
    bool   m_converged = false;
    unsigned int m_converged_step = 0;
    unsigned int m_last_check_ts = 0;
    unsigned int m_peak_step = 0;

    // Device scratch for reduction
    float* d_energy_sum = nullptr;
    float* d_field_buf  = nullptr;  // temporary copy for coalesced read

    void ComputeEnergy();
};
