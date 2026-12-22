#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <vector>

class Engine_CUDA;

// GPU-native port monitor.
// Computes voltage (line integral of E-field along port direction)
// and current (loop integral of H-field around the port cross-section)
// directly on GPU arrays, accumulating time series in GPU memory.
class CUDAPortMonitor
{
public:
    // port_dir: 0=x, 1=y, 2=z
    // start/stop: integer cell indices (inclusive) for voltage probe
    // curr_start/stop: optional separate geometry for current loop.
    //   If nullptr, current loop is inferred from voltage start (1-cell offset).
    // volt_weight / curr_weight: openEMS probe weights (e.g. volt=-1, curr=+/-1)
    CUDAPortMonitor(Engine_CUDA* eng,
                    const unsigned int start[3],
                    const unsigned int stop[3],
                    unsigned int port_dir,
                    float volt_weight = 1.0f,
                    float curr_weight = 1.0f,
                    const unsigned int curr_start[3] = nullptr,
                    const unsigned int curr_stop[3] = nullptr);
    ~CUDAPortMonitor();

    void Record(unsigned int numTS);

    // Pre-allocate the time-series buffers to hold at least `max_samples`
    // entries so Record() never calls cudaMalloc/cudaFree.  Required when
    // Record() is invoked inside a stream-capture region (cudaMalloc is not
    // capturable).  Call this once before the inner timestep loop begins.
    void PrepareForCapture(size_t max_samples);

    std::pair<std::vector<float>, std::vector<float>> FetchTimeSeries();

    size_t GetNumSamples() const { return m_num_samples; }

    // Allow fused batch runner to redirect launches onto a shared stream.
    void SetStream(cudaStream_t s) { m_stream = s; }

    // ── Accessors for the fused batch port monitor ────────────────────────
    // These let an external batched kernel build a device-side slot table
    // without owning per-engine state.
    Engine_CUDA* GetEngine()      const { return m_eng;      }
    const unsigned int* GetVoltPos()   const { return d_volt_pos;   }
    const unsigned int* GetCurrEdges() const { return d_curr_edges; }
    unsigned int  GetNVolt()      const { return m_n_volt;   }
    unsigned int  GetNCurr()      const { return m_n_curr;   }
    float         GetVoltWeight() const { return m_volt_weight; }
    float         GetCurrWeight() const { return m_curr_weight; }
    float*        GetVoltTSDev()  const { return d_volt_ts;  }
    float*        GetCurrTSDev()  const { return d_curr_ts;  }
    void          AdvanceSampleCount(size_t n) { m_num_samples += n; }

protected:
    Engine_CUDA* m_eng;
    cudaStream_t m_stream;

    unsigned int m_start[3];
    unsigned int m_stop[3];
    unsigned int m_port_dir;
    float        m_volt_weight;
    float        m_curr_weight;

    float* d_volt_ts = nullptr;
    float* d_curr_ts = nullptr;
    size_t m_capacity = 0;
    size_t m_num_samples = 0;

    // Persistent device scratch buffers for async reduction (avoid cudaMalloc in loop)
    float* d_v_sum = nullptr;
    float* d_c_sum = nullptr;

    // Device geometry for voltage (list of cells to sum)
    unsigned int* d_volt_pos = nullptr;
    unsigned int m_n_volt = 0;

    // Device geometry for current (list of H-field edges with signs)
    unsigned int* d_curr_edges = nullptr;  // [5 * n_edges] = {i,j,k,comp,sign}
    unsigned int m_n_curr = 0;

    void GrowBuffers(size_t needed);
    void BuildGeometry(const unsigned int curr_start[3] = nullptr,
                       const unsigned int curr_stop[3] = nullptr);
};

// Fuses Record() across many CUDAPortMonitors into 2 kernel launches per
// timestep (an init + a single atomic-accumulation kernel) instead of 6 per
// port. Eliminates kernel-launch overhead which dominates inner-loop time
// for arrays with many ports.
//
// Lifetime: built after all CUDAPortMonitors have been registered; borrows
// non-owning pointers to them, advances their m_num_samples after each
// Record(). Callers still use CUDAPortMonitor::FetchTimeSeries() unchanged.
class FusedMultiPortMonitor
{
public:
    FusedMultiPortMonitor(Engine_CUDA* eng,
                          const std::vector<CUDAPortMonitor*>& monitors,
                          size_t expected_steps);
    ~FusedMultiPortMonitor();

    void Record(unsigned int numTS);
    // Graph-capturable recording reading sample index from *d_step.
    // If d_bump_after is non-null, writes (*d_bump_after) = (*d_step) + 1.
    void RecordDevice(const uint32_t* d_step, uint32_t* d_bump_after = nullptr);
    void AdvanceStepHost(size_t n);
    void SetStream(cudaStream_t s) { m_stream = s; }
    int  GetNumPorts() const { return m_n_ports; }

private:
    Engine_CUDA* m_eng;
    cudaStream_t m_stream;
    std::vector<CUDAPortMonitor*> m_monitors;   // borrowed

    // Concatenated entries: 6 uints per entry = {i, j, k, comp, sign, packed},
    // packed = (port_idx & 0xFFFF) | (field_type << 16)  (field 0=V, 1=C).
    unsigned int* d_entries = nullptr;
    size_t        m_n_entries = 0;

    // Pointer tables, one slot per port → that port's d_volt_ts / d_curr_ts.
    float**       d_v_ts_ptrs = nullptr;
    float**       d_c_ts_ptrs = nullptr;
    int           m_n_ports = 0;

    size_t        m_step = 0;
};
