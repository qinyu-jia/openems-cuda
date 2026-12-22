#include "engine_cuda.h"
#include <chrono>
#include <cstdlib>
#include <iostream>
#include "FDTD/operator.h"
#include "FDTD/extensions/operator_extension.h"
#include "FDTD/extensions/engine_extension.h"
#include "FDTD/extensions/operator_ext_upml.h"
#include "FDTD/extensions/operator_ext_excitation.h"

// CUDA extensions (defined in extensions/)
#include "engine_ext_cuda_pml.h"
#include "engine_ext_cuda_exc.h"
#include "engine_ext_cuda_mur_abc.h"
#include "engine_ext_cuda_lumpedrlc.h"
#include "cuda_port_monitor.h"
#include "cuda_nf2ff.h"
#include "cuda_energy_monitor.h"

using std::cout;
using std::endl;

// ── helper macro ─────────────────────────────────────────────────────────────
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                          \
                    __FILE__, __LINE__, cudaGetErrorString(_e));                 \
            throw std::runtime_error(cudaGetErrorString(_e));                   \
        }                                                                       \
    } while (0)

// ── Yee kernel: voltage update ───────────────────────────────────────────────
//
// One thread per (i,j,k) cell.  Updates all three E-field components.
// Read-only arrays (vv, vi, curr) use __ldg() for L1 texture cache.
//
// Boundary handling: the original CPU code uses shift[n] = pos[n], which
// equals 0 at the domain edge and 1 elsewhere — preventing out-of-bounds
// access.  We replicate this with si/sj/sk integer flags.
__global__ void update_voltages_kernel(
    float* __restrict__       volt,
    const float* __restrict__ curr,
    const float* __restrict__ vv,
    const float* __restrict__ vi,
    uint32_t Nx, uint32_t Ny, uint32_t Nz)
{
    const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t j = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= Nx || j >= Ny || k >= Nz) return;

    const size_t Njk  = (size_t)Ny * Nz;
    const size_t Nijk = (size_t)Nx * Njk;

    // Flat index helper (N-I-J-K layout)
    auto I = [Njk, Nijk, Nz](uint32_t n, uint32_t x, uint32_t y, uint32_t z) -> size_t {
        return (size_t)n * Nijk + (size_t)x * Njk + (size_t)y * Nz + (size_t)z;
    };

    const int si = (i > 0) ? 1 : 0;
    const int sj = (j > 0) ? 1 : 0;
    const int sk = (k > 0) ? 1 : 0;

    // Ex update: curl Hy,Hz around x-edge
    volt[I(0,i,j,k)] = __ldg(&vv[I(0,i,j,k)]) * volt[I(0,i,j,k)]
        + __ldg(&vi[I(0,i,j,k)]) * (
              curr[I(2, i, j,    k   )]
            - curr[I(2, i, j-sj, k   )]
            - curr[I(1, i, j,    k   )]
            + curr[I(1, i, j,    k-sk)]);

    // Ey update: curl Hx,Hz around y-edge
    volt[I(1,i,j,k)] = __ldg(&vv[I(1,i,j,k)]) * volt[I(1,i,j,k)]
        + __ldg(&vi[I(1,i,j,k)]) * (
              curr[I(0, i,    j, k   )]
            - curr[I(0, i,    j, k-sk)]
            - curr[I(2, i,    j, k   )]
            + curr[I(2, i-si, j, k   )]);

    // Ez update: curl Hx,Hy around z-edge
    volt[I(2,i,j,k)] = __ldg(&vv[I(2,i,j,k)]) * volt[I(2,i,j,k)]
        + __ldg(&vi[I(2,i,j,k)]) * (
              curr[I(1, i,    j,    k)]
            - curr[I(1, i-si, j,    k)]
            - curr[I(0, i,    j,    k)]
            + curr[I(0, i,    j-sj, k)]);
}

// ── Yee kernel: current update ───────────────────────────────────────────────
//
// Current update does not touch the last cell in each direction (the original
// code iterates [0..Nx-1) × [0..Ny-1) × [0..Nz-1)).  We guard with
// (i < Nx-1 && j < Ny-1 && k < Nz-1).
__global__ void update_currents_kernel(
    float* __restrict__       curr,
    const float* __restrict__ volt,
    const float* __restrict__ ii,
    const float* __restrict__ iv,
    uint32_t Nx, uint32_t Ny, uint32_t Nz)
{
    const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t j = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t i = blockIdx.z * blockDim.z + threadIdx.z;
    // current update: [0, Nx-1) x [0, Ny-1) x [0, Nz-1)
    if (i >= Nx - 1 || j >= Ny - 1 || k >= Nz - 1) return;

    const size_t Njk  = (size_t)Ny * Nz;
    const size_t Nijk = (size_t)Nx * Njk;

    auto I = [Njk, Nijk, Nz](uint32_t n, uint32_t x, uint32_t y, uint32_t z) -> size_t {
        return (size_t)n * Nijk + (size_t)x * Njk + (size_t)y * Nz + (size_t)z;
    };

    // Hx update: curl Ey,Ez around x-face
    curr[I(0,i,j,k)] = __ldg(&ii[I(0,i,j,k)]) * curr[I(0,i,j,k)]
        + __ldg(&iv[I(0,i,j,k)]) * (
              volt[I(2, i, j,   k  )]
            - volt[I(2, i, j+1, k  )]
            - volt[I(1, i, j,   k  )]
            + volt[I(1, i, j,   k+1)]);

    // Hy update: curl Ex,Ez around y-face
    curr[I(1,i,j,k)] = __ldg(&ii[I(1,i,j,k)]) * curr[I(1,i,j,k)]
        + __ldg(&iv[I(1,i,j,k)]) * (
              volt[I(0, i,   j, k  )]
            - volt[I(0, i,   j, k+1)]
            - volt[I(2, i,   j, k  )]
            + volt[I(2, i+1, j, k  )]);

    // Hz update: curl Ex,Ey around z-face
    curr[I(2,i,j,k)] = __ldg(&ii[I(2,i,j,k)]) * curr[I(2,i,j,k)]
        + __ldg(&iv[I(2,i,j,k)]) * (
              volt[I(1, i,   j,   k)]
            - volt[I(1, i+1, j,   k)]
            - volt[I(0, i,   j,   k)]
            + volt[I(0, i,   j+1, k)]);
}

// ── Engine_CUDA implementation ────────────────────────────────────────────────

Engine_CUDA* Engine_CUDA::New(const Operator* op, int gpu_id, cudaStream_t stream)
{
    cout << "Create CUDA FDTD engine (GPU " << gpu_id << ")" << endl;
    Engine_CUDA* e = new Engine_CUDA(op, gpu_id, stream);
    e->Init();
    return e;
}

Engine_CUDA::Engine_CUDA(const Operator* op, int gpu_id, cudaStream_t stream)
    : Engine(op), m_gpu_id(gpu_id), m_stream(stream), m_owns_stream(false)
{
    // BASIC tells Engine_Extension_Dispatcher to call Apply2VoltagesImpl<Engine>()
    // which uses virtual GetVolt()/SetVolt() calls — our overrides copy GPU↔CPU.
    m_type = BASIC;
}

Engine_CUDA::~Engine_CUDA()
{
    Reset();
}

void Engine_CUDA::Init()
{
    CUDA_CHECK(cudaSetDevice(m_gpu_id));

    // Create a dedicated stream if the caller didn't provide one
    if (m_stream == 0) {
        CUDA_CHECK(cudaStreamCreate(&m_stream));
        m_owns_stream = true;
    }

    numTS = 0;

    const uint32_t Nx = numLines[0], Ny = numLines[1], Nz = numLines[2];

    // Allocate CPU-side mirror arrays (for DownloadFields and processing probes).
    // volt_ptr and curr_ptr are inherited from Engine; we allocate them here
    // instead of calling Engine::Init() to avoid creating CPU extensions.
    volt_ptr = new ArrayLib::ArrayNIJK<FDTD_FLOAT>("volt", numLines);
    curr_ptr = new ArrayLib::ArrayNIJK<FDTD_FLOAT>("curr", numLines);

    // Allocate GPU field arrays (initialised to zero by CudaArray::alloc)
    d_volt.alloc(3, Nx, Ny, Nz);
    d_curr.alloc(3, Nx, Ny, Nz);

    // Upload operator coefficients to GPU.
    // Operator_SSE_Compressed stores coefficients in a compressed format and
    // leaves vv_ptr/vi_ptr/ii_ptr/iv_ptr as NULL.  Use the virtual GetVV/GetVI/
    // GetII/GetIV accessors to materialise a dense ArrayNIJK copy, then upload.
    if (Op->vv_ptr && Op->vi_ptr && Op->ii_ptr && Op->iv_ptr) {
        // Fast path: dense arrays already exist (plain Operator or Operator_sse)
        d_vv.alloc(3, Nx, Ny, Nz);  d_vv.upload(*Op->vv_ptr, m_stream);
        d_vi.alloc(3, Nx, Ny, Nz);  d_vi.upload(*Op->vi_ptr, m_stream);
        d_ii.alloc(3, Nx, Ny, Nz);  d_ii.upload(*Op->ii_ptr, m_stream);
        d_iv.alloc(3, Nx, Ny, Nz);  d_iv.upload(*Op->iv_ptr, m_stream);
    } else {
        // Slow path: extract via virtual accessors (handles compressed operators)
        auto build = [&](CudaArray<FDTD_FLOAT>& dst,
                         FDTD_FLOAT (Operator::*getter)(unsigned int, unsigned int, unsigned int, unsigned int) const) {
            ArrayLib::ArrayNIJK<FDTD_FLOAT> tmp("coeff", numLines);
            for (uint32_t n = 0; n < 3; ++n)
                for (uint32_t x = 0; x < Nx; ++x)
                    for (uint32_t y = 0; y < Ny; ++y)
                        for (uint32_t z = 0; z < Nz; ++z)
                            tmp(n, x, y, z) = (Op->*getter)(n, x, y, z);
            dst.alloc(3, Nx, Ny, Nz);
            dst.upload(tmp, m_stream);
        };
        build(d_vv, &Operator::GetVV);
        build(d_vi, &Operator::GetVI);
        build(d_ii, &Operator::GetII);
        build(d_iv, &Operator::GetIV);
    }
    // Build extension chain (CUDA-aware variants where available)
    InitExtensions();
    SortExtensionByPriority();
}

void Engine_CUDA::InitExtensions()
{
    // Walk operator extensions and create matching GPU engine extensions.
    // Known types get CUDA implementations; unknown types fall back to CPU
    // (requiring a field sync each call — safe but slow).
    for (size_t n = 0; n < Op->GetNumberOfExtentions(); ++n)
    {
        Operator_Extension* op_ext = Op->GetExtension(n);

        Engine_Extension* eng_ext = nullptr;

        if (auto* upml = dynamic_cast<Operator_Ext_UPML*>(op_ext))
        {
            eng_ext = new Engine_Ext_CUDA_PML(upml, this);
        }
        else if (auto* exc = dynamic_cast<Operator_Ext_Excitation*>(op_ext))
        {
            eng_ext = new Engine_Ext_CUDA_Exc(exc, this);
        }
        else if (auto* mur = dynamic_cast<Operator_Ext_Mur_ABC*>(op_ext))
        {
            eng_ext = new Engine_Ext_CUDA_Mur_ABC(mur, this);
        }
        else if (auto* rlc = dynamic_cast<Operator_Ext_LumpedRLC*>(op_ext))
        {
            eng_ext = new Engine_Ext_CUDA_LumpedRLC(rlc, this);
        }
        else
        {
            // CPU fallback: use the operator extension's own factory.
            eng_ext = op_ext->CreateEngineExtention();
        }

        if (eng_ext)
        {
            eng_ext->SetEngine(this);
            m_Eng_exts.push_back(eng_ext);
        }
    }
}

void Engine_CUDA::SetPortMonitor(CUDAPortMonitor* mon, unsigned int record_interval)
{
    delete m_fused_port_mon; m_fused_port_mon = nullptr;
    m_port_monitors.clear();
    if (mon)
        m_port_monitors.push_back(mon);
    m_port_interval = std::max(1u, record_interval);
}

void Engine_CUDA::AddPortMonitor(CUDAPortMonitor* mon, unsigned int record_interval)
{
    delete m_fused_port_mon; m_fused_port_mon = nullptr;
    if (mon)
        m_port_monitors.push_back(mon);
    m_port_interval = std::max(1u, record_interval);
}

void Engine_CUDA::ClearPortMonitors()
{
    delete m_fused_port_mon; m_fused_port_mon = nullptr;
    m_port_monitors.clear();
}

void Engine_CUDA::BuildFusedPortMonitor(size_t expected_steps)
{
    delete m_fused_port_mon; m_fused_port_mon = nullptr;
    if (expected_steps == 0 || m_port_monitors.empty()) return;
    m_fused_port_mon = new FusedMultiPortMonitor(this, m_port_monitors, expected_steps);
}

void Engine_CUDA::SetNF2FF(CUDANF2FF* nf2ff, unsigned int interval)
{
    m_nf2ff = nf2ff;
    m_nf2ff_interval = std::max(1u, interval);
}

void Engine_CUDA::SetTimestepCallback(std::function<void(unsigned int)> cb, unsigned int interval)
{
    m_ts_callback = std::move(cb);
    m_ts_callback_interval = std::max(1u, interval);
}

void Engine_CUDA::SetEnergyMonitor(CUDAEnergyMonitor* mon)
{
    m_energy_monitor = mon;
}

void Engine_CUDA::SetStreamForBatch(cudaStream_t stream)
{
    m_orig_stream = m_stream;
    m_stream = stream;
    for (auto* ext : m_Eng_exts)
    {
        if (auto* pml = dynamic_cast<Engine_Ext_CUDA_PML*>(ext))
            pml->SetStream(stream);
        else if (auto* exc = dynamic_cast<Engine_Ext_CUDA_Exc*>(ext))
            exc->SetStream(stream);
        else if (auto* mur = dynamic_cast<Engine_Ext_CUDA_Mur_ABC*>(ext))
            mur->SetStream(stream);
        else if (auto* rlc = dynamic_cast<Engine_Ext_CUDA_LumpedRLC*>(ext))
            rlc->SetStream(stream);
    }
    for (auto* pm : m_port_monitors) pm->SetStream(stream);
    if (m_fused_port_mon) m_fused_port_mon->SetStream(stream);
    if (m_nf2ff)        m_nf2ff->SetStream(stream);
    if (m_energy_monitor) m_energy_monitor->SetStream(stream);
}

void Engine_CUDA::RestoreStream()
{
    if (m_orig_stream == 0) return;
    m_stream = m_orig_stream;
    m_orig_stream = 0;
    for (auto* ext : m_Eng_exts)
    {
        if (auto* pml = dynamic_cast<Engine_Ext_CUDA_PML*>(ext))
            pml->SetStream(m_stream);
        else if (auto* exc = dynamic_cast<Engine_Ext_CUDA_Exc*>(ext))
            exc->SetStream(m_stream);
        else if (auto* mur = dynamic_cast<Engine_Ext_CUDA_Mur_ABC*>(ext))
            mur->SetStream(m_stream);
        else if (auto* rlc = dynamic_cast<Engine_Ext_CUDA_LumpedRLC*>(ext))
            rlc->SetStream(m_stream);
    }
    for (auto* pm : m_port_monitors) pm->SetStream(m_stream);
    if (m_fused_port_mon) m_fused_port_mon->SetStream(m_stream);
    if (m_nf2ff)        m_nf2ff->SetStream(m_stream);
    if (m_energy_monitor) m_energy_monitor->SetStream(m_stream);
}

void Engine_CUDA::Reset()
{
    if (m_gpu_id >= 0) cudaSetDevice(m_gpu_id);

    DestroyStepGraph();

    delete m_fused_port_mon;
    m_fused_port_mon = nullptr;

    d_volt.free();
    d_curr.free();
    d_vv.free(); d_vi.free();
    d_ii.free(); d_iv.free();

    if (m_owns_stream && m_stream) {
        cudaStreamDestroy(m_stream);
        m_stream = 0;
        m_owns_stream = false;
    }

    ClearExtensions();
}

// ── Yee update dispatchers ────────────────────────────────────────────────────

void Engine_CUDA::UpdateVoltages(unsigned int /*startX*/, unsigned int /*numX*/)
{
    // Launch over the full grid; the kernel handles boundary guards internally.
    const uint32_t Nx = numLines[0], Ny = numLines[1], Nz = numLines[2];
    // N-I-J-K layout has K contiguous, so map threadIdx.x to k for coalesced
    // warp loads/stores.  The previous x->i mapping forced warp lanes to stride
    // by Ny*Nz floats through memory.
    dim3 block(32, 4, 2);
    dim3 grid((Nz + block.x - 1) / block.x,
              (Ny + block.y - 1) / block.y,
              (Nx + block.z - 1) / block.z);

    update_voltages_kernel<<<grid, block, 0, m_stream>>>(
        d_volt.data(), d_curr.data(),
        d_vv.data(),   d_vi.data(),
        Nx, Ny, Nz);
}

void Engine_CUDA::UpdateCurrents(unsigned int /*startX*/, unsigned int /*numX*/)
{
    const uint32_t Nx = numLines[0], Ny = numLines[1], Nz = numLines[2];
    dim3 block(32, 4, 2);
    dim3 grid((Nz + block.x - 1) / block.x,
              (Ny + block.y - 1) / block.y,
              (Nx + block.z - 1) / block.z);

    update_currents_kernel<<<grid, block, 0, m_stream>>>(
        d_curr.data(), d_volt.data(),
        d_ii.data(),   d_iv.data(),
        Nx, Ny, Nz);
}

// ── Main time-stepping loop ───────────────────────────────────────────────────
//
// Mirrors Engine::IterateTS but keeps everything async on m_stream.
// The caller must cudaStreamSynchronize if it needs to read results.
bool Engine_CUDA::IterateTS(unsigned int iterTS)
{
    cudaSetDevice(m_gpu_id);
    for (unsigned int iter = 0; iter < iterTS; ++iter)
    {
        DoPreVoltageUpdates();
        UpdateVoltages(0, numLines[0]);
        DoPostVoltageUpdates();
        // Sync before CPU extensions (e.g. MUR) call GetVolt()/SetVolt().
        // DoPostVoltageUpdates() may also queue GPU work on m_stream — sync covers that too.
        cudaStreamSynchronize(m_stream);
        Apply2Voltages();

        DoPreCurrentUpdates();
        UpdateCurrents(0, numLines[0] - 1);
        DoPostCurrentUpdates();
        cudaStreamSynchronize(m_stream);
        Apply2Current();

        ++numTS;

        // In-memory monitoring (no file I/O) — fused path if available.
        if (numTS % m_port_interval == 0) {
            if (m_fused_port_mon) {
                m_fused_port_mon->Record(numTS);
            } else {
                for (auto* pm : m_port_monitors)
                    pm->Record(numTS);
            }
        }

        if (m_nf2ff && (numTS % m_nf2ff_interval == 0))
            m_nf2ff->AccumulateFields(numTS);

        if (m_ts_callback && (numTS % m_ts_callback_interval == 0))
            m_ts_callback(numTS);
    }
    return true;
}

void Engine_CUDA::DestroyStepGraph()
{
    if (m_one_step_exec)  { cudaGraphExecDestroy(m_one_step_exec);  m_one_step_exec  = nullptr; }
    if (m_chunk_exec)     { cudaGraphExecDestroy(m_chunk_exec);     m_chunk_exec     = nullptr; }
    if (m_one_step_graph) { cudaGraphDestroy(m_one_step_graph);     m_one_step_graph = nullptr; }
    if (m_chunk_graph)    { cudaGraphDestroy(m_chunk_graph);        m_chunk_graph    = nullptr; }
    if (d_numTS)          { cudaFree(d_numTS);                      d_numTS          = nullptr; }
    m_graph_chunk_steps = 0;
    m_step_graph_ready  = false;
}

bool Engine_CUDA::InitStepGraph(unsigned int chunk_steps)
{
    if (m_step_graph_ready) return true;
    if (m_step_graph_failed) return false;

    const char* env_sg = std::getenv("OPENEMS_CUDA_SINGLE_GRAPH");
    if (env_sg && env_sg[0] == '0') return false;
    if (std::getenv("ENGINE_CUDA_PROFILE") != nullptr) return false;
    if (!m_fused_port_mon || m_port_interval != 1 || m_nf2ff || m_ts_callback)
        return false;

    // Verify all extensions are graph-capturable GPU-native extensions.
    std::vector<Engine_Ext_CUDA_Exc*> exc_exts;
    for (auto* ext : m_Eng_exts) {
        if (dynamic_cast<Engine_Ext_CUDA_PML*>(ext)) continue;
        if (auto* exc = dynamic_cast<Engine_Ext_CUDA_Exc*>(ext)) {
            exc_exts.push_back(exc);
            continue;
        }
        if (auto* rlc = dynamic_cast<Engine_Ext_CUDA_LumpedRLC*>(ext)) {
            if (rlc->GetCount() == 0) continue;
            return false;
        }
        return false;
    }

    if (const char* env_u = std::getenv("OPENEMS_CUDA_GRAPH_UNROLL")) {
        int u = std::atoi(env_u);
        if (u >= 1 && u <= 100) chunk_steps = (unsigned int)u;
    }
    if (chunk_steps < 1) chunk_steps = 1;

    cudaSetDevice(m_gpu_id);
    if (!d_numTS) {
        if (cudaMalloc(&d_numTS, sizeof(uint32_t)) != cudaSuccess) {
            m_step_graph_failed = true;
            return false;
        }
    }
    uint32_t ts0 = numTS;
    CUDA_CHECK(cudaMemcpyAsync(d_numTS, &ts0, sizeof(uint32_t), cudaMemcpyHostToDevice, m_stream));
    CUDA_CHECK(cudaStreamSynchronize(m_stream));

    auto emit_one_step = [&]() {
        DoPreVoltageUpdates();
        UpdateVoltages(0, numLines[0]);
        DoPostVoltageUpdates();
        for (auto* exc : exc_exts)
            exc->Apply2VoltagesDevice(d_numTS);

        DoPreCurrentUpdates();
        UpdateCurrents(0, numLines[0] - 1);
        DoPostCurrentUpdates();
        for (auto* exc : exc_exts)
            exc->Apply2CurrentDevice(d_numTS);

        m_fused_port_mon->RecordDevice(d_numTS, d_numTS);
    };

    auto capture_n = [&](cudaGraph_t& g, cudaGraphExec_t& exec, unsigned int n) -> cudaError_t {
        cudaError_t err = cudaStreamBeginCapture(m_stream, cudaStreamCaptureModeThreadLocal);
        if (err != cudaSuccess) return err;
        for (unsigned int i = 0; i < n; ++i)
            emit_one_step();
        err = cudaStreamEndCapture(m_stream, &g);
        if (err != cudaSuccess) return err;
        return cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0);
    };

    cudaError_t err = capture_n(m_one_step_graph, m_one_step_exec, 1);
    if (err == cudaSuccess && chunk_steps > 1) {
        err = capture_n(m_chunk_graph, m_chunk_exec, chunk_steps);
    }
    if (err != cudaSuccess) {
        fprintf(stderr, "[Engine_CUDA] step graph capture failed (%s); falling back\n",
                cudaGetErrorString(err));
        DestroyStepGraph();
        m_step_graph_failed = true;
        return false;
    }

    m_graph_chunk_steps = chunk_steps;
    m_step_graph_ready = true;
    return true;
}

bool Engine_CUDA::LaunchStepChunk(unsigned int steps)
{
    if (!m_step_graph_ready || steps == 0) return false;
    unsigned int rem = steps;
    if (m_chunk_exec && m_graph_chunk_steps > 1) {
        while (rem >= m_graph_chunk_steps) {
            CUDA_CHECK(cudaGraphLaunch(m_chunk_exec, m_stream));
            rem -= m_graph_chunk_steps;
        }
    }
    while (rem > 0) {
        CUDA_CHECK(cudaGraphLaunch(m_one_step_exec, m_stream));
        --rem;
    }
    numTS += steps;
    if (m_fused_port_mon)
        m_fused_port_mon->AdvanceStepHost(steps);
    return true;
}

bool Engine_CUDA::IterateTS_Async(unsigned int iterTS)
{
    cudaSetDevice(m_gpu_id);

    const bool prof = std::getenv("ENGINE_CUDA_PROFILE") != nullptr;
    if (!prof && InitStepGraph(100)) {
        const unsigned int check_interval =
            m_energy_monitor ? m_energy_monitor->GetCheckInterval() : m_graph_chunk_steps;
        unsigned int done = 0;
        while (done < iterTS) {
            unsigned int do_steps = std::min(check_interval, iterTS - done);
            LaunchStepChunk(do_steps);
            done += do_steps;
            if (m_energy_monitor && m_energy_monitor->CheckConvergence(numTS))
                break;
        }
        CUDA_CHECK(cudaStreamSynchronize(m_stream));
        DestroyStepGraph();
        return true;
    }

    constexpr int kProfStages = 10;
    cudaEvent_t ev[kProfStages + 1] = {};
    double t_acc[kProfStages] = {};
    int prof_ok[kProfStages] = {};
    double t_energy_wall_ms = 0.0;
    int n_energy_checks = 0;
    if (prof)
    {
        std::cout << "[Engine_CUDA prof] grid=" << numLines[0] << "x" << numLines[1] << "x" << numLines[2]
                  << " exts=" << m_Eng_exts.size() << ":";
        for (auto* ext : m_Eng_exts)
            std::cout << " [" << ext->GetExtensionName() << "]";
        std::cout << "\n";
        for (int i = 0; i <= kProfStages; ++i)
            cudaEventCreate(&ev[i]);
    }
    auto add_ev = [&](int idx) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, ev[idx], ev[idx + 1]) == cudaSuccess) {
            t_acc[idx] += ms;
            ++prof_ok[idx];
        }
    };

    for (unsigned int iter = 0; iter < iterTS; ++iter)
    {
        if (prof) cudaEventRecord(ev[0], m_stream);
        DoPreVoltageUpdates();
        if (prof) cudaEventRecord(ev[1], m_stream);
        UpdateVoltages(0, numLines[0]);
        if (prof) cudaEventRecord(ev[2], m_stream);
        DoPostVoltageUpdates();
        if (prof) cudaEventRecord(ev[3], m_stream);
        Apply2Voltages();
        if (prof) cudaEventRecord(ev[4], m_stream);

        DoPreCurrentUpdates();
        if (prof) cudaEventRecord(ev[5], m_stream);
        UpdateCurrents(0, numLines[0] - 1);
        if (prof) cudaEventRecord(ev[6], m_stream);
        DoPostCurrentUpdates();
        if (prof) cudaEventRecord(ev[7], m_stream);
        Apply2Current();
        if (prof) cudaEventRecord(ev[8], m_stream);

        ++numTS;

        if (numTS % m_port_interval == 0) {
            if (m_fused_port_mon) {
                m_fused_port_mon->Record(numTS);
            } else {
                for (auto* pm : m_port_monitors)
                    pm->Record(numTS);
            }
        }
        if (prof) cudaEventRecord(ev[9], m_stream);

        if (m_nf2ff && (numTS % m_nf2ff_interval == 0))
            m_nf2ff->AccumulateFields(numTS);
        if (prof) cudaEventRecord(ev[10], m_stream);

        if (m_ts_callback && (numTS % m_ts_callback_interval == 0))
            m_ts_callback(numTS);

        bool converged = false;
        if (m_energy_monitor) {
            if (prof) {
                auto te0 = std::chrono::steady_clock::now();
                converged = m_energy_monitor->CheckConvergence(numTS);
                auto te1 = std::chrono::steady_clock::now();
                double dms = std::chrono::duration<double, std::milli>(te1 - te0).count();
                if (dms > 0.05) { t_energy_wall_ms += dms; ++n_energy_checks; }
            } else {
                converged = m_energy_monitor->CheckConvergence(numTS);
            }
        }

        if (prof) {
            cudaEventSynchronize(ev[kProfStages]);
            for (int s = 0; s < kProfStages; ++s) add_ev(s);
        }

        if (converged) break;
    }

    if (prof)
    {
        const char* names[kProfStages] = {
            "PreV_PML", "Yee_V", "PostV_PML", "Exc_V",
            "PreC_PML", "Yee_C", "PostC_PML", "Exc_C",
            "Port", "NF2FF"
        };
        double sum_ms = 0.0;
        std::cout << "[Engine_CUDA prof] " << numTS << " steps (valid=" << prof_ok[0] << "):\n";
        for (int s = 0; s < kProfStages; ++s) {
            std::cout << "  " << names[s] << "=" << t_acc[s] << " ms ("
                      << (prof_ok[s] ? (t_acc[s] * 1000.0 / prof_ok[s]) : 0.0) << " us/step)\n";
            sum_ms += t_acc[s];
        }
        std::cout << "  SUM_GPU_STAGES=" << sum_ms << " ms (" << (sum_ms * 1000.0 / numTS)
                  << " us/step), energy_checks=" << n_energy_checks
                  << " (" << t_energy_wall_ms << " ms)\n";
        for (int i = 0; i <= kProfStages; ++i)
            cudaEventDestroy(ev[i]);
    }

    return true;
}

// ── Field download ────────────────────────────────────────────────────────────

void Engine_CUDA::DownloadFields()
{
    // Ensure CPU arrays exist (they do — inherited from Engine::Init via volt_ptr)
    if (!volt_ptr || !curr_ptr) return;
    cudaSetDevice(m_gpu_id);
    d_volt.download(*volt_ptr, m_stream);
    d_curr.download(*curr_ptr, m_stream);
    cudaStreamSynchronize(m_stream);
}

// ── Single-element field accessors ───────────────────────────────────────────
// These do synchronous per-element GPU↔CPU transfers.
// Used by processing probes and CPU-fallback extensions — infrequent.

FDTD_FLOAT Engine_CUDA::GetVolt(unsigned int n, unsigned int x,
                                 unsigned int y, unsigned int z) const
{
    if (m_field_cache && volt_ptr) {
        return (*volt_ptr)(n, x, y, z);
    }
    FDTD_FLOAT v;
    size_t flat = d_volt.idx(n, x, y, z);
    cudaMemcpy(&v, d_volt.data() + flat, sizeof(FDTD_FLOAT),
               cudaMemcpyDeviceToHost);
    return v;
}

void Engine_CUDA::SetVolt(unsigned int n, unsigned int x,
                           unsigned int y, unsigned int z, FDTD_FLOAT value)
{
    size_t flat = d_volt.idx(n, x, y, z);
    cudaMemcpy(d_volt.data() + flat, &value, sizeof(FDTD_FLOAT),
               cudaMemcpyHostToDevice);
}

FDTD_FLOAT Engine_CUDA::GetCurr(unsigned int n, unsigned int x,
                                 unsigned int y, unsigned int z) const
{
    if (m_field_cache && curr_ptr) {
        return (*curr_ptr)(n, x, y, z);
    }
    FDTD_FLOAT v;
    size_t flat = d_curr.idx(n, x, y, z);
    cudaMemcpy(&v, d_curr.data() + flat, sizeof(FDTD_FLOAT),
               cudaMemcpyDeviceToHost);
    return v;
}

void Engine_CUDA::SetCurr(unsigned int n, unsigned int x,
                           unsigned int y, unsigned int z, FDTD_FLOAT value)
{
    size_t flat = d_curr.idx(n, x, y, z);
    cudaMemcpy(d_curr.data() + flat, &value, sizeof(FDTD_FLOAT),
               cudaMemcpyHostToDevice);
}

FDTD_FLOAT Engine_CUDA::GetVolt(unsigned int n, const unsigned int pos[3]) const
{
    return GetVolt(n, pos[0], pos[1], pos[2]);
}
void Engine_CUDA::SetVolt(unsigned int n, const unsigned int pos[3], FDTD_FLOAT v)
{
    SetVolt(n, pos[0], pos[1], pos[2], v);
}
FDTD_FLOAT Engine_CUDA::GetCurr(unsigned int n, const unsigned int pos[3]) const
{
    return GetCurr(n, pos[0], pos[1], pos[2]);
}
void Engine_CUDA::SetCurr(unsigned int n, const unsigned int pos[3], FDTD_FLOAT v)
{
    SetCurr(n, pos[0], pos[1], pos[2], v);
}
