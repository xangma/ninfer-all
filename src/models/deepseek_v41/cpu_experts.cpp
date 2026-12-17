#include "models/deepseek_v41/cpu_experts.h"

#include "core/cpu_spin_pool.h"
#include "core/expert_split.h"
#include "core/qtype.h"
#include "ops/linear/gguf/ggml_bridge.h"
#include "ops/linear/gguf/gguf_linear.h"
// After the bridge, which brings the CUDA host definitions fixed_point.cuh's qualifiers need.
#include "ops/common/fixed_point.cuh"

#include <algorithm>
#if defined(__x86_64__) || defined(_M_X64)
#    include <emmintrin.h>
#endif
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace ninfer::models::deepseek_v41 {
namespace {

namespace gguf = ops::gguf;

// Down tasks own disjoint rows of every CPU expert, so no two tasks add to the same sums.
// Keep each task a multiple of 16 rows (64 bytes of FP32 output).
constexpr int kRowQuantum = 16;

template <class Job>
void run(CpuSpinPool* pool, std::size_t count, Job&& job,
         const std::function<void()>* submit = nullptr) {
    if (pool && submit) { return pool->run(count, job, *submit); }
    if (pool) { return pool->run(count, job); }
    for (std::size_t i = 0; i < count; ++i) { job(i); }
}

} // namespace

CpuExperts::CpuExperts(std::vector<CpuExpertLayer> layers, int hidden, int width, int top_k,
                       float limit)
    : layers_(std::move(layers)), hidden_(hidden), width_(width), top_k_(top_k), limit_(limit),
      backend_(ops::gguf_cpu_backend_selected(ops::GgufCpuBackend::Automatic)) {
    if (hidden <= 0 || width <= 0 || hidden % 32 != 0 || width % 32 != 0 || top_k <= 0 ||
        !(limit > 0)) {
        throw std::invalid_argument("DeepSeek-V4.1 CPU experts: invalid expert geometry");
    }
}

bool CpuExperts::computes(const CpuExpertLayer& layer, int hidden, int width) noexcept {
    const auto fits = [](QType format, int k) {
        return ops::gguf_cpu_supported(format) && k % gguf_block_shape(format).elements == 0;
    };
    return fits(layer.gate_up, hidden) && fits(layer.down, width);
}

std::size_t CpuExperts::activation_bytes(int tokens) const {
    return gguf::vector_activation_bytes(hidden_, tokens);
}
std::size_t CpuExperts::weight_bytes(int tokens) const { return std::size_t(tokens) * top_k_ * 4; }
std::size_t CpuExperts::input_bytes() const {
    return activation_bytes(kMaxTokens) + weight_bytes(kMaxTokens) + scale_bytes(kMaxTokens);
}
std::size_t CpuExperts::product_bytes() const { return std::size_t(kMaxTokens) * hidden_ * 8; }

bool CpuExperts::supports(std::size_t layer) const {
    return layer < layers_.size() && computes(layers_[layer], hidden_, width_);
}

ExpertCpuProducts::Done CpuExperts::compute(const Work& work) {
    using Clock                 = std::chrono::steady_clock;
    const auto started          = Clock::now();
    const CpuExpertLayer& layer = layers_.at(work.layer);
    const int pairs  = int(work.ids.size());
    const int tokens = pairs / top_k_;
    if (pairs % top_k_ != 0 || tokens < 1 || tokens > kMaxTokens) {
        throw std::invalid_argument("DeepSeek-V4.1 CPU experts: a call of 1 to 64 tokens");
    }
    const auto* base    = reinterpret_cast<const std::uint8_t*>(work.inputs);
    const auto* codes   = reinterpret_cast<const std::int8_t*>(base);
    const auto* ds      = reinterpret_cast<const std::uint16_t*>(
        base + gguf::vector_activation_scales_offset(hidden_, tokens));
    const auto* weights = reinterpret_cast<const float*>(base + activation_bytes(tokens));
    const auto* scales  =
        reinterpret_cast<const float*>(base + activation_bytes(tokens) + weight_bytes(tokens));
    auto* sums = reinterpret_cast<std::uint64_t*>(work.products);


    const std::size_t count = work.experts.size();
    if (jobs_.size() < count) { jobs_.resize(count); }
    for (std::size_t i = 0; i < count; ++i) {
        Job& job   = jobs_[i];
        job.expert = work.experts[i];
        job.pairs.clear();
        job.tokens.clear();
        for (int p = 0; p < pairs; ++p) {
            if (work.ids[std::size_t(p)] != job.expert) { continue; }
            job.pairs.push_back(p);
            job.tokens.push_back(p / top_k_);
        }
        if (job.pairs.empty() || work.blobs[i].size() < 2) {
            throw std::invalid_argument("DeepSeek-V4.1 CPU experts: an expert without pairs or blobs");
        }
        job.gate_up = reinterpret_cast<const std::uint8_t*>(work.blobs[i][0]);
        job.down    = reinterpret_cast<const std::uint8_t*>(work.blobs[i][1]);
        const std::size_t n = job.pairs.size();
        job.input.fit(int(n), hidden_);
        job.middle.fit(int(n), width_);
        job.input.load_q8_1(layer.gate_up, codes, ds, job.tokens);
        job.middle.reset(layer.down, int(n));
        job.middle_bf16.resize(n * width_);
    }

    // Each worker owns whole 32-value quantization groups. Finish gate, up, SwiGLU and
    // quantization on those rows before handing the middle to the down projection.
    constexpr int kGroup = 32;
    std::vector<RowPart> parts;
    double cost = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double one = ExpertSplit::cpu_work(1.0, int(jobs_[i].pairs.size()));
        parts.push_back({width_, one});
        cost += one;
    }
    const std::uint32_t threads = work.pool ? work.pool->threads() : 1;
    // IQ1_M lookup work has a longer tail. Split its gate and up projections
    // into more pieces, keeping the same whole-group ownership.
    const auto lanes = layer.gate_up == QType::GGUF_IQ1_M ? 2 * threads : threads;
    auto tasks       = row_tasks(parts, lanes, kGroup);
    // Start the largest pieces first so the final workers have short pieces
    // left to steal. Tasks own disjoint quantization groups.
    std::sort(tasks.begin(), tasks.end(), [&](const RowTask& a, const RowTask& b) {
        return parts[a.part].cost * (a.end - a.begin) > parts[b.part].cost * (b.end - b.begin);
    });
    run(work.pool, tasks.size(), [&](std::size_t index) {
        const RowTask& task = tasks[index];
        Job& job            = jobs_[task.part];
        // Gate and up values are task-local. Only the middle crosses phases.
        // Keep the common narrow shapes private to the worker and reuse the
        // same cache lines when it takes its next tile.
        const int rows = task.end - task.begin;
        const std::size_t n = std::size_t(rows) * job.pairs.size();
        alignas(64) float small[2 * 512];
        std::vector<float> extra;
        if (n > 512) {
            extra.resize(2 * n);
        }
        float* gate = n <= 512 ? small : extra.data();
        float* up = gate + n;
        const auto* start = job.gate_up + std::size_t(task.begin) * layer.gate_up_row_bytes;
        const ops::GgufCpuMatrix g{layer.gate_up, start, layer.gate_up_row_bytes, rows, hidden_};
        const ops::GgufCpuMatrix u{
            layer.gate_up, start + std::size_t(width_) * layer.gate_up_row_bytes,
            layer.gate_up_row_bytes, rows, hidden_};
        ops::gguf_cpu_rows(g, job.input, 0, rows, gate, rows, backend_);
        ops::gguf_cpu_rows(u, job.input, 0, rows, up, rows, backend_);
        for (std::size_t j = 0; j < job.pairs.size(); ++j) {
            auto* middle = job.middle_bf16.data() + j * width_;
            ops::gguf_cpu_clamped_swiglu_bf16(gate + j * rows, up + j * rows, rows,
                scales[job.tokens[j]], limit_, middle + task.begin, backend_);
            job.middle.quantize_bf16(int(j), middle, task.begin / kGroup, task.end / kGroup);
        }
    }, work.submit);
    const auto rows_done = work.pool ? work.pool->finished() : Clock::now();
    const auto middle    = Clock::now();
    const RowPart down{hidden_, cost};
    // Each down task works on all CPU experts. Use finer pieces to limit
    // the cost of the last wave, still aligned to whole output cache lines.
    tasks = row_tasks(std::span(&down, 1), 2 * threads, kRowQuantum);
    run(work.pool, tasks.size(), [&](std::size_t index) {
        const int begin = tasks[index].begin;
        const int end   = tasks[index].end;
        // Clear only this worker's rows, in parallel with the other down tasks.
        for (int token = 0; token < tokens; ++token) {
            auto* row = sums + std::size_t(token) * hidden_;
            std::fill(row + begin, row + end, std::uint64_t{0});
        }
        for (std::size_t i = 0; i < count; ++i) {
            Job& job = jobs_[i];
            const int rows = end - begin;
            const std::size_t n = std::size_t(rows) * job.pairs.size();
            alignas(64) float small[512];
            std::vector<float> extra;
            if (n > 512) { extra.resize(n); }
            float* output = n <= 512 ? small : extra.data();
            const ops::GgufCpuMatrix w{layer.down, job.down + std::size_t(begin) * layer.down_row_bytes,
                                       layer.down_row_bytes, rows, width_};
            ops::gguf_cpu_rows(w, job.middle, 0, rows, output, rows, backend_);
            for (std::size_t j = 0; j < job.pairs.size(); ++j) {
                const float weight = weights[job.pairs[j]];
                const float* row = output + j * rows;
                std::uint64_t* sum = sums + std::size_t(job.tokens[j]) * hidden_ + begin;
#if defined(__x86_64__) || defined(_M_X64)
                // The product and power-of-two scale are exact in FP64. SSE2
                // converts to int64 with ties to even under the default MXCSR.
                if (_MM_GET_ROUNDING_MODE() == _MM_ROUND_NEAREST) {
                    const auto factor = _mm_set_sd(double(weight) * 0x1p32);
                    const auto limit = _mm_set_sd(double(ops::kFixedClamp));
                    const auto low = _mm_set_sd(-double(ops::kFixedClamp));
                    for (int r = 0; r < rows; ++r) {
                        const auto v = _mm_mul_sd(_mm_set_sd(double(row[r])), factor);
                        // maxsd selects its second argument on NaN.
                        const auto clipped = _mm_min_sd(_mm_max_sd(v, low), limit);
                        sum[r] += static_cast<std::uint64_t>(_mm_cvtsd_si64(clipped));
                    }
                    continue;
                }
#endif
                // Two's complement: the GPU's unsigned atomic additions, modulo 2^64.
                for (int r = 0; r < rows; ++r) {
                    sum[r] += static_cast<std::uint64_t>(ops::fixed_product(row[r], weight));
                }
            }
        }
    });
    const auto done = Clock::now();
    return {
        std::size_t(tokens) * hidden_ * 8,
        std::chrono::duration<double, std::micro>(rows_done - started + (done - middle)).count()};
}

} // namespace ninfer::models::deepseek_v41
