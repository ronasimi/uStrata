// src/poly/cpu_experts.cpp - see the header.
#include "cpu_experts.hpp"
#include "cpu_iq_avx2_8row.hpp"

#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <climits>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <mutex>
#include <numeric>
#include <utility>
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif

namespace strata::poly {
namespace {

// Rows of gate and up, and of down, a task.  With fewer tasks than several a thread, the last round left threads
// idle at the end of every layer: 64 rows gave Tiel's 512-row experts 8 tasks each, and its down products 32 tasks.
constexpr int kRowsPerTask = 32;
constexpr int kRowsStep = 4;   // a gate and up task's rows are a multiple of this, from it up to kRowsPerTask
constexpr int kRowsPerDownTask = 16;
constexpr int kRowsOnCaller = 4;   // up to this many rows' activations are quantized by the caller's thread
constexpr int kSpinsBeforeSleep = 20000;   // legacy fallback (~0.3-1 ms of pause instructions)
constexpr int kSpinCheckBatch = 256;       // check steady_clock every 256 pauses (~5-10 us)

int64_t cpu_spin_us() noexcept {
    static const int64_t us = []() -> int64_t {
        const char* v = std::getenv("STRATA_POLY_CPU_SPIN_US");
        if (v && *v) {
            const long long n = std::atoll(v);
            if (n <= 0) return 0;
            return n > 20000 ? 20000 : static_cast<int64_t>(n);
        }
#if defined(_WIN32)
        return 2500;
#else
        return 0;
#endif
    }();
    return us;
}

namespace Q = strata::quant;

// A weight type's rows: its dot product and the quantizer of the activations that product reads, from Strata's quant
// layer (src/quant) in the arithmetic this CPU's ggml-cpu build runs, so the products are the ones ggml-cpu gave.
// The layer has no rows for the float types (F32, F16, BF16): those are multiplied here, a value at a time, with the
// activations left as floats and the sum kept in a double.  That is not ggml-cpu's order of additions.
using ActFn = void (*)(const float* x, void* y, int64_t n);
using DotFn = void (*)(int n, float* s, const void* w, const void* a);

void act_floats(const float* x, void* y, int64_t n) { std::memcpy(y, x, (size_t) n * sizeof(float)); }

void dot_f32(int n, float* s, const void* w, const void* a) {
    const float* wf = (const float*) w;
    const float* af = (const float*) a;
    double acc = 0.0;
    for (int i = 0; i < n; ++i) acc += (double) wf[i] * af[i];
    *s = (float) acc;
}

void dot_f16(int n, float* s, const void* w, const void* a) {
    const uint16_t* wh = (const uint16_t*) w;
    const float* af = (const float*) a;
    double acc = 0.0;
    for (int i = 0; i < n; ++i) acc += (double) Q::fp16_to_fp32(wh[i]) * af[i];
    *s = (float) acc;
}

void dot_bf16(int n, float* s, const void* w, const void* a) {
    const uint16_t* wb = (const uint16_t*) w;
    const float* af = (const float*) a;
    double acc = 0.0;
    for (int i = 0; i < n; ++i) acc += (double) Q::f32_from_bits((uint32_t) wb[i] << 16) * af[i];
    *s = (float) acc;
}

struct Rows {
    DotFn dot = nullptr;
    Q::DotRowsFn dots = nullptr;   // the same products for several activation rows at once, where there is one
    ActFn act = nullptr;
    int blck = 1;          // values a block of the weights
    int act_blck = 1;      // values a block of the activations
    size_t act_block = 4;  // bytes a block of the activations
    int act_type = 0;      // which activations: two types with the same one share a row of them
    int weight_type = 0;   // ggml weight type id for 8-row AVX2 dispatch
    size_t row(int64_t n) const { return (size_t) (n / act_blck) * act_block; }
};

Rows rows_of(int type) {
    Rows r;
    const Q::TypeInfo* t = Q::type_info(type);
    if (t == nullptr) return r;
    r.weight_type = type;
    if (t->type == Q::Type::F32 || t->type == Q::Type::F16 || t->type == Q::Type::BF16) {
        r.dot = t->type == Q::Type::F32 ? dot_f32 : t->type == Q::Type::F16 ? dot_f16 : dot_bf16;
        r.act = act_floats;
        return r;
    }
    const Q::TypeInfo* a = t->has_dot ? Q::type_info(t->act) : nullptr;
    if (a == nullptr) return r;
    const Q::Arith arith = Q::default_arith();
    const Q::DotKernel* dot = Q::dot_kernel(t->type, arith);
    const Q::ActKernel* act = Q::act_kernel(t->act, arith);
    if (dot == nullptr || act == nullptr) return r;
    r.dot = dot->fn;
    r.dots = Q::dot_rows_kernel(t->type, arith);
    r.act = act->fn;
    r.blck = t->blck;
    r.act_blck = a->blck;
    r.act_block = a->bytes;
    r.act_type = (int) t->act;
    return r;
}

std::atomic<int> g_cpu_iq8_override{-1};

int cpu_iq8_min_m(int type, bool has_dots) noexcept {
    static const int env_min_m = [] {
        const char* v = std::getenv("STRATA_POLY_CPU_IQ8_MIN_M");
        if (v && *v) {
            const int n = std::atoi(v);
            if (n >= 1 && n <= 8) return n;
        }
        return 0;
    }();
    if (env_min_m > 0) return env_min_m;
    // Types without a 4-row dot_rows_kernel (Q2_K, Q4_K, Q5_K, Q6_K, IQ2_XS, IQ4_NL, IQ3_S, IQ4_XS) win starting at m >= 2;
    // Q4_0 (type 2) is already cheap at m=2..3 on Haswell DDR3 (-3.2% E2E on Gemma 4 at m=2) so restrict to m >= 5,
    // matching types with a fast 4-row dot_rows_kernel (Q3_K, IQ2_XXS, IQ3_XXS, IQ2_S).
    if (!has_dots || type == 10 || type == 12 || type == 13 || type == 14 || type == 17 || type == 20 ||
        type == 21 || type == 23)
        return 2;
    return 5;
}

inline void dot_uses(const Rows& t, int n, int m, float* out, const uint8_t* w, const void* const* a) noexcept {
    const int align_k = (t.weight_type == 2 || t.weight_type == 20) ? 32 : 256;
    if (m >= cpu_iq8_min_m(t.weight_type, t.dots != nullptr) && (n % align_k) == 0 && cpu_iq8_enabled() &&
        cpu_iq8_supported(t.weight_type)) {
        cpu_iq8_dot_rows(t.weight_type, n, m, out, w, a);
        return;
    }
    if (m > 1 && t.dots) {
        t.dots(n, m, out, w, a);
        return;
    }
    for (int k = 0; k < m; ++k) t.dot(n, out + k, w, a[k]);
}

thread_local bool in_task = false;   // this thread is running a task of a batch

#ifdef __linux__
bool poly_pin_threads_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_POLY_PIN_THREADS");
        return !(v && v[0] == '0');
    }();
    return on;
}

bool capture_allowed_cpus(std::vector<unsigned long>& mask, std::vector<int>& ordered) {
    for (int count = CPU_SETSIZE; count <= INT_MAX / 2; count *= 2) {
        const size_t bytes = CPU_ALLOC_SIZE(count);
        cpu_set_t* set = CPU_ALLOC(count);
        if (!set) return false;
        CPU_ZERO_S(bytes, set);
        const int err = pthread_getaffinity_np(pthread_self(), bytes, set);
        if (err == 0) {
            mask.resize(bytes / sizeof(unsigned long));
            std::memcpy(mask.data(), set, bytes);
            std::vector<int> allowed;
            for (int cpu = 0; cpu < count; ++cpu)
                if (CPU_ISSET_S(cpu, bytes, set)) allowed.push_back(cpu);
            CPU_FREE(set);
            auto read_topo = [](int cpu, const char* what) -> long {
                char path[96];
                std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/%s", cpu, what);
                long v = -1;
                if (std::FILE* f = std::fopen(path, "r")) {
                    if (std::fscanf(f, "%ld", &v) != 1) v = -1;
                    std::fclose(f);
                }
                return v;
            };
            std::vector<int> primary, siblings;
            std::vector<long> seen_cores;
            for (int cpu : allowed) {
                const long pkg = read_topo(cpu, "physical_package_id");
                const long core = read_topo(cpu, "core_id");
                const long key = (pkg >= 0 && core >= 0) ? (pkg * 1000000L + core) : -1L;
                if (key >= 0 && std::find(seen_cores.begin(), seen_cores.end(), key) != seen_cores.end()) {
                    siblings.push_back(cpu);
                } else {
                    if (key >= 0) seen_cores.push_back(key);
                    primary.push_back(cpu);
                }
            }
            ordered = std::move(primary);
            ordered.insert(ordered.end(), siblings.begin(), siblings.end());
            return true;
        }
        CPU_FREE(set);
        if (err != EINVAL) return false;
    }
    return false;
}

void pin_self_to_cpu(int core) noexcept {
    if (core < 0) return;
    const int count = core < CPU_SETSIZE ? CPU_SETSIZE : core + 1;
    const size_t bytes = CPU_ALLOC_SIZE(count);
    cpu_set_t* set = CPU_ALLOC(count);
    if (!set) return;
    CPU_ZERO_S(bytes, set);
    CPU_SET_S(core, bytes, set);
    (void) pthread_setaffinity_np(pthread_self(), bytes, set);
    CPU_FREE(set);
}

void restore_self_mask(const std::vector<unsigned long>& mask) noexcept {
    if (mask.empty()) return;
    const int count = (int) (mask.size() * sizeof(unsigned long) * CHAR_BIT);
    const size_t bytes = CPU_ALLOC_SIZE(count);
    cpu_set_t* set = CPU_ALLOC(count);
    if (!set) return;
    CPU_ZERO_S(bytes, set);
    std::memcpy(set, mask.data(), std::min(bytes, mask.size() * sizeof(unsigned long)));
    (void) pthread_setaffinity_np(pthread_self(), bytes, set);
    CPU_FREE(set);
}
#endif

}  // namespace

bool cpu_iq8_enabled() noexcept {
    const int ov = g_cpu_iq8_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_POLY_CPU_IQ8");
        if (!v || !*v) return true;  // default ON on AVX2; STRATA_POLY_CPU_IQ8=0 disables
        return std::atoi(v) != 0;
    }();
    return env_on;
}

void cpu_iq8_override(int mode) noexcept { g_cpu_iq8_override.store(mode, std::memory_order_relaxed); }

bool cpu_iq8_supported(int type) noexcept {
#ifdef STRATA_POLY_HAVE_CPU_IQ8
    if (!Q::isa_ok(Q::Isa::Avx2)) return false;
    switch (type) {
        case 2:   // Q4_0
        case 10:  // Q2_K
        case 11:  // Q3_K
        case 12:  // Q4_K
        case 13:  // Q5_K
        case 14:  // Q6_K
        case 16:  // IQ2_XXS
        case 17:  // IQ2_XS
        case 18:  // IQ3_XXS
        case 20:  // IQ4_NL
        case 21:  // IQ3_S
        case 22:  // IQ2_S
        case 23:  // IQ4_XS
            return true;
        default:
            return false;
    }
#else
    (void) type;
    return false;
#endif
}

void cpu_iq8_dot_rows(int type, int n, int m, float* out, const uint8_t* w_row, const void* const* act_rows) noexcept {
#ifdef STRATA_POLY_HAVE_CPU_IQ8
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
    static const bool use_vnni = Q::isa_ok(Q::Isa::AvxVnni);
    if (use_vnni) {
        detail::cpu_iq8_dot_rows_avxvnni(type, n, m, out, w_row, act_rows);
        return;
    }
#endif
    detail::cpu_iq8_dot_rows_avx2(type, n, m, out, w_row, act_rows);
#else
    (void) type, (void) n, (void) m, (void) out, (void) w_row, (void) act_rows;
#endif
}

Workers::Workers(int threads, bool pin_cores) : busy_((size_t) std::max(threads - 1, 0)) {
#ifdef __linux__
    if (pin_cores && threads >= 2 && poly_pin_threads_enabled() &&
        capture_allowed_cpus(saved_mask_, ordered_cpus_) && (int) ordered_cpus_.size() >= threads) {
        pin_cores_ = true;
    }
#else
    (void) pin_cores;
#endif
    for (int i = 1; i < threads; ++i) th_.emplace_back([this, i] { loop(i - 1); });
}

Workers::~Workers() {
    quit_.store(true);
    posted_.fetch_add(1);
    posted_.notify_all();
    for (auto& t : th_) t.join();
}

void Workers::restore_unpinned() const {
#ifdef __linux__
    if (pin_cores_ && !saved_mask_.empty()) restore_self_mask(saved_mask_);
#endif
}

// Whether it ran a task.  next is read before it is counted up, so it stops near n however often a worker comes
// back to a batch whose tasks are taken.  The tasks it ran come off left together, once it finds no more.
bool Workers::drain(Batch& b) {
    int ran = 0;
    while (b.next.load(std::memory_order_relaxed) < b.n) {
        const int i = b.next.fetch_add(1, std::memory_order_relaxed);
        if (i >= b.n) break;
        in_task = true;
        (*b.fn)(i);
        in_task = false;
        ++ran;
    }
    if (ran) b.left.fetch_sub(ran, std::memory_order_release);
    return ran > 0;
}

// A worker with nothing to do only reads posted_: a write by each of them, every turn of the loop, kept run() from
// ever seeing its Batch free for long.  When a batch has been posted since the worker last looked, it raises its
// Busy mark and reads cur_ again before it uses it, so run() can tell when nobody holds its Batch any more: the mark
// is stored and cur_ loaded in that order, and run() stores cur_ and loads the marks in that order (all seq_cst), so
// either the worker finds cur_ empty or run() finds the mark up.
//
// A batch stays posted after its last task is taken, until run() takes it down, and run() cannot while it has no
// CPU.  That happens with more threads than the system runs: a laptop that parks cores under load makes that of
// any count.  So a worker that found no task in what is posted leaves it alone: it pauses, then sleeps, until
// posted_ moves.  Going round the finished batch instead, the workers kept run() off the CPU for the rest of
// their time slices, every batch.
void Workers::loop(int i) {
#ifdef __linux__
    if (pin_cores_ && (size_t) (i + 1) < ordered_cpus_.size()) pin_self_to_cpu(ordered_cpus_[(size_t) (i + 1)]);
#endif
    std::atomic<int>& busy = busy_[(size_t) i].on;
    const int64_t spin_us = cpu_spin_us();
    int idle = 0;
    std::chrono::steady_clock::time_point idle_t0{};
    uint32_t seen = posted_.load() - 1;   // the count at which this worker last found nothing to do
    while (!quit_.load(std::memory_order_relaxed)) {
        const uint32_t now = posted_.load(std::memory_order_acquire);
        if (now != seen) {
            // cur_ is set before posted_ counts: the batch of `now` is there, or a later one, or it is done
            bool ran = false;
            if (cur_.load(std::memory_order_acquire)) {
                busy.store(1);
                Batch* b = cur_.load();
                if (b) ran = drain(*b);
                busy.store(0, std::memory_order_release);
            }
            if (ran) {
                idle = 0;
                continue;
            }
            seen = now;
        }
        if (spin_us > 0) {
            if (idle == 0) idle_t0 = std::chrono::steady_clock::now();
            ++idle;
            if ((idle & (kSpinCheckBatch - 1)) != 0 ||
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - idle_t0).count() < spin_us) {
                _mm_pause();
                continue;
            }
        } else if (++idle < kSpinsBeforeSleep) {
            _mm_pause();
            continue;
        }
        // run() counts posted_ up before it reads sleepers_, and wait() returns at once when posted_ has moved
        sleepers_.fetch_add(1);
        if (!quit_.load()) posted_.wait(seen);
        sleepers_.fetch_sub(1);
        idle = 0;
    }
}

void Workers::run(int n, const std::function<void(int)>& fn) {
    if (n <= 0) return;
    // One task is nothing to share out.  And a task that shares out work of its own does it alone: there is one
    // batch at a time, and a worker that waited below for the others to let go of theirs would wait for itself.
    if (n == 1 || in_task) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    const std::lock_guard<std::mutex> one(one_);
    Batch b;
    b.fn = &fn;
    b.n = n;
    b.left.store(n);
    cur_.store(&b);
    posted_.fetch_add(1);
    if (sleepers_.load() > 0) posted_.notify_all();
    drain(b);
    cur_.store(nullptr);   // every task is taken: a worker that comes now has nothing to find
    while (b.left.load(std::memory_order_acquire) != 0) _mm_pause();
    for (Busy& w : busy_)
        while (w.on.load() != 0) _mm_pause();
}

Aside::Aside() : th_([this] { loop(); }) {}

Aside::~Aside() {
    quit_.store(true);
    posted_.fetch_add(1);
    posted_.notify_all();
    th_.join();
}

// It pauses between functions, as an idle worker does, and sleeps once that has gone on for long: the next comes a
// few hundred microseconds after the last while a model answers.
void Aside::loop() {
    uint32_t seen = 0;
    int idle = 0;
    while (true) {
        const uint32_t now = posted_.load(std::memory_order_acquire);
        if (quit_.load(std::memory_order_relaxed)) return;
        if (now != seen) {
            seen = now;
            try {
                (*fn_)();
            } catch (...) {
                failed_ = std::current_exception();
            }
            done_.store(now, std::memory_order_release);
            idle = 0;
            continue;
        }
        if (++idle < kSpinsBeforeSleep) {
            _mm_pause();
            continue;
        }
        // start() counts posted_ up before it reads sleeping_, and wait() returns at once when posted_ has moved
        sleeping_.store(true);
        posted_.wait(seen);
        sleeping_.store(false);
        idle = 0;
    }
}

void Aside::start(const std::function<void()>& fn) {
    finish();   // one function at a time: the one before is done first
    fn_ = &fn;
    posted_.fetch_add(1);
    if (sleeping_.load()) posted_.notify_one();
}

void Aside::finish() {
    const uint32_t want = posted_.load(std::memory_order_relaxed);
    while (done_.load(std::memory_order_acquire) != want) _mm_pause();
    if (failed_) std::rethrow_exception(std::exchange(failed_, nullptr));
}

bool cpu_expert_types_ok(int gu_type, int d_type, int n_embd, int n_ff, std::string& err) {
    for (const int type : {gu_type, d_type}) {
        const Rows t = rows_of(type);
        if (t.dot == nullptr) {
            err = "the CPU has no dot product for tensor type " + std::to_string(type);
            return false;
        }
        const int n = type == gu_type ? n_embd : n_ff;
        if (n % t.blck || n % t.act_blck) {
            err = "a row of " + std::to_string(n) + " values is not whole blocks of tensor type " + std::to_string(type);
            return false;
        }
    }
    return true;
}

void cpu_experts(Workers& workers, const CpuExpert* experts, int n, int rows, int gu_type, int u_type, int d_type,
                 int n_embd, int n_ff, const float* x, float limit, bool gelu, float* out,
                 const std::function<void()>* meanwhile, const uint8_t* late, const std::function<void(int)>* wait,
                 float situ_beta, float situ_lb, bool relu2) {
    const Rows tg = rows_of(gu_type), tu = rows_of(u_type), td = rows_of(d_type);
    const size_t gu_row = Q::row_bytes(gu_type, n_embd);
    const size_t u_row = Q::row_bytes(u_type, n_embd);
    const size_t d_row = Q::row_bytes(d_type, n_ff);
    const size_t a_bytes = tg.row(n_embd);
    const size_t au_bytes = tu.row(n_embd);
    const size_t h_bytes = td.row(n_ff);
    const bool own_act = tu.act_type != tg.act_type;   // up's dot product takes another quantization

    // The workers get these through the pointers below: a thread_local named in their code would be their own.
    static thread_local std::vector<uint8_t> act, act_u, hq;
    static thread_local std::vector<float> h;
    static thread_local std::vector<int> by, run;
    act.resize((size_t) rows * a_bytes);
    if (own_act) act_u.resize((size_t) rows * au_bytes);
    hq.resize((size_t) n * h_bytes);
    h.resize((size_t) n * n_ff);
    // Quantizing the activations takes about a microsecond a row.  A few rows are done here: sharing them out cost
    // a round of the workers, more than the rows.  Many rows on one thread kept the others waiting.
    uint8_t* actp = act.data();
    uint8_t* actup = own_act ? act_u.data() : actp;
    const ActFn act_from = tg.act, au_from = tu.act;
    const auto quantize = [&](int t) {
        act_from(x + (size_t) t * n_embd, actp + (size_t) t * a_bytes, n_embd);
        if (own_act) au_from(x + (size_t) t * n_embd, actup + (size_t) t * au_bytes, n_embd);
    };
    if (rows <= kRowsOnCaller)
        for (int t = 0; t < rows; ++t) quantize(t);
    else
        workers.run(rows, quantize);
    const size_t au_step = own_act ? au_bytes : a_bytes;

    // The uses of one expert next to each other (by), and where each expert's run of them starts (run).
    by.resize((size_t) n);
    std::iota(by.begin(), by.end(), 0);
    std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return experts[a].gate < experts[b].gate; });
    run.clear();
    for (int i = 0; i < n; ++i)
        if (i == 0 || experts[by[(size_t) i]].gate != experts[by[(size_t) i - 1]].gate) run.push_back(i);
    const int n_run = (int) run.size();
    run.push_back(n);
    // the runs in the order their products are taken: the late experts' last, so their reads go on meanwhile
    static thread_local std::vector<int> order;
    order.resize((size_t) n_run);
    std::iota(order.begin(), order.end(), 0);
    if (late)
        std::stable_partition(order.begin(), order.end(), [&](int u) { return !late[by[(size_t) run[(size_t) u]]]; });

    float* hp = h.data();
    const int* byp = by.data();
    const int* runp = run.data();
    const int* orderp = order.data();
    // Rows a task: about four tasks a thread, so the last round leaves few threads idle.  At 6 GB a call has two or
    // three experts on the CPU, which at 32 rows a task were two rounds of 32 threads, the second one mostly idle.
    const int threads = std::max(workers.threads(), 1);
    int per = (n_run * n_ff) / (4 * threads);
    per = std::clamp(per - per % kRowsStep, kRowsStep, kRowsPerTask);
    const int gu_tasks = (n_ff + per - 1) / per;
    // The task that finishes an expert's run quantizes its uses' rows for the down products: a round of the workers
    // less than doing it after all of them.
    uint8_t* hqp = hq.data();
    const ActFn hq_from = td.act;
    static thread_local std::vector<std::atomic<int>> left_of;
    if (left_of.size() < (size_t) n_run) left_of = std::vector<std::atomic<int>>((size_t) n_run);
    for (int u = 0; u < n_run; ++u) left_of[(size_t) u].store(gu_tasks, std::memory_order_relaxed);
    std::atomic<int>* leftp = left_of.data();
    const int first = meanwhile ? 1 : 0;   // task 0, so it is taken at once
    workers.run(first + n_run * gu_tasks, [&](int t) {
        if (t < first) return (*meanwhile)();
        t -= first;
        const int u = orderp[t / gu_tasks], i0 = runp[u], i1 = runp[u + 1];
        if (late && late[byp[i0]]) (*wait)(byp[i0]);
        const CpuExpert& e = experts[byp[i0]];
        const int r0 = (t % gu_tasks) * per, r1 = std::min(n_ff, r0 + per);
        for (int r = r0; r < r1; ++r) {
            const uint8_t* gate = e.gate + (size_t) r * gu_row;
            const uint8_t* up = e.up + (size_t) r * u_row;
            // The expert's uses kUses at a time: where the format has a kernel for several activation rows
            // (Rows::dots), the weight row is decoded once for all of them, each product the bits of its own.
            for (int i = i0; i < i1;) {
                constexpr int kUses = 8;
                const int m = std::min(kUses, i1 - i);
                float gs[kUses], us[kUses];
                const void *as[kUses], *aus[kUses];
                for (int k = 0; k < m; ++k) {
                    as[k] = actp + (size_t) experts[byp[i + k]].row * a_bytes;
                    aus[k] = actup + (size_t) experts[byp[i + k]].row * au_step;
                }
                dot_uses(tg, n_embd, m, gs, gate, as);
                if (relu2) {
                    for (int k = 0; k < m; ++k, ++i) {
                        const int j = byp[i];
                        const float v = std::max(0.f, gs[k] * e.gate_scale);
                        hp[(size_t) j * n_ff + r] = v * v;
                    }
                    continue;
                }
                dot_uses(tu, n_embd, m, us, up, aus);
                for (int k = 0; k < m; ++k, ++i) {
                    const int j = byp[i];
                    float g = gs[k] * e.gate_scale, u = us[k] * e.up_scale;
                    if (situ_beta > 0.f) {
                        if (situ_lb > 0.f) u = situ_lb * std::tanh(u / situ_lb);
                        hp[(size_t) j * n_ff + r] = situ_beta * std::tanh(g / situ_beta) / (1.f + std::exp(-g)) * u;
                        continue;
                    }
                    if (gelu) {
                        hp[(size_t) j * n_ff + r] =
                            0.5f * g * (1.f + std::tanh(0.7978845608f * g * (1.f + 0.044715f * g * g))) * u;
                        continue;
                    }
                    g = std::min(g, limit);
                    u = std::clamp(u, -limit, limit);
                    hp[(size_t) j * n_ff + r] = g / (1.f + std::exp(-g)) * u;
                }
            }
        }
        // the last of the run's tasks sees every other one's rows (release by each, acquire by the last)
        if (leftp[u].fetch_sub(1, std::memory_order_acq_rel) == 1)
            for (int i = i0; i < i1; ++i) {
                const int j = byp[i];
                hq_from(hp + (size_t) j * n_ff, hqp + (size_t) j * h_bytes, n_ff);
            }
    });

    const int d_tasks = (n_embd + kRowsPerDownTask - 1) / kRowsPerDownTask;
    workers.run(d_tasks, [&](int t) {
        static thread_local std::vector<float> tile;   // [rows_in_task][n]: stream each expert's 16 contiguous rows once
        const int r0 = t * kRowsPerDownTask, r1 = std::min(n_embd, r0 + kRowsPerDownTask);
        const int nr = r1 - r0;
        tile.resize((size_t) nr * (size_t) n);
        float* tp = tile.data();
        for (int u = 0; u < n_run; ++u) {
            const int i0 = runp[u], i1 = runp[u + 1];
            const uint8_t* down_base = experts[byp[i0]].down + (size_t) r0 * d_row;
            for (int dr = 0; dr < nr; ++dr) {
                const uint8_t* down = down_base + (size_t) dr * d_row;
                float* s = tp + (size_t) dr * (size_t) n;
                for (int i = i0; i < i1;) {
                    constexpr int kUses = 8;
                    const int m = std::min(kUses, i1 - i);
                    float ds[kUses];
                    const void* hqs[kUses];
                    for (int k = 0; k < m; ++k) hqs[k] = hqp + (size_t) byp[i + k] * h_bytes;
                    dot_uses(td, n_ff, m, ds, down, hqs);
                    for (int k = 0; k < m; ++k, ++i) s[byp[i]] = ds[k];
                }
            }
        }
        for (int dr = 0; dr < nr; ++dr) {
            const float* s = tp + (size_t) dr * (size_t) n;
            // a token's sum in the order its experts were given: the order it has in a call of its own
            int j = 0;
            for (int row = 0; row < rows; ++row) {
                float acc = 0.f;
                for (; j < n && experts[j].row == row; ++j) acc += experts[j].weight * s[j];
                out[(size_t) row * n_embd + (r0 + dr)] = acc;
            }
        }
    });
}

}  // namespace strata::poly
