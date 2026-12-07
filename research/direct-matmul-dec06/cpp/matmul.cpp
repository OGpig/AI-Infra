#include "matmul.hpp"
#include "prefill_trace.hpp"
#include "page_probe.hpp"
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#ifndef QWEN_CPU
#include "rknn_matmul_api.h"
#endif

namespace qwen {
#ifndef QWEN_CPU
static void checked(int rc, const char *name) {
    require(rc == 0, std::string(name) + ": " + std::to_string(rc));
}
struct Backend::Context {
    int core = -1;
    rknn_matmul_ctx ctx{};
    bool ready = false;
    size_t bbytes = 0;
    rknn_tensor_mem *a = nullptr, *b = nullptr, *c = nullptr;
    void init(int k, int n, int bits, int m, bool f16a) {
        rknn_matmul_info info{};
        info.M = m;
        info.K = k;
        info.N = n;
        if (f16a) {
            info.type = RKNN_FLOAT16_MM_INT4_TO_FLOAT32;
        } else {
            info.type = bits == 4 ? RKNN_INT8_MM_INT4_TO_INT32 : RKNN_INT8_MM_INT8_TO_INT32;
        }
        info.B_layout = RKNN_MM_LAYOUT_NATIVE;
        rknn_matmul_io_attr io{};
        checked(rknn_matmul_create(&ctx, &info, &io), "create");
        ready = true;
        const size_t expect_b = size_t(k) * n * bits / 8;
        require(io.B.size == expect_b && io.A.size >= size_t(k) * m * (f16a ? 2 : 1) &&
                io.C.size >= size_t(n) * 4 * m, "unexpected RKNN tensor size");
        bbytes = io.B.size;
        a = rknn_create_mem(ctx, io.A.size);
        b = rknn_create_mem(ctx, io.B.size);
        c = rknn_create_mem(ctx, io.C.size);
        require(a && b && c, "RKNN allocation failed");
        std::memset(a->virt_addr, 0, io.A.size);
        checked(rknn_matmul_set_io_mem(ctx, a, &io.A), "bind A");
        checked(rknn_matmul_set_io_mem(ctx, b, &io.B), "bind B");
        checked(rknn_matmul_set_io_mem(ctx, c, &io.C), "bind C");
    }
    ~Context() {
        if (c) {
            rknn_destroy_mem(ctx, c);
        }
        if (b) {
            rknn_destroy_mem(ctx, b);
        }
        if (a) {
            rknn_destroy_mem(ctx, a);
        }
        if (ready) {
            rknn_matmul_destroy(ctx);
        }
    }
};
#else
struct Backend::Context {};
#endif
// Only the inference thread touches resident. Once sync C has completed on the
// final chunk, move that independent context to a single teardown worker.
struct Backend::Reclaimer {
    std::mutex mutex;
    std::condition_variable wake;
    std::deque<std::unique_ptr<Context>> queue;
    bool stopping = false;
    std::thread worker{[this] {
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex);
            wake.wait(lock, [this] { return stopping || !queue.empty(); });
            if (queue.empty()) return;
            auto retired = std::move(queue.front());
            queue.pop_front();
            lock.unlock();
            retired.reset();
        }
    }};
    void push(std::unique_ptr<Context> ctx) {
        { std::lock_guard<std::mutex> lock(mutex); queue.push_back(std::move(ctx)); }
        wake.notify_one();
    }
    ~Reclaimer() {
        { std::lock_guard<std::mutex> lock(mutex); stopping = true; }
        wake.notify_one();
        worker.join();
    }
};
void Backend::begin_last_chunk() {
#ifndef QWEN_CPU
    if (!std::getenv("QWEN_SERIAL_RECLAIM")) reclaim = std::make_unique<Reclaimer>();
#endif
}
Backend::Backend(int rows) : batch_rows(rows) {
    require(rows == 32 || rows == kBatch, "unsupported prefill row count");
    lanes = std::getenv("QWEN_LANES") ? std::getenv("QWEN_LANES") : "off";
    require(lanes=="off" || lanes=="serial" || lanes=="same" || lanes=="dual" || lanes=="hybrid", "invalid QWEN_LANES");
    const std::string dp=std::getenv("QWEN_DECODE_PAIR") ? std::getenv("QWEN_DECODE_PAIR") : "0";
    require(dp=="0" || (dp=="1" && (lanes=="dual" || lanes=="hybrid")), "invalid QWEN_DECODE_PAIR");
    decode_pair=dp=="1";
    std::string copies = std::getenv("QWEN_PAGE_THREADS") ? std::getenv("QWEN_PAGE_THREADS") : "1";
    require(copies=="1" || copies=="2" || copies=="4", "invalid QWEN_PAGE_THREADS");
    copy_threads = std::stoi(copies);
    page_size = size_t(sysconf(_SC_PAGESIZE));
    require(page_size >= 1024 && page_size <= 65536, "unexpected system page size");
#ifndef _OPENMP
    require(lanes=="off", "multicore study requires the OpenMP board target");
#endif
}
Backend::~Backend() = default;

void Backend::pin(uint32_t id, int m, int core) {
#ifndef QWEN_CPU
    auto *op = resident.at({id,m}).get();
    checked(rknn_matmul_set_core_mask(op->ctx, core ? RKNN_NPU_CORE_1 : RKNN_NPU_CORE_0), "pin core");
    op->core = core;
#else
    (void)id; (void)m; (void)core;
#endif
}

static uint32_t next_block_id() {
    static uint32_t counter = 0;
    return ++counter;
}

void Backend::upload(uint32_t id, const Tile &t, const void *w, size_t wbytes, int bits, int m,
                     bool f16a) {
#ifndef QWEN_CPU
    auto it = resident.find({id, m * (f16a ? -1 : 1)});
    require(it == resident.end(), "duplicate block id");
    auto op = std::make_unique<Context>();
    op->init(t.k, t.n, bits, m, f16a);
    require(wbytes <= op->bbytes, "weight buffer too small");
    std::memcpy(op->b->virt_addr, w, wbytes);
    checked(rknn_mem_sync(op->ctx, op->b, RKNN_MEMORY_SYNC_TO_DEVICE), "sync B");
    uploaded += wbytes;
    resident.emplace(std::pair<uint32_t, int>{id, m * (f16a ? -1 : 1)}, std::move(op));
#else
    (void)id; (void)t; (void)w; (void)wbytes; (void)bits; (void)m; (void)f16a;
#endif
}

int8_t *Backend::input_buffer(uint32_t id, int m) const {
#ifndef QWEN_CPU
    return static_cast<int8_t *>(resident.at({id, m})->a->virt_addr);
#else
    (void)id; (void)m;
    return nullptr;
#endif
}

void Backend::multiply(uint32_t id, const Tile &t, const void *w, size_t wbytes, int bits,
                       const int8_t *x, int32_t *y, int m, int n_total, int k_total, bool staged) {
    const int cols = n_total > 0 ? n_total : t.n;
    const int stride = k_total > 0 ? k_total : t.k;
#ifndef QWEN_CPU
    // 权重在 upload() 时已常驻设备；这里只写 A、跑、读 C
    (void)w; (void)wbytes; (void)bits;
    auto it = resident.find({id, m});
    require(it != resident.end(), "block not resident");
    Context *op = it->second.get();
    if (staged) {
        require(t.col == 0 && stride == t.k, "staged input must cover K");
    } else if (t.col == 0 && stride == t.k) {
        std::memcpy(op->a->virt_addr, x, size_t(t.k) * m);
    } else {
        // K 方向被切开时，激活按行跨度取子块
        auto *dst = static_cast<int8_t *>(op->a->virt_addr);
        for (int r = 0; r < m; ++r) {
            std::memcpy(dst + size_t(r) * t.k, x + size_t(r) * stride + t.col, t.k);
        }
    }
    checked(rknn_mem_sync(op->ctx, op->a, RKNN_MEMORY_SYNC_TO_DEVICE), "sync A");
    {
        PrefillSpan call(op->core < 0 ? "run" : (op->core ? "run1" : "run0"));
        checked(rknn_matmul_run(op->ctx), "run");
    }
    checked(rknn_mem_sync(op->ctx, op->c, RKNN_MEMORY_SYNC_FROM_DEVICE), "sync C");
    const auto *out = static_cast<const int32_t *>(op->c->virt_addr);
    for (int r = 0; r < m; ++r) {
        int32_t *row = y + size_t(r) * cols + t.row;
        const int32_t *src = out + size_t(r) * t.n;
        for (int j = 0; j < t.n; ++j) {
            row[j] += src[j];
        }
    }
    if (reclaim && m > 1) {
        reclaim->push(std::move(it->second));
        resident.erase(it);
    }
#else
    (void)wbytes; (void)staged;
    const auto *q = static_cast<const uint8_t *>(w);
    const auto *qs = static_cast<const int8_t *>(w);
    for (int r = 0; r < m; ++r) {
        const int8_t *xr = x + size_t(r) * stride + t.col;
        int32_t *yr = y + size_t(r) * cols + t.row;
        size_t b = 0;
        for (int nb = 0; nb < t.n; nb += 32) {
            for (int kb = 0; kb < t.k; kb += 32) {
                const int rows = std::min(32, t.n - nb), ncols = std::min(32, t.k - kb);
                for (int i = 0; i < rows; ++i) {
                    int32_t acc = 0;
                    if (bits == 4) {
                        for (int c = 0; c < ncols; c += 2) {
                            const auto packed = q[b++];
                            const int lo = ((packed & 15) ^ 8) - 8, hi = ((packed >> 4) ^ 8) - 8;
                            acc += lo * xr[kb + c];
                            if (c + 1 < ncols) {
                                acc += hi * xr[kb + c + 1];
                            }
                        }
                    } else {
                        for (int c = 0; c < ncols; ++c) {
                            acc += int32_t(qs[b++]) * xr[kb + c];
                        }
                    }
                    yr[nb + i] += acc;
                }
            }
        }
    }
#endif
    ++calls;   // 计真实 NPU 调用次数（不是行数）
}

void Backend::multiply_f16(uint32_t id, const Tile &t, const __fp16 *x, float *y, int m, int n_total,
                           int k_total) {
    const int cols = n_total > 0 ? n_total : t.n;
    const int stride = k_total > 0 ? k_total : t.k;
#ifndef QWEN_CPU
    auto it = resident.find({id, -m});
    require(it != resident.end(), "batch block not resident");
    Context *op = it->second.get();
    auto *dst = static_cast<__fp16 *>(op->a->virt_addr);
    for (int r = 0; r < m; ++r) {
        std::memcpy(dst + size_t(r) * t.k, x + size_t(r) * stride + t.col,
                    size_t(t.k) * sizeof(__fp16));
    }
    checked(rknn_mem_sync(op->ctx, op->a, RKNN_MEMORY_SYNC_TO_DEVICE), "sync A");
    checked(rknn_matmul_run(op->ctx), "run");
    checked(rknn_mem_sync(op->ctx, op->c, RKNN_MEMORY_SYNC_FROM_DEVICE), "sync C");
    const auto *out = static_cast<const float *>(op->c->virt_addr);
    for (int r = 0; r < m; ++r) {
        float *row = y + size_t(r) * cols + t.row;
        const float *src = out + size_t(r) * t.n;
        for (int j = 0; j < t.n; ++j) {
            row[j] += src[j];
        }
    }
#else
    (void)x; (void)y; (void)m; (void)n_total; (void)k_total; (void)id;
    throw std::runtime_error("multiply_f16 仅在 NPU 构建可用");
#endif
}

void Backend::drop_batches() {
    reclaim.reset(); // Join here: no teardown debt in decode or shutdown.
    for (auto it = resident.begin(); it != resident.end();) {
        if (it->first.second > 1) {
            it = resident.erase(it);
        } else {
            ++it;
        }
    }
}

Linear::Linear(const fs::path &dir, const std::string &key, const Projection &p, Backend &backend)
    : n(p.n), k(p.k) {
    scales = read_array<float>(dir / (key + ".scale"), n);
    if (p.bias) {
        bias = read_array<float>(dir / (key + ".bias.f32"), n);
    }
    for (auto t : tiles(n, k)) {
        Block b{t, next_block_id(), read_array<uint8_t>(dir / tile_name(key, t), t.n * t.k / 2)};
        backend.upload(b.id, b.tile, b.bytes.data(), b.bytes.size(), 4, 1);
        backend.upload(b.id, b.tile, b.bytes.data(), b.bytes.size(), 4, backend.batch_rows);
#ifndef QWEN_CPU
        b.bytes.clear();          // 常驻设备后释放 host 副本（容量保留，避免反复分配）
        b.bytes.shrink_to_fit();
#endif
        blocks.push_back(std::move(b));
    }
}
std::vector<int32_t> Linear::integer(Backend &backend, const std::vector<int8_t> &x) const {
    require(x.size() == size_t(k), "linear input shape mismatch");
    std::vector<int32_t> y(n);
    for (auto &b : blocks) {
        backend.multiply(b.id, b.tile, b.bytes.data(), b.bytes.size(), 4, x.data(),
                         y.data(), 1, n, k);
    }
    return y;
}
Fused::Fused(const fs::path &dir, const std::vector<std::pair<std::string, Projection>> &parts,
             Backend &backend) {
    k = parts.front().second.k;
    n = 0;
    for (auto &pr : parts) {
        require(pr.second.k == k, "fused parts must share K");
        widths.push_back(pr.second.n);
        n += pr.second.n;
    }
    std::vector<uint8_t> payload;
    payload.reserve(size_t(n) * k / 2);
    for (auto &pr : parts) {
        const std::string &key = pr.first;
        const Projection &p = pr.second;
        auto s = read_array<float>(dir / (key + ".scale"), p.n);
        scales.insert(scales.end(), s.begin(), s.end());
        if (p.bias) {
            auto b = read_array<float>(dir / (key + ".bias.f32"), p.n);
            bias.insert(bias.end(), b.begin(), b.end());
        } else {
            bias.insert(bias.end(), size_t(p.n), 0.f);
        }
        // 载荷按 [nb][kb] 块序存放，沿 nb 拼接即等价于沿 N 拼接
        auto raw = read_array<uint8_t>(dir / (key + ".0.0.w4"), size_t(p.n) * k / 2);
        payload.insert(payload.end(), raw.begin(), raw.end());
    }
    size_t off = 0;
    for (auto t : tiles(n, k)) {
        Block b;
        b.tile = t;
        b.id = next_block_id();
        b.bytes.assign(payload.begin() + off, payload.begin() + off + size_t(t.n) * k / 2);
        off += size_t(t.n) * k / 2;
        backend.upload(b.id, b.tile, b.bytes.data(), b.bytes.size(), 4, 1);
        backend.upload(b.id, b.tile, b.bytes.data(), b.bytes.size(), 4, backend.batch_rows);
        b.bytes.clear();
        b.bytes.shrink_to_fit();
        blocks.push_back(std::move(b));
    }
    require(off == payload.size(), "fused payload size mismatch");
    acc.resize(size_t(backend.batch_rows) * n);
}

Head::Head(const fs::path &dir, int vocab_size, int hidden_size, int bits_, Backend &backend)
    : n(vocab_size), k(hidden_size), bits(bits_) {
    require(bits == 8, "预量化词表头仅支持 int8");
    for (int i = 0; i < n; i += rows_per_tile) {
        const int rows = std::min(rows_per_tile, n - i);
        Block b;
        b.tile = {i, 0, rows, k};
        b.id = next_block_id();
        auto codes = read_array<int8_t>(dir / ("head." + std::to_string(i) + ".w8"),
                                        size_t(rows) * k);
        b.scales = read_array<float>(dir / ("head." + std::to_string(i) + ".scale"), rows);
        backend.upload(b.id, b.tile, codes.data(), size_t(rows) * k, 8, 1);
        if (backend.lanes != "off")
            backend.pin(b.id, 1, backend.lanes == "dual" || backend.lanes=="hybrid" ? int(blocks.size()%2) : 0);
        b.codes.assign(codes.begin(), codes.end());
#ifndef QWEN_CPU
        b.codes.clear();
        b.codes.shrink_to_fit();
#endif
        blocks.push_back(std::move(b));
    }
}

void Fused::forward(Backend &backend, const float *x, int m, std::vector<float> &out) const {
    require(m <= backend.batch_rows, "batch too large");
    std::vector<float> row_scale(size_t(kBatch), 1.f);
    std::vector<int8_t> q(size_t(kBatch) * k, 0);
    for (int r = 0; r < m; ++r) {
        const float *xr = x + size_t(r) * k;
        float peak = 0;
        for (int j = 0; j < k; ++j) {
            peak = std::max(peak, std::abs(xr[j]));
        }
        const float s = peak == 0 ? 1.f : peak / 127.f;
        row_scale[size_t(r)] = s;
        int8_t *qr = q.data() + size_t(r) * k;
        for (int j = 0; j < k; ++j) {
            qr[j] = code(xr[j], s, 127);
        }
    }
    // m==1（decode）用单行 context，避免把 1 个 token 按 kBatch 行计算
    const int mm = (m == 1) ? 1 : backend.batch_rows;
    std::fill(acc.begin(), acc.end(), 0);
    for (auto &b : blocks) {
        backend.multiply(b.id, b.tile, nullptr, 0, 4, q.data(), acc.data(), mm, n, k);
    }
    out.assign(size_t(m) * n, 0.f);
    for (int r = 0; r < m; ++r) {
        const float s = row_scale[size_t(r)];
        for (int i = 0; i < n; ++i) {
            out[size_t(r) * n + i] = float(acc[size_t(r) * n + i]) * s * scales[size_t(i)] +
                                     bias[size_t(i)];
        }
    }
}

void Linear::forward_batch(Backend &backend, const float *x, int m, float *out) const {
    run_batch(backend, prepare(x, m), m, out);
}

int8_t *Linear::single_tile_input(Backend &backend) const {
    require(blocks.size() == 1 && blocks[0].tile.k == k, "expected a single gate/up tile");
    return backend.input_buffer(blocks[0].id, backend.batch_rows);
}

void Linear::pin_batch(Backend &backend, int core) const {
    for (const auto &b : blocks) {
        backend.pin(b.id, backend.batch_rows, backend.lanes=="hybrid" ? 0 : core);
        if (backend.decode_pair) backend.pin(b.id,1,core);
    }
}

void Linear::paired(Backend &be, const Linear &other, const float *x, int m, float *g, float *u, bool decode) const {
#ifndef QWEN_CPU
    require(blocks.size()==1 && other.blocks.size()==1 && other.n==n && other.k==k &&
            m>0 && m<=be.batch_rows && bias.empty() && other.bias.empty(), "unexpected gate/up shape");
    PrefillSpan span("pair");
    const int rows=decode ? 1 : be.batch_rows;
    const auto a = prepare(x,m,decode ? 1 : kBatch);
    const uint32_t ids[2]={blocks.front().id, other.blocks.front().id};
    Backend::Context *ops[2]={be.resident.at({ids[0],rows}).get(),
                              be.resident.at({ids[1],rows}).get()};
    const size_t ps=be.page_size, bytes=size_t(rows)*k, ap=(bytes+ps-1)/ps;
#ifdef QWEN_COPY_AUDIT
    PageWorkers writers,readers;
#endif
    {
        PrefillSpan s("scatter");
#ifdef _OPENMP
#pragma omp parallel for num_threads(be.copy_threads) schedule(static) if(be.copy_threads>1)
#endif
        for (size_t j=0;j<2*ap;++j) {
#ifdef QWEN_COPY_AUDIT
            writers.record(j);
#endif
            size_t off=j%ap*ps;
            std::memcpy(static_cast<char*>(ops[j/ap]->a->virt_addr)+off,a.codes.data()+off,
                        std::min(ps,bytes-off));
        }
    }
    auto submit=[&](int l) {
        auto *op=ops[l];
        checked(rknn_mem_sync(op->ctx,op->a,RKNN_MEMORY_SYNC_TO_DEVICE),"sync paired A");
        {
            PrefillSpan run(op->core ? "run1" : "run0");
            checked(rknn_matmul_run(op->ctx),"run paired");
        }
        checked(rknn_mem_sync(op->ctx,op->c,RKNN_MEMORY_SYNC_FROM_DEVICE),"sync paired C");
    };
    const size_t elems=size_t(m)*n, per=ps/sizeof(int32_t), cp=(elems+per-1)/per;
    const float *scale[2]={scales.data(),other.scales.data()};
    float *out[2]={g,u};
    auto gather_page=[&](size_t j) {
#ifdef QWEN_COPY_AUDIT
        readers.record(j);
#endif
        const size_t l=j/cp, begin=j%cp*per, end=std::min(elems,begin+per);
        const auto *src=static_cast<const int32_t*>(ops[l]->c->virt_addr);
        for (size_t i=begin;i<end;) {
            size_t col=i%size_t(n), stop=std::min(end,i+n-col);
            float s=a.scales[i/size_t(n)];
            for (;i<stop;++i,++col) out[l][i]=float(src[i])*s*scale[l][col]+0.f;
        }
    };
    static const bool pipe=[] {
        const char *v=std::getenv("QWEN_PAIR_PIPE");
        if (!v || std::string(v)=="0") return false;
        require(std::string(v)=="1","invalid QWEN_PAIR_PIPE");
        return true;
    }();
    std::exception_ptr errors[2];
    if (pipe && !decode && be.lanes=="hybrid" && be.copy_threads==1) {
        submit(0); // Gate C is synchronized before its consumer starts.
#ifdef _OPENMP
#pragma omp parallel for num_threads(2) schedule(static,1)
#endif
        for (int task=0;task<2;++task) {
            try {
                if (task==0) { // Keep both RKNN submissions on the inference thread.
                    PrefillSpan s("up_submit"); submit(1);
                    for (size_t j=cp;j<2*cp;++j) gather_page(j);
                } else {
                    PrefillSpan s("gate_read");
                    for (size_t j=0;j<cp;++j) gather_page(j);
                }
            } catch (...) { errors[task]=std::current_exception(); }
        }
    } else {
#ifdef _OPENMP
#pragma omp parallel for num_threads(2) schedule(static,1) if(decode || (be.lanes!="serial" && be.lanes!="hybrid"))
#endif
        for (int l=0;l<2;++l) {
            try { submit(l); } catch (...) { errors[l]=std::current_exception(); }
        }
        for (auto &e:errors) if(e) std::rethrow_exception(e);
        PrefillSpan s("gather");
#ifdef _OPENMP
#pragma omp parallel for num_threads(be.copy_threads) schedule(static) if(be.copy_threads>1)
#endif
        for (size_t j=0;j<2*cp;++j) gather_page(j);
    }
    for (auto &e:errors) if(e) std::rethrow_exception(e);
    be.calls.fetch_add(2,std::memory_order_relaxed);
    static bool sampled=false;
    if (!sampled && std::getenv("QWEN_PAGE_SAMPLE")) {
        sampled=true;
#ifdef QWEN_COPY_AUDIT
        writers.report("scatter"); readers.report("gather");
#endif
        for(int l=0;l<2;++l) {
            page_sample("A",l,ops[l]->a->virt_addr,bytes,ps);
            page_sample("B",l,ops[l]->b->virt_addr,ops[l]->bbytes,ps);
            page_sample("C",l,ops[l]->c->virt_addr,size_t(rows)*n*sizeof(int32_t),ps);
        }
    }
    if (be.reclaim && rows>1) for(uint32_t id:ids) {
        auto it=be.resident.find({id,be.batch_rows});
        be.reclaim->push(std::move(it->second));
        be.resident.erase(it);
    }
#else
    (void)be; (void)other; (void)x; (void)m; (void)g; (void)u; (void)decode;
    throw std::runtime_error("paired execution requires RKNN");
#endif
}

Linear::Input Linear::prepare(const float *x, int m, int padded) const {
    require(m > 0 && m <= padded && padded<=kBatch, "batch too large");
    // A 侧只能 per-layer 量化，但 scale 不必共享：按行各自归一，NPU 出原始累加，
    // 再由 CPU 按行乘回自己的 scale —— 数学上等价于 per-row 量化。
    std::vector<float> row_scale(size_t(padded), 1.f);
    std::vector<int8_t> q(size_t(padded) * k, 0);
    for (int r = 0; r < m; ++r) {
        const float *xr = x + size_t(r) * k;
        float peak = 0;
        for (int j = 0; j < k; ++j) {
            peak = std::max(peak, std::abs(xr[j]));
        }
        const float s = peak == 0 ? 1.f : peak / 127.f;
        row_scale[size_t(r)] = s;
        int8_t *qr = q.data() + size_t(r) * k;
        for (int j = 0; j < k; ++j) {
            qr[j] = code(xr[j], s, 127);
        }
    }
    return {std::move(row_scale), std::move(q)};
}

void Linear::run_batch(Backend &backend, const Input &input, int m, float *out, bool staged) const {
    require(m <= backend.batch_rows, "batch too large");
    const auto &q = input.codes;
    const auto &row_scale = input.scales;
    std::vector<int32_t> acc(size_t(kBatch) * n, 0);
    for (auto &b : blocks) {
        backend.multiply(b.id, b.tile, b.bytes.data(), b.bytes.size(), 4, q.data(), acc.data(), backend.batch_rows, n, k, staged);
    }
    for (int r = 0; r < m; ++r) {
        const float s = row_scale[size_t(r)];
        for (int i = 0; i < n; ++i) {
            out[size_t(r) * n + i] =
                float(acc[size_t(r) * n + i]) * s * scales[i] + (bias.empty() ? 0.f : bias[i]);
        }
    }
}

Vec Linear::forward(Backend &backend, const Vec &x) const {
    require(x.size() == size_t(k), "linear input shape mismatch");
    float s = activation_scale(x.data(), k);
    std::vector<int8_t> q(k);
    for (int j = 0; j < k; ++j) {
        q[j] = code(x[j], s, 127);
    }
    auto accum = integer(backend, q);
    Vec y(n);
    for (int i = 0; i < n; ++i) {
        y[i] = float(accum[i]) * s * scales[i] + (bias.empty() ? 0.f : bias[i]);
    }
    return y;
}

Head::Head(const uint16_t *table, int vocab_size, int hidden_size, int head_bits,
           Backend &backend)
    : n(vocab_size), k(hidden_size), bits(head_bits) {

    for (int i = 0; i < n; i += rows_per_tile) {
        Block b;
        b.tile = {i, 0, std::min(rows_per_tile, n - i), k};
        b.id = next_block_id();
        b.scales.resize(b.tile.n);
        for (int r = 0; r < b.tile.n; ++r) {
            const uint16_t *row = table + size_t(i + r) * k;
            float peak = 0;
            for (int c = 0; c < k; ++c) {
                peak = std::max(peak, std::abs(bf16(row[c])));
            }
            b.scales[r] = peak == 0 ? 1.f : peak / float(bits == 4 ? 7 : 127);
        }
        // NPU 的 B 是 NATIVE 布局：按 32x32 块顺序（[nb][kb] → 块内行优先）打包。
        // bits=8 每元素 1 字节；bits=4 每字节压两列（低半字节 = 偶列），与 4bit 投影同构。
        const int limit = bits == 4 ? 7 : 127;
        b.codes.assign(size_t(b.tile.n) * k * bits / 8, 0);
        size_t pos = 0;
        for (int nb = 0; nb < b.tile.n; nb += 32) {
            for (int kb = 0; kb < k; kb += 32) {
                const int rows = std::min(32, b.tile.n - nb), cols = std::min(32, k - kb);
                for (int r = 0; r < rows; ++r) {
                    const uint16_t *row = table + size_t(i + nb + r) * k + kb;
                    const float s = b.scales[nb + r];
                    if (bits == 4) {
                        for (int c = 0; c < cols; c += 2) {
                            const auto lo = uint8_t(code(bf16(row[c]), s, limit) & 15);
                            const auto hi = uint8_t(code(bf16(row[c + 1]), s, limit) & 15);
                            b.codes[pos++] = uint8_t(lo | (hi << 4));
                        }
                    } else {
                        for (int c = 0; c < cols; ++c) {
                            b.codes[pos++] = uint8_t(code(bf16(row[c]), s, limit) & 0xFF);
                        }
                    }
                }
            }
        }
        backend.upload(b.id, b.tile, b.codes.data(), b.codes.size(), bits);
        if (backend.lanes != "off")
            backend.pin(b.id, 1, backend.lanes == "dual" || backend.lanes=="hybrid" ? int(blocks.size()%2) : 0);
#ifndef QWEN_CPU
        b.codes.clear();
        b.codes.shrink_to_fit();
#endif
        blocks.push_back(std::move(b));
    }
}
template<class Fn>
static void visit_head_tiles(const Backend &backend, size_t count, Fn tile) {
    if (backend.lanes == "dual" || backend.lanes == "same" || backend.lanes=="hybrid") {
        std::exception_ptr errors[2];
#ifdef _OPENMP
#pragma omp parallel for num_threads(2) schedule(static,1)
#endif
        for (int lane=0; lane<2; ++lane) {
            try { for (size_t i=lane; i<count; i+=2) tile(i); }
            catch (...) { errors[lane]=std::current_exception(); }
        }
        for (auto &e : errors) if (e) std::rethrow_exception(e);
    } else {
        for (size_t i=0; i<count; ++i) tile(i);
    }
}

static std::vector<int8_t> pack_head(const Vec &x, int k, float &s) {
    require(x.size() == size_t(k), "head input shape mismatch");
    s = activation_scale(x.data(), k);
    std::vector<int8_t> q(k);
    for (int j = 0; j < k; ++j) q[j] = code(x[j], s, 127);
    return q;
}

Vec Head::forward(Backend &backend, const Vec &x) const {
    float s;
    const auto q = pack_head(x, k, s);
    std::vector<int32_t> accum(n);
    PrefillSpan head("vocab_head");
    visit_head_tiles(backend, blocks.size(), [&](size_t i) {
        const auto &b = blocks[i];
        backend.multiply(b.id, b.tile, b.codes.data(), b.codes.size(), bits, q.data(),
                         accum.data(), 1, n, k);
    });
    Vec y(n);
    for (int i = 0; i < n; ++i) {
        y[i] = float(accum[i]) * s * blocks[size_t(i) / rows_per_tile].scales[i % rows_per_tile];
    }
    return y;
}
int Head::greedy_tiles(Backend &backend, const Vec &x, Vec *dump) const {
    float s;
    const auto q = pack_head(x, k, s);
    std::vector<std::pair<float, int>> best(blocks.size());
    if (dump) dump->resize(n);
    PrefillSpan head("vocab_head");
    visit_head_tiles(backend, blocks.size(), [&](size_t i) {
        const auto &b = blocks[i];
        Tile local = b.tile;
        local.row = 0;  // Accumulate into tile-local output, not vocabulary coordinates.
        int32_t accum[rows_per_tile]{};
        backend.multiply(b.id, local, b.codes.data(), b.codes.size(), bits, q.data(),
                         accum, 1, local.n, k);
        PrefillSpan reduce("head_reduce");
        float scratch[rows_per_tile];
        float *scores = dump ? dump->data() + b.tile.row : scratch;
        for (int j = 0; j < local.n; ++j) scores[j] = float(accum[j]) * s * b.scales[j];
        const auto winner = std::max_element(scores, scores + local.n);
        best[i] = {*winner, b.tile.row + int(winner - scores)};
    });
    // Block indices are in vocabulary order; equal finite scores select the first ID.
    return std::max_element(best.begin(), best.end(), [](const auto &a, const auto &b) {
        return a.first < b.first;
    })->second;
}
size_t Head::bytes() const {
    size_t total = 0;
    for (auto &b : blocks) {
        total += b.codes.size() + b.scales.size() * sizeof(float);
    }
    return total;
}
} // namespace qwen
