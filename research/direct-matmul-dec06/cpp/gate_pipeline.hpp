#pragma once
#include "matmul.hpp"
#include "prefill_trace.hpp"
#include <condition_variable>
#include <future>
#include <mutex>
#include <optional>
#include <pthread.h>
#include <thread>

namespace qwen {
// Only one prepared up projection may be in flight. All RKNN calls, map
// lookups and retirement remain on the inference thread.
class GatePipeline {
    using Task = std::packaged_task<Linear::Input()>;
    std::string mode;
    std::mutex mu;
    std::condition_variable cv;
    std::optional<Task> pending;
    bool stop = false;
    std::thread worker;

    void work() {
        pthread_setname_np(pthread_self(), "qwen-prep");
        for (;;) {
            std::unique_lock<std::mutex> lock(mu);
            cv.wait(lock, [&] { return stop || pending; });
            if (!pending) return;
            Task task = std::move(*pending);
            pending.reset();
            lock.unlock();
            task();
        }
    }
public:
    GatePipeline() {
        const char *setting = std::getenv("QWEN_GATE_SCHEDULE");
        mode = setting ? setting : "off";
        require(mode == "off" || mode == "serial" || mode == "overlap" || mode == "reuse",
                "invalid QWEN_GATE_SCHEDULE");
        if (mode == "overlap") worker = std::thread([this]{ work(); });
    }
    ~GatePipeline() {
        if (!worker.joinable()) return;
        { std::lock_guard<std::mutex> lock(mu); stop = true; }
        cv.notify_one();
        worker.join();
    }
    void run(Backend &backend, const Linear &gate, const Linear &up, const float *x,
             int m, float *g, float *u) {
        PrefillSpan pair("gate_up");
        if (mode == "off") {
            gate.forward_batch(backend, x, m, g);
            up.forward_batch(backend, x, m, u);
            return;
        }
        auto gate_input = [&]{ PrefillSpan s("prep_gate"); return gate.prepare(x, m); }();
        // Resolve the independent destination while the map still belongs to this thread.
        auto buf = up.single_tile_input(backend);
        size_t bytes = size_t(backend.batch_rows) * hidden;
        auto prepare_up = [&, x, buf, bytes, m] {
            PrefillSpan s("prep_up");
            auto input = up.prepare(x, m);
            if (buf) std::memcpy(buf, input.codes.data(), bytes);
            return input;
        };
        std::future<Linear::Input> future;
        if (mode == "overlap") {
            Task task(prepare_up);
            future = task.get_future();
            { std::lock_guard<std::mutex> lock(mu); pending.emplace(std::move(task)); }
            cv.notify_one();
        }
        { PrefillSpan s("gate"); gate.run_batch(backend, gate_input, m, g); }
        if (mode == "reuse") {
            { PrefillSpan s("stage_up"); if (buf) std::memcpy(buf, gate_input.codes.data(), bytes); }
            PrefillSpan s("up");
            up.run_batch(backend, gate_input, m, u, buf != nullptr);
        } else {
            auto up_input = future.valid() ? future.get() : prepare_up();
            PrefillSpan s("up");
            up.run_batch(backend, up_input, m, u, buf != nullptr);
        }
    }
};
} // namespace qwen
