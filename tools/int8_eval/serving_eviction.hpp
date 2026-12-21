#pragma once
// Included after model/qwen.hpp and the lab's embeddings() helper.
#include <algorithm>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

inline void eviction_lab(QwenCPU& model, const uint16_t* embed, const std::vector<int>& x, int rep) {
    constexpr int prefix = 32, suffix = 4, span = 16;
    require(x.size() >= prefix + suffix + 9 && rep >= 0, "invalid eviction inputs");
    struct Entry {
        std::vector<int> ids;
        std::unique_ptr<kv::Cache> table;
        int last, uses;
    };
    struct Result {
        std::vector<int> outputs;
        int hits = 0, evictions = 0, peak = 0;
        double ms = 0;
    };
    const char* policy[] = {"none", "lru", "lfu"};
    for (const std::string trace : {"AAABCADEAF", "AAABCBCBCB"}) {
        Result result[3];
        for (int k = 0; k < 3; ++k) {
            const int p = (k + rep) % 3;
            Result& r = result[p];
            // Two complete prefix entries and the in-flight private tail.
            kv::Cache::Pool pool(24, kv::Type::F32, span, 5);
            auto table = [&] {
                return std::make_unique<kv::Cache>(24, 230, kv::Type::F32, true, true, span, &pool);
            };
            std::vector<Entry> cache;
            r.outputs.reserve(trace.size());
            Stopwatch wall;
            for (int i = 0; i < int(trace.size()); ++i) {
                std::vector<int> key(x.begin(), x.begin() + prefix);
                key[0] = (key[0] + trace[i] - 'A') % 151936;
                auto request = table();
                std::vector<float> hidden;
                const auto hit = std::find_if(cache.begin(), cache.end(),
                    [&](const Entry& e) { return e.ids == key; });
                if (hit != cache.end()) {
                    request->share_prefix(*hit->table, prefix);
                    ++r.hits;
                    ++hit->uses;
                    hit->last = i;
                } else {
                    if (cache.size() == 2) {
                        // LFU counts only the current residency, breaking ties by LRU.
                        cache.erase(std::min_element(cache.begin(), cache.end(),
                            [p](const Entry& a, const Entry& b) {
                                if (p == 2 && a.uses != b.uses) return a.uses < b.uses;
                                return a.last < b.last;
                            }));
                        ++r.evictions;
                    }
                    model.step_batch(0, prefix, embeddings(embed, key.data(), prefix),
                                     hidden, 1, nullptr, request.get());
                    if (p != 0) {
                        auto saved = table();
                        saved->share_prefix(*request, prefix);
                        cache.push_back({std::move(key), std::move(saved), i, 1});
                    }
                }
                // The uncached control also splits the prompt into M32 and M4.
                model.step_batch(prefix, suffix, embeddings(embed, x.data() + prefix + i, suffix),
                                 hidden, 1, nullptr, request.get());
                r.outputs.push_back(model.greedy(hidden));
            }
            cache.clear();
            r.ms = wall.elapsed_ms();
            r.peak = pool.peak();
            require(pool.live() == 0, "prefix page leak");
        }
        for (int p = 0; p < 3; ++p) {
            const Result& r = result[p];
            require(r.outputs == result[0].outputs, "eviction output mismatch");
            std::printf("{\"suite\":\"eviction\",\"trace\":\"%s\",\"rep\":%d,\"policy\":\"%s\","
                        "\"hits\":%d,\"evictions\":%d,\"peak_pages\":%d,\"peak_bytes\":%d,"
                        "\"prefill_tokens\":%d,\"elapsed_ms\":%.6f,\"tokens\":[",
                        trace.c_str(), rep, policy[p], r.hits, r.evictions, r.peak,
                        r.peak * span * 24576, int(trace.size()) * (prefix + suffix) - r.hits * prefix,
                        r.ms);
            for (size_t i = 0; i < r.outputs.size(); ++i)
                std::printf("%s%d", i ? "," : "", r.outputs[i]);
            std::puts("]}");
        }
        std::fflush(stdout);
    }
}
