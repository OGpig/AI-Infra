#!/usr/bin/env python3
"""按 coding.txt 原文编译 13 段 C++17 手写题，在独立临时目录运行断言。"""

import argparse
from pathlib import Path
import subprocess
import tempfile

HEADERS = """algorithm cmath condition_variable cstddef cstdint cstdio limits
memory mutex queue stdexcept utility vector"""

TESTS = r"""
#include <cassert>
#include <thread>

static bool near(double x, double y) { return std::abs(x - y) < 1e-6; }

template<class Error, class Fn>
static void expect_error(Fn fn) {
    try { fn(); }
    catch (const Error&) { return; }
    assert(false && "expected exception");
}

int main() {
    using F = std::vector<float>;
    using I8 = std::vector<std::int8_t>;
    using Ids = std::vector<std::size_t>;

    const float masked = -std::numeric_limits<float>::infinity();
    const auto p = stableSoftmax({1000, 1001, masked});
    assert(p.size() == 3 && near(p[0], 0.268941421) && near(p[1], 1 - p[0]) && p[2] == 0);
    assert(stableSoftmax({masked, masked}) == F(2, 0));
    assert(stableSoftmax({}).empty());

    const float a[] = {1, 2, 3, 4, 5, 6}, b[] = {7, 8, 9, 10, 11, 12};
    assert(gemm(a, b, 2, 2, 3) == F({58, 64, 139, 154}));
    assert(gemm(nullptr, nullptr, 2, 3, 0) == F(6, 0));

    assert(rmsNorm({0, 0}, {1, 2}, 1e-5f) == F(2, 0));
    const auto norm = rmsNorm({3, 4}, {1, 2}, .5f);
    assert(near(norm.at(0), 3 / std::sqrt(13.0)) && near(norm.at(1), 8 / std::sqrt(13.0)));
    expect_error<std::invalid_argument>([] { rmsNorm({1}, {}, 1); });
    expect_error<std::invalid_argument>([] { rmsNorm({1}, {1}, 0); });

    const auto sym = quantSym({-2, 0, 1, 2});
    assert(near(sym.first, 2.0 / 127) && sym.second == I8({-127, 0, 64, 127}));
    assert(quantSym({0, 0}) == std::make_pair(1.f, I8(2, 0)));

    const auto af = quantAffine({0, 1, 255});
    assert(af.zero == -128 && af.scale == 1 && af.centeredSum == 256);
    assert(af.q == I8({-128, -127, 127}));
    const auto zeros = quantAffine({0, 0});
    assert(zeros.scale == 1 && zeros.zero == 0 && zeros.centeredSum == 0 && zeros.q == I8(2, 0));

    assert(correctedDot(43, 12, 3, 4, 2, 1, 1) == 7);
    const auto x = quantAffine({-1, 0, 2}), w = quantAffine({-3, 1, 0});
    int raw = 0, sum = 0, centered = 0;
    for (std::size_t i = 0; i < x.q.size(); ++i) {
        raw += x.q.at(i) * w.q.at(i);
        sum += x.q.at(i);
        centered += (x.q.at(i) - x.zero) * (w.q.at(i) - w.zero);
    }
    assert(near(correctedDot(raw, sum, w.centeredSum, x.zero, w.zero, x.scale, w.scale),
                double(centered) * x.scale * w.scale));

    I8 input(64 * 896);
    for (std::size_t i = 0; i < input.size(); ++i) input[i] = int(i % 251) - 125;
    const auto packed = packNative(input, 64, 896);
    assert(packed.size() == input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        const std::size_t r = i / 896, c = i % 896;
        const auto off = (r / 32 * 28 + c / 32) * 1024 + r % 32 * 32 + c % 32;
        assert(packed.at(off) == input[i]);
    }
    expect_error<std::invalid_argument>([] { packNative(I8(31 * 32), 31, 32); });

    const auto stats = mergeSoftmax({2, 1}, {5, 1});
    assert(stats.maximum == 5 && near(stats.sum, 1 + std::exp(-3.0)));
    assert(mergeSoftmax({}, stats).sum == stats.sum && mergeSoftmax({}, {}).sum == 0);

    const auto y = attentionOne({1, 0}, {1000, 0, 1001, 0}, {2, 4, 8, 6});
    const double alpha = 1 / (1 + std::exp(1 / std::sqrt(2.0)));
    assert(near(y.at(0), 8 - 6 * alpha) && near(y.at(1), 6 - 2 * alpha));
    assert(attentionOne({1}, {}, {}) == std::vector<double>(1, 0));
    expect_error<std::invalid_argument>([] { attentionOne({1, 1}, {1}, {1}); });

    assert(topK({2, 5, 5, 3}, 2) == Ids({1, 2}));
    assert(topK({2, 5, 5, 3}, 8) == Ids({1, 2, 3, 0}));
    assert(topK({5, 5, 5}, 1) == Ids({0}) && topK({1}, 0).empty());

    assert(alignUp(20518, 64) == 20544 && alignUp(64, 64) == 64);
    expect_error<std::invalid_argument>([] { alignUp(3, 24); });
    expect_error<std::overflow_error>([] { alignUp(std::numeric_limits<std::size_t>::max(), 2); });

    assert(readPrefix("sample.bin", 3) == std::vector<unsigned char>({0, 255, 3}));
    expect_error<std::runtime_error>([] { readPrefix("sample.bin", 5); });
    expect_error<std::runtime_error>([] { readPrefix("missing.bin", 1); });

    TaskQueue q;
    assert(q.push(7) && q.push(9));
    q.close();
    int task = -1;
    assert(!q.push(11) && q.pop(task) && task == 7 && q.pop(task) && task == 9 && !q.pop(task));
    TaskQueue concurrent;
    std::vector<int> slots[2];
    auto consume = [&](int id) {
        int value;
        while (concurrent.pop(value)) slots[id].push_back(value);
    };
    std::thread first(consume, 0), second(consume, 1);
    for (int i = 0; i < 1000; ++i) assert(concurrent.push(i));
    concurrent.close();
    first.join();
    second.join();
    auto& all = slots[0];
    all.insert(all.end(), slots[1].begin(), slots[1].end());
    std::sort(all.begin(), all.end());
    assert(all.size() == 1000);
    for (int i = 0; i < 1000; ++i) assert(all[i] == i);
    std::puts("PASS: 13 C++17 examples including 1000 queued tasks");
}
"""


def make_source(path):
    rows = path.read_text(encoding="utf-8-sig").splitlines()
    if len(rows) != 13:
        raise ValueError("Expected 13 examples. Update the tests alongside the question set.")
    source = [f"#include <{name}>" for name in HEADERS.split()]
    for number, row in enumerate(rows, 1):
        parts = row.split("§")
        if len(parts) != 9 or parts[0] != "code" or not parts[8].strip():
            raise ValueError(f"Invalid coding.txt row {number}")
        source.extend([f'#line 1 "coding.txt-row-{number}"', parts[8].replace(r"\n", "\n")])
    return "\n".join([*source, '#line 1 "tests.cpp"', TESTS])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sanitize", action="store_true", help="Enable ASan and UBSan")
    args = parser.parse_args()
    source = make_source(Path(__file__).with_name("coding.txt"))
    flags = ["-std=c++17", "-pthread", "-Wall", "-Wextra", "-pedantic"]
    if args.sanitize:
        flags.extend(["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                      "-fno-omit-frame-pointer"])
    else:
        flags.append("-O2")
    with tempfile.TemporaryDirectory(prefix="code-examples-", dir=".") as folder:
        work = Path(folder)
        (work / "examples.cpp").write_text(source, encoding="utf-8")
        (work / "sample.bin").write_bytes(bytes([0, 255, 3, 1]))
        cmd = ["g++", *flags, "examples.cpp", "-o", "examples"]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=work, check=True, timeout=120)
        subprocess.run(["./examples"], cwd=work, check=True, timeout=15)


if __name__ == "__main__":
    main()
