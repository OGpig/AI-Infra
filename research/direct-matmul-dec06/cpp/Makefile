CXX ?= g++
CROSS ?= aarch64-linux-gnu-g++
FLAGS = -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -pthread -I$(DEPS)/usr/include
DEPS ?= deps
RKNN ?= ../../../third_party/rknn
ARM_GLIB ?= $(DEPS)/arm/usr
RUN = main.cpp decoder.cpp matmul.cpp tokenizer.cpp
HEADERS = model.hpp decoder.hpp matmul.hpp tokenizer.hpp prefill_compute.hpp prefill_pmu.hpp prefill_trace.hpp gate_pipeline.hpp page_probe.hpp ../../../tools/ttft_phase.hpp
.PHONY: all
all: qwen-export qwen-run qwen-cpu qwen-fp16

qwen-fp16: fp16_check.cpp model.hpp
	$(CROSS) $(FLAGS) -I$(RKNN)/include fp16_check.cpp -L$(RKNN)/lib/aarch64 -lrknnrt -o $@

qwen-export: export.cpp model.hpp
	$(CXX) $(FLAGS) export.cpp -o $@

qwen-run: $(RUN) $(HEADERS)
	$(CROSS) $(FLAGS) -fopenmp -I$(RKNN)/include -I$(ARM_GLIB)/include/glib-2.0 -I$(ARM_GLIB)/lib/aarch64-linux-gnu/glib-2.0/include $(RUN) -L$(RKNN)/lib/aarch64 -lrknnrt -L$(DEPS) -lglib-2.0 -Wl,--allow-shlib-undefined -o $@

qwen-cpu: $(RUN) $(HEADERS)
	$(CXX) $(FLAGS) -DQWEN_CPU $(RUN) $$(pkg-config --cflags --libs glib-2.0) -o $@

qwen-board-cpu: $(RUN) $(HEADERS)
	$(CROSS) $(FLAGS) -DQWEN_CPU -I$(ARM_GLIB)/include/glib-2.0 -I$(ARM_GLIB)/lib/aarch64-linux-gnu/glib-2.0/include $(RUN) -L$(DEPS) -lglib-2.0 -Wl,--allow-shlib-undefined -o $@
