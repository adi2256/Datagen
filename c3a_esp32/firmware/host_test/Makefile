# Host tests for the C3A ESP32 firmware.  Usage:  make   (build + run, writes result.txt)
# Picks up c3a_weights.h (this folder) and ../c3a_detector/c3a_norm.h automatically once they exist.
CC     ?= gcc
CFLAGS ?= -std=c99 -O2 -Wall -Wextra -pedantic
CSV    ?= ../../export/feature_test_vectors.csv
BUILD  ?= /tmp/fw/build
DEFS   := $(if $(wildcard c3a_weights.h),-DUSE_REAL_WEIGHTS) $(if $(wildcard ../c3a_detector/c3a_norm.h),-DUSE_REAL_NORM)

all: run

$(BUILD)/test_features: test_features.c ../c3a_detector/c3a_features.h
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -o $@ test_features.c -lm
	g++ -x c++ -std=c++17 -Wall -Wextra -fsyntax-only test_features.c

$(BUILD)/mlp_ref: mlp_ref.c ../c3a_detector/c3a_features.h $(wildcard c3a_weights*.h)
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(DEFS) -o $@ mlp_ref.c -lm

run: $(BUILD)/test_features $(BUILD)/mlp_ref
	{ echo "== c3a host tests, $$($(CC) --version | head -1)"; \
	  echo "== test_features"; $(BUILD)/test_features $(CSV); \
	  echo "== mlp_ref"; $(BUILD)/mlp_ref $(CSV); } 2>&1 | tee result.txt

.PHONY: all run
