# Convenience targets for neutrino-linux (see README for full instructions).
.PHONY: all build install download test test-gpu test-full bench bench-contexts needle clean

all: build

build:
	cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
	cmake --build build -j "$$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"

install: build
	./scripts/install_local.sh

download:
	./scripts/download_weights.sh

test:
	./scripts/verify_all.sh

test-gpu:
	RUN_VULKAN=1 ./scripts/verify_all.sh

test-full:
	RUN_FULL=1 ./scripts/verify_all.sh

bench: build
	./build/bench_graph 2048 0 10 0

bench-contexts: build
	./scripts/bench_contexts.sh

needle:
	.venv/bin/python scripts/needle_test.py --backend vulkan --ctx 12288 --fillers 420

clean:
	rm -rf build
