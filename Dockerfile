# syntax=docker/dockerfile:1.7
#
# Caphlon CUDA `llama-server` image — CUDA 12.4, sm_75 (RTX 2060 / Turing).
#
# Builds the patched PrismML llama.cpp (PTQ1_SB / type 144 ternary superblock) and
# ships **only** `llama-server` plus the shared libraries it needs. No model, no
# `llama-cli`, no `llama-bench`, no web UI:
#
#   docker run --gpus all -p 8080:8080 -v /srv/models:/models \
#     ghcr.io/maobui2907/caphlon-server-cuda:cu124-latest \
#     -m /models/Caphlon-2-27B-PTQ1_SB.gguf
#
# The CUDA source is fetched at build time (this repo only carries the patch), so
# the whole build context is `patches/` — see .dockerignore.

ARG CUDA_VERSION=12.4.1
ARG UBUNTU_VERSION=22.04

# ---------------------------------------------------------------------------
# Stage 1: build llama-server with the PTQ1_SB patch
# ---------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS builder

# PrismML-Eng/llama.cpp revision the patch in patches/ applies cleanly to.
ARG PRISM_COMMIT=6447906bf96c1a023980d3453fb59daa6af3bb23
# Reported by `llama-server --version` (the upstream build number this fork tracks).
ARG PRISM_BUILD_NUMBER=12128
# Turing = 75. RTX 2060 is the target; extra archs would only lengthen the build.
ARG CUDA_ARCH=75
# CCCL tag the patched CUDA sources need (same as the repo's release-binaries CI).
ARG CCCL_VERSION=v3.4.3

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git cmake ninja-build build-essential libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src

# 1. Fetch the exact source revision (a tar.gz keeps the layer ~39 MB).
RUN curl -fsSL --retry 5 --retry-delay 3 --http1.1 \
        "https://codeload.github.com/PrismML-Eng/llama.cpp/tar.gz/${PRISM_COMMIT}" \
        -o /tmp/prism_src.tar.gz \
    && mkdir -p llsrc \
    && tar -xzf /tmp/prism_src.tar.gz -C llsrc --strip-components=1 \
    && rm -f /tmp/prism_src.tar.gz

# 2. Apply the PTQ1_SB kernel patch and prove it landed. An unpatched tree builds a
#    stock server that cannot read Caphlon-2 GGUFs, so this is a hard failure.
COPY patches/prismll_ptq1_sb_cuda_metal.patch /src/prismll_ptq1_sb_cuda_metal.patch
RUN git -C llsrc init -q \
    && git -C llsrc apply /src/prismll_ptq1_sb_cuda_metal.patch \
    && grep -q 'GGML_TYPE_PTQ1_SB' llsrc/ggml/include/ggml.h \
    && grep -q 'GGML_TYPE_PTQ1_SB' llsrc/ggml/src/ggml-cuda/common.cuh

# 3. Configure + build. GGML_BACKEND_DL makes ggml load each backend with dlopen at
#    runtime instead of linking them in (what upstream's own `server-cuda` image
#    does): libcuda.so.1 is only injected by the NVIDIA container runtime, so a
#    directly-linked CUDA backend would make the image refuse to start anywhere a
#    GPU driver is not mounted. Only `llama-server` is built — the patch's other
#    tool targets are configured but never compiled.
RUN cmake -S llsrc -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DLLAMA_BUILD_NUMBER="${PRISM_BUILD_NUMBER}" \
        -DLLAMA_BUILD_COMMIT="${PRISM_COMMIT}" \
        -DGGML_NATIVE=OFF \
        -DGGML_AVX2=ON \
        -DGGML_BACKEND_DL=ON \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
        -DGGML_CUDA_CCCL_VERSION="${CCCL_VERSION}" \
        -DGGML_CUDA_NCCL=OFF \
        -DGGML_CUDA_FA_QUANTS="q8_0-q8_0;f16-f16" \
        -DLLAMA_DSPARK_MARKOV_CUDA=OFF \
        -DLLAMA_OPENSSL=OFF \
        -DLLAMA_CURL=OFF \
        -DLLAMA_BUILD_UI=OFF \
        -DLLAMA_USE_PREBUILT_UI=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_APP=OFF \
        -DLLAMA_BUILD_TOOLS=ON \
        -DLLAMA_BUILD_SERVER=ON \
    && cmake --build build --target llama-server -j"$(nproc)"

# 4. Build-time assertions: real sm_75 device code in the CUDA backend, a binary
#    that runs, and no other llama.cpp tool produced. The stub lib dir is only on
#    the loader path here so `--version` can start without a GPU driver.
RUN set -eu; \
    export LD_LIBRARY_PATH="/usr/local/cuda/lib64/stubs:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"; \
    test -f ./build/bin/libggml-cuda.so; \
    ./build/bin/llama-server --version > /tmp/version.txt 2>&1; \
    cat /tmp/version.txt; \
    grep -q 'version:' /tmp/version.txt; \
    cuobjdump --list-elf ./build/bin/libggml-cuda.so > /tmp/elf.txt; \
    echo "== cuobjdump --list-elf (first 5) =="; head -5 /tmp/elf.txt; \
    if ! grep -q 'sm_75' /tmp/elf.txt; then \
      echo "FAIL: libggml-cuda.so has no sm_75 device code" >&2; \
      echo "--- archs actually present (real) ---" >&2; \
      grep -oE 'sm_[0-9]+' /tmp/elf.txt | sort -u >&2 || echo "(none)" >&2; \
      echo "--- archs present (virtual/PTX) ---" >&2; \
      cuobjdump --list-ptx ./build/bin/libggml-cuda.so 2>&1 | grep -oE 'compute_[0-9]+' | sort -u >&2 || echo "(none)" >&2; \
      exit 1; \
    fi; \
    cuobjdump --list-ptx ./build/bin/libggml-cuda.so > /tmp/ptx.txt || true; \
    test ! -e ./build/bin/llama-cli; \
    test ! -e ./build/bin/llama-bench; \
    ls -lh ./build/bin; \
    { echo "== cuobjdump --list-elf (sm_75 device code) =="; \
      grep 'sm_75' /tmp/elf.txt; \
      echo "sm_75 ELF images: $(grep -c 'sm_75' /tmp/elf.txt)"; \
      echo "== cuobjdump --list-ptx =="; \
      grep 'sm_75' /tmp/ptx.txt || echo "(no PTX images listed)"; \
      echo "== llama-server =="; \
      head -1 /tmp/version.txt; \
    } > /src/cuda-arch.txt; \
    cat /src/cuda-arch.txt

# ---------------------------------------------------------------------------
# Stage 2: runtime image — llama-server only
# ---------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION} AS runtime

ARG PRISM_COMMIT=6447906bf96c1a023980d3453fb59daa6af3bb23

ENV DEBIAN_FRONTEND=noninteractive

# libgomp1 is the only extra runtime dependency (OpenMP, used by the CPU backend).
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Binary and every shared library in one directory: ggml finds its backends next
# to the executable, and DT_NEEDED siblings resolve from the same dir.
WORKDIR /app
COPY --from=builder /src/build/bin/llama-server /app/
COPY --from=builder /src/build/bin/lib*.so* /app/
# Proof, produced at build time, that the shipped backend really contains sm_75
# device code. cuobjdump is not in the runtime image, so the evidence travels with
# the image and the CI smoke test asserts on it.
COPY --from=builder /src/cuda-arch.txt /app/cuda-arch.txt

# Fail the build here — not at model-load time — if a library is missing.
# `libcuda.so.1` is expected to be unresolved: the NVIDIA container runtime
# injects it from the host driver, and the CUDA backend is dlopened, so its
# absence only means "no GPU" (the server then runs on CPU).
RUN set -eu; \
    export LD_LIBRARY_PATH="/usr/local/cuda/lib64:/app:${LD_LIBRARY_PATH:-}"; \
    test -f /app/libggml-cuda.so; \
    for f in /app/llama-server /app/lib*.so; do \
      bad="$(ldd "$f" | grep 'not found' | grep -v 'libcuda\.so' || true)"; \
      if [ -n "$bad" ]; then echo "unresolved libs in $f:" >&2; echo "$bad" >&2; exit 1; fi; \
    done; \
    /app/llama-server --version > /tmp/rt-version.txt 2>&1; \
    cat /tmp/rt-version.txt; \
    grep -q 'version:' /tmp/rt-version.txt

# The NVIDIA container runtime mounts the host driver under /usr/local/nvidia (GKE
# only mounts it there), and the dlopened CUDA libs need /app on the loader path.
ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/nvidia/lib:/usr/local/cuda/lib64:/app

# So `docker run -m /models/x.gguf` is enough: bind 0.0.0.0:8080 by default.
ENV LLAMA_ARG_HOST=0.0.0.0 \
    LLAMA_ARG_PORT=8080

LABEL org.opencontainers.image.title="caphlon-server-cuda" \
      org.opencontainers.image.description="llama.cpp llama-server with the Caphlon PTQ1_SB patch — CUDA 12.4, sm_75 (RTX 2060)" \
      org.opencontainers.image.source="https://github.com/MaoBui2907/Caphlon-Model" \
      org.opencontainers.image.revision="${PRISM_COMMIT}" \
      org.opencontainers.image.licenses="Apache-2.0"

WORKDIR /models
EXPOSE 8080

ENTRYPOINT ["/app/llama-server"]
