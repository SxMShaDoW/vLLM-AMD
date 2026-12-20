# SPDX-License-Identifier: Apache-2.0
# Slim multi-stage Docker image for AMD Strix Halo / Gorgon Halo (gfx1151) + dual-USB4 TP=2.
#
# Architecture (zero /opt/venv duplication, strips 5.4 GiB _rocm_sdk_devel from final image,
# and keeps vllm-strix + _C*.so in a ~15 MB top layer for ~2s updates):
#
#   Stage 1 (runtime-base):  Ubuntu 24.04 + ROCm 10.x gfx1151 runtime + PyTorch ROCm + Triton
#   Stage 2 (builder):       Adds _rocm_sdk_devel + build tools -> builds upstream vLLM wheel
#   Stage 3 (strix-builder): Compiles vllm_strix/_C*.so for gfx1151 (~10s incremental rebuild)
#   Stage 4 (runtime):       FROM runtime-base + prebuilt vLLM wheel + ~15 MB vllm-strix layer
#
# Build:
#   docker build -t ghcr.io/charlie12345/vllm-amd:gfx1151 .

# =============================================================================
# Stage 1: Slim Runtime Base (ROCm 10.x runtime + PyTorch + Triton; NO devel SDK)
# =============================================================================
FROM ubuntu:24.04 AS runtime-base

ARG DEBIAN_FRONTEND=noninteractive
ARG ROCM_INDEX_URL=https://nightly.repo.amd.com/rocm/whl-next/

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTORCH_ROCM_ARCH=gfx1151 \
    VENV=/opt/venv

# Minimal runtime deps (g++ + python3.12-dev kept for torch.compile / Inductor C++ wrappers)
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl g++ git iproute2 libnuma1 python3.12 python3.12-dev python3.12-venv \
    && rm -rf /var/lib/apt/lists/* \
    && curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh \
    && uv venv --python python3.12 "$VENV"

ENV PATH="$VENV/bin:/usr/local/bin:/usr/bin:/bin"

# Install ROCm 10.x runtime + gfx1151 device libs first (smaller layer commit)
RUN uv pip install --python "$VENV/bin/python" --prerelease=allow \
      --index "$ROCM_INDEX_URL" \
      --default-index https://pypi.org/simple \
      rocm-sdk-core rocm-sdk-libraries rocm-sdk-device-gfx1151 \
    && rm -rf /root/.cache/uv /root/.cache/pip

# Install PyTorch ROCm + gfx1151 kernels + Triton + HF download tools
RUN uv pip install --python "$VENV/bin/python" --prerelease=allow \
      --index "$ROCM_INDEX_URL" \
      --default-index https://pypi.org/simple \
      torch amd-torch-device-gfx1151 torchvision amd-torchvision-device-gfx1151 torchaudio triton \
    && "$VENV/bin/python" -c "import torch; assert torch.version.hip, f'Expected ROCm torch, got {torch.__version__}'; print('ROCm torch OK:', torch.__version__, 'HIP:', torch.version.hip)" \
    && uv pip install --python "$VENV/bin/python" huggingface_hub hf_transfer hf_xet \
    && rm -rf /root/.cache/uv /root/.cache/pip

RUN ROCM_CORE="$("$VENV/bin/python" -c 'import _rocm_sdk_core, os; print(os.path.dirname(_rocm_sdk_core.__file__))')" \
    && ln -sfn "$ROCM_CORE" /opt/rocm-core

# =============================================================================
# Stage 2: Build Tools + _rocm_sdk_devel -> Compile upstream vLLM wheel
# =============================================================================
FROM runtime-base AS builder

ARG ROCM_INDEX_URL=https://nightly.repo.amd.com/rocm/whl-next/
ARG VLLM_REPO=https://github.com/charlie12345/vllm.git
ARG VLLM_REF=rocm-dfly2
ARG MAX_JOBS=4

ENV VLLM_TARGET_DEVICE=rocm

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build pkg-config \
    && rm -rf /var/lib/apt/lists/* \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
       | sh -s -- -y --profile minimal --default-toolchain stable \
    && uv pip install --python "$VENV/bin/python" --prerelease=allow \
      --index "$ROCM_INDEX_URL" \
      --default-index https://pypi.org/simple \
      rocm-sdk-devel \
    && uv pip install --python "$VENV/bin/python" \
      "cmake>=3.26.1,<4" ninja pybind11 "packaging>=24.2" wheel \
      "setuptools>=78.1.1,<80.0.0" "setuptools-scm>=8" "setuptools-rust>=1.9.0" \
      "jinja2>=3.1.6" regex \
    && rm -rf /root/.cache/uv /root/.cache/pip

ENV PATH="/root/.cargo/bin:$PATH"

RUN rocm-sdk init \
    && ROCM_DEVEL="$(rocm-sdk path --root)" \
    && ln -sfn "$ROCM_DEVEL" /opt/rocm-devel \
    && mkdir -p /opt/rocm-bitcode \
    && cp -aL "$ROCM_DEVEL/lib/llvm/amdgcn/bitcode/." /opt/rocm-bitcode/

ENV ROCM_PATH=/opt/rocm-devel \
    HIP_PATH=/opt/rocm-devel \
    HIP_DEVICE_LIB_PATH=/opt/rocm-bitcode \
    CMAKE_HIP_COMPILER=/opt/rocm-devel/lib/llvm/bin/clang++ \
    CMAKE_PREFIX_PATH="/opt/rocm-devel/lib/cmake:/opt/rocm-devel" \
    CPLUS_INCLUDE_PATH="/opt/rocm-devel/include/hipccl" \
    PATH="/root/.cargo/bin:/opt/rocm-devel/bin:/opt/rocm-devel/lib/llvm/bin:$VENV/bin:/usr/local/bin:/usr/bin:/bin"

# Build specialized ROCm/gfx1151 vLLM wheel (override VLLM_REPO/VLLM_REF for upstream main)
RUN git clone --depth 1 --branch "$VLLM_REF" "$VLLM_REPO" /opt/vllm \
    && mkdir -p /opt/wheels /opt/vllm-reqs \
    && cp /opt/vllm/requirements/common.txt /opt/vllm-reqs/ \
    && cd /opt/vllm \
    && VLLM_TARGET_DEVICE=rocm PYTORCH_ROCM_ARCH=gfx1151 MAX_JOBS="$MAX_JOBS" \
       CMAKE_ARGS="-DCMAKE_HIP_COMPILER=/opt/rocm-devel/lib/llvm/bin/clang++ -DCMAKE_HIP_FLAGS=-isystem/opt/rocm-devel/include/hipccl -DCMAKE_CXX_FLAGS=-isystem/opt/rocm-devel/include/hipccl" \
       uv build --wheel --no-build-isolation --python "$VENV/bin/python" --out-dir /opt/wheels . \
    && rm -rf /opt/vllm /root/.cache/uv /root/.cache/pip /root/.cargo/registry /root/.cargo/git

# =============================================================================
# Stage 3: Compile vllm_strix/_C*.so natively for gfx1151 (fast ~10s rebuild)
# =============================================================================
FROM builder AS strix-builder

WORKDIR /opt/vllm-strix
COPY . /opt/vllm-strix

RUN rm -rf /opt/vllm-strix/build \
    && cmake -B /opt/vllm-strix/build -G Ninja \
      -DCMAKE_HIP_COMPILER=/opt/rocm-devel/lib/llvm/bin/clang++ \
      -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
      -DROCM_SDK_DEVEL=/opt/rocm-devel \
      -DROCM_SDK_CORE=/opt/rocm-core \
      -DPython3_EXECUTABLE="$VENV/bin/python" \
      -Dpybind11_DIR="$("$VENV/bin/python" -m pybind11 --cmakedir)" \
    && cmake --build /opt/vllm-strix/build --target _C -j"$(nproc)" \
    && rm -rf /opt/vllm-strix/build \
    && chmod +x /opt/vllm-strix/docker/entrypoint.py \
                /opt/vllm-strix/scripts/strix_usb4_sync.py \
                /opt/vllm-strix/scripts/strix_mem_guard.py \
                /opt/vllm-strix/scripts/usb4_link_model.py \
                /opt/vllm-strix/scripts/usb4_setup.sh \
                /opt/vllm-strix/scripts/strix_doctor.sh

# =============================================================================
# Stage 4: Slim Runtime Image (NO _rocm_sdk_devel; ~15 MB vllm-strix top layer)
# =============================================================================
FROM runtime-base AS runtime

ARG INSTALL_VLLM_ERNIE=1

COPY --from=builder /opt/rocm-bitcode /opt/rocm-bitcode
COPY --from=builder /opt/wheels /opt/wheels
COPY --from=builder /opt/vllm-reqs /opt/vllm-reqs

ENV ROCM_PATH=/opt/rocm-core \
    HIP_PATH=/opt/rocm-core \
    HIP_DEVICE_LIB_PATH=/opt/rocm-bitcode \
    PATH="$VENV/bin:/opt/rocm-core/bin:/usr/local/bin:/usr/bin:/bin"

# Install prebuilt upstream vLLM wheel + runtime deps + optional vLLM-ERNIE
RUN uv pip install --python "$VENV/bin/python" --prerelease=allow \
      -r /opt/vllm-reqs/common.txt \
      "mistral-common[image]>=2.0.0rc1" \
      "numba>=0.60" "grpcio>=1.70" "grpcio-reflection>=1.70" "packaging>=24.2" scipy gguf \
    && uv pip install --python "$VENV/bin/python" --no-deps /opt/wheels/vllm-*.whl \
    && if [ "$INSTALL_VLLM_ERNIE" = "1" ]; then \
         git clone --depth 1 https://github.com/baidu/vLLM-ERNIE.git /opt/vllm-ernie \
         && uv pip install --python "$VENV/bin/python" --no-deps -e /opt/vllm-ernie \
         && rm -rf /opt/vllm-ernie/.git; \
       fi \
    && rm -rf /opt/wheels /opt/vllm-reqs /root/.cache/uv /root/.cache/pip

# Top layer (~15 MB): vllm-strix plugin + prebuilt gfx1151 _C*.so
WORKDIR /opt/vllm-strix
COPY --from=strix-builder /opt/vllm-strix /opt/vllm-strix

RUN uv pip install --python "$VENV/bin/python" --no-build-isolation --no-deps -e /opt/vllm-strix \
    && echo "/opt/rocm-core/share/amd_smi" > "$VENV/lib/python3.12/site-packages/amdsmi.pth" \
    && /usr/sbin/groupadd -f render \
    && "$VENV/bin/python" -c "import torch, amdsmi, vllm, vllm_strix, vllm_strix._C; assert torch.version.hip; print('vllm-strix slim runtime OK:', vllm.__version__, torch.__version__, 'HIP:', torch.version.hip)"

LABEL org.opencontainers.image.title="vLLM-AMD (vllm-strix) gfx1151" \
      org.opencontainers.image.description="Slim ROCm runtime for AMD Strix Halo / Gorgon Halo (gfx1151) with dual-USB4 TP=2, BF16/NVFP4/MXFP4/MLX-6bit/W4A16 HIP kernels, and DFlash2/DSpark spec decode" \
      org.opencontainers.image.source="https://github.com/charlie12345/vLLM-AMD" \
      org.opencontainers.image.licenses="Apache-2.0"

EXPOSE 8080
ENTRYPOINT ["/opt/venv/bin/python", "/opt/vllm-strix/docker/entrypoint.py"]
