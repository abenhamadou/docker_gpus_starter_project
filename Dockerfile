# Start from a PyTorch + CUDA compatible base
#FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04
# ───────────────────────────────────────────────
# Base image: Ubuntu with CUDA 12.8 and cuDNN
# ───────────────────────────────────────────────
FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

# Set working directory
WORKDIR /app


# Remove problematic NVIDIA repos to avoid GPG errors
RUN rm -f /etc/apt/sources.list.d/cuda.list && \
    rm -f /etc/apt/sources.list.d/nvidia-ml.list

# --- System dependencies ---
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.8-dev \
    build-essential \
    ffmpeg \
    libavformat-dev \
    libavcodec-dev \
    libavdevice-dev \
    libavfilter-dev \
    libavutil-dev \
    libswscale-dev \
    libswresample-dev \
    wget \
    git \
    cmake \
    libgl1-mesa-glx \
    libglib2.0-0 \
    ca-certificates \
    bzip2 \
    curl \
    pkg-config \
    unzip \
    && update-ca-certificates \
    && rm -rf /var/lib/apt/lists/*


# --- Set CUDA environment variables ---
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}
ENV FORCE_CUDA=1
ENV TORCH_CUDA_ARCH_LIST="6.0;6.1;7.0;7.5;8.0;8.6"

# --- Install micromamba (minimal, fast, conda-compatible) ---
RUN curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C /usr/local/bin/ bin/micromamba --strip-components=1

# --- Set environment variables for micromamba ---
ENV MAMBA_ROOT_PREFIX=/opt/micromamba
ENV PATH=$MAMBA_ROOT_PREFIX/bin:$PATH
SHELL ["/bin/bash", "-c"]


# --- Copy environment.yml ---
COPY environment.yaml /app/environment.yaml

# --- Create environment from environment.yml ---
RUN micromamba create -y -n myenv -f /app/environment.yaml \
    -c nvidia -c pytorch \
    pytorch=2.10 torchvision torchaudio \
    && micromamba clean -a -y

# --- Verify CUDA is available ---
RUN nvcc --version && echo "CUDA compilation tools available"

#RUN micromamba install -n myenv -y -c nvidia -c pytorch \
#    pytorch=2.10 torchvision torchaudio

# Copy requirements and install pip packages
COPY requirements.txt /app/requirements.txt
RUN micromamba run -n myenv pip install --no-cache-dir -r /app/requirements.txt \
    --exists-action=w \
    --disable-pip-version-check \
    --prefer-binary \
    --upgrade-strategy only-if-needed

# Copy application code
COPY . /app

# --- Default environment on container start ---
ENTRYPOINT ["micromamba", "run", "-n", "myenv"]
CMD ["python"]


