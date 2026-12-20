# Franka sim2sim environment (MuJoCo Playground rss2025 + native MuJoCo)
# Base image is already present locally (no Docker Hub pull needed).
FROM registry.cluster.local/user_liaoyang111/dit:5.6-20261122

SHELL ["/bin/bash", "-lc"]
ENV DEBIAN_FRONTEND=noninteractive

# Isolated Python 3.12 environment (Playground rss2025 requires >=3.12)
RUN conda create -y -p /opt/py312 python=3.12 pip && conda clean -afy
ENV PATH=/opt/py312/bin:$PATH

RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel

COPY docker/requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt

# CPU PyTorch is enough for policy export / weight patching (training uses JAX/MJX).
RUN python -m pip install --no-cache-dir torch==2.9.1+cpu \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple

# Bake a copy of the source for console scripts, while runtime PYTHONPATH points
# to the mounted /data1/ly tree so host edits take effect immediately.
COPY third_party/mujoco_playground/rss2025 /opt/mujoco_playground_rss2025
RUN python -m pip install --no-cache-dir --no-deps -e /opt/mujoco_playground_rss2025

ENV MUJOCO_GL=egl \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    JAX_DEFAULT_MATMUL_PRECISION=highest \
    PYTHONPATH=/data1/ly/franka-sim2sim/src:/data1/ly/franka-sim2sim/third_party/mujoco_playground/rss2025

WORKDIR /data1/ly/franka-sim2sim

ENTRYPOINT []
CMD ["bash"]
