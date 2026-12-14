# Worker image: our worker code + vendored OpenPCDet / WildDet3D on top of the CUDA dependency layer
# (docker/worker-deps). CUDA extensions are compiled here; model weights are mounted at runtime
# from assets/checkpoints (python tools/atk.py assets pull).
# Build with `docker compose build worker-base`: compose supplies `worker-deps` (additional_contexts).
FROM worker-deps

ARG HTTP_PROXY
ARG HTTPS_PROXY
ARG http_proxy
ARG https_proxy
ARG NO_PROXY
ARG no_proxy

ENV WORKER_SOURCE_ROOT=/workspace/services/workers/base \
    WORKER_CKPT_ROOT=/workspace/services/workers/base/ckpts \
    OPENPCDET_SOURCE_ROOT=/workspace/services/workers/base/vendor/openpcdet \
    OPENPCDET_CKPT_ROOT=/workspace/services/workers/base/ckpts/openpcdet \
    WILDDET3D_SOURCE_ROOT=/workspace/services/workers/base/vendor/WildDet3D \
    WILDDET3D_CKPT_ROOT=/workspace/services/workers/base/ckpts/wilddet3d \
    YOLO_SOURCE_ROOT=/workspace/services/workers/base/yolo \
    YOLO_CKPT_ROOT=/workspace/services/workers/base/ckpts/yolo \
    DATASET_PLUGIN_ROOT=/workspace/services/datasets \
    PYTHONPATH=/workspace/services:/workspace/services/workers/base:/workspace/services/workers/base/vendor:/workspace/services/workers/base/vendor/openpcdet

WORKDIR /workspace/services/workers/base/vendor/openpcdet

RUN mkdir -p /tmp/runtime-root /workspace/services/workers/base/ckpts

# Compile OpenPCDet's CUDA ops in place (pcdet/ops/**/*.so are build outputs, never committed).
# Only vendor/openpcdet is copied first, so edits to the rest of the worker, WildDet3D or the
# dataset plugins reuse this cached (slow) compile step.
COPY services/workers/base/vendor/openpcdet /workspace/services/workers/base/vendor/openpcdet
RUN /opt/venv/bin/python setup.py develop

# The rest of the source; COPY adds files and keeps the compiled .so / egg-info from the step above.
COPY services/workers/base /workspace/services/workers/base
COPY services/datasets /workspace/services/datasets

EXPOSE 8010

CMD ["/opt/venv/bin/python", "-m", "uvicorn", "worker_base.main:app", "--host", "0.0.0.0", "--port", "8010"]
