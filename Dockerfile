# KERMT property prediction: finetune NV-KERMT-70M-v2 on a SMILES + property CSV, then serve the model.
# Port of the built-in kermt image (tamarind-tools-kermt): same public CUDA base, same conda env, same pinned weights.
# Base image is public (Docker Hub). Ubuntu 22.04 on purpose: the conda env below was built and measured on it.
FROM nvidia/cuda:12.6.3-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends wget ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Miniforge, pinned and checksummed (the sha256 is the release asset's digest published by GitHub).
ARG MINIFORGE_VERSION=26.3.2-3
ARG MINIFORGE_SHA256=848194851a98903134187fbb4ab50efe87b003e0c0f808f97644b7524a62bf2c
RUN wget -q "https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/Miniforge3-${MINIFORGE_VERSION}-Linux-x86_64.sh" -O /tmp/miniforge.sh \
    && echo "${MINIFORGE_SHA256}  /tmp/miniforge.sh" | sha256sum --check --strict - \
    && /bin/bash /tmp/miniforge.sh -b -p /opt/miniforge3 \
    && rm -f /tmp/miniforge.sh

# The tool env. CONDA_OVERRIDE_CUDA lets conda resolve the GPU build with no GPU on the build machine.
COPY environment.yml /tmp/environment.yml
RUN CONDA_OVERRIDE_CUDA=12.6 PATH=/opt/miniforge3/bin:$PATH conda env create -n kermt -f /tmp/environment.yml \
    && PATH=/opt/miniforge3/bin:$PATH conda clean -afy

# The SDK from a pinned commit of the public repo: PyPI 0.7.1 lacks tm.log_dataset and @tm.splitter.
RUN /opt/miniforge3/envs/kermt/bin/pip install --no-cache-dir \
    https://github.com/Tamarind-Bio/tamarind-cli/archive/c8aca7ebf7a488032334caa7f3eb719caeb75183.tar.gz

# Pretrained checkpoint and its vocabularies, from the public HF repo at a pinned revision, baked OUTSIDE /app (uploaded source
# replaces /app at run time; the run has no network). The checkpoint's sha256 is the one HF publishes for that revision.
ENV HF_HOME=/opt/hf
RUN /opt/miniforge3/envs/kermt/bin/python -c "\
from huggingface_hub import snapshot_download; \
snapshot_download('nvidia/NV-KERMT-70M-v2', revision='7df5eb3179235fdea1e8124db73215da33d77dce', \
local_dir='/opt/kermt/model/NV-KERMT-70M-v2')" \
    && cd /opt/kermt/model/NV-KERMT-70M-v2 \
    && echo "e9e6649bc96503fbdb3023e312764ecbbbafd686d9a62865a1fec9466cea6be3  kermt_contrastive_v2.0.pt" | sha256sum --check --strict - \
    && echo "c30db667d18aa8dbbfb1c6d843f5cb56dcf3bfd6718ae91e766192c54c6d4863  pretrain_smiles_vocab.pkl" | sha256sum --check --strict - \
    && test -f pretrain_atom_vocab.json && test -f pretrain_bond_vocab.json && test -f LICENSE

# NVIDIA Open Model License section 3.1: a copy of the agreement (LICENSE, downloaded above) and this notice travel with the weights.
RUN printf '%s\n' \
    'Licensed by NVIDIA Corporation under the NVIDIA Open Model License' \
    'Model: nvidia/NV-KERMT-70M-v2 (revision 7df5eb3179235fdea1e8124db73215da33d77dce)' \
    'Source code: Apache License 2.0 (NVIDIA-Digital-Bio/KERMT)' \
    > /opt/kermt/model/NV-KERMT-70M-v2/NOTICE

ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PATH=/opt/miniforge3/envs/kermt/bin:$PATH

WORKDIR /app
COPY . /app
