# Adds a C++ compiler to an existing trainfuzz image so torch.compile(backend="inductor") works on CPU.
# The base image is not modified.
#   docker build -f docker/Dockerfile.cc --build-arg BASE=trainfuzz:cpu -t trainfuzz:cpu-cc docker
#   docker build -f docker/Dockerfile.cc --build-arg BASE=trainfuzz:nightly-20261103 -t trainfuzz:nightly-20261103-cc docker
ARG BASE=trainfuzz:cpu
FROM ${BASE}
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
