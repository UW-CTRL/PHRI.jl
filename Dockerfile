# PHRI.jl (ICRA 2024): run the closed-loop simulations of Figs. 5 and 6 again
# and compare them with the results the authors saved in experimental_results/.
#
#   docker build -t phri .
#   docker run --rm --init phri                        # 20 of 199 scenarios each
#   docker run --rm --init -e PHRI_STRIDE=5 phri       # 40 of 199
#
# PHRI_STRIDE  simulate every n-th of the 199 scenarios (default 10)
# PHRI_PROCS   worker processes (default 2)
# PHRI_OUT     folder for the per-run CSV (default /out; a folder mounted there
#              must be writable for the user of the container, uid 1000)
#
# CPU only, no display, no commercial solver (ECOS and HiGHS).
# Julia 1.9.3 is the version stored in the authors' notebooks; it matters both
# for reading the serialized .dat files and for the random numbers.
FROM julia:1.9.3-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl libgl1 xauth xvfb \
 && rm -rf /var/lib/apt/lists/*

ENV JULIA_DEPOT_PATH=/opt/julia PHRI_ENV=/opt/phri_env GKSwstype=nul \
    JULIA_NUM_PRECOMPILE_TASKS=2 JULIA_CPU_TARGET=generic

# General registry at the state of 2023-09-07 21:30 UTC, used once and removed
ARG REGISTRY=b672684d71241df575cfcb711f6f51890205b96b
COPY docker/install_env.jl /opt/install_env.jl
RUN mkdir -p /opt/julia/registries/General \
 && curl -fsSL --retry 5 --retry-all-errors \
      "https://github.com/JuliaRegistries/General/archive/${REGISTRY}.tar.gz" -o /tmp/registry.tar.gz \
 && tar -xzf /tmp/registry.tar.gz -C /opt/julia/registries/General --strip-components=1 \
 && xvfb-run -a julia /opt/install_env.jl \
 && rm -rf /tmp/registry.tar.gz /opt/julia/registries

COPY . /phri
RUN useradd -m phri && mkdir -p /out && chown phri /out

ENV PHRI_OUT=/out JULIA_DEPOT_PATH=/home/phri/.julia:/opt/julia
USER phri
WORKDIR /phri/src
CMD ["bash", "/phri/docker/run_demo.sh"]
