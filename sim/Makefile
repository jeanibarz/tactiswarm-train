CC      := gcc
CFLAGS  := -O3 -march=native -fopenmp -ffp-contract=off -fno-fast-math -Wall -Wextra -shared -fPIC
LDFLAGS := -lm
TARGET  := libtactiswarm.so
ASAN_TARGET  := libtactiswarm_asan.so
UBSAN_TARGET := libtactiswarm_ubsan.so
ASAN_FLAGS   := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -ffp-contract=off -fno-fast-math -Wall -Wextra -shared -fPIC
UBSAN_FLAGS  := -O1 -g -fsanitize=undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -ffp-contract=off -fno-fast-math -Wall -Wextra -shared -fPIC
WCONV_FLAGS  := -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Wconversion -fsyntax-only -fPIC
SRC     := tactiswarm_core.c tactiswarm_bots.c
KM_SRC  := tactiswarm_km.c
HDR     := tactiswarm_core.h tactiswarm_maps.h tactiswarm_maps_large.h tactiswarm_maps_proc.h tactiswarm_comms.h \
           $(wildcard tactiswarm_maps_custom*.h)
INC     := $(sort $(wildcard *.inc))

NVCC        := $(shell which nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
CUDA_ARCH   ?= native
NVCCFLAGS   := -O3 --std=c++17 --fmad=false --prec-div=true --prec-sqrt=true \
               -arch=$(CUDA_ARCH) -Xcompiler -fPIC -shared
CUDA_TARGET := libtactiswarm_cuda.so
CUDA_SRC    := tactiswarm_core.cu

FAST_CFLAGS := -O3 -march=native -ffp-contract=fast -Wall -Wextra -shared -fPIC
FAST_TARGET := libtactiswarm_fast.so
FAST_SRC    := fast_policy_fma.c

.PHONY: all fast-lib cuda asan ubsan wconversion clean

all: $(TARGET) $(if $(wildcard $(FAST_SRC)),$(FAST_TARGET))

fast-lib: $(FAST_TARGET)

$(FAST_TARGET): $(FAST_SRC)
	$(CC) $(FAST_CFLAGS) $(FAST_SRC) $(LDFLAGS) -o $(FAST_TARGET)

$(TARGET): $(SRC) $(KM_SRC) $(HDR) $(INC)
	$(CC) $(CFLAGS) $(SRC) $(KM_SRC) $(LDFLAGS) -o $(TARGET)

asan: $(ASAN_TARGET)

$(ASAN_TARGET): $(SRC) $(KM_SRC) $(HDR) $(INC)
	$(CC) $(ASAN_FLAGS) $(SRC) $(KM_SRC) $(LDFLAGS) -o $(ASAN_TARGET)

ubsan: $(UBSAN_TARGET)

$(UBSAN_TARGET): $(SRC) $(KM_SRC) $(HDR) $(INC)
	$(CC) $(UBSAN_FLAGS) $(SRC) $(KM_SRC) $(LDFLAGS) -o $(UBSAN_TARGET)

wconversion: $(SRC) $(KM_SRC) $(HDR) $(INC)
	$(CC) $(WCONV_FLAGS) tactiswarm_core.c
	$(CC) $(WCONV_FLAGS) tactiswarm_bots.c
	$(CC) $(WCONV_FLAGS) tactiswarm_km.c

cuda: $(CUDA_TARGET)

$(CUDA_TARGET): $(CUDA_SRC) $(SRC) $(HDR) $(INC)
	$(NVCC) $(NVCCFLAGS) $(CUDA_SRC) -o $(CUDA_TARGET)

clean:
	rm -f $(TARGET) $(FAST_TARGET) $(ASAN_TARGET) $(UBSAN_TARGET) $(CUDA_TARGET)
