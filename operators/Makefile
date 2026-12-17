
ifndef CFG
  CFG=release
endif

# CUDA support is disabled by default
# To enable CUDA, explicitly set CUDA_AVAILABLE=1
# Requirements: an NVIDIA GPU and driver, and at run time the CUDA 12 runtime libraries
# (cudart, cublas, cublasLt, curand, cufft) and cuDNN 8 on the library path. The build
# needs no CUDA toolkit; ONNX Runtime's CUDA provider loads these when a session starts.
ifndef CUDA_AVAILABLE
  CUDA_AVAILABLE=0
else
  $(info CUDA_AVAILABLE explicitly set to $(CUDA_AVAILABLE))
endif

ifeq ($(CFG),debug)
  BUILD_TYPE=Debug
else ifeq ($(CFG),asan)
  BUILD_TYPE=RelWithDebInfo
else
  BUILD_TYPE=Release
endif

BUILD_DIR := $(BUILD_TYPE)

ifeq ($(CFG),asan)
  BUILD_DIR := Asan
  CMAKE_SANITIZER_FLAG := -DENABLE_SANITIZER=ON
else
  CMAKE_SANITIZER_FLAG :=
endif

# Number of parallel ninja jobs. High parallelism can exceed the power limits
# or OOM some hosts, so allow overriding via AXELERA_NINJA_JOBS.
ifdef AXELERA_NINJA_JOBS
  NINJA_JOBS := $(AXELERA_NINJA_JOBS)
else
  NINJA_JOBS := $(shell nproc --all --ignore=2)
endif

PREFIX_DIR := $(realpath $(dir $(abspath $(firstword $(MAKEFILE_LIST)))))
PKG_CONFIG_PATH := $(AXELERA_RUNTIME_DIR)/lib/pkgconfig:$(PKG_CONFIG_PATH)

INSTALL_DIR := $(PREFIX_DIR)/lib

ARCH := $(shell uname -m)
ifeq ($(ARCH),arm64)
  ONNX_RUNTIME_ARCH := aarch64
else
ifeq ($(ARCH),aarch64)
  ONNX_RUNTIME_ARCH := aarch64
else
ifeq ($(ARCH),arm)
  ONNX_RUNTIME_ARCH := aarch64
else
ifeq ($(ARCH),x86_64)
  ONNX_RUNTIME_ARCH := x64
else
ifeq ($(ARCH),riscv64)
  # No ONNX Runtime release exists for riscv64, so nothing is downloaded.
  # CMake then uses an ONNX Runtime that the user provides: the
  # libonnxruntime pkg-config module, or else the default search paths.
  ONNX_RUNTIME_SYSTEM := 1
else
  $(error Unsupported architecture: $(ARCH) "$(MACHINE_ARCH)")
endif
endif
endif
endif
endif

OS := $(shell uname -s)
ifeq ($(OS),Linux)
  ONNX_RUNTIME_OS := linux
  SHA256SUM := sha256sum
else
ifeq ($(OS),Darwin)
  ONNX_RUNTIME_OS := osx
  ONNX_RUNTIME_ARCH := arm64
  SHA256SUM := shasum -a 256
else
  $(error Unsupported OS: $(OS))
endif
endif
ONNX_RUNTIME_VERSION := 1.17.1
ONNX_RUNTIME_BASEDIR := onnxruntime
# ONNX Runtime comes from Microsoft's NuGet packages, which carry the same binaries as
# the GitHub release tarballs. The tree under $(ONNX_RUNTIME_DIR) keeps the tarball layout.
# The build takes the package from Microsoft's feed first and from our Artifactory, which holds
# an unmodified copy, if that fails; the pinned sha256 checks either copy.
ONNX_RUNTIME_MIRROR := https://software.axelera.ai/artifactory/axelera-third-party/onnxruntime
ifeq ($(CUDA_AVAILABLE),1)
  ONNX_RUNTIME_DIRNAME := onnxruntime-$(ONNX_RUNTIME_OS)-$(ONNX_RUNTIME_ARCH)-cuda-$(ONNX_RUNTIME_VERSION)
  ONNX_RUNTIME_PACKAGE := microsoft.ml.onnxruntime.gpu.linux
  # nuget.org has the CUDA 11 build of this version; Microsoft's CUDA 12 feed has the CUDA 12 one.
  ONNX_RUNTIME_FEED := https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/nuget/v3/flat2
  ONNX_RUNTIME_SHA256 := 3b8710e919c64443be4ec72662c71c056d49ebed91662193baef1d215c50720b
  ONNX_RUNTIME_INCLUDE := buildTransitive/native/include
else
  ONNX_RUNTIME_DIRNAME := onnxruntime-$(ONNX_RUNTIME_OS)-$(ONNX_RUNTIME_ARCH)-$(ONNX_RUNTIME_VERSION)
  ONNX_RUNTIME_PACKAGE := microsoft.ml.onnxruntime
  ONNX_RUNTIME_FEED := https://api.nuget.org/v3-flatcontainer
  ONNX_RUNTIME_SHA256 := 60493669633f99542a0a3e4dd17bfa9542cbfcd9852ef672f8c36ce6a9d2d935
  ONNX_RUNTIME_INCLUDE := build/native/include
endif
ONNX_RUNTIME_NAME := $(ONNX_RUNTIME_PACKAGE).$(ONNX_RUNTIME_VERSION)
ONNX_RUNTIME_MIRROR_URL := $(ONNX_RUNTIME_MIRROR)/$(ONNX_RUNTIME_NAME).nupkg
ONNX_RUNTIME_URL := $(ONNX_RUNTIME_FEED)/$(ONNX_RUNTIME_PACKAGE)/$(ONNX_RUNTIME_VERSION)/$(ONNX_RUNTIME_NAME).nupkg
# NuGet runtime identifier of the library to take from the package.
ONNX_RUNTIME_RID := $(ONNX_RUNTIME_OS)-$(subst aarch64,arm64,$(ONNX_RUNTIME_ARCH))
ifeq ($(OS),Darwin)
  ONNX_RUNTIME_LIB := libonnxruntime.dylib
  ONNX_RUNTIME_LIB_VERSIONED := libonnxruntime.$(ONNX_RUNTIME_VERSION).dylib
else
  ONNX_RUNTIME_LIB := libonnxruntime.so
  ONNX_RUNTIME_LIB_VERSIONED := libonnxruntime.so.$(ONNX_RUNTIME_VERSION)
endif
ONNX_RUNTIME_DIR := $(ONNX_RUNTIME_BASEDIR)/$(ONNX_RUNTIME_DIRNAME)
ifeq ($(ONNX_RUNTIME_SYSTEM),1)
  # No bundled ONNX Runtime, so the download rule has nothing to fetch.
  ONNX_RUNTIME_DIR :=
endif

CMAKE_CACHE := $(BUILD_DIR)/CMakeCache.txt

# [tracy] AX_ENABLE_TRACY=ON|OFF sets the CMake option of the same name. Left unset,
# the build keeps what its cache holds. A value that differs from the cache
# reconfigures and rebuilds (check_cmake_rerun), so switching needs no clobber.
# The cached value is passed back explicitly when unset, because the --fresh
# reconfigure of check_cmake_rerun discards the cache and would reset it to OFF.
CACHED_TRACY := $(shell sed -n 's/^AX_ENABLE_TRACY:BOOL=//p' $(CMAKE_CACHE) 2>/dev/null)
ifdef AX_ENABLE_TRACY
  CMAKE_TRACY_FLAG := -DAX_ENABLE_TRACY=$(AX_ENABLE_TRACY)
else ifneq ($(CACHED_TRACY),)
  CMAKE_TRACY_FLAG := -DAX_ENABLE_TRACY=$(CACHED_TRACY)
endif
# AX_TRACY_NETWORK=ON|OFF sets whether the Tracy client accepts profilers from other
# hosts (operators/AxTracy.cmake), the same way: sticky, carried across --fresh, and
# a value that differs from the cache reconfigures, which rebuilds the client.
CACHED_TRACY_NETWORK := $(shell sed -n 's/^AX_TRACY_NETWORK:BOOL=//p' $(CMAKE_CACHE) 2>/dev/null)
ifdef AX_TRACY_NETWORK
  CMAKE_TRACY_FLAG += -DAX_TRACY_NETWORK=$(AX_TRACY_NETWORK)
else ifneq ($(CACHED_TRACY_NETWORK),)
  CMAKE_TRACY_FLAG += -DAX_TRACY_NETWORK=$(CACHED_TRACY_NETWORK)
endif
# Whether a value passed on the command line differs from the cache.
TRACY_RECONFIGURE :=
ifdef AX_ENABLE_TRACY
  ifneq ($(AX_ENABLE_TRACY),$(CACHED_TRACY))
    TRACY_RECONFIGURE := 1
  endif
endif
ifdef AX_TRACY_NETWORK
  ifneq ($(AX_TRACY_NETWORK),$(CACHED_TRACY_NETWORK))
    TRACY_RECONFIGURE := 1
  endif
endif
# Whether this configure builds with Tracy. Its configure downloads the Tracy source,
# so it can fail on a machine without network access. That failure must not remove
# a working install: instead of clobber-it, the build is configured back without
# Tracy, and lib/ and the onnxruntime download stay.
TRACY_CONFIGURE := $(filter ON on 1 TRUE true YES yes,$(lastword $(subst =, ,$(filter -DAX_ENABLE_TRACY=%,$(CMAKE_TRACY_FLAG)))))
define tracy-configure-failed
	echo "\n*** The configure with AX_ENABLE_TRACY=ON failed, see above. The operators are" && \
	echo "*** configured back with AX_ENABLE_TRACY=OFF; the installed libraries are left as" && \
	echo "*** they were. If the Tracy download failed, see docs/tutorials/tracy-profiling.md" && \
	echo "*** (offline build). If cmake reported missing packages, install them and run" && \
	echo "*** make operators AX_ENABLE_TRACY=ON again.\n" && \
	(cd $(BUILD_DIR) && PKG_CONFIG_PATH=$(PKG_CONFIG_PATH) cmake .. -DAX_ENABLE_TRACY=OFF > /dev/null 2>&1 || true)
endef

define run-cmake
	mkdir -p $(BUILD_DIR)
	cd $(BUILD_DIR) && \
	PKG_CONFIG_PATH=$(PKG_CONFIG_PATH) cmake .. $(1) $(CMAKE_SANITIZER_FLAG) $(CMAKE_TRACY_FLAG) $(CMAKE_EXTRA_ARGS) -GNinja -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_BUILD_TYPE=$(BUILD_TYPE) \
		-DCMAKE_INSTALL_PREFIX=$(PREFIX_DIR) -DCMAKE_INSTALL_LIBDIR=lib -DCUDA_AVAILABLE=$(CUDA_AVAILABLE)$(if $(filter 1,$(ONNX_RUNTIME_SYSTEM)), -DONNX_RUNTIME_SYSTEM=1) || \
		(cd .. && \
		$(if $(TRACY_CONFIGURE),$(call tracy-configure-failed) && exit 1,\
		echo "\n*** Some platforms may have different/extra package requirements not covered by SDK installation." && \
		echo "*** If cmake has reported missing packages you may need to identify and install these separately.\n" && \
		$(call clobber-it) && exit 1))
endef

gst_ops_install:  $(BUILD_DIR) $(ONNX_RUNTIME_DIR) $(INSTALL_DIR) | check_cmake_rerun
# If build directory doesn't exist, its prerequisites will create it and run ninja
# If it exists, only run ninja if there's work to do
ifneq ($(wildcard $(BUILD_DIR)),)
ifeq (,$(findstring no work to do,$(shell ninja -n -C $(BUILD_DIR))))
	ninja -C $(BUILD_DIR) install -j $(NINJA_JOBS)
endif
endif

check_cmake_rerun:
ifneq ($(wildcard $(BUILD_DIR)),)
ifneq (,$(findstring build.ninja older,$(shell ninja -n -d explain -C $(BUILD_DIR) 2>&1)))
	$(call run-cmake,--fresh)
endif
ifneq ($(TRACY_RECONFIGURE),)
	$(call run-cmake)
	ninja -C $(BUILD_DIR) install -j $(NINJA_JOBS)
endif
endif

$(CMAKE_CACHE):
	$(call run-cmake)

$(BUILD_DIR) $(INSTALL_DIR): $(ONNX_RUNTIME_DIR) $(CMAKE_CACHE) | check_cmake_rerun
	ninja -C $(BUILD_DIR) install -j $(NINJA_JOBS)
	$(if $(filter asan,$(CFG)),cp $(BUILD_DIR)/fix_deepbind.so $(INSTALL_DIR)/)
	@touch $@

ifeq ($(CFG),asan)
$(BUILD_DIR)/fix_deepbind.so: $(PREFIX_DIR)/fix_deepbind.c $(CMAKE_CACHE)
	gcc -shared -fPIC -o $@ $< -ldl

$(BUILD_DIR): $(BUILD_DIR)/fix_deepbind.so
endif

# The tree is assembled in $(ONNX_RUNTIME_STAGE) and renamed last, so a failed step
# never leaves a $(ONNX_RUNTIME_DIR) that make would take as complete.
# The package headers have CRLF line endings; they are stored with LF like the tarball's.
ONNX_RUNTIME_STAGE := $(ONNX_RUNTIME_DIRNAME).part
$(ONNX_RUNTIME_DIR):
	mkdir -p $(ONNX_RUNTIME_BASEDIR)
	(cd $(ONNX_RUNTIME_BASEDIR) && rm -rf $(ONNX_RUNTIME_STAGE) && \
		(wget -O $(ONNX_RUNTIME_NAME).nupkg $(ONNX_RUNTIME_URL) || \
			wget -O $(ONNX_RUNTIME_NAME).nupkg $(ONNX_RUNTIME_MIRROR_URL)) && \
		echo "$(ONNX_RUNTIME_SHA256)  $(ONNX_RUNTIME_NAME).nupkg" | $(SHA256SUM) -c - && \
		mkdir -p $(ONNX_RUNTIME_STAGE)/include && \
		unzip -q -j $(ONNX_RUNTIME_NAME).nupkg '$(ONNX_RUNTIME_INCLUDE)/*' -d $(ONNX_RUNTIME_STAGE)/crlf && \
		for h in $(ONNX_RUNTIME_STAGE)/crlf/*; do \
			tr -d '\r' < "$$h" > "$(ONNX_RUNTIME_STAGE)/include/$${h##*/}" || exit 1; done && \
		rm -rf $(ONNX_RUNTIME_STAGE)/crlf && \
		unzip -q -j $(ONNX_RUNTIME_NAME).nupkg 'runtimes/$(ONNX_RUNTIME_RID)/native/*' -d $(ONNX_RUNTIME_STAGE)/lib && \
		mv $(ONNX_RUNTIME_STAGE)/lib/$(ONNX_RUNTIME_LIB) $(ONNX_RUNTIME_STAGE)/lib/$(ONNX_RUNTIME_LIB_VERSIONED) && \
		ln -s $(ONNX_RUNTIME_LIB_VERSIONED) $(ONNX_RUNTIME_STAGE)/lib/$(ONNX_RUNTIME_LIB) && \
		unzip -q -j $(ONNX_RUNTIME_NAME).nupkg LICENSE ThirdPartyNotices.txt -d $(ONNX_RUNTIME_STAGE) && \
		mv $(ONNX_RUNTIME_STAGE) $(ONNX_RUNTIME_DIRNAME)) || ($(call clobber-it) && exit 1)
	ln -snf $(ONNX_RUNTIME_DIRNAME) onnxruntime/onnxruntime
	mkdir -p lib
	for lib in onnxruntime/onnxruntime/lib/*; do ln -snf "../$${lib}" lib; done

clear-cmake-cache:
	rm -rf $(CMAKE_CACHE)

clean:
	-ninja clean -C $(BUILD_DIR)

define clobber-it
	rm -rf $(BUILD_DIR) $(INSTALL_DIR)  $(ONNX_RUNTIME_DIR) $(ONNX_RUNTIME_BASEDIR)/$(ONNX_RUNTIME_NAME).nupkg $(ONNX_RUNTIME_BASEDIR)/$(ONNX_RUNTIME_STAGE) $(ONNX_RUNTIME_BASEDIR)/onnxruntime
endef

clobber:
	$(call clobber-it)

.phony: clean clobber gst_ops_install check_cmake_rerun
