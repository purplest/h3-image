# h3-image — MiniMax-H3-Image inference on Apple Silicon (C / Objective-C / Metal).
# SPEC.md is the source of truth — kept local-only (untracked, gitignored);
# the build contract is SPEC part 6 §4. GPU runtime derived from h3.c@8974cc0 (MIT).
#
#   make            → h3-image + build/h3i_shaders.metal
#   make lib        → build/libh3image.a + build/h3i_shaders.metal (no CLI yet)
#   make app-lib    → build/app/ staged for the macOS app (lib + shaders +
#                     public headers + module.modulemap; PLAN-macos-app.md)
#   make test       → every build/test_* (stop at first failure), then tests/test_cli.sh
#   make test-quick → layout weights stream gpu_ops handoff ane + cli
#   make check-images
#   make bench      → tools/bench.sh WxH RUNS (BENCH_ARGS, default 1024x1024 2)
#   make tools      → build/<name> for each tools/*.c
#   make clean

CC = clang
AR = ar

# FP contraction OFF everywhere: the spec's separately-rounded F32 ops must
# not fuse; explicit fma() calls still emit FMA (SPEC §1.4, §4.0, §5).
CFLAGS = -std=c11 -O3 -MMD -MP -Wall -Wextra -Wpedantic -Wshadow -Wconversion \
         -Wno-sign-conversion -ffp-contract=off -D_DARWIN_C_SOURCE -Isrc \
         $(EXTRA_CFLAGS)
OBJCFLAGS = $(CFLAGS) -fobjc-arc
FRAMEWORKS = -framework Foundation -framework Metal -framework MetalPerformanceShaders \
             -framework MetalPerformanceShadersGraph -framework Accelerate \
             -framework ImageIO -framework CoreGraphics -framework UniformTypeIdentifiers \
             -framework CoreML
LDLIBS = $(FRAMEWORKS) -licucore -lm

C_SRCS := $(shell find src -name '*.c' 2>/dev/null)
M_SRCS := $(shell find src -name '*.m' 2>/dev/null)
LIB_C_SRCS := $(filter-out src/app/main.c,$(C_SRCS))
LIB_OBJS := $(patsubst %,build/%.o,$(LIB_C_SRCS) $(M_SRCS))
MAIN_OBJ := build/src/app/main.c.o

TEST_C_BINS := $(patsubst tests/%.c,build/%,$(wildcard tests/test_*.c))
TEST_M_BINS := $(patsubst tests/%.m,build/%,$(wildcard tests/test_*.m))
TEST_BINS := $(TEST_C_BINS) $(TEST_M_BINS)
TOOL_SRCS := $(wildcard tools/*.c)
TOOL_BINS := $(patsubst tools/%.c,build/%,$(TOOL_SRCS))

# SPEC §6.5 quick suite (the full gate is `make test`).
QUICK_TESTS := test_layout test_weights test_stream test_gpu_ops test_handoff test_ane

.PHONY: all lib app-lib app headers test test-quick check-images bench tools clean tests-build

all: h3-image build/h3i_shaders.metal

# Library + shaders only: lets tests build and run before src/app/main.c
# (the CLI) exists — SPEC §1.7 build order step 8.
lib: build/libh3image.a build/h3i_shaders.metal

# The macOS app links the engine at its own deployment target (macOS 15,
# per app/Info.plist); these objects carry that minos so the link is
# clean. They live in build/appobj — not build/app, which app-lib
# restages from scratch on every run.
APP_MIN_VERSION ?= 15.0
APP_LIB_OBJS := $(patsubst %.c,build/appobj/%.c.o,$(LIB_C_SRCS)) \
                $(patsubst %.m,build/appobj/%.m.o,$(M_SRCS))

build/appobj/%.c.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -mmacosx-version-min=$(APP_MIN_VERSION) -c $< -o $@

build/appobj/%.m.o: %.m
	@mkdir -p $(dir $@)
	$(CC) $(OBJCFLAGS) -mmacosx-version-min=$(APP_MIN_VERSION) -c $< -o $@

build/appobj/libh3image.a: $(APP_LIB_OBJS)
	@mkdir -p build/appobj
	rm -f $@
	$(AR) rcs $@ $(APP_LIB_OBJS)

# Stage everything the macOS app target needs (PLAN-macos-app.md phase 1):
# the static library, the shader bundle, the public header tree (consumed
# with HEADER_SEARCH_PATHS = build/app/include; quoted includes inside the
# headers are rooted there) and a module map for Swift import.
app-lib: build/appobj/libh3image.a build/h3i_shaders.metal
	@rm -rf build/app
	@mkdir -p build/app/include/app build/app/include/gpu
	cp build/appobj/libh3image.a build/app/libh3image.a
	cp build/h3i_shaders.metal build/app/h3i_shaders.metal
	cp src/h3i.h build/app/include/h3i.h
	cp src/app/api.h src/app/pipeline.h src/app/paths.h src/app/progress.h \
	   build/app/include/app/
	cp src/gpu/gpu.h build/app/include/gpu/gpu.h
	@printf 'module h3image {\n    umbrella "include"\n    export *\n}\n' \
	    > build/app/module.modulemap
	@echo "staged build/app/ (libh3image.a + h3i_shaders.metal + include/ + module.modulemap)"

# macOS app bundle: build/H3Image.app (PLAN-macos-app.md phase 2).
# Script-driven (app/build.sh): swiftc + the staged app-lib tree, no
# .xcodeproj needed; headless bridge check:
#   build/H3Image.app/Contents/MacOS/H3Image --selftest
app:
	./app/build.sh

# Stage the public integration headers (the docs/INTEGRATION.md
# contract) into a stable build/include/ tree for library consumers.
headers:
	@rm -rf build/include
	@mkdir -p build/include/app build/include/gpu
	cp src/h3i.h build/include/
	cp src/app/api.h src/app/pipeline.h src/app/paths.h src/app/progress.h \
	   build/include/app/
	cp src/gpu/gpu.h build/include/gpu/
	@echo "staged build/include/ (public headers: app/api.h + deps)"

build/%.c.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

build/%.m.o: %.m
	@mkdir -p $(dir $@)
	$(CC) $(OBJCFLAGS) -c $< -o $@

# Archive deleted and recreated each time (SPEC §6.4).
build/libh3image.a: $(LIB_OBJS)
	@mkdir -p build
	rm -f $@
	$(AR) rcs $@ $(LIB_OBJS)

h3-image: $(MAIN_OBJ) build/libh3image.a
	$(CC) $(CFLAGS) -o $@ $(MAIN_OBJ) build/libh3image.a $(LDLIBS)

# Combined shader source (SPEC §6.4): h3.c-derived base + h3-image kernels.
build/h3i_shaders.metal: src/gpu/shaders.metal src/gpu/kernels.metal
	@mkdir -p build
	cat src/gpu/shaders.metal src/gpu/kernels.metal > $@

# Two-step test build: compile to an object, then link object + archive.
build/tests/%.c.o: tests/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

build/tests/%.m.o: tests/%.m
	@mkdir -p $(dir $@)
	$(CC) $(OBJCFLAGS) -c $< -o $@

$(TEST_C_BINS): build/test_%: build/tests/test_%.c.o build/libh3image.a
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

$(TEST_M_BINS): build/test_%: build/tests/test_%.m.o build/libh3image.a
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

# ggml oracle (A1): compiled with contraction FAST so `dl*q - ml` fuses
# exactly as ggml does on Apple Silicon (tests/ggml_ref.h); vendored
# upstream code keeps its own conversion warnings suppressed.
build/tests/ggml_ref.c.o: tests/ggml_ref.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -ffp-contract=fast -Wno-conversion -c $< -o $@

build/test_gguf: build/tests/ggml_ref.c.o

build/tools/%.c.o: tools/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(TOOL_BINS): build/%: build/tools/%.c.o build/libh3image.a
	$(CC) $(CFLAGS) -o $@ $^ $(LDLIBS)

tests-build: $(TEST_BINS) $(TOOL_BINS)

# SPEC §6.4: every build/test_* (stop at first nonzero), then test_cli.sh,
# each preceded by "== <name>".
test: build/h3i_shaders.metal $(TEST_BINS)
	@for t in $(TEST_BINS); do echo "== $${t##*/}"; ./$$t || exit 1; done
	@echo "== test_cli.sh"; ./tests/test_cli.sh

test-quick: build/h3i_shaders.metal $(addprefix build/,$(QUICK_TESTS))
	@for t in $(QUICK_TESTS); do echo "== $$t"; ./build/$$t || exit 1; done
	@echo "== test_cli.sh"; ./tests/test_cli.sh

check-images: all
	./tests/check_images.sh

# SPEC §6 benchmark script; BENCH_ARGS overrides the default WxH RUNS.
BENCH_ARGS ?= 1024x1024 2

bench: all tools
	./tools/bench.sh $(BENCH_ARGS)

tools: $(TOOL_BINS)

clean:
	rm -rf build h3-image

# Keep pattern-built objects (make would otherwise delete them as intermediates).
.SECONDARY:

-include $(shell find build -name '*.d' 2>/dev/null)