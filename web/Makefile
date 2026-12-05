# every folder with a <env>/<env>.c is an env (libc/ has none). A page's input[data-wasm] switches to its other build:
# USE_PIXELS=1 if its .c has an #if USE_PIXELS, PRETRAINED (webrl.h) if it has an <env>_pretrained.bin
ENVS       = $(patsubst %/,%,$(dir $(wildcard */*.c)))
PIXEL_ENVS = $(patsubst %/,%,$(dir $(shell grep -l '^.if USE_PIXELS' */*.c)))
WASMS      = $(foreach e,$(ENVS),$(e)/$(e).wasm)
VARIANTS   = $(foreach e,$(PIXEL_ENVS),$(e)/$(e)_pixels.wasm)
PRETRAINED = $(patsubst %.bin,%.wasm,$(wildcard */*_pretrained.bin))
# make seeded: WEB_SEEDED copies for ../test/web/train.mjs, with webrl.h's web_seed exported, flat in SEED_DIR
# (gitignored)
SEED_DIR   = ../test/web/build
SEEDED     = $(addprefix $(SEED_DIR)/,$(notdir $(WASMS) $(VARIANTS)))

# what env.js calls; only these are exported, so the rest can be inlined away
EXPORTS = game_init game_resize game_set_model game_update game_act \
          game_info_ptr game_env_set game_render game_show_env \
          train_start train_step train_epoch train_n_epochs train_batch_size train_mean_return train_metric \
          net_params_ptr net_n_params game_view_ptr game_view_c game_view_h game_view_w game_view_decimals \
          game_view_diff game_paddle_ptr \
          set_n_threads thread_main thread_stack_top __stack_pointer
SEEDED_EXPORTS = game_init game_env_set train_start train_step train_epoch train_n_epochs train_mean_return \
                 train_metric set_n_threads thread_main thread_stack_top __stack_pointer web_seed

CC = clang
# -inline-threshold=100 (default 225): ~10% smaller at the same speed
CFLAGS   = --target=wasm32 --no-standard-libraries -O3 -mllvm -inline-threshold=100 -mbulk-memory -msimd128 \
           -matomics -fopenmp  # libc/omp.h: the train worker's threads
CPPFLAGS = -I../flashrl/env -I../flashrl/flash/cpu -I. -isystem libc
STRIP    = -Wl,--strip-all
LDFLAGS  = -Wl,--no-entry -Wl,--allow-undefined $(EXPORTS:%=-Wl,--export=%) $(STRIP) -Wl,--stack-first \
           -Wl,--shared-memory -Wl,--import-memory -Wl,--export-memory \
           -Wl,--initial-memory=33554432 -Wl,--max-memory=4294967296  # as env.js's sharedMemory
DEPS     = $(addprefix ../flashrl/,env/core.h env/common.h flash/cpu/net.h flash/cpu/optim.h) \
           $(wildcard libc/*.h) webrl.h

.PHONY: all pages seeded clean
all: $(WASMS) $(VARIANTS) $(PRETRAINED)
# every env's index.html and index.html (from home.html), generated from pages.mjs's configs
pages: pages.mjs style.css home.html
	node pages.mjs
seeded: $(SEEDED)

# the env class's FPS (else EnvBase's): play's STEP_HZ, as play.py's (no comment after it: its spaces would be in
# the value)
fps_in = $(shell sed -n 's/^ *FPS = \([0-9.]*\).*/\1/p' $(1))
fps    = $(or $(call fps_in,../flashrl/env/$(1).py),$(call fps_in,../flashrl/env/base.py))

$(SEEDED): EXPORTS = $(SEEDED_EXPORTS)
$(SEEDED): STRIP =
$(SEEDED): CPPFLAGS += -DWEB_SEEDED
$(VARIANTS) $(filter %_pixels.wasm,$(SEEDED)): CPPFLAGS += -DUSE_PIXELS=1
$(WASMS): %.wasm: %.c ../flashrl/env/%.h ../flashrl/env/%.py $(DEPS)
	$(CC) $(CFLAGS) $(CPPFLAGS) -DSTEP_HZ=$(call fps,$*).f $(LDFLAGS) -o $@ $<
$(VARIANTS): %_pixels.wasm: %.c ../flashrl/env/%.h ../flashrl/env/%.py $(DEPS)
	$(CC) $(CFLAGS) $(CPPFLAGS) -DSTEP_HZ=$(call fps,$*).f $(LDFLAGS) -o $@ $<
$(PRETRAINED): %_pretrained.wasm: %.c %_pretrained.bin ../flashrl/env/%.h ../flashrl/env/%.py $(DEPS)
	xxd -i < $*_pretrained.bin > $*_pretrained.inc
	$(CC) $(CFLAGS) $(CPPFLAGS) -DPRETRAINED='"$*_pretrained.inc"' -DSTEP_HZ=$(call fps,$*).f $(LDFLAGS) -o $@ $<
	rm $*_pretrained.inc

.SECONDEXPANSION:
$(SEEDED): $(SEED_DIR)/%.wasm: $$(subst _pixels,,$$*)/$$(subst _pixels,,$$*).c $(DEPS)
	mkdir -p $(@D)
	$(CC) $(CFLAGS) $(CPPFLAGS) -DSTEP_HZ=$(call fps,$(basename $<)).f $(LDFLAGS) -o $@ $<

clean:
	rm -f $(WASMS) $(VARIANTS) $(PRETRAINED)
	rm -rf $(SEED_DIR)
