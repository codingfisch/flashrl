// Fuzz: a synthetic env for the test suite's config fuzzing. Every shape is a -D macro (fuzz.py
// passes them); the dynamics are cheap integer hashes, so cpu and cuda builds agree bitwise.
// Reward: per discrete head, the act hits a state-dependent target; per continuous act, it lands
// within .5 of one. Done at random (done_rate) or at max_steps, which resets every agent of the env
#define N_RAM_BYTES FUZZ_RAM_BYTES  // bytes past the struct are padding, never read
#define N_RAM_OBS_BYTES (4 * N_AGENTS_PER_ENV)  // state only, not step

typedef struct { f32 done_rate; i32 max_steps; f32 reward_scale; } EnvConfig;
typedef struct { u32 state[N_AGENTS_PER_ENV]; } EnvObsRam;
typedef struct {
    EnvObsRam obs;
    u32 step;
} EnvRam;
RAM_ASSERT_FITS(EnvRam, N_RAM_BYTES);

static inline u32 fuzz_hash(u32 x) {  // lowbias32
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

static inline f32 fuzz_unit(u32 x) {  // exact, [0, 1)
    return (f32)(fuzz_hash(x) >> 8) * (1.0f / 16777216.0f);
}

static inline u32 fuzz_rand_bits(f32 *rand, i32 a) {
    return (u32)(rand[a % N_RANDS] * 16777216.0f) + (u32)a * 0x9e3779b9u;
}

static inline void env_reset(EnvConfig *config, EnvRam *ram, f32 *rand) {
    ram->step = 0;
    for (i32 a = 0; a < N_AGENTS_PER_ENV; a++)
        ram->obs.state[a] = fuzz_hash(fuzz_rand_bits(rand, a) + 1);
}

static inline void
env_step(EnvConfig *config, EnvRam *ram, f32 *act, f32 *rand, f32 *reward, i8 *done, f32 *metrics) {
    const i32 dims[2] = {N_DISC_CHOICES_0, N_DISC_CHOICES_1};
    i32 timeout = ++ram->step >= (u32)config->max_steps;
    if (timeout) ram->step = 0;
    for (i32 a = 0; a < N_AGENTS_PER_ENV; a++) {
        const f32 *acts = &act[a * N_ACT];
        u32 s = ram->obs.state[a], mix = 0;
        i32 hits = 0;
        for (i32 c = 0; c < N_CONT_ACTS; c++) {
            f32 ac = acts[c], target = 2.0f * fuzz_unit(s ^ (0x51u + c)) - 1.0f;
            hits += ac > target - .5f && ac < target + .5f;
            mix ^= (u32)(ac > target) << c;
        }
        for (i32 h = 0; h < N_DISC_ACTS; h++) {
            u32 ad = (u32)acts[N_CONT_ACTS + h];
            hits += ad == fuzz_hash(s ^ (0x7au + h)) % (u32)dims[h];
            mix ^= ad << (8 * h + 8);
        }
        s = fuzz_hash(s ^ mix ^ fuzz_hash(fuzz_rand_bits(rand, a)));
        reward[a] = config->reward_scale * hits;
        done[a] = timeout || (fuzz_hash(s ^ 0xd0eu) & 0xffff) < (u32)(config->done_rate * 65536.0f);
        ram->obs.state[a] = done[a] ? fuzz_hash(fuzz_rand_bits(rand, a) + 1) : s;
        metrics[a * N_METRICS] = (f32)hits;
    }
}

static inline void env_ram_obs(EnvConfig *config, EnvObsRam *obs_ram, i32 agent_id, f32 *obs) {
    u32 s = obs_ram->state[agent_id];
    for (i32 k = 0; k < N_RAW_OBS; k++)  // scales 1..8, offsets -1..1: work for the norm
        obs[k] = (f32)(1 << (k % 4)) * (fuzz_unit(s + (u32)k * 0x9e3779b9u) - .5f) + (f32)(k % 3 - 1);
}

static inline void env_render(EnvConfig *config, EnvRam *ram) {
    printf("step %u  state[0] %08x\n", ram->step, ram->obs.state[0]);
}
