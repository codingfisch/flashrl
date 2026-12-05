// One env on one canvas, without any page around it: its wasm (webrl.h) drawn by the platform_* functions below, the
// game loop, speed, the observation view, keys' actions, training and the saved agent. webrl.js builds an env's
// own page on it (panels, plots, keys), index.html builds its cards on it. Params, plots and env settings persist in
// localStorage under flashrl-<kind>-<env>, which both read. Kinds: params, score, train, env, shown (the play env on
// the canvas), view, speed and the page's open-<panel title>.
//
// Whatever a page wants to show is a hook it sets on the Env: onModel, onShow, onSpeed, onResize, onPlot, onTrainStart,
// onTrainEnd, onSave. Training needs the page cross-origin isolated to use threads (coi.js).

// ---- the wasm, and training in a worker ----

// Loading a page's wasm (webrl.h), and training: a module worker on its own wasm instance (this file): train_start,
// then one train_step per epoch, posting each epoch's stats and net params back. The OpenMP threads (libc/omp.h) are
// more workers of this file on the same shared memory, started with a tid. Training only threads when the page is
// cross-origin isolated (coi.js). The worker handler is only set up inside a worker; test/web/train.mjs imports the
// loading functions.

// as the Makefile's --initial-memory and --max-memory, or a smaller max where 4 GB can't be reserved
export function sharedMemory() {
    for (const maximum of [65536, 4096]) {
        try {
            return new WebAssembly.Memory({ initial: 512, maximum, shared: true });
        } catch {}
    }
}

const LIBM = { cosf: Math.cos, sinf: Math.sin, expf: Math.exp, logf: Math.log, tanhf: Math.tanh };

// platform: the canvas's platform_* functions, which are no-ops where it's missing (in training)
export async function instantiate(module, memory, platform = {}) {
    const env = { memory, ...LIBM, ...platform };
    for (const { name } of WebAssembly.Module.imports(module))
        if (name.startsWith('platform_') && !(name in env)) env[name] = () => {};
    const { exports } = await WebAssembly.instantiate(module, { env });
    return exports;
}

const MAX_THREADS = 8;  // as libc/omp.h's

async function runThread({ module, memory, tid }) {
    const wasm = await instantiate(module, memory);
    wasm.__stack_pointer.value = wasm.thread_stack_top(tid);
    postMessage('started');
    wasm.thread_main(tid);  // never returns: the thread blocks here until the page terminates training
}

function startThread(module, memory, tid) {
    return new Promise(resolve => {
        const thread = new Worker(import.meta.url, { type: 'module' });
        thread.onmessage = resolve;
        thread.postMessage({ module, memory, tid });
    });
}

async function trainInWorker({ module, env, hp }) {
    const memory = sharedMemory();
    const wasm = await instantiate(module, memory);
    const cores = self.crossOriginIsolated ? navigator.hardwareConcurrency : 1;
    const nThreads = Math.min(Math.max(cores - 1, 1), MAX_THREADS);  // a core left for the page
    // all threads must have started first: one can't start while this thread blocks in a parallel for
    const started = [];
    for (let tid = 1; tid < nThreads; tid++) started.push(startThread(module, memory, tid));
    await Promise.all(started);
    wasm.set_n_threads(nThreads);
    wasm.game_init(1, 1);
    for (const [idx, value] of env) wasm.game_env_set(idx, value);
    wasm.train_start(...hp);
    let running = 1;
    while (running) {
        const t0 = performance.now();
        running = wasm.train_step();
        const seconds = (performance.now() - t0) / 1000;
        const params = new Float32Array(memory.buffer, wasm.net_params_ptr(), wasm.net_n_params()).slice();
        postMessage({
            epoch: wasm.train_epoch(),
            n_epochs: wasm.train_n_epochs(),
            running,
            sps: wasm.train_batch_size() / seconds,
            metric: wasm.train_metric(),
            params,
        });
    }
}

if (typeof WorkerGlobalScope !== 'undefined' && self instanceof WorkerGlobalScope) {  // this file, as a worker
    onmessage = ({ data }) => {
        if (data.tid) runThread(data);
        else trainInWorker(data);
    };
}

// ---- the env ----

export const N_PLAY_ENVS = 4;  // as webrl.h's
export const SPEEDS = [.25, .5, 1, 2, 4, 8, 16, 32];
export const SPEED_LABELS = { .25: '¼', .5: '½' };
export const HYPERPARAMS = [  // train_start's order; an env's train panel (data-<name>) overrides the default
    ['n_epochs', '200'], ['n_agents', '64'], ['optim', 'anvil2'], ['lr', '0.01'], ['n_steps', '128'],
    ['lr_cooldown', '0.2'], ['gamma', '0.99'], ['lambda', '0.95'], ['entropy_coef', '0.01'], ['value_coef', '0.5'],
    ['sched_end', '1'],
];
export const OPTIMS = ['adam', 'muon', 'anvil2'];
const AGENT_KINDS = ['params', 'score', 'train'];

export function toFixed(v, decimals) {
    return v.toFixed(decimals).replace(/^-(?=[0.]*$)/, '');  // no "-0.00"
}

export function seriesDecimals(peak) {  // 3 significant digits
    if (!(peak > 0)) return 2;
    return Math.min(Math.max(2 - Math.floor(Math.log10(peak)), 0), 4);
}

export function formatSeconds(v) {
    return `${v < 10 ? v.toFixed(1) : Math.round(v)} s`;
}

// ---- cross-origin isolation, for the training threads: the pages and index.html share it ----

// coi.js adds the headers a page needs for it, to the pages served through it (scope: web/, which covers every page).
export function registerCoi() {  // resolves once it's active
    const sw = navigator.serviceWorker;
    return sw.register(new URL('coi.js', import.meta.url)).then(() => sw.ready);
}

// Only the first Train needs it: it registers coi.js and reloads once, and the reload starts the training (the flag in
// sessionStorage, which the page checks at startup). Returns whether the page reloads.
export function isolate(flag) {
    if (self.crossOriginIsolated || !navigator.serviceWorker) return false;
    try {
        sessionStorage.setItem(flag, '1');
    } catch {
        return false;
    }
    registerCoi().then(() => location.reload());
    return true;
}

// ---- the loop: every env's frame, in one requestAnimationFrame ----

const envs = new Set();
let looping = false;

function frame(t) {
    for (const env of envs) env.frame(t);
    requestAnimationFrame(frame);
}

function storageKey(name, kind) {
    return `flashrl-${kind}-${name}`;
}

export function load(name, kind) {
    try {
        return localStorage.getItem(storageKey(name, kind));
    } catch {
        return null;
    }
}

export function save(name, kind, value) {  // value null: removed. Returns false if the storage is full
    try {
        if (value === null) localStorage.removeItem(storageKey(name, kind));
        else localStorage.setItem(storageKey(name, kind), value);
        return true;
    } catch {
        return false;
    }
}

export function forgetAgent(name) {
    for (const kind of AGENT_KINDS) save(name, kind, null);
}

function hex(color) {
    return '#' + (color >>> 0).toString(16).padStart(6, '0');
}

const VECTOR_MAX_LINE = 16;  // a vector's cells per column, more wrap into the next
const VECTOR_CELL_PX = 56;  // css px, so every env's vector looks the same
const VECTOR_LABEL = '-0.00';  // the widest label: all of a vector's labels get its size
const MIN_LABEL_PX = 9;
const DIFF_LABEL = '\u0394 pixels: this \u2212 last frame';  // on a view of current - previous frame
const DIFF_LIGHT_BELOW = 96;  // gray under which a diff cell's label turns light: near-zero cells (128) keep one color
const DIFF_MIN_SCALE = 1 / 16;  // the diff view's smallest +- range
const DIFF_PEAK_DECAY = .99;  // per frame: the range follows the diff's peak up at once, down slowly
const DIFF_WIDEST = '-.00';  // a diff view's cells all size their labels by it
const LABEL_CONTRAST = 50;  // gray levels between a cell and its label
const decoder = new TextDecoder();

export class Env {
    // name: the env's folder. canvas: its canvas. keys: "dir:act ...", as the env's KEY_MAP; none: the act with no
    // key held. wasm: the wasm's url, or a promise of its compiled module (to start fetching before the Env exists).
    // metric and score: the train panel's data-metric and data-score="lo hi [log]", for the saved score.
    constructor(name, canvas, { keys = '', wasm, metric = '', score = '' }) {
        this.name = name;
        this.canvas = canvas;
        this.ctx = canvas.getContext('2d');
        this.metric = metric;
        this.score = score;
        this.modulePromise = typeof wasm === 'string' ? WebAssembly.compileStreaming(fetch(wasm)) : wasm;
        this.wasm = null;
        this.module = null;
        this.playing = false;
        this.model = false;  // the autopilot
        this.speedIdx = SPEEDS.indexOf(1);
        this.keyActs = {};
        for (const pair of keys.split(' ').filter(Boolean)) {
            const [dir, act] = pair.split(':');
            this.keyActs[dir] = +act;
        }
        this.keysHeld = [];  // the latest last
        this.lastFrame = performance.now();
        this.renderIdle = true;  // drawn every frame, even when the game stands still (else only when it plays)
        this.visible = true;  // not: no playing, no drawing (a card scrolled out of view)
        this.resizer = null;
        // the observation view
        this.view = false;
        this.viewCanvas = document.createElement('canvas');
        this.viewCtx = this.viewCanvas.getContext('2d');
        this.labelWidths = new Map();  // text -> its width per px of font size
        this.viewLayout = '';
        this.viewPrev = null;
        this.viewPeak = 0;  // a diff view's recent largest |value|
        this.viewFloat = null;  // per cell: it ever showed a fraction, so it shows 2 decimals from then on
        // training
        this.worker = null;
        this.resolveTrain = null;
        this.trainT0 = 0;
        this.metricData = [];  // per epoch, NaN: no value yet
        this.maxEpochs = 0;
        this.lastEpoch = 0;
        this.sps = 0;  // an EMA over epochs, as single ones jitter
        this.trainSeconds = 0;  // wall time since train(), the worker's start included
        this.plotDirty = false;
        this.platform = this.makePlatform();
    }

    // ---- storage ----

    load(kind) {
        return load(this.name, kind);
    }

    save(kind, value) {
        return save(this.name, kind, value);
    }

    // ---- wasm ----

    async start() {
        this.module = await this.modulePromise;
        this.wasm = await instantiate(this.module, sharedMemory(), this.platform);
        this.wasm.game_init(this.canvas.width, this.canvas.height);
    }

    run() {  // the loop plays and draws it, from now on
        this.lastFrame = performance.now();
        envs.add(this);
        if (!looping) {
            looping = true;
            requestAnimationFrame(frame);
        }
    }

    readCString(ptr) {
        const bytes = new Uint8Array(this.wasm.memory.buffer);
        return decoder.decode(bytes.slice(ptr, bytes.indexOf(0, ptr)));  // a copy: decode rejects shared memory
    }

    fillTextCentered(text, x, y, w, h, font) {
        const { ctx } = this;
        ctx.font = font;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(text, x + w / 2, y + h / 2);
    }

    makePlatform() {
        const { ctx, canvas } = this;
        return {
            platform_clear(color) {
                ctx.fillStyle = hex(color);
                ctx.fillRect(0, 0, canvas.width, canvas.height);
            },
            platform_fill_rect(x, y, w, h, color) {
                ctx.fillStyle = hex(color);
                ctx.fillRect(x, y, w, h);
            },
            platform_draw_line(x1, y1, x2, y2, w, color) {
                ctx.strokeStyle = hex(color);
                ctx.lineWidth = w;
                ctx.lineCap = 'butt';
                ctx.beginPath();
                ctx.moveTo(x1, y1);
                ctx.lineTo(x2, y2);
                ctx.stroke();
            },
            platform_draw_emoji: (x, y, w, h, ptr) => {
                this.fillTextCentered(this.readCString(ptr), x, y, w, h, `${Math.min(w, h) * 0.82}px serif`);
            },
            platform_draw_number: (x, y, w, h, color, n) => {
                const text = String(n);
                let scale = 0.3;
                if (text.length <= 2) scale = 0.5;
                else if (text.length <= 3) scale = 0.4;
                ctx.fillStyle = hex(color);
                this.fillTextCentered(text, x, y, w, h, `bold ${Math.min(w, h) * scale}px sans-serif`);
            },
            platform_set_alpha(a) {
                ctx.globalAlpha = a;
            },
        };
    }

    setModel(on) {
        this.model = on;
        this.wasm.game_set_model(+on);
        if (!on) this.sendHeld(0);  // the held keys' action, not the model's last one
        this.onModel?.(on);
    }

    // ---- the info panel's rows ----

    infoRows() {
        const mem = new DataView(this.wasm.memory.buffer);
        const rows = [];
        for (let p = this.wasm.game_info_ptr(); mem.getUint32(p, true) !== 0; p += 12) {  // webrl.h's InfoRow
            const name = this.readCString(mem.getUint32(p, true));
            const value = toFixed(mem.getFloat32(p + 4, true), mem.getInt32(p + 8, true));
            rows.push([name, value]);
        }
        return rows;
    }

    // ---- observation view ----

    labelWidth(text) {
        if (!this.labelWidths.has(text)) {
            this.viewCtx.font = '100px sans-serif';
            this.labelWidths.set(text, this.viewCtx.measureText(text).width / 100);
        }
        return this.labelWidths.get(text);
    }

    drawCell(x, y, w, h, label, v, decimals, lo, hi, sizeText, compact) {
        const { viewCtx } = this;
        const g = Math.round(255 * (v - lo) / (hi - lo));
        viewCtx.fillStyle = `rgb(${g},${g},${g})`;
        viewCtx.fillRect(x, y, w, h);
        const text = compact ? toFixed(v, decimals).replace(/^(-?)0\./, '$1.') : toFixed(v, decimals);  // ".12"
        const size = Math.min(.82 * label, .9 * label / this.labelWidth(sizeText));  // not w, h: rounding
        if (size < MIN_LABEL_PX * devicePixelRatio) return;
        const dark = g > (compact ? DIFF_LIGHT_BELOW : 128);
        const t = dark ? g - LABEL_CONTRAST : g + LABEL_CONTRAST;  // close to the cell's gray, to keep its mean
        viewCtx.font = `${size}px sans-serif`;
        viewCtx.textAlign = 'center';
        viewCtx.textBaseline = 'middle';
        viewCtx.fillStyle = `rgb(${t},${t},${t})`;
        viewCtx.fillText(text, x + w / 2, y + h / 2);
    }

    // What the agent sees, as gray cells with their values. Only changed cells are redrawn, all of them when the layout
    // or the gray scale changes. A vector runs top to bottom in columns; images sit side by side, or stacked if wide.
    drawView() {
        const { wasm, viewCtx, viewCanvas, canvas } = this;
        const c = wasm.game_view_c(), decimals = wasm.game_view_decimals(), diff = wasm.game_view_diff();
        let h = wasm.game_view_h(), w = wasm.game_view_w();
        const n = h * w;  // per channel
        const view = new Float32Array(wasm.memory.buffer, wasm.game_view_ptr(), c * n);
        const W = canvas.width, H = canvas.height;
        const vector = h === 1;
        if (vector) {
            w = Math.ceil(n / VECTOR_MAX_LINE);
            h = Math.ceil(n / w);
        }
        let lo = 0, hi = 1, max = -Infinity;
        for (const v of view) {
            lo = Math.min(lo, v);
            max = Math.max(max, v);
        }
        hi = Math.max(hi, max);
        if (diff) {  // symmetric, so 0 stays gray; a decayed peak in powers of 2 keeps it from pumping and redrawing
            this.viewPeak = Math.max(-lo, max, this.viewPeak * DIFF_PEAK_DECAY);
            hi = 2 ** Math.ceil(Math.log2(Math.max(this.viewPeak, DIFF_MIN_SCALE)));
            lo = -hi;
        } else if (!vector && lo < 0 && hi <= 1) {  // any other signed image: gray is 0, the scale symmetric
            hi = Math.max(-lo, max, 1e-6);
            lo = -hi;
        }
        if (this.viewFloat?.length !== view.length) this.viewFloat = new Uint8Array(view.length);

        const stack = !vector && w > h;
        const cols = stack ? w : c * w + c - 1;
        const rows = stack ? c * h + c - 1 : h;
        let cell = Math.min(W / cols, H / rows);
        if (vector) cell = Math.min(cell, VECTOR_CELL_PX * devicePixelRatio);
        const x0 = (W - cell * cols) / 2, y0 = (H - cell * rows) / 2;
        const gap = cell >= 8 ? Math.max(1, Math.round(cell / 24)) : 0;

        const layout = [W, H, c, n, h, w, lo, hi].join(' ');
        const redrawAll = layout !== this.viewLayout;
        if (redrawAll) {
            this.viewLayout = layout;
            this.viewPrev = new Float32Array(view.length);
            viewCanvas.width = W;
            viewCanvas.height = H;
            viewCtx.fillStyle = '#181818';
            viewCtx.fillRect(0, 0, W, H);
        }
        for (let k = 0; k < c; k++) {
            for (let i = 0; i < n; i++) {
                const j = k * n + i, v = view[j];
                if (!redrawAll && v === this.viewPrev[j]) continue;
                this.viewPrev[j] = v;
                if (!Number.isInteger(v)) this.viewFloat[j] = 1;
                let col, row;
                if (vector) {
                    col = Math.floor(i / h);
                    row = i % h;
                } else {
                    col = i % w;
                    row = Math.floor(i / w);
                }
                if (stack) row += k * (h + 1);
                else col += k * (w + 1);
                const x = Math.round(x0 + col * cell), y = Math.round(y0 + row * cell);  // whole px, so no seams
                const cw = Math.round(x0 + (col + 1) * cell) - x, ch = Math.round(y0 + (row + 1) * cell) - y;
                const d = diff ? 2 * !Number.isInteger(v) : decimals < 0 ? 2 * this.viewFloat[j] : decimals;
                const sizeText = diff ? DIFF_WIDEST : VECTOR_LABEL;  // one size per view: all labels or none
                this.drawCell(x + gap, y + gap, cw - gap, ch - gap, cell - gap, v, d, lo, hi, sizeText, diff);
            }
        }
        this.ctx.drawImage(viewCanvas, 0, 0);
        if (diff) this.drawDiffLabel();
    }

    drawDiffLabel() {  // on the canvas, not the cached view: cells redraw only where they changed
        const { ctx, canvas } = this;
        const size = Math.max(MIN_LABEL_PX * devicePixelRatio, .035 * canvas.height), m = size * .6;
        const padX = size * .55, padY = size * .35;
        ctx.font = `${size}px sans-serif`;
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillStyle = 'rgba(0,0,0,.55)';
        ctx.beginPath();
        ctx.roundRect(m, m, ctx.measureText(DIFF_LABEL).width + 2 * padX, size + 2 * padY, (size + 2 * padY) / 2);
        ctx.fill();
        ctx.fillStyle = 'rgba(255,255,255,.9)';
        ctx.fillText(DIFF_LABEL, m + padX, m + padY + size / 2);
    }

    loadView() {
        this.view = this.load('view') === '1';
    }

    render() {
        if (this.view) this.drawView();
        else this.wasm.game_render();
    }

    // ---- canvas size ----

    setAspect(w, h) {
        this.canvas.style.aspectRatio = `${w} / ${h}`;
        this.canvas.style.setProperty('--ar', w / h);  // a number for CSS math (the cards' fit)
    }

    observeSize() {  // one canvas pixel per device pixel
        this.resizer = new ResizeObserver(([entry]) => {
            const { canvas } = this;
            const device = entry.devicePixelContentBoxSize?.[0];  // exact, where supported
            const w = device ? device.inlineSize : Math.round(entry.contentRect.width * devicePixelRatio);
            const h = device ? device.blockSize : Math.round(entry.contentRect.height * devicePixelRatio);
            if (w === canvas.width && h === canvas.height) return;
            canvas.width = w;
            canvas.height = h;
            this.wasm.game_resize(w, h);
            this.render();
            this.onResize?.(entry.contentRect);
        });
        this.resizer.observe(this.canvas);
    }

    destroy() {  // for another Env on the canvas
        envs.delete(this);
        this.resizer?.disconnect();
        this.worker?.terminate();
        this.worker = null;
    }

    // ---- play envs ----

    shownEnv() {  // 1 to N_PLAY_ENVS
        return Math.min(Math.max(parseInt(this.load('shown')) || 1, 1), N_PLAY_ENVS);
    }

    showEnv(env) {
        this.wasm.game_show_env(env - 1);
        this.sendHeld(0);  // the held keys' action, into the env now shown
        if (env !== this.shownEnv()) this.save('shown', String(env));
        this.render();
        this.onShow?.(env);
    }

    stepEnv(step) {
        this.showEnv((this.shownEnv() - 1 + step + N_PLAY_ENVS) % N_PLAY_ENVS + 1);
    }

    setVisible(visible) {
        this.visible = visible;
        if (visible) this.render();  // what it missed
    }

    // ---- speed ----

    setSpeed(idx) {  // saved, as index.html sets it too
        this.speedIdx = Math.min(Math.max(idx, 0), SPEEDS.length - 1);
        const speed = SPEEDS[this.speedIdx];
        if (speed !== +(this.load('speed') ?? 1)) this.save('speed', speed === 1 ? null : String(speed));
        this.onSpeed?.(this.speedIdx);
    }

    loadSpeed() {
        const idx = SPEEDS.indexOf(+(this.load('speed') ?? 1));
        this.setSpeed(idx < 0 ? SPEEDS.indexOf(1) : idx);
    }

    // ---- keys' actions ----

    sendHeld(press) {  // without a none act, the last action stays when all keys are up
        const act = this.keyActs[this.keysHeld.at(-1)] ?? this.keyActs.none;
        if (act !== undefined) this.wasm.game_act(act, press);
    }

    keyDown(dir) {
        if (!(dir in this.keyActs) || this.keysHeld.includes(dir)) return;
        this.keysHeld.push(dir);
        this.sendHeld(1);
    }

    keyUp(dir) {
        if (!this.keysHeld.includes(dir)) return;
        this.keysHeld.splice(this.keysHeld.indexOf(dir), 1);
        this.sendHeld(0);
    }

    releaseKeys() {  // the keyups go to another window
        this.keysHeld.length = 0;
        this.sendHeld(0);
    }

    // ---- the loop ----

    frame(t) {
        const dt = Math.min((t - this.lastFrame) / 1000, .1);  // clamped, as a hidden tab pauses
        this.lastFrame = t;
        if (this.plotDirty) {
            this.plotDirty = false;
            this.onPlot?.();
        }
        if (this.visible) {
            if (this.playing) this.wasm.game_update(dt * SPEEDS[this.speedIdx]);
            if (this.playing || this.renderIdle) this.render();
        }
        this.onFrame?.();
    }

    // ---- saved agent ----

    paramsBytes() {
        return new Uint8Array(this.wasm.memory.buffer, this.wasm.net_params_ptr(), 4 * this.wasm.net_n_params());
    }

    // the mean metric over the last 10% of epochs, mapped to 0..1 by the train panel's data-score="lo hi [log]", for
    // index.html's card
    currentScore() {
        const { metricData } = this;
        let sum = 0, n = 0, peak = 0;
        for (const v of metricData.slice(-Math.ceil(metricData.length / 10))) {
            if (!Number.isFinite(v)) continue;
            sum += v;
            n++;
        }
        for (const v of metricData) if (Number.isFinite(v)) peak = Math.max(peak, Math.abs(v));
        const [lo, hi, log] = this.score.split(' ');
        const scale = log ? Math.log2 : Number;
        const score = (scale(sum / n) - scale(lo)) / (scale(hi) - scale(lo));
        return {
            value: Math.min(Math.max(score, 0), 1),
            text: `${this.metric}: ${toFixed(sum / n, seriesDecimals(peak))}`,
            seconds: this.trainSeconds,
        };
    }

    saveAgent() {  // all of it or nothing
        if (!this.metricData.length) return;  // stopped before the first epoch
        const score = this.currentScore();
        const data = [this.metricData.map(v => +v.toPrecision(4))];  // half the JSON, the same plot
        const train = JSON.stringify({ data, n_epochs: this.maxEpochs, sps: this.sps, seconds: this.trainSeconds });
        const saved = this.save('params', this.paramsBytes().toBase64())
                      && this.save('train', train)
                      && this.save('score', Number.isFinite(score.value) ? JSON.stringify(score) : null);
        if (!saved) forgetAgent(this.name);
        this.onSave?.(saved);
    }

    loadAgent() {  // the last training's params and plot
        try {
            const bytes = Uint8Array.fromBase64(this.load('params') ?? '');
            const view = this.paramsBytes();
            if (bytes.length === view.length) view.set(bytes);
        } catch {}
        try {
            const train = JSON.parse(this.load('train'));
            if (!train) return;
            this.metricData = train.data.at(-1);  // older saves have the return's series first
            this.lastEpoch = this.metricData.length;
            this.maxEpochs = train.n_epochs;
            this.sps = train.sps;
            this.trainSeconds = train.seconds ?? 0;
            this.plotDirty = true;
        } catch {}
    }

    // ---- training ----

    // hp: HYPERPARAMS' values in order (optim: its index), env: [[idx, value], ...] the env's settings. Resolves when
    // the training ends or stop() ends it.
    train({ hp, env }) {
        this.lastEpoch = 0;
        this.trainSeconds = 0;
        this.trainT0 = performance.now();
        this.metricData = [];
        this.setModel(true);  // the autopilot plays each epoch's params live
        const worker = new Worker(import.meta.url, { type: 'module' });
        this.worker = worker;
        worker.onmessage = ({ data }) => this.onEpoch(worker, data);
        worker.postMessage({ module: this.module, env, hp });
        this.onTrainStart?.();
        return new Promise(resolve => { this.resolveTrain = resolve; });
    }

    stop() {
        if (!this.worker) return;
        this.worker.terminate();
        this.worker = null;
        this.setModel(true);
        this.saveAgent();
        this.onTrainEnd?.();
        this.resolveTrain?.();
        this.resolveTrain = null;
    }

    onEpoch(worker, msg) {
        if (worker !== this.worker) return;  // sent before its worker was stopped
        new Float32Array(this.wasm.memory.buffer, this.wasm.net_params_ptr(), msg.params.length).set(msg.params);
        this.metricData.push(msg.metric);
        this.lastEpoch = msg.epoch;
        this.trainSeconds = (performance.now() - this.trainT0) / 1000;
        this.sps = msg.epoch <= 2 ? msg.sps : .9 * this.sps + .1 * msg.sps;  // the first epoch warms up: restarted at 2
        this.maxEpochs = msg.n_epochs;  // as train_start clamped it
        this.plotDirty = true;  // drawn by the frame loop, as epochs can come faster than frames
        if (!msg.running) this.stop();
    }
}
