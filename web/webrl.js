// An env's own page's runtime, on the body pages.mjs built into its HTML: puts an Env (env.js) on the canvas and wires
// up the play, train, config and info panels, the keys and the touch controls around it. Params, plots and env settings
// persist in localStorage under flashrl-<kind>-<env>, which index.html reads too.
//
// Sections: page setup, panels, info panel, training plot, config panel, speed, keys, touch, training, startup.
// Startup runs at the bottom, after every const.
import { Env, load, forgetAgent, HYPERPARAMS, OPTIMS, SPEEDS, SPEED_LABELS, N_PLAY_ENVS, toFixed, seriesDecimals,
         formatSeconds, registerCoi, isolate } from './env.js';

const envName = location.pathname.split('/').at(-2);

// ---- page setup ----

// Training threads need the page cross-origin isolated (env.js): the first Train reloads it once, and the reload
// starts the training.
const AUTO_TRAIN = `flashrl-autotrain-${envName}`;
if (!self.crossOriginIsolated && navigator.serviceWorker)  // quietly, once loaded: later visits go through it
    addEventListener('load', () => registerCoi());

const canvas = document.getElementById('app');
let savedEnv = {};  // the env inputs off their default, by data-env-idx ('wasm': the other build's checkbox)
try {
    savedEnv = JSON.parse(load(envName, 'env')) ?? {};
} catch {}
const variantInput = document.querySelector('input[data-wasm]');  // checked: the page runs the other build
const variant = !!variantInput && (savedEnv.wasm ?? variantInput.defaultChecked);

const trainPanel = document.getElementById('train-panel');
if (variant) Object.assign(trainPanel.dataset, variantInput.dataset);  // its data-<name>s replace the train panel's
// compiling while the rest loads, from the preload the page's <head> started (the default build; else a fetch)
const env = new Env(envName, canvas, {
    keys: canvas.dataset.keys,
    wasm: variant ? variantInput.dataset.wasm : canvas.dataset.wasm,
    metric: trainPanel.dataset.metric,  // WEB_METRIC's, the one plot and index.html's score
    score: trainPanel.dataset.score ?? '',
});

const modelToggle = document.getElementById('model-toggle');
const viewToggle = document.getElementById('view-toggle');
const stateGrid = document.getElementById('state-grid');
const plots = document.getElementById('plots');
const plotLabel = plots.querySelector('.plot-label');
const plotPath = plots.querySelector('path');
const plotStat = plots.querySelector('.plot-stat');
const trainTime = plots.querySelector('.train-time');
const trainBtn = document.getElementById('train-btn');
const saveNote = trainPanel.querySelector('.save-note');
const speedDown = document.getElementById('speed-down');
const speedUp = document.getElementById('speed-up');
const speedLabel = document.getElementById('speed-label');
const envDots = document.querySelectorAll('.env-dot');
const envReset = document.querySelector('.env-reset');
const envInputs = [...document.querySelectorAll('[data-env-idx], input[data-wasm]')];

// ---- panels ----

function buildHyperparams() {  // tuned values (the train panel's data-<name>) in bold
    const labels = [];
    for (const [name, defaultValue] of HYPERPARAMS) {
        const tuned = trainPanel.dataset[name];
        const value = tuned ?? defaultValue;
        let input;
        if (name === 'optim') {
            const options = [];
            for (const o of OPTIMS) options.push(`<option${o === value ? ' selected' : ''}>${o}</option>`);
            input = `<select id="hp-${name}">${options.join('')}</select>`;
        } else {
            input = `<input id="hp-${name}" type="number" value="${value}" step="any">`;
        }
        if (tuned === undefined) labels.push(`<label class="hp">${name} ${input}</label>`);
        else labels.push(`<label class="hp tuned" title="default: ${defaultValue}">${name} ${input}</label>`);
    }
    document.getElementById('hp-grid').innerHTML = labels.join('');
}

function wireSegments() {  // a .seg's two buttons set its hidden checkbox
    for (const seg of document.querySelectorAll('.seg:has(input)')) {
        const input = seg.querySelector('input');
        for (const button of seg.querySelectorAll('button')) {
            button.addEventListener('click', () => {
                const on = button.dataset.on === '1';
                if (input.checked === on) return;
                input.checked = on;
                input.dispatchEvent(new Event('change', { bubbles: true }));
            });
        }
    }
}

function rememberOpenPanels() {
    for (const details of document.querySelectorAll('details[data-title]')) {
        const kind = `open-${details.dataset.title}`;
        details.open = env.load(kind) === '1';
        details.addEventListener('toggle', () => env.save(kind, details.open ? '1' : '0'));
    }
}

// ---- info panel ----

function makeSpan(className) {
    return Object.assign(document.createElement('span'), { className });
}

function updateInfo() {  // rebuilt only when the row count changes, so values stay selectable
    const rows = env.infoRows();
    if (stateGrid.childElementCount !== 2 * rows.length) {
        const cells = [];
        for (let i = 0; i < rows.length; i++) cells.push(makeSpan('grid-key'), makeSpan('grid-value'));
        stateGrid.replaceChildren(...cells);
    }
    for (let i = 0; i < rows.length; i++) {
        const [name, value] = rows[i];
        const nameEl = stateGrid.children[2 * i], valueEl = stateGrid.children[2 * i + 1];
        if (nameEl.textContent !== name) nameEl.textContent = name;
        if (valueEl.textContent !== value) valueEl.textContent = value;
    }
}

// ---- training plot ----

function formatSps(v) {
    if (v >= 1e6) return `${(v / 1e6).toFixed(1)}M`;
    if (v >= 1e3) return `${Math.round(v / 1e3)}K`;
    return String(Math.round(v));
}

function drawPlot() {  // NaNs are gaps
    const { metricData, sps, lastEpoch, maxEpochs, trainSeconds } = env;
    const n = metricData.length, last = metricData[n - 1];
    let lo = Infinity, hi = -Infinity;
    for (const v of metricData) {
        if (!Number.isFinite(v)) continue;
        lo = Math.min(lo, v);
        hi = Math.max(hi, v);
    }
    const decimals = seriesDecimals(Math.max(Math.abs(lo), Math.abs(hi)));
    plotLabel.textContent = `${env.metric}  ${Number.isFinite(last) ? toFixed(last, decimals) : '-'}`;
    let d = '', penDown = false;
    for (let i = 0; i < n; i++) {
        if (!Number.isFinite(metricData[i])) {
            penDown = false;
            continue;
        }
        const x = i / Math.max(n - 1, 1);
        const y = hi > lo ? 1 - (metricData[i] - lo) / (hi - lo) : .5;
        d += `${penDown ? 'L' : 'M'}${x.toFixed(4)} ${y.toFixed(4)}`;
        penDown = true;
    }
    plotPath.setAttribute('d', d);
    plotStat.textContent = `${formatSps(sps)} steps/s · ${lastEpoch} / ${maxEpochs}`;
    trainTime.textContent = trainSeconds ? `trained in ${formatSeconds(trainSeconds)}` : '';
}

// ---- config panel ----

function envValue(input) {
    if (input.type === 'checkbox') return +input.checked;
    return parseFloat(input.value) || 0;
}

function inputRow(input) {
    return input.closest('label, .toggle-row, .seg');
}

function saveEnv() {  // values off their default show in bold and persist; index.html's card plays them too
    const changed = {};
    for (const input of envInputs) {
        const checkbox = input.type === 'checkbox';
        const off = checkbox ? input.checked !== input.defaultChecked : input.value !== input.defaultValue;
        inputRow(input).classList.toggle('changed', off);
        if (off) changed[input.dataset.envIdx ?? 'wasm'] = checkbox ? input.checked : input.value;
    }
    const any = Object.keys(changed).length > 0;
    if (envReset) envReset.hidden = !any;
    env.save('env', any ? JSON.stringify(changed) : null);
}

function applyEnvInput(input) {
    env.wasm.game_env_set(+input.dataset.envIdx, envValue(input));
    if (input.dataset.aspect) {  // data-aspect="w" and "h": the grid size sets the canvas's aspect ratio
        const width = document.querySelector('[data-aspect="w"]');
        const height = document.querySelector('[data-aspect="h"]');
        if (width && height) env.setAspect(parseInt(width.value) || 1, parseInt(height.value) || 1);
    }
    env.render();
}

function setupEnvInputs() {
    const fixedIdxs = variant ? (variantInput.dataset.fixed ?? '').split(' ') : [];  // data-fixed="idx ..."
    for (const input of envInputs) {
        if (input === variantInput) {
            input.checked = variant;
            input.addEventListener('change', () => {
                saveEnv();
                if (input.checked === variant) return;
                forgetAgent(envName);  // the other build has other obs
                location.reload();
            });
            continue;
        }
        input.addEventListener('change', () => {
            applyEnvInput(input);
            saveEnv();
        });
        const saved = savedEnv[input.dataset.envIdx];
        if (fixedIdxs.includes(input.dataset.envIdx)) {
            input.disabled = true;
            inputRow(input).title = 'fixed at build time in this variant';
        } else if (saved !== undefined) {
            if (input.type === 'checkbox') input.checked = saved;
            else input.value = saved;
        }
        applyEnvInput(input);
    }
    saveEnv();
    envReset?.addEventListener('click', e => {
        e.preventDefault();  // it's in the panel's summary: no toggle
        for (const input of envInputs) {
            input.checked = input.defaultChecked;
            input.value = input.defaultValue;
            input.dispatchEvent(new Event('change'));
        }
    });
}

// ---- speed ----

function showSpeed(idx) {
    const speed = SPEEDS[idx];
    speedLabel.textContent = `${SPEED_LABELS[speed] ?? speed}×`;
    speedDown.disabled = idx === 0;
    speedUp.disabled = idx === SPEEDS.length - 1;
}

// ---- keys ----

const KEY_DIRS = {  // e.code -> direction: by position, so WASD works on any layout
    KeyA: 'left', ArrowLeft: 'left', KeyD: 'right', ArrowRight: 'right',
    KeyW: 'up', ArrowUp: 'up', KeyS: 'down', ArrowDown: 'down', Space: 'fire',
};

function isTyping(e) {
    return e.target.matches('input:not([type=checkbox]), select');
}

function onKeyDown(e) {
    if (isTyping(e)) return;
    const speedSteps = { '-': -1, '+': 1, '=': 1 };  // '=': '+' without Shift on US layouts
    if (e.key in speedSteps) {
        env.setSpeed(env.speedIdx + speedSteps[e.key]);
        return;
    }
    if (e.code in KEY_DIRS) e.preventDefault();  // no page scroll
    if (e.repeat) return;
    if (e.key.toLowerCase() === 'm') {
        env.setModel(!env.model);
        return;
    }
    if (e.key >= '1' && e.key <= String(N_PLAY_ENVS)) {
        env.showEnv(+e.key);
        return;
    }
    env.keyDown(KEY_DIRS[e.code]);
}

// ---- touch ----

// the canvas's data-touch: a zone mode maps the pointer's position (canvas fractions) to a held direction (undefined:
// none), swipe sends one move per swipe. Paddle modes: move the paddle toward the pointer; on its middle half (still,
// so no jitter) none, or fire in paddle-x-fire.
const ZONES = {
    leftright: (x, y) => x < .5 ? 'left' : 'right',
    'paddle-y': (x, y) => towardPaddle(y, 'up', 'down'),
    'paddle-x-fire': (x, y) => towardPaddle(x, 'left', 'right') ?? 'fire',
};
const touchMode = canvas.dataset.touch;
const zone = ZONES[touchMode];
const pointerAt = new Map();  // pointerId -> its [x, y] in canvas fractions, while it's down in a zone mode
const pointerDirs = new Map();  // pointerId -> the direction it holds
const swipeStart = new Map();  // pointerId -> [x, y] where it went down, until its swipe fires
let paddleSpan;  // webrl.h's game_paddle_ptr's [start, end], a view into the wasm's (shared, never detached) memory

function towardPaddle(p, before, after) {
    paddleSpan ??= new Float32Array(env.wasm.memory.buffer, env.wasm.game_paddle_ptr(), 2);
    const [start, end] = paddleSpan;
    const mid = (start + end) / 2, still = (end - start) / 4;
    return p < mid - still ? before : p > mid + still ? after : undefined;
}

function hold(pointerId, dir) {  // dir undefined: none. A direction is down while any pointer holds it
    const prev = pointerDirs.get(pointerId);
    if (prev === dir) return;
    pointerDirs.delete(pointerId);
    if (prev !== undefined && ![...pointerDirs.values()].includes(prev)) env.keyUp(prev);
    if (dir === undefined) return;
    env.keyDown(dir);
    pointerDirs.set(pointerId, dir);
}

function aim(e) {
    const r = canvas.getBoundingClientRect();
    const at = [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
    pointerAt.set(e.pointerId, at);
    hold(e.pointerId, zone(...at));
}

function reaim() {  // every frame: the paddle moves under a still pointer
    for (const [pointerId, at] of pointerAt) hold(pointerId, zone(...at));
}

function swipe(e) {
    const [x0, y0] = swipeStart.get(e.pointerId);
    const dx = e.clientX - x0, dy = e.clientY - y0;
    const r = canvas.getBoundingClientRect();
    if (Math.hypot(dx, dy) < .08 * Math.min(r.width, r.height)) return;
    swipeStart.delete(e.pointerId);
    let dir;
    if (Math.abs(dx) > Math.abs(dy)) dir = dx > 0 ? 'right' : 'left';
    else dir = dy > 0 ? 'down' : 'up';
    env.keyDown(dir);
    env.keyUp(dir);
}

function setupTouch() {
    canvas.addEventListener('pointerdown', e => {
        if (e.button !== 0) return;  // a mouse's right or middle button
        canvas.setPointerCapture(e.pointerId);  // keeps tracking a finger that slides off the canvas
        if (zone) aim(e);
        else swipeStart.set(e.pointerId, [e.clientX, e.clientY]);
    });
    canvas.addEventListener('pointermove', e => {
        if (pointerAt.has(e.pointerId)) aim(e);
        else if (swipeStart.has(e.pointerId)) swipe(e);
    });
    const release = e => {
        swipeStart.delete(e.pointerId);
        pointerAt.delete(e.pointerId);
        hold(e.pointerId);
    };
    canvas.addEventListener('pointerup', release);
    canvas.addEventListener('pointercancel', release);
}

// ---- training ----

function startTraining() {
    const hp = [];
    for (const [name] of HYPERPARAMS) {
        const input = document.getElementById(`hp-${name}`);
        hp.push(name === 'optim' ? input.selectedIndex : +input.value);
    }
    const settings = [];
    for (const input of envInputs)
        if (input !== variantInput) settings.push([+input.dataset.envIdx, envValue(input)]);
    env.train({ hp, env: settings });
}

// ---- startup ----

buildHyperparams();
wireSegments();
rememberOpenPanels();

await env.start();
env.playing = true;

env.onModel = on => { modelToggle.checked = on; };
env.onShow = shown => envDots.forEach((dot, i) => dot.classList.toggle('on', i + 1 === shown));
env.onSpeed = showSpeed;
env.onResize = ({ width, height }) => {  // the panels' column count follows the canvas's shape
    document.documentElement.style.setProperty('--cols', Math.max(1, Math.round(2 * width / height)));
};
env.onPlot = () => {
    plots.hidden = false;
    drawPlot();
};
env.onFrame = () => {
    reaim();
    updateInfo();
};
env.onTrainStart = () => {
    plots.hidden = true;
    trainBtn.textContent = 'Stop';
};
env.onTrainEnd = () => { trainBtn.textContent = 'Train'; };
env.onSave = saved => { saveNote.textContent = saved ? '' : 'storage full: not saved'; };

modelToggle.addEventListener('change', () => env.setModel(modelToggle.checked));

const loadView = () => {
    env.loadView();
    viewToggle.checked = env.view;
};
loadView();
viewToggle.addEventListener('change', () => {
    env.view = viewToggle.checked;
    env.save('view', env.view ? '1' : '0');
});

env.setAspect(canvas.width, canvas.height);
env.observeSize();

env.loadAgent();
if (variant && variantInput.dataset.wasm.endsWith('_pretrained.wasm')) env.setModel(true);  // its agent plays
document.querySelector('.env-arrow.prev')?.addEventListener('click', () => env.stepEnv(-1));
document.querySelector('.env-arrow.next')?.addEventListener('click', () => env.stepEnv(1));
setupEnvInputs();

speedDown.addEventListener('click', () => env.setSpeed(env.speedIdx - 1));
speedUp.addEventListener('click', () => env.setSpeed(env.speedIdx + 1));
speedLabel.addEventListener('click', () => env.setSpeed(SPEEDS.indexOf(1)));
env.loadSpeed();
addEventListener('pageshow', e => {  // back from the bfcache: index.html may have changed these
    if (!e.persisted) return;
    loadView();
    env.showEnv(env.shownEnv());
    env.loadSpeed();
});

document.addEventListener('change', e => e.target.blur());  // so the keys play again
document.addEventListener('click', e => e.target.closest?.('button')?.blur());  // so Space plays, not clicks
document.addEventListener('keydown', onKeyDown);
document.addEventListener('keyup', e => {
    if (!isTyping(e)) env.keyUp(KEY_DIRS[e.code]);
});
addEventListener('blur', () => env.releaseKeys());
if (touchMode) setupTouch();

trainBtn.addEventListener('click', () => {
    if (env.worker) env.stop();
    else if (!isolate(AUTO_TRAIN)) startTraining();
});

env.showEnv(env.shownEnv());
env.run();
try {
    if (sessionStorage.getItem(AUTO_TRAIN)) {  // the reload isolate() did
        sessionStorage.removeItem(AUTO_TRAIN);
        startTraining();
    }
} catch {}
