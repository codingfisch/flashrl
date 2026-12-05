// index.html's cards: each env's Env (env.js) on a canvas, built from the inline #envs (pages.mjs) once its wasm has
// compiled. The switches and buttons write the envs' storage keys, as the env pages do (env.js), and refresh()
// brings the cards in line with them. Train trains the cards one after the other, each on its own canvas.
import { Env, load, save, forgetAgent, HYPERPARAMS, OPTIMS, SPEEDS, SPEED_LABELS, N_PLAY_ENVS, formatSeconds,
         registerCoi, isolate } from './env.js';

// Training threads need this page cross-origin isolated (env.js): the first Train reloads it once, and the reload
// clicks Train. coi.js is registered quietly once loaded, so later visits are isolated from the start.
const AUTO_TRAIN = 'flashrl-autotrain-main';
if (!self.crossOriginIsolated && navigator.serviceWorker) addEventListener('load', () => registerCoi());
const manifest = JSON.parse(document.getElementById('envs').textContent);
const readEnv = page => {
    try { return JSON.parse(load(page, 'env')) ?? {}; } catch { return {}; }
};

// the other build (pixels or pretrained, fetched only once used): as the card or env page saved it, else its default
const usesVariant = page => {
    let saved = null;
    try { saved = JSON.parse(localStorage.getItem(`flashrl-env-${page}`)); } catch {}
    return !!manifest[page].variant && (saved?.wasm ?? manifest[page].variant.checked);
};
// on: the card runs its other build, or has no other obs (a disabled Use Pixels)
const switchOn = c => c.switchable ? usesVariant(c.page) : true;
const setVariant = (c, on) => {
    const env = readEnv(c.page);
    if (on !== c.variantDefault) env.wasm = on;  // kept only off its default, as the env page's saveEnv
    else delete env.wasm;
    save(c.page, 'env', Object.keys(env).length ? JSON.stringify(env) : null);
    forgetAgent(c.page);  // can't play the other build
};
const cards = [...document.querySelectorAll('.game-card')].map(card => {
    const page = new URL(card.href).pathname.split('/').at(-2);
    const m = manifest[page];
    const c = {
        card, page, params: load(page, 'params'), envStore: load(page, 'env'),
        canvas: card.querySelector('canvas'),
        stage: card.querySelector('.stage'),
        dots: card.querySelectorAll('.env-dot'),
        badge: card.querySelector('.badge'),
        time: card.querySelector('.train-time'),
        viewSwitch: card.querySelector('[data-switch="view"]'),
        variantSwitch: card.querySelector('[data-switch="variant"]'),
        switchable: !!m.variant,
        pixels: m.variant?.kind === 'pixels',  // #obs switches it
        variantDefault: !!m.variant?.checked,
        env: null, training: false,
    };
    c.ready = new Promise(resolve => { c.firstBuilt = resolve; });  // a rebuild replaces it
    return c;
});

// A card's switches and arrows are spans in its link: a click on them doesn't follow it.
document.addEventListener('click', e => {
    const el = e.target.closest?.('.game-card [data-switch], .game-card .env-arrow');
    if (!el) return;
    e.preventDefault();
    const c = cards.find(c => c.card.contains(el));
    if (el.classList.contains('env-arrow')) {
        const step = el.classList.contains('next') ? 1 : -1;
        const shown = (parseInt(load(c.page, 'shown')) || 1) - 1;
        save(c.page, 'shown', String((shown + step + N_PLAY_ENVS) % N_PLAY_ENVS + 1));
    } else if (el.getAttribute('aria-disabled') !== 'true') {
        const on = el.getAttribute('aria-checked') !== 'true';
        if (el.dataset.switch === 'view') save(c.page, 'view', on ? '1' : '0');
        else setVariant(c, on);
    }
    refresh();
});

// A card out of view doesn't play or draw (and draws what it missed when it's back).
const watcher = new IntersectionObserver(entries => {
    for (const e of entries) {
        const c = cards.find(c => c.stage === e.target);
        c.visible = e.isIntersecting;
        c.env?.setVisible(c.visible);
    }
}, { rootMargin: '100px' });
for (const c of cards) {
    c.visible = true;
    watcher.observe(c.stage);
}

// ---- the envs: each card's Env on its canvas, built from the manifest once its wasm has compiled ----

const settingValue = v => typeof v === 'boolean' ? +v : parseFloat(v) || 0;  // as the env page's envValue
const sendPlay = c => { if (c.env) c.env.playing = playing || c.training; };
const showResult = (c, text, seconds, prefix) => {  // text '': no badge
    c.badge.textContent = text;
    c.time.textContent = seconds ? prefix + formatSeconds(seconds) : '';
};

const build = async c => {  // also a rebuild: its agent or settings changed, or its build
    const m = manifest[c.page];
    const token = c.token = (c.token ?? 0) + 1;  // a newer build of this card replaces this one
    c.stage.classList.remove('live');
    c.env?.destroy();
    c.env = null;
    const variant = usesVariant(c.page);
    const train = { ...m.train, ...(variant ? m.variant : {}) };
    const saved = readEnv(c.page);
    const fixed = (train.fixed ?? '').split(' ');
    c.settings = m.config.map((cfg, idx) => {
        const value = saved[idx];
        return value !== undefined && !fixed.includes(String(idx)) ? settingValue(value) : cfg.value;
    });
    c.hp = HYPERPARAMS.map(([name, fallback]) => {
        const value = train[name] ?? fallback;
        return name === 'optim' ? OPTIMS.indexOf(value) : +value;
    });
    const [w, h] = m.size;
    c.canvas.width = w;
    c.canvas.height = h;
    const wasm = `${c.page}/${c.page}${variant ? `_${m.variant.kind}` : ''}.wasm`;
    const env = new Env(c.page, c.canvas, { keys: m.keys, wasm, metric: train.metric, score: train.score });
    await env.start();
    if (token !== c.token) return env.destroy();
    c.settings.forEach((value, idx) => env.wasm.game_env_set(idx, value));
    const aw = m.config.findIndex(cfg => cfg.aspect === 'w'), ah = m.config.findIndex(cfg => cfg.aspect === 'h');
    if (aw >= 0 && ah >= 0) env.setAspect(c.settings[aw] || 1, c.settings[ah] || 1);
    else env.setAspect(w, h);
    env.renderIdle = false;  // a still game is drawn when it changes
    env.visible = c.visible;
    env.onShow = shown => c.dots.forEach((dot, i) => dot.classList.toggle('on', i + 1 === shown));
    env.onPlot = () => {
        if (!c.training) return;
        c.card.style.setProperty('--progress', env.lastEpoch / env.maxEpochs);
        const score = env.currentScore();
        if (!Number.isFinite(score.value)) return;
        c.badge.classList.add('live');
        showResult(c, score.text, score.seconds, '');
    };
    env.observeSize();
    env.loadAgent();
    env.loadView();
    env.loadSpeed();
    env.setModel(true);
    c.env = env;
    c.shown = parseInt(load(c.page, 'shown')) || 1;
    env.showEnv(c.shown);
    sendPlay(c);
    env.run();
    c.stage.classList.add('live');
    c.firstBuilt?.();
};
// One after the other, a frame between: each card shows as soon as it's built, instead of all at once after the
// slowest, and the page stays responsive meanwhile. (A hidden tab gets no frames: it waits only 100 ms.)
const nextPaint = () => new Promise(resolve => {
    requestAnimationFrame(() => setTimeout(resolve));
    setTimeout(resolve, 100);
});
let building = null;
const buildAll = () => building ??= (async () => {
    for (const c of cards) {
        await build(c);
        await nextPaint();
    }
})();

const viewButtons = document.querySelectorAll('#view button');
for (const b of viewButtons) {
    b.addEventListener('click', () => {
        for (const c of cards) save(c.page, 'view', b.dataset.view);
        refresh();
    });
}
const obsButtons = document.querySelectorAll('#obs button');
const obsPixels = (obs, c) => obs === 'default' ? c.variantDefault : obs === 'pixels';
for (const b of obsButtons) {
    b.addEventListener('click', () => {
        for (const c of cards) {
            const on = obsPixels(b.dataset.obs, c);
            if (c.pixels && usesVariant(c.page) !== on) setVariant(c, on);  // forgets only these agents
        }
        refresh();
    });
}

const speedOf = c => SPEEDS.includes(+load(c.page, 'speed')) ? +load(c.page, 'speed') : 1;
const commonSpeed = () => cards.every(c => speedOf(c) === speedOf(cards[0])) ? speedOf(cards[0]) : null;
const speedLabel = document.getElementById('speed-label');
const setSpeeds = speed => {
    for (const c of cards) save(c.page, 'speed', speed === 1 ? null : String(speed));
    refresh();
};
const speedSteps = [['speed-down', -1], ['speed-up', 1]];
for (const [id, step] of speedSteps) {
    document.getElementById(id).addEventListener('click', () => {  // from the cards' common speed, else 1x
        const i = SPEEDS.indexOf(commonSpeed() ?? 1) + step;
        setSpeeds(SPEEDS[Math.min(Math.max(i, 0), SPEEDS.length - 1)]);
    });
}
speedLabel.addEventListener('click', () => setSpeeds(1));

const PLAY_ICON = '<svg viewBox="0 0 16 16"><path d="M4 2.5v11l9.5-5.5z"/></svg>';
const STOP_ICON = '<svg viewBox="0 0 16 16"><rect x="3" y="3" width="10" height="10" rx="1"/></svg>';
const playButton = document.getElementById('play');
let playing = load('index', 'play') === '1';
const showPlay = () => {
    playButton.innerHTML = playing ? STOP_ICON : PLAY_ICON;
    playButton.title = playing ? 'stop the games' : 'play the games';
    playButton.setAttribute('aria-label', playButton.title);
};
showPlay();
const setPlaying = on => {
    playing = on;
    save('index', 'play', playing ? '1' : null);
    showPlay();
    for (const c of cards) sendPlay(c);
};
playButton.addEventListener('click', () => setPlaying(!playing));

const showSwitches = () => {
    const speed = commonSpeed();
    speedLabel.textContent = speed === null ? 'mixed' : `${SPEED_LABELS[speed] ?? speed}×`;
    document.getElementById('speed-down').disabled = speed === SPEEDS[0];
    document.getElementById('speed-up').disabled = speed === SPEEDS.at(-1);
    for (const b of viewButtons)
        b.setAttribute('aria-pressed', cards.every(c => (load(c.page, 'view') ?? '0') === b.dataset.view));
    const pixels = cards.filter(c => c.pixels);
    const pos = [...obsButtons].find(b => pixels.every(c => usesVariant(c.page) === obsPixels(b.dataset.obs, c)));
    for (const b of obsButtons) b.setAttribute('aria-pressed', b === pos);
};

const showCard = c => {
    c.viewSwitch.setAttribute('aria-checked', load(c.page, 'view') === '1');
    c.variantSwitch?.setAttribute('aria-checked', switchOn(c));
    const shown = parseInt(load(c.page, 'shown')) || 1;
    c.dots.forEach((dot, i) => dot.classList.toggle('on', i + 1 === shown));
};

const syncEnv = c => {  // the env as the storage has it: a new agent or settings build it again
    const params = load(c.page, 'params'), envStore = load(c.page, 'env');
    if (params !== c.params || envStore !== c.envStore) {
        c.params = params;
        c.envStore = envStore;
        c.ready = build(c);
    } else if (c.env) {  // this page's own writes: an env reads them only at its start
        const view = load(c.page, 'view') === '1';
        if (c.env.view !== view) {
            c.env.view = view;
            c.env.render();
        }
        c.env.loadSpeed();
        const shown = parseInt(load(c.page, 'shown')) || 1;
        if (c.shown !== shown) {
            c.shown = shown;
            c.env.showEnv(shown);
        }
    }
};

const showBadge = c => {
    c.badge.classList.remove('live');
    if (load(c.page, 'params') === null) return showResult(c, '', 0, '');
    let score = null;
    try { score = JSON.parse(load(c.page, 'score')); } catch {}
    showResult(c, score?.text ?? 'trained', score?.seconds, 'trained in ');
};

const refresh = () => {
    showSwitches();
    for (const c of cards) {
        showCard(c);
        syncEnv(c);
        showBadge(c);
    }
};
refresh();
addEventListener('pageshow', e => { if (e.persisted) refresh(); });  // back from the bfcache
buildAll();

const buttons = document.querySelectorAll('#reset, #obs button');  // #obs: would forget agents
const trainButton = document.getElementById('train');
let trainingCard = null, stopped = false;
trainButton.addEventListener('click', async () => {  // each env in turn, on its card; Stop ends them all
    if (!trainingCard && isolate(AUTO_TRAIN)) return;
    if (trainingCard) {
        stopped = true;
        trainingCard.env?.stop();  // keeps its agent, as the page's own Stop
        return;
    }
    stopped = false;
    setPlaying(true);
    trainingCard = cards[0];  // Stop until the first env is ready
    trainButton.textContent = 'Starting…';
    for (const b of buttons) b.disabled = true;
    buildAll();
    for (const c of cards) {
        c.card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        await c.ready;
        if (stopped) break;
        trainingCard = c;
        c.training = true;
        trainButton.textContent = 'Stop';
        sendPlay(c);  // it plays the live params, even with the games stopped
        await c.env.train({ hp: c.hp, env: c.settings.map((value, idx) => [idx, value]) });
        c.params = load(c.page, 'params');  // its env has them: no rebuild
        showBadge(c);  // the saved score: the live badge misses the last epoch
        c.training = false;
        sendPlay(c);
        c.card.style.removeProperty('--progress');
        if (stopped) break;
    }
    trainingCard = null;
    trainButton.textContent = 'Train';
    for (const b of buttons) b.disabled = false;
    refresh();
});
document.getElementById('reset').addEventListener('click', () => {
    for (const c of cards) {
        forgetAgent(c.page);
        save(c.page, 'shown', null);
        save(c.page, 'env', null);
    }
    refresh();
});
try {
    if (sessionStorage.getItem(AUTO_TRAIN)) {  // the reload isolate() did
        sessionStorage.removeItem(AUTO_TRAIN);
        trainButton.click();
    }
} catch {}
