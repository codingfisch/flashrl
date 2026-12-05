// Generates every env's web/<env>/index.html and web/index.html (node pages.mjs, or make pages). An env page's whole
// body is in the HTML, so it paints on the first response, and webrl.js brings it to life. The env is the page's
// folder, its wasm <env>[_pixels|_pretrained].wasm beside it. Per env: the title, canvas (size, touch zones, key map),
// train panel (data-<hyperparameter> overrides), the optional pixels or pretrained build (obs or title: its switch's
// tooltip; its keys override the train panel's when it runs; fixed: env idxs it can't change, checked: default), the
// Config inputs (env idx = position) and the key and touch hints. index.html is home.html with a card per env and what the cards need of each (index.js).
import { readFileSync, writeFileSync } from 'node:fs';
import { N_PLAY_ENVS } from './env.js';

// inlined: no request to wait for
const STYLE = readFileSync(new URL('style.css', import.meta.url), 'utf8').trim();

const ENVS = {
    cookie: {
        title: 'Cookie',
        size: [500, 500], touch: 'swipe', keys: 'left:1 right:2 up:3 down:4',
        train: { score: '.35 1', metric: 'good act', n_epochs: 50, lr: 0.02 },
        obs: 'the agent sees the grid as 8&times;8 pixels instead of 4 coordinates: another build, with the grid size '
             + 'fixed',
        pixels: { fixed: '0 1', gamma: 0.999 },
        config: [
            { label: 'Grid W', value: 8, min: 2, max: 50, step: 1, aspect: 'w' },
            { label: 'Grid H', value: 8, min: 2, max: 50, step: 1, aspect: 'h' },
            { toggle: 'Hide Cookie', title: "the cookie shows only on an episode's first step" },
        ],
        hint: ['WASD / arrows &mdash; move &nbsp;&middot;&nbsp; find the cookie',
               'swipe &mdash; move &nbsp;&middot;&nbsp; find the cookie'],
    },
    selfplay_pong: {
        title: 'Selfplay Pong',
        size: [600, 450], touch: 'paddle-y', keys: 'up:1 down:2 none:0',
        train: { score: '.67 .99', metric: 'hit rate', n_epochs: 150 },
        obs: 'the agents see the board as 16&times;8 pixels instead of 4 coordinates: another build, with the board '
             + 'size fixed',
        pixels: { fixed: '0 1' },
        config: [
            { label: 'Grid W', value: 16, min: 4, max: 50, step: 1, aspect: 'w' },
            { label: 'Grid H', value: 8, min: 4, max: 50, step: 1, aspect: 'h' },
            { label: 'Ball Speed', value: '1.0', min: 0.1, max: 5, step: 0.1 },
            { label: 'Paddle H', value: 3, min: 1, max: 50, step: 1 },
        ],
        hint: ['W/S or &uarr;/&darr; &mdash; your paddle (right) vs. the AI (left)',
               'hold above/below your paddle &mdash; it follows &nbsp;&middot;&nbsp; you: right, AI: left'],
    },
    cartpole: {
        title: 'Cartpole',
        size: [600, 400], touch: 'leftright', keys: 'left:0 right:1',
        train: { score: '20 500 log', metric: 'upright', n_epochs: 100, lambda: 0.98, lr: 0.005 },
        obs: 'the agent sees what moved since the last frame as 24&times;16 pixels (the screen, 25&times; smaller), in '
             + '8&times;8 patches, instead of the 4 state values: another build, with the pole length fixed',
        pixels: { fixed: '0', n_epochs: 200, n_steps: 256, optim: 'muon' },
        config: [
            { label: 'Pole Length', value: 0.5, min: 0.1, max: 5, step: 0.1 },
            { label: 'Pole Mass', value: 0.1, min: 0.01, max: 5, step: 0.05 },
            { label: 'Gravity', value: 9.8, min: 0, max: 50, step: 0.1 },
            { label: 'Cart Mass', value: '1.0', min: 0.1, max: 10, step: 0.1 },
            { label: 'Push Force', value: 10, min: 1, max: 50, step: 1 },
            { label: 'Time Step', value: 0.02, min: 0.005, max: 0.1, step: 0.005, title: 'seconds per step' },
        ],
        hint: ['A/D or &larr;/&rarr; &mdash; push cart left/right',
               'touch left/right half &mdash; push cart left/right'],
    },
    snake: {
        title: 'Snake',
        size: [480, 480], touch: 'swipe', keys: 'left:1 right:2 up:3 down:4',
        train: { score: '2 25', metric: 'length', n_epochs: 600 },
        obs: 'the agents see the board around their heads as pixels, the only obs this port has',
        hint: ['WASD or arrows &mdash; steer', 'swipe &mdash; steer'],
    },
    atari_pong: {
        title: 'Atari Pong',
        size: [480, 630], touch: 'paddle-y', keys: 'up:1 down:2 none:0',
        train: { score: '-21 21', metric: 'points diff', n_epochs: 2400, lr: 0.005, lr_cooldown: 1 },
        obs: 'the agent sees the screen as 52&times;40 pixel patches instead of 8 ram values (ball, paddles, scores): '
             + 'another build',
        pixels: { checked: true, n_epochs: 1500, n_agents: 32, n_steps: 512, lr: 0.002, lr_cooldown: 0.2,
                  lambda: 0.98, sched_end: 0.5 },
        config: [
            { label: 'Sticky Actions', value: 0.25, min: 0, max: 1, step: 0.05,
              title: 'chance each frame repeats the last action, so the play envs diverge (play only, training uses '
                     + '0.25)' },
        ],
        hint: ['W/S or &uarr;/&darr; &mdash; move paddle', 'hold above/below the paddle &mdash; it follows'],
    },
    atari_breakout: {
        title: 'Atari Breakout',
        size: [480, 630], touch: 'paddle-x-fire', keys: 'left:3 right:2 fire:1 none:0',
        train: { score: '0 100', metric: 'score', n_epochs: 1300, n_agents: 256, lr: 0.001, n_steps: 192,
                 gamma: 0.9999 },
        obs: 'the agent sees the screen as 52&times;40 pixel patches instead of 117 ram values (ball, paddle, score, '
             + 'lives, bricks): another build',
        pixels: { checked: true, n_epochs: 1200, n_agents: 64, n_steps: 1024, lr: 0.001, lambda: 0.98,
                  sched_end: 0.5 },
        config: [
            { toggle: 'Auto-Fire', checked: true },
            { label: 'Sticky Actions', value: 0.25, min: 0, max: 1, step: 0.05,
              title: 'chance each frame repeats the last action' },
        ],
        hint: ['A/D or &larr;/&rarr; &mdash; move paddle &nbsp;&middot;&nbsp; Space &mdash; fire',
               'hold left/right of the paddle &mdash; it follows &nbsp;&middot;&nbsp; on it &mdash; fire'],
    },
    g2048: {
        title: '2048',
        size: [480, 480], touch: 'swipe', keys: 'left:0 right:1 up:2 down:3',
        train: { score: '0 1', metric: 'reach 512', n_epochs: 2000, n_agents: 256, lr: 0.002, gamma: 0.9995,
                 lambda: 0.9, entropy_coef: 0.002 },
        pretrained: { title: 'the agent is a 256&times;4 net trained on a GPU, its weights int8: another build, '
                             + 'which Train fine-tunes', metric: 'reach 2048' },
        hint: ['WASD or arrows &mdash; slide tiles', 'swipe &mdash; slide tiles'],
    },
};

const attrs = obj => Object.entries(obj).map(([key, value]) => ` data-${key}="${value}"`).join('');

// the switch to an env's other build: its seg's label, off and on button
const VARIANTS = { pixels: ['Obs', 'RAM', 'Pixels'], pretrained: ['Net', 'Fresh', 'Pretrained'] };

function variantHtml(name, env) {
    const kind = Object.keys(VARIANTS).find(k => env[k]);
    if (!kind) return env.obs ? `<div class="seg" title="${env.obs}"><span>Obs</span><span>Pixels</span></div>` : '';
    const [label, off, on] = VARIANTS[kind], { checked, title = env.obs, ...data } = env[kind];
    return `<div class="seg" title="${title}">
          <span>${label}</span><button data-on="0">${off}</button><button data-on="1">${on}</button>
          <input type="checkbox" hidden${checked ? ' checked' : ''} data-wasm="${name}_${kind}.wasm"${attrs(data)}>
        </div>`;
}

function configHtml(config) {
    const rows = [];
    for (let idx = 0; idx < config.length; idx++) {
        const c = config[idx], title = c.title ? ` title="${c.title}"` : '';
        if (c.toggle) rows.push(`<div class="toggle-row"${title}>
            <label class="switch"><input type="checkbox"${c.checked ? ' checked' : ''} data-env-idx="${idx}">`
                                + `<span class="slider"></span></label>
            <span class="toggle-label">${c.toggle}</span>
          </div>`);
        else rows.push(`<label class="hp"${title}>${c.label} <input type="number" value="${c.value}" min="${c.min}" `
                        + `max="${c.max}" step="${c.step}" data-env-idx="${idx}"`
                        + `${c.aspect ? ` data-aspect="${c.aspect}"` : ''}></label>`);
    }
    return panelHtml('Config', '<span class="env-reset" hidden>reset</span>',
                     `<div class="hp-grid">\n          ${rows.join('\n          ')}\n        </div>`);
}

// a collapsible panel: webrl.js remembers whether it's open, by its title
function panelHtml(title, note, body) {
    return `<div class="panel">
      <details data-title="${title}">
        <summary><span>${title}</span>${note}</summary>
        ${body}
      </details>
    </div>`;
}

// the canvas with the env arrows and dots on it, on an env page and on index.html's cards (inLink: spans, as a button
// can't be in a link)
function stageHtml(canvas, inLink = false) {
    const arrows = [['prev', 'previous env', '15 5 8 12 15 19'], ['next', 'next env', '9 5 16 12 9 19']];
    const [open, close] = inLink ? ['span role="button"', 'span'] : ['button', 'button'];
    const buttons = [];
    for (const [side, label, points] of arrows)
        buttons.push(`<${open} class="env-arrow ${side}" aria-label="${label}">`
                     + `<svg viewBox="0 0 24 24"><polyline points="${points}"/></svg></${close}>`);
    const dots = '<span class="env-dot"></span>'.repeat(N_PLAY_ENVS);
    return `<div class="stage">
      ${canvas}
      <span class="env-dots" title="the shown env: all play the same agent, each on its own rands">${dots}</span>
      ${buttons.join('\n      ')}
    </div>`;
}

const PLAY_HTML = `
      <div class="seg" title="who plays (M)">
        <span>Player</span><button data-on="0">You</button><button data-on="1">Agent</button>
        <input type="checkbox" id="model-toggle" hidden>
      </div>
      <div class="seg" title="game speed (- / +)">
        <button id="speed-down" aria-label="slower">
          <svg viewBox="0 0 16 16"><path d="M8 3v10L1.5 8zM14.5 3v10L8 8z"/></svg>
        </button>
        <button id="speed-label" title="reset to 1&times;">1&times;</button>
        <button id="speed-up" aria-label="faster">
          <svg viewBox="0 0 16 16"><path d="M1.5 3v10L8 8zM8 3v10l6.5-5z"/></svg>
        </button>
      </div>
      <div class="seg" title="what the agent gets as its input">
        <span>View</span><button data-on="0">Game</button><button data-on="1">Observation</button>
        <input type="checkbox" id="view-toggle" hidden>
      </div>`;

const LINKS_HTML = `
    <a class="github" href="https://github.com/codingfisch/flashrl" aria-label="GitHub" title="GitHub">
      <svg viewBox="0 0 16 16">
        <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38
        0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01
        1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95
        0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08 -2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2
        .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65
        3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46 .55.38A8.013 8.013 0 0016
        8c0-4.42-3.58-8-8-8z"/></svg>
    </a>
    <a class="back" href="../" aria-label="all envs" title="all envs">
      <svg viewBox="0 0 24 24"><polyline points="15 5 8 12 15 19"/></svg>
    </a>`;

function bodyHtml(name, env) {
    const [w, h] = env.size;
    const canvas = `<canvas id="app" width="${w}" height="${h}" data-wasm="${name}.wasm" `
                   + `data-touch="${env.touch}" data-keys="${env.keys}"></canvas>`;
    const plots = '<div class="plot"><div class="plot-head"><span class="plot-label"></span>'
                  + '<span class="plot-stat"></span></div>'
                  + '<svg viewBox="0 -0.05 1 1.1" preserveAspectRatio="none"><path/></svg></div>';
    const hpNote = '<span class="hp-note"><b>bold</b>: tuned for this env</span>';
    const keyHints = ' &nbsp;&middot;&nbsp; M &mdash; you / agent &nbsp;&middot;&nbsp; -/+ &mdash; speed'
                     + ` &nbsp;&middot;&nbsp; 1-${N_PLAY_ENVS} &mdash; env`;
    return `${LINKS_HTML}
    <div class="group" id="play-mount" role="group" aria-label="Play">${PLAY_HTML}
    </div>
    ${stageHtml(canvas)}

    <div class="panels">
      <div class="panel" id="train-panel"${attrs(env.train)}>
        <div class="group" role="group" aria-label="Train">
          <button id="train-btn">Train</button>
          ${variantHtml(name, env)}
        </div>
        <div class="save-note"></div>
        <div id="plots" hidden>${plots}<div class="train-time"></div></div>
      </div>

      ${panelHtml('Hyperparameters', hpNote, '<div class="hp-grid" id="hp-grid"></div>')}

      ${env.config ? configHtml(env.config) : ''}

      ${panelHtml('Info', '', '<div class="kv-grid" id="state-grid"></div>')}
    </div>

    <nav>
      <span class="keys-only">${env.hint[0]}${keyHints}</span>
      <span class="touch-only">${env.hint[1]}</span>
    </nav>`;
}

// style.css is inlined, so the first response paints; preloaded: the default build (a saved one is fetched by webrl.js)
function pageHtml(name, env) {
    const wasm = `${name}${env.obs && env.pixels?.checked ? '_pixels' : ''}.wasm`;
    return `<!DOCTYPE html>
<html lang="en">
  <head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>flashrl — ${env.title}</title>
    <link rel="preload" href="${wasm}" as="fetch" crossorigin>
    <link rel="modulepreload" href="../webrl.js">
    <link rel="modulepreload" href="../env.js">
    <style>
${STYLE}
    :root { --app-max: ${env.size[0]}px; }
    </style>
  </head>
  <body class="page">
    ${bodyHtml(name, env).trimStart()}
    <script type="module" src="../webrl.js"></script>
  </body>
</html>
`;
}

for (const [name, env] of Object.entries(ENVS))
    writeFileSync(new URL(`${name}/index.html`, import.meta.url), pageHtml(name, env));

// A card: its switches (spans, as an input can't be in a link; the variant's: Use Pixels with an Obs switch, disabled
// without a pixels build, or Pretrained), its stage, its title and badge (index.js fills it)
function switchHtml(kind, label, disabled = false) {
    return `<span class="card-switch" role="switch" data-switch="${kind}"${disabled ? ' aria-disabled="true"' : ''}>`
           + `<span class="track"></span><span class="label">${label}</span></span>`;
}

function cardHtml(name, env) {
    const variant = env.pretrained ? switchHtml('variant', 'Pretrained')
                    : env.obs ? switchHtml('variant', 'Use Pixels', !env.pixels) : '';
    const stage = stageHtml('<canvas aria-hidden="true"></canvas>', true).replaceAll('\n', '\n    ');  // nested deeper
    return `      <a class="game-card" href="${name}/">
        <div class="card-switches">${switchHtml('view', 'Observation')}${variant}</div>
        ${stage}
        <div class="card-title"><span>${env.title}</span>`
           + `<span class="result"><span class="badge"></span><span class="train-time"></span></span></div>
      </a>`;
}

// index.html: home.html with style.css, a card per env and, inline, what the cards need of each env without loading
// its page: the canvas's size and keys, the train panel's data-<name>s, the other build's (kind: its wasm is
// <env>_<kind>.wasm, `checked`: it's the default, the rest replace the train panel's), and the config inputs' defaults,
// by env idx (aspect: the grid size's w or h)
const cards = [], envs = [];
for (const [name, env] of Object.entries(ENVS)) {
    cards.push(cardHtml(name, env));
    const kind = Object.keys(VARIANTS).find(k => env[k]), { checked, title, ...data } = env[kind] ?? {};
    const manifest = {
        size: env.size,
        keys: env.keys,
        train: env.train,
        variant: kind ? { ...data, kind, checked: !!checked } : null,
        config: (env.config ?? []).map(c => ({ value: c.toggle ? +!!c.checked : +c.value, aspect: c.aspect })),
    };
    envs.push(`      "${name}": ${JSON.stringify(manifest).replaceAll('<', '\\u003c')}`);  // an env per line
}
const home = readFileSync(new URL('home.html', import.meta.url), 'utf8')
    .replace('/* style.css */', () => STYLE)  // inlined, as on the env pages: no request to wait for
    .replace('<!-- CARDS -->', cards.join('\n'))
    .replace('<!-- ENVS -->', `    <script type="application/json" id="envs">{\n${envs.join(',\n')}\n    }</script>`);
writeFileSync(new URL('index.html', import.meta.url), home);
