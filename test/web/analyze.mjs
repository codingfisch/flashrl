// Summarizes a directory of train.mjs outputs named <env>_<config>_s<seed>.json: per config, the seeds whose metric
// (a moving mean over n_epochs / 20) reaches the env's threshold, the epochs to it, and the seeds whose final metric
// (the mean over the last 10% of epochs, as the page's card) passes. With a cost file, also the seconds at 8 threads.
// node analyze.mjs dir [cost.json]  (cost.json: train.mjs' cost, {"<build>:<n_agents>:<n_steps>": seconds per epoch})
import fs from 'fs';

const [dir, costFile] = process.argv.slice(2);
const cost = costFile ? JSON.parse(fs.readFileSync(costFile)) : {};
const THRESHOLDS = { cookie: .85, selfplay_pong: .95, cartpole: 475, snake: 25, g2048: 150, atari_pong: .5,
                     atari_breakout: 100 };  // good act, hit rate, upright, length, max tile, points diff > 0, score

const groups = {};
for (const f of fs.readdirSync(dir)) {
    const text = fs.readFileSync(`${dir}/${f}`, 'utf8').trim();
    if (!text) continue;
    const key = f.replace(/_s\d+\.json$/, '');
    (groups[key] ??= []).push(JSON.parse(text));
}
for (const key of Object.keys(groups).sort()) {
    const runs = groups[key];
    const env = Object.keys(THRESHOLDS).find(e => key.startsWith(e + '_'));
    const threshold = THRESHOLDS[env], hp = runs[0].hp;
    const build = runs[0].file.replace(/^.*\/|\.wasm$/g, '');
    const secPerEpoch = cost[`${build}:${hp.n_agents}:${hp.n_steps}`];
    const window = Math.max(3, Math.round(hp.n_epochs / 20));
    const reached = [], finals = [];
    for (const run of runs) {
        const metric = run.metric.map(v => Number.isFinite(v) ? v : -Infinity);
        let hit = null;
        for (let e = window; e <= metric.length && hit === null; e++) {
            let sum = 0;
            for (let i = e - window; i < e; i++) sum += metric[i];
            if (sum / window >= threshold) hit = e;
        }
        if (hit !== null) reached.push(hit);
        const tail = metric.slice(-Math.ceil(metric.length / 10)).filter(Number.isFinite);
        finals.push(tail.reduce((a, b) => a + b, 0) / tail.length);
    }
    reached.sort((a, b) => a - b);
    const median = reached[Math.floor(reached.length / 2)];
    const worst = reached.length === runs.length ? reached.at(-1) : undefined;
    const seconds = e => secPerEpoch && e ? (e * secPerEpoch).toFixed(1) + 's' : '-';
    const passed = finals.filter(f => f >= threshold).length;
    console.log(`${key.padEnd(34)} n=${String(hp.n_epochs).padEnd(5)} reach ${reached.length}/${runs.length}` +
                ` final ${passed}/${runs.length}  epochs med ${median ?? '-'} worst ${worst ?? '-'}` +
                `  to threshold med ${seconds(median)} worst ${seconds(worst)}  page run ${seconds(hp.n_epochs)}` +
                `  finals ${Math.min(...finals).toFixed(2)}..${Math.max(...finals).toFixed(2)}`);
}
