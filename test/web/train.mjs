// One training run of a seeded wasm (web/Makefile's seeded), as env.js's train worker runs it: threads 1.. are
// worker_threads on its shared memory. Prints one JSON line: hp, env, wall seconds and the per-epoch train_metric (what the page plots).
// node train.mjs build/<build>.wasm n_threads seed [hp=value ...] [env<idx>=value ...] [cost]
// hps default to env.js HYPERPARAMS (optim 2: anvil2); env<idx> calls game_env_set(idx, value), as the Config panel.
// Results don't depend on n_threads, so sweeps can run 1-thread jobs in parallel and time a config once at 8 threads:
// cost adds its seconds per epoch to cost.json for analyze.mjs (alone on the machine, n_epochs ~40000 / n_agents).
import fs from 'fs';
import { Worker, isMainThread, workerData, parentPort } from 'worker_threads';
import { instantiate, sharedMemory } from '../../web/env.js';

if (!isMainThread) {
    const { module, memory, tid } = workerData;
    const wasm = await instantiate(module, memory);
    wasm.__stack_pointer.value = wasm.thread_stack_top(tid);
    parentPort.postMessage(0);
    wasm.thread_main(tid);  // blocks until the process exits
} else {
    const [file, nThreads, seed, ...args] = process.argv.slice(2);
    const hp = { n_epochs: 200, n_agents: 64, optim: 2, lr: 1e-2, n_steps: 128, lr_cooldown: 0.2, gamma: 0.99,
                 lambda: 0.95, entropy_coef: 0.01, value_coef: 0.5, sched_end: 1 };  // train_start's order
    const env = [];
    for (const arg of args.filter(a => a !== 'cost')) {
        const [key, value] = arg.split('=');
        if (key.startsWith('env')) env.push([+key.slice(3), +value]);
        else if (key in hp) hp[key] = +value;
        else throw new Error(`unknown hp ${key}`);
    }
    const module = new WebAssembly.Module(fs.readFileSync(file));
    const memory = sharedMemory();
    const wasm = await instantiate(module, memory);
    const threads = +nThreads;
    const started = [];
    for (let tid = 1; tid < threads; tid++)
        started.push(new Promise(ok => new Worker(new URL(import.meta.url), { workerData: { module, memory, tid } })
            .once('message', ok)));
    await Promise.all(started);
    new Uint32Array(memory.buffer)[wasm.web_seed.value / 4] = +seed;
    wasm.set_n_threads(threads);
    wasm.game_init(1, 1);
    for (const [idx, value] of env) wasm.game_env_set(idx, value);
    wasm.train_start(...Object.values(hp));
    const t0 = performance.now(), metric = [];
    let running = 1;
    while (running) {
        running = wasm.train_step();
        metric.push(+wasm.train_metric().toFixed(4));
    }
    const wall = (performance.now() - t0) / 1000;
    console.log(JSON.stringify({ file, seed: +seed, threads, hp, env, wall: +wall.toFixed(2), metric }));
    if (args.includes('cost')) {
        const path = new URL('cost.json', import.meta.url);
        const cost = fs.existsSync(path) ? JSON.parse(fs.readFileSync(path)) : {};
        cost[`${file.split('/').pop().slice(0, -5)}:${hp.n_agents}:${hp.n_steps}`] = wall / metric.length;
        fs.writeFileSync(path, JSON.stringify(cost, null, 1));
    }
    process.exit(0);
}
