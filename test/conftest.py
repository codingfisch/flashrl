# Tiers: --full adds the slow tests, --speed test_speed.py (idle GPU only), --parity test/parity.
# Prebuilds: after collection, every selected case compiles in one thread pool, via its module's
# builds(cases), which returns jobs, or else build(config, backend) per case.
# Metrics: a module's METRICS {'table/col/row': value} vs its baseline file (lower is better),
# printed as tables of the moved ones (-v: all): ↑/↓ past the trend ratio, ↗/↘ past the change
# ratio. Optional module attributes:
# - REPORT: unit, baseline file, ratios and formats, merged into REPORT below
# - FLOORS: a metric's resolution; NOTES: caveats, printed, they block the store
# - NO_TREND: tables never marked ↑/↓; NO_BASELINE: configs never stored
# UPDATE_BASELINE=1 stores the metrics: a passing full run of the whole dir replaces the file, any
# other run merges into it
import os
import re
from pathlib import Path
from functools import partial
from concurrent.futures import ThreadPoolExecutor
REPORT = dict(title='mismatch', unit='', baseline='baseline.txt', change=1.01, trend=4, fmt='.1e', store='.2e')
BASELINE_DIR = Path(__file__).parent/'baselines'
NOISE_FLOOR = 1e-7  # changes below this are float noise, not trends
COL_W = 13
COLORS = {'↑': 31, '↓': 32, '↗': 33, '↘': 92}  # ANSI red, green, yellow, light green
ITEMS = []
FUZZ_FAILS = {}  # name -> seed
OPT_IN = {'parity': '--parity', 'test_speed.py': '--speed'}


def pytest_addoption(parser):
    parser.addoption('--full', action='store_true', help='also run the tests marked slow')
    parser.addoption('--speed', action='store_true',
                     help='also run test_speed.py (benchmarks, needs an idle GPU)')
    parser.addoption('--parity', action='store_true',
                     help='also run test/parity (the envs vs gymnasium and ALE; slow, '
                          'needs the parity extra)')


def pytest_configure(config):
    config.addinivalue_line('markers', 'fuzz: sampled Fuzz env configs (fuzz/fuzz.py)')
    config.addinivalue_line('markers', 'slow: runs with --full only')


def pytest_ignore_collect(collection_path, config):
    for name, option in OPT_IN.items():
        path = Path(__file__).parent / name
        if not config.getoption(option) and path in (collection_path, *collection_path.parents):
            return True
    return None


def pytest_collection_modifyitems(config, items):
    speeds, rest, deselected = [], [], []
    for item in items:
        if item.get_closest_marker('slow') and not config.getoption('--full'):
            deselected.append(item)
        elif item.module.__name__ == 'test_speed':
            speeds.append(item)
        else:
            rest.append(item)
    config.hook.pytest_deselected(items=deselected)
    items[:] = speeds + rest  # speeds first: later 3-6% slower


def pytest_collection_finish(session):
    ITEMS.extend(session.items)
    cases = {item.module: {} for item in session.items}  # unparametrized modules prebuild too, with []
    for item in session.items:
        params = item.callspec.params if hasattr(item, 'callspec') else {}
        if 'config' in params:
            cases[item.module][params['config'], params.get('backend')] = None
    jobs = []
    for module, module_cases in cases.items():
        if hasattr(module, 'builds'):
            jobs += module.builds(list(module_cases))
        elif hasattr(module, 'build'):
            for case in module_cases:
                jobs.append(partial(module.build, *case))
    with ThreadPoolExecutor() as pool:
        futures = [pool.submit(job) for job in jobs]
        for future in futures:
            future.result()


def pytest_runtest_logreport(report):
    if report.failed and (m := re.search(r'\bfuzz(\d{6})\b', report.nodeid)):
        FUZZ_FAILS[m[0]] = int(m[1])


def pytest_terminal_summary(terminalreporter):
    if FUZZ_FAILS:
        terminalreporter.section('fuzz repro')
        seeds = ','.join(map(str, FUZZ_FAILS.values()))
        names = ' or '.join(FUZZ_FAILS)
        terminalreporter.write_line(f'FUZZ_SEED={seeds} python -m pytest test -k "{names}"')
    groups = {}  # baseline file -> its report, its modules
    for module in dict.fromkeys(item.module for item in ITEMS):
        report = REPORT | getattr(module, 'REPORT', {})
        if report['baseline'] not in groups:
            groups[report['baseline']] = (report, [])
        groups[report['baseline']][1].append(module)
    for report, modules in groups.values():
        summarize(terminalreporter, modules, report)


def summarize(terminalreporter, modules, report):
    metrics = {}
    for module in modules:
        no_baseline = getattr(module, 'NO_BASELINE', ())  # configs with random seeds vary
        for k, v in getattr(module, 'METRICS', {}).items():
            if k.split('/')[2] not in no_baseline:
                metrics[k] = v
    if not metrics:
        return
    write = terminalreporter.write_line
    path = BASELINE_DIR/report['baseline']
    baseline = read_baseline(path)
    resolutions = {k: v for module in modules for k, v in getattr(module, 'FLOORS', {}).items()}
    no_trend = {stage for module in modules for stage in getattr(module, 'NO_TREND', ())}
    ratios = {}
    for k, v in metrics.items():
        if k in baseline:
            floor = max(NOISE_FLOOR, resolutions.get(k, 0))
            ratios[k] = max(v, floor) / max(baseline[k], floor)
    moved = {}  # k -> arrow
    for k, r in ratios.items():
        if max(r, 1 / r) > report['trend'] and k.split('/')[0] not in no_trend:
            moved[k] = '↑' if r > 1 else '↓'
        elif max(r, 1 / r) > report['change']:
            moved[k] = '↗' if r > 1 else '↘'
    arrows = list(moved.values())
    title = report['title']
    terminalreporter.section(f'{title} metrics')
    unit = f' in {report["unit"]} (lower is better)' if report['unit'] else ''
    write(f'{len(metrics)} {title} metrics{unit}: {arrows.count("↑")} regressed, '
          f'{arrows.count("↓")} improved, {arrows.count("↗")} slightly regressed, '
          f'{arrows.count("↘")} slightly improved, {len(metrics) - len(ratios)} new')
    notes = [note for module in modules for note in getattr(module, 'NOTES', [])]
    for note in notes:
        write(f'note: {note}')
    tables = {}  # table -> row -> col -> cell, from 'table/col/row' keys
    shown = metrics if terminalreporter.config.getoption('verbose') > 0 else moved
    for k in shown:
        cell = f'{metrics[k]:{report["fmt"]}}{moved.get(k, "")}'.ljust(COL_W)
        if terminalreporter.hasmarkup and k in moved:
            cell = f'\033[{COLORS[moved[k]]}m{cell}\033[0m'
        table, col, row = k.split('/', 2)
        table_rows = tables.setdefault(table, {})
        table_rows.setdefault(row, {})[col] = cell
    for table, rows in tables.items():
        cols = list(dict.fromkeys(col for cells in rows.values() for col in cells))
        label = max(map(len, rows)) + 4
        header = table.ljust(label) + ''.join(col.ljust(COL_W) for col in cols)
        write(header.rstrip())
        for row, cells in rows.items():
            line = f'  {row}'.ljust(label) + ''.join(cells.get(col, '-'.ljust(COL_W)) for col in cols)
            write(line.rstrip())
    update = os.environ.get('UPDATE_BASELINE') == '1'
    if update and notes:
        write(f'did not write {path.name}: see the notes')
    elif update:
        stats = terminalreporter.stats
        whole_dir = [Path(arg).resolve() for arg in terminalreporter.config.args] == [BASELINE_DIR.parent]
        all_passed = not stats.get('deselected') and len(stats.get('passed', [])) == len(ITEMS)
        full_run = whole_dir and all_passed  # only it drops removed tests' metrics
        baseline = metrics if full_run else baseline | metrics
        width = max(map(len, baseline))  # one value column in e-notation: high ones are easy to find
        lines = [f'{k:{width}}  {v:{report["store"]}}\n' for k, v in sorted(baseline.items())]
        path.write_text(''.join(lines))
        write(f'wrote {len(metrics)} metrics to {path.name}, {"replaced" if full_run else "merged"}')


def read_baseline(path):  # 'name value' lines -> {name: value}
    if not path.exists():
        return {}
    baseline = {}
    for line in path.read_text().splitlines():
        name, value = line.split()
        baseline[name] = float(value)
    return baseline
