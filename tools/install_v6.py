"""Safe, opt-in V6 changes to the LOCAL REBUILT simulator.

Run from the simulator root:
    py -3 tools/install_v6.py --check
    py -3 tools/install_v6.py --install
    py -3 tools/install_v6.py --restore

The only file this installer changes is js/opponent.js.
It preserves a byte-for-byte backup at js/opponent.before-v6.js.
"""
from pathlib import Path
import argparse, shutil, sys

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / 'js' / 'opponent.js'
BACKUP = ROOT / 'js' / 'opponent.before-v6.js'
STAMP = '/* FRSIM_V6_EXPERIMENT_A */'

def patch(src: str) -> str:
    if STAMP in src:
        raise ValueError('V6 already installed. Nothing was changed.')
    def replace_once(old: str, new: str):
        nonlocal src
        count = src.count(old)
        if count != 1:
            raise ValueError(f'Expected exactly one matching code location, found {count}: {old[:100]!r}')
        src = src.replace(old, new, 1)

    replace_once("import { NavGrid, obstacleAt, underTrench } from './nav.js';",
                 "import { NavGrid, obstacleAt, underTrench, towerRect } from './nav.js';")

    replace_once('    const loadTime = Math.max(0, cap - stored) / Math.max(0.8, this.rate);',
                 STAMP + "\n"
                 "    // Opt-in load-aware staging: preserve the full original logic for ordinary brains.\n"
                 "    // Less waiting when partially loaded; a bit more slack when defended.\n"
                 "    const stageSlack = B.__v6 === true\n"
                 "      ? Math.min(B.stageMargin, 0.35 + 0.8 * Math.min(1, stored / Math.max(1, cap)) + (this.foes.length ? 0.25 : 0))\n"
                 "      : B.stageMargin;\n"
                 '    const loadTime = Math.max(0, cap - stored) / Math.max(0.8, this.rate);')
    replace_once('const feed = B.shuttle >= 0.5 && !canShoot && untilActive > travel + loadTime + B.stageMargin;',
                 'const feed = B.shuttle >= 0.5 && !canShoot && untilActive > travel + loadTime + stageSlack;')
    replace_once('|| (stored >= 3 && !active && untilActive <= travel + B.stageMargin)',
                 '|| (stored >= 3 && !active && untilActive <= travel + stageSlack)')

    replace_once('    const tall = !r.fitsTrenchLowered();',
                 '    const tall = !r.fitsTrenchLowered();\n'
                 "    // Reachable FUEL beside the tower can be useful; still reject FUEL\n"
                 "    // INSIDE any solid navigation obstacle (including the tower).\n"
                 '    const v6Tower = B.__v6 === true ? towerRect(this.own) : null;')
    replace_once('      let gain = 1 + B.density * (Math.min(room, around(i, j)) - 1);',
                 '      let gain = 1 + B.density * (Math.min(room, around(i, j)) - 1);\n'
                 '      // Experiment: modest preference for accessible FUEL around our tower.\n'
                 '      if (v6Tower && Math.abs(p.x - v6Tower.x) < v6Tower.hx + 1.2\n'
                 '          && Math.abs(p.z - v6Tower.z) < v6Tower.hz + 1.2) gain *= 1.25;')
    return src

def main():
    a=argparse.ArgumentParser(description=__doc__)
    g=a.add_mutually_exclusive_group(required=True)
    g.add_argument('--check',action='store_true'); g.add_argument('--install',action='store_true'); g.add_argument('--restore',action='store_true')
    opt=a.parse_args()
    if not SOURCE.exists():
        sys.exit(f'Missing {SOURCE}; extract this ZIP into your rebuilt-sim-2026 folder.')
    if opt.restore:
        if not BACKUP.exists(): sys.exit(f'No backup found: {BACKUP}')
        if STAMP not in SOURCE.read_text('utf-8'):
            sys.exit('Current source is not the V6 patch; refusing to overwrite newer edits.')
        shutil.copy2(BACKUP,SOURCE)
        print('Restored original js/opponent.js from backup.'); return
    data=SOURCE.read_text(encoding='utf-8')
    try: new=patch(data)
    except ValueError as e: sys.exit('SAFE STOP: '+str(e))
    if opt.check:
        print('Compatible source anchors found. No files were modified.');return
    if BACKUP.exists(): sys.exit('SAFE STOP: Existing backup found. Check it before installing again.')
    shutil.copy2(SOURCE, BACKUP)
    try:
        SOURCE.write_text(new, encoding='utf-8')
    except BaseException:
        shutil.copy2(BACKUP, SOURCE);raise
    print('Installed opt-in V6 source additions; preserved js/opponent.before-v6.js')
    print('Unmodified behavior remains default. V6 only activates with a brain containing __v6:true.')

if __name__=='__main__': main()
