"""Create an experimental CPU trainer alongside the original, without changing it."""
from pathlib import Path
import ast
import sys

ROOT = Path.cwd()
source = ROOT / 'tools' / 'nn' / 'train.py'
target = source.with_name('train_navigation.py')
obs_file = ROOT / 'js' / 'nn' / 'obs.js'
if not source.is_file() or not obs_file.is_file():
    sys.exit('Open PowerShell in your rebuilt-sim-2026 folder and run this script again.')
if target.exists():
    sys.exit(f'{target.name} already exists. No files changed. Rename it before regenerating.')
text = source.read_text(encoding='utf-8-sig')
obs = obs_file.read_text(encoding='utf-8-sig')
# The source must match the verified observation layout and reward protocol.
checks = ['put(x / HALF_L); put(z / HALF_W); put(c); put(sn);',
          'put((s * robot.vel.x) / 5); put((s * robot.vel.z) / 5);',
          'export const DECISION_DT = 0.1;', 'export const ACT_CONT = 3;']
if not all(x in obs for x in checks) or 'REW_N = 6' not in text or 'dFoulPtsGiven' not in text:
    sys.exit('Your simulator uses a different observation/reward layout. No files changed.')
anchor = "                r, d = self.reward(c['rew'], c['done'], c['act']), c['done']\n"
if text.count(anchor) != 1:
    sys.exit('Your train.py is a different version. No files changed.')
addition = '''                # Experimental extra shaping: 0.10 per foul point conceded,
                # plus 0.02 per decision after 0.5 s of failed motion attempts.
                # Observations 4:6 are alliance-frame velocity / 5 m/s.
                r = r - 0.10 * np.maximum(c['rew'][:, 4], 0.0)
                current = c['obs']
                following = np.concatenate([current[1:], c['next'][None]], axis=0)
                demand = np.linalg.norm(np.clip(c['act'][:, :2], -1, 1), axis=1)
                speed0 = 5.0 * np.linalg.norm(current[:, 4:6], axis=1)
                speed1 = 5.0 * np.linalg.norm(following[:, 4:6], axis=1)
                blocked = (demand > 0.45) & (speed0 < 0.20) & (speed1 < 0.20) & (d < 0.5)
                streak = 0
                for j, is_blocked in enumerate(blocked):
                    streak = streak + 1 if is_blocked else 0
                    if streak >= 5:
                        r[j] -= 0.02
'''
new = text.replace(anchor, anchor + addition, 1)
try:
    ast.parse(new, filename=str(target))
except SyntaxError as e:
    sys.exit(f'Patch failed syntax validation: {e}. No files changed.')
with target.open('x', encoding='utf-8', newline='\n') as f:
    f.write(new)
print(f'Created {target.relative_to(ROOT)}')
print('Original trainer, browser driver, recordings and checkpoints are unchanged.')
print('The new trainer is experimental: test its scores and foul behavior against your baseline.')
