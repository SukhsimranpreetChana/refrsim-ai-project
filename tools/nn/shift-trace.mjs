import { BLUE, RED, PHYSICS_DT } from '../../js/constants.js';

// Score events may arrive during frame processing, after the physics trace.
// Credit endgame FUEL scored during settle to the last shift.
export function createShiftTrace() {
  let match;
  const shifts = [];
  const previous = [];
  return {
    trace(game) {
      match = game.match;
      const index = match.shiftIndex();
      if (index < 0 && !match.isAuto && match.phase !== 'autoGap') return;
      const shift = index < 0 ? null : shifts[index] ??= {
        name: match.shiftName(),
        [BLUE]: { active: match.hubActive(BLUE), fuel: 0 },
        [RED]: { active: match.hubActive(RED), fuel: 0 },
        robots: game.units.map(({ robot, entry }) => ({
          robot: robot.cfg.key, alliance: robot.alliance, station: entry.station + 1,
          pickups: 0, shots: 0, passes: 0, shooting: 0, loadedOutside: 0,
        })),
      };
      game.units.forEach(({ robot }, i) => {
        const prior = previous[i] ??= { intaked: 0, shots: 0, passes: 0 };
        const { intaked, shots, passes } = robot.stats;
        if (shift) {
          const stats = shift.robots[i];
          const passesNow = passes - prior.passes;
          stats.pickups += intaked - prior.intaked;
          stats.shots += shots - prior.shots - passesNow;
          stats.passes += passesNow;
          if (shift[robot.alliance].active) {
            if (robot.cmd.shoot) stats.shooting++;
            if (!robot.lastInZone && robot.stored.length > 0) stats.loadedOutside++;
          }
        }
        prior.intaked = intaked;
        prior.shots = shots;
        prior.passes = passes;
      });
    },
    onEvent(type, { alliance, pts }) {
      if (type !== 'score') return;
      const shift = match?.phase === 'post' ? shifts.at(-1) : shifts[match?.shiftIndex()];
      if (shift) shift[alliance].fuel += pts;
    },
    result() {
      const seconds = (ticks) => +(ticks * PHYSICS_DT).toFixed(2);
      return shifts.map((shift) => ({
        ...shift,
        robots: shift.robots.map(({ shooting, loadedOutside, ...stats }) => ({
          ...stats, shootCommandSeconds: seconds(shooting), loadedOutsideSeconds: seconds(loadedOutside),
        })),
      }));
    },
  };
}
