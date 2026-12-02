import { BLUE } from '../../js/constants.js';

// Limit the question to a partially loaded robot in the neutral zone while
// its HUB can score. Leaving earlier still uses the scripted route home.
export function canAskCollectionExit(robot, match) {
  const x = robot.alliance === BLUE ? robot.pos.x : -robot.pos.x;
  const load = robot.stored.length, capacity = robot.maxCapacity();
  return robot.cfg.key === '4414' && match.isTeleop && match.hubActive(robot.alliance)
    && !robot.inAllianceZone() && x >= -3.25 && x <= 0.9
    && load >= Math.max(24, 0.55 * capacity) && load < 0.94 * capacity;
}

// Action zero is velocity toward the far wall in alliance coordinates.
export function collectionExit(action) {
  return action[0] <= -0.35 ? 'return' : 'collect';
}
