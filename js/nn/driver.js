// Neural-network driver: decides 10 times a second like the training workers do.
// Can hand over to a tactical controller at the start of TELEOP.
import { buildObs, actionToCmd, DECISION_DT, OBS_DIM } from './obs.js';

export function nearest(robot, list) {
  let best = null, bd = Infinity;
  for (const r of list) {
    const d = (r.pos.x - robot.pos.x) ** 2 + (r.pos.z - robot.pos.z) ** 2;
    if (d < bd) { bd = d; best = r; }
  }
  return best;
}

export class NNDriver {
  // foes: the other ALLIANCE's robots; the network watches the nearest one
  // foes / mates: the robots on the other ALLIANCE and its own
  constructor({ robot, foes = [], mates = [], match, fuel, policy, sampleButtons = true, createTeleop = null, scriptedAuto = false }) {
    Object.assign(this, { robot, foes, mates, match, fuel, policy, sampleButtons, createTeleop });
    this.drivesAuto = !scriptedAuto;
    this.t = DECISION_DT;   // decide on the first step
    this.obs = new Float32Array(OBS_DIM);
    this.state = policy.newState ? policy.newState() : null; // its memory this match (attn-gru networks)
    this.strategy = 'nn';
    this.label = 'Neural net';
    this.status = 'Neural net';
  }

  update(dt) {
    if (!this.drivesAuto && !this.match.isTeleop) return;
    if (this.match.isTeleop && this.createTeleop) {
      this.teleop ??= this.createTeleop();
      this.teleop.update(dt);
      this.label = this.teleop.label;
      return;
    }
    this.t += dt;
    if (this.t < DECISION_DT - 1e-9) return;
    this.t = 0;
    buildObs(this.robot, { foes: this.foes, mates: this.mates }, this.match, this.fuel, this.obs);
    const { action } = this.policy.act(this.obs, { sampleButtons: this.sampleButtons, state: this.state });
    actionToCmd(this.robot, action, this.robot.cmd);
  }
}
