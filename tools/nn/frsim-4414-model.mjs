// The 4414 as FRSim plays it, for the transfer benchmark (frsim-transfer.mjs --frsim-shooter).
//
// Sixteen FRSim replays (15 trainer matches and the expert's) give the robot's true hopper count 30 times
// a second. FRSim's 4414 fires a steady 14 FUEL a second standing still (median and upper quartile of
// half-second windows inside a volley), 10-12 while it drives, and holds up to 115. Its shots all but
// always score: in lit periods the FUEL leaving the robot matched the points (shift 2: 901 out, 914
// scored).
//
// This game's 4414 is built from its physical mechanisms (js/mech/phys4414.js): the Dye Rotor feeds a
// full load at 9 a second on average (12.8 through the middle of a dump, tools/mechlab4414.mjs dump),
// and the hopper holds 88. In the benchmark that scored about 7.5 a second on the move, so it
// undervalued staying home to finish a load and a second trip in AUTO.
//
// The stand-in drops the physical mechanisms for the game's simple single-stream shooter, which fires
// one FUEL every 1/bps seconds while the shot is ready, and the simple hopper at FRSim's capacity. It is
// the benchmark's default (--shooter frsim; --shooter physical for the mechanisms).
//
// Spin-up is left as the simple flywheel has it. Lined up with the replays by position, FRSim's first FUEL
// leaves a median 0.4 s after a press is sent (0.17 s of that is FRSim's input lag), whether the trigger
// was let go 0.3 s or 3 s before, and the rate is up within a second. The simple flywheel is ready about
// 0.35 s after the benchmark's one-frame-late command.

//
// Its intake takes any FUEL whose centre is inside a box in front of it: up to 0.71 m ahead of the robot's centre, 0.52 m
// to either side and 0.21 m high, at most one a tick (60 a second). In five replays (four players' and our own live
// match, 7,677 pickups) 99% lay inside that box, and FUEL 0.1 m outside it was never taken. This game's own intake has to
// touch a FUEL with a 30 in roller. Driven along the players' own paths from their own positions it took 48 FUEL in 8 s
// where they took 92, so until 2026-12-16 the benchmark undervalued every pickup.

export const FRSIM_INTAKE = { zone: { ahead: .71, side: .52, height: .21, rate: 60 } };

/**
 * cfg's drivetrain geared and limited to drive as FRSim's 4414 does. In 11 replays (its own top speed is 4.3 m/s) it went
 * from rest to 1 m/s in 0.10 s at best, 2 in 0.28, 3 in 0.53, 4 in 0.80, and from 3.8 to 1 in 0.20. This game's 4414
 * tops out at 3.54 m/s and is at 3 in 0.30 s: until 2026-12-17 the driver trained on a slower, snappier robot than it
 * plays.
 */
export const FRSIM_DRIVE = { maxSpeed: 4.3, ratio: 6.31, stator: 38, supply: 70, brake: 110 };

/**
 * How FUEL rolls in FRSim. roll: its rolling resistance (m/s2), from 8,558 rolls in six replays at 30 frames a second: it
 * slows by 0.23 at 0.25-0.8 m/s and 0.40 at 3, where this game's 0.35 gives 0.36 and 0.53, so a FUEL goes half as far
 * again. exit: its speed out of the HUB, as a share of this game's: 1.3 m/s once on the carpet, coming to rest 2.6-2.9 m
 * past the HUB's centre. Until 2026-12-17 the simulator had 0.35 and 0.85, which stopped it in the right place at the
 * wrong speed, and a pile pushed at a TRENCH stopped short of it.
 */
export const FRSIM_FUEL = { roll: .225, exit: .6 };

/**
 * When FRSim's HUB counts a FUEL: 2.5 s after it leaves the robot, whatever the distance (1,583 shots in 53 replays at 30
 * frames a second, middle half 2.4-2.6), where this game's counts it 1.3 s after. It scores if it is counted between our
 * light coming on and 4.3 s after it goes out (the last points came 4.47 s after, the first lost ones 4.1 s), so the
 * first shot that scores leaves 2.5 s before the light and the last 1.8 s after it. Until 2026-12-17 the simulator had
 * 1.3 s and 3 s, and the driver learned to be home and firing a second later than pays.
 *
 * Some shots miss, more the faster the robot was going as it fired: of the points 15 replays' home shots should have
 * brought, 1% were missing standing still, 2-3% at 0.3-0.8 m/s, 5-7% at 0.8-1.3, 10% at 1.3-2 and 25% past 2, for the
 * players as for our robot. The benchmark aims from the true pose (--aim truth) and missed almost none.
 */
export const FRSIM_HUB = { count_s: 2.5, spread_s: .15, grace_s: 4.3, miss: .052, miss_power: 1.6 };

/** Holds each FUEL our game's HUB takes until FRSim's would have counted it. */
export class FrsimHub {
  constructor(count, random, settings = {}) {
    Object.assign(this, { count, random, ...FRSIM_HUB, ...settings, inside: [] });
  }

  /** speed: the robot's (m/s) as it fired this FUEL, if it did. */
  enter(alliance, ball, t, speed = 0) {
    if (this.random() < this.miss * speed ** this.miss_power) return;
    const left = ball.launch?.by === 'robot' ? ball.launch.t : t - 1.3;
    this.inside.push({ at: Math.max(t, left + this.count_s + this.spread_s * (2 * this.random() - 1)), alliance, ball: { launch: ball.launch, _shot: ball._shot } });
  }

  step(t) {
    const due = this.inside.filter(f => f.at <= t);
    if (!due.length) return;
    this.inside = this.inside.filter(f => f.at > t);
    for (const f of due) this.count(f.alliance, f.ball, t);
  }
}

/**
 * FRSim's 4414 fires its 14 a second only while its velocity is steady: its aim leads the shot by the robot's velocity,
 * and has to catch up with every change. share: what is left of the 14 at each change of velocity over the last 0.1 s, as
 * m/s2 (14 replays at 30 frames a second, 1,070 s loaded at home). Nothing else slows it: the players' rate is the rule's to
 * 3% at any turn rate, speed or half second before. Passes, which needn't be exact, lose a third as much.
 *
 * This game's own shooter also waits for its turret and flywheel. FRSim's replays already have that in the rule, so here
 * it doesn't wait: charged twice, a player's own path fired 345 in shift 2 where they fired 392.
 *
 * It is what live play loses most by. At home with the light on, our robot turned sharply 54 times a match, 27 in the
 * simulator and the players 10, and lost 142 shots by it to 73 and 48 (2026-12-17): round 432 scored 981 here and 905 live.
 */
export const FRSIM_AIM = { share: [[2.5, 1], [2.9, .935], [3.75, .89], [4.8, .86], [6.1, .755], [7.9, .58], [10.2, .42], [15, .15], [25, .08]],
  pass: .35, over_s: .1, frame_s: 1 / 30 };

/** The share of its full rate FRSim's 4414 fires at, at this acceleration (m/s2). */
export function fireShare(acceleration, passing = false, aim = FRSIM_AIM) {
  const { share } = aim, k = share.findIndex(([a]) => acceleration <= a);
  let left = share.at(k)[1];
  if (k > 0) {
    const [a, u] = share[k - 1], [b, v] = share[k];
    left = u + (v - u) * (acceleration - a) / (b - a);
  }
  return passing ? 1 - aim.pass * (1 - left) : left;
}

/** Slows the benchmark robot's shooter as its velocity changes; step(robot) after every physics step. */
export class FrsimAim {
  constructor(dt, aim = {}) {
    for (const name of Object.keys(aim)) if (!Object.hasOwn(FRSIM_AIM, name)) throw new Error(`Unknown setting ${name} of FRSIM_AIM`);
    this.aim = { ...FRSIM_AIM, ...aim };
    this.over = Math.max(1, Math.round(this.aim.over_s / dt));
    this.frame = Math.max(1, Math.round(this.aim.frame_s / dt));
    this.past = [];
    this.bps = null;
  }

  /** The turret and flywheel are on target whenever there is a shot. */
  ready(robot) {
    robot.cfg.shooter.turretRate = 1e5;
    const spin = robot._spin?.bind(robot);
    if (!spin) return;
    robot._spin = (wheel, dt, t, on, setpoint) => {
      spin(wheel, dt, t, on, setpoint);
      if (setpoint > 0 && wheel.fly > .6 * setpoint) wheel.fly = setpoint;
    };
  }

  step(robot) {
    const { past, over, frame } = this;
    if (this.bps === null) {
      this.bps = robot.cfg.shooter.bps;
      this.ready(robot);
    }
    past.push([robot.vel.x, robot.vel.z]);
    if (past.length > over + frame + 1) past.shift();
    const at = k => past[Math.max(0, past.length - 1 - k)];
    const change = k => Math.hypot(at(k)[0] - at(k + over)[0], at(k)[1] - at(k + over)[1]) / this.aim.over_s;
    // As the replays were measured: over the last two frames.
    robot.cfg.shooter.bps = this.bps * fireShare((change(0) + change(frame)) / 2, !robot.inAllianceZone(), this.aim);
    // (the game waits out the gap set at the last shot, with a timer it stops at two gaps of the rate now)
    robot.nextPeriod = 1 / robot.cfg.shooter.bps;
  }
}

export const FRSIM_4414 = { bps: 14, capacity: 115, intake: FRSIM_INTAKE, drive: FRSIM_DRIVE };

export function frsim4414(cfg, model = FRSIM_4414) {
  return { ...cfg, drive: { ...cfg.drive, ...model.drive }, physical: undefined, storage: { ...cfg.storage, capacity: model.capacity },
    shooter: { ...cfg.shooter, bps: model.bps }, intake: { ...cfg.intake, ...model.intake } };
}
