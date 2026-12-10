const clamp = (value, low, high) => Math.max(low, Math.min(high, value));
const angle = (from, to) => Math.atan2(Math.sin(to - from), Math.cos(to - from));

function row(time, x, z, yaw) { return { time, x, z, yaw }; }

function poseAt(path, time) {
  if (time <= path[0].time) return path[0];
  if (time >= path.at(-1).time) return path.at(-1);
  const index = path.findIndex(point => point.time > time);
  const first = path[index - 1], second = path[index];
  const q = (time - first.time) / (second.time - first.time);
  return row(time, first.x + q * (second.x - first.x), first.z + q * (second.z - first.z),
    first.yaw + q * angle(first.yaw, second.yaw));
}

function intakeScore(points, fuel) {
  const samples = [];
  const begin = points[0].time + .26;
  const end = points.at(-2).time;
  for (let time = begin; time <= end; time += .14) {
    const pose = poseAt(points, time);
    samples.push({ ...pose, dx: Math.cos(pose.yaw), dz: -Math.sin(pose.yaw) });
  }
  return fuel.reduce((score, [x, z]) => {
    let weight = 0;
    for (const pose of samples) {
      const dx = x - pose.x, dz = z - pose.z;
      const depth = dx * pose.dx + dz * pose.dz;
      const side = Math.abs(dx * pose.dz - dz * pose.dx);
      if (depth >= .48 && depth <= .92 && side <= .52) {
        weight = Math.max(weight, 1 - .72 * (side / .52) ** 2);
      }
    }
    return score + weight;
  }, 0);
}

function selectRefill(input, first, time, config) {
  const x = input.position_x_m, z = input.position_z_m;
  const side = Math.sign(z) || 1;
  const homeZ = -side * 1.54;
  const raw = input.observed_hopper_fill ?? input.remembered_fill ?? .06;
  const start = row(time, x, z, input.yaw_rad ?? 0);
  const visible = input.fuel.filter(([bx, bz]) => bx > -2.65 && bx < 3.35 && Math.abs(bz) < 3.12);
  const canShootUntil = first ? 146.95 : 163;
  let best = null;
  const columns = [-1.52, -1.12, -.65, -.15, .35, .85, 1.3, 1.85, 2.34];
  for (const center of columns) {
    for (const shift of [-.48, 0, .48]) {
      const ax = center - shift / 2, bx = center + shift / 2;
      const az = 1.62 * side, bz = -1.66 * side;
      const align = Math.atan2(az - bz, bx - ax);
      const arrive = time + Math.max(.82, Math.hypot(ax - x, az - z) / 3.40 + .12);
      const swept = arrive + Math.hypot(bx - ax, bz - az) / (config.sweepPace ?? 2.79) + .16;
      const exit = swept + Math.max(.72, Math.hypot(-2.19 - bx, homeZ - bz) / 3.66 + .13);
      const home = exit + 1.30;
      const entryAngle = Math.atan2(z - az, ax - x);
      const face = entryAngle + .57 * angle(entryAngle, align);
      const route = [
        start, row(arrive, ax, az, face), row(swept - .24, bx - shift * .13, bz + side * .34, align),
        row(swept, bx, bz, align + .22 * angle(align, Math.PI)), row(exit, -2.19, homeZ, Math.PI),
        row(home, -5.28, homeZ, Math.PI),
      ];
      const available = raw * 106 + intakeScore(route, visible) * (config.visibilityFactor ?? 1.54);
      const potential = Math.min(110, available, Math.max(0, canShootUntil - home - .48) * 12.3);
      const value = potential - (config.travelCost ?? 1.45) * (home - time);
      if (!best || value > best.value) best = { route, value, arrival: home, load: potential };
    }
  }
  return best;
}

export class AdaptiveRefill {
  constructor(settings) {
    this.settings = settings;
    this.mode = "entry";
    this.lowSince = null;
    this.path = null;
    this.arrival = null;
  }

  pose(input, time, reference) {
    if (input.phase !== "endgame" || !Number.isFinite(time)) return reference;
    const x = input.position_x_m, z = input.position_z_m;
    if (this.mode === "entry" && time > 135.5 && time < 138.0 && x > -2.70 && Math.abs(z) >= 1.35
        && input.fuel.length >= 28) {
      const chosen = selectRefill(input, true, time, this.settings);
      if (chosen && chosen.value >= (this.settings.minimum ?? 25)) {
        this.mode = "first";
        this.path = chosen.route;
        this.arrival = chosen.arrival;
      }
    }
    // endgame_trips: once the second load is out, go again while a trip still has time to come home and
    // shoot. Live, the robot sat empty at home for the last 5.7 s (median of 50 matches) after its second.
    // The trip's own load estimate sets how long it takes to fire (about 12 a second): a loaded hopper
    // can read 0 for seconds while the camera can't see into it.
    const again = this.mode === "second" && this.settings.moreTrips && input.inside_blue_zone && x < -5.05
      && time > this.arrival + Math.max(.5, (this.load ?? 0) / 12);
    if ((this.mode === "first" && input.inside_blue_zone && x < -5.05 && time > this.arrival - .24) || again) {
      const fill = input.observed_hopper_fill ?? input.remembered_fill;
      if (Number.isFinite(fill) && fill < (this.settings.leaveFill ?? .18)) this.lowSince ??= time;
      else this.lowSince = null;
      const low = this.lowSince !== null && time - this.lowSince >= .44;
      const ready = time > this.arrival + 4.4 && low;
      const go = again ? low && time <= 163 - (this.settings.lastTripS ?? 6.5)
        : (ready && time >= 145.30) || time >= (this.settings.repeatAt ?? 147.0);
      if (go) {
        this.lowSince = null;
        const lane = Math.sign(z) * 1.54;
        this.mode = "outbound";
        this.path = [
          row(time, x, z, input.yaw_rad ?? Math.PI),
          row(time + .45, -5.16, lane, 0),
          row(time + 1.81, -2.10, lane, 0),
          // An extra trip that finds no sweep worth taking comes back instead of waiting out the match.
          ...(again ? [row(time + 2.4, -2.10, lane, Math.PI), row(time + 3.8, -5.28, lane, Math.PI)] : []),
        ];
      }
    }
    if (this.mode === "outbound" && x > -2.60 && x < 2.90 && input.fuel.length >= 18) {
      const chosen = selectRefill(input, false, time, this.settings);
      if (chosen) {
        this.path = chosen.route;
        this.arrival = chosen.arrival;
        this.load = chosen.load;
        this.mode = "second";
      }
    }
    return this.path ? at => poseAt(this.path, at) : reference;
  }

  settled(time, original) {
    if (this.mode === "entry") return original;
    return (this.mode === "first" || this.mode === "second") && time >= this.arrival + .10;
  }
}
