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

export const FRSIM_4414 = { bps: 14, capacity: 115 };

export function frsim4414(cfg, model = FRSIM_4414) {
  return { ...cfg, physical: undefined, storage: { ...cfg.storage, capacity: model.capacity },
    shooter: { ...cfg.shooter, bps: model.bps }, intake: { ...cfg.intake, ...model.intake } };
}
