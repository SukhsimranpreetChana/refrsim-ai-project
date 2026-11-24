// V6 matched-seed benchmarks. This file does not write weights or modify original files.
import fs from 'node:fs';
import { createWorld, mulberry32 } from './headless.mjs';
import { createGame, stepGame, frameGame } from '../js/game.js';
import { ROBOT_ORDER } from '../js/robotConfigs.js';
import { BLUE, RED, PHYSICS_DT } from '../js/constants.js';
import { towerRect } from '../js/nav.js';

const argv=process.argv.slice(2);
const get=(k,f)=>{const i=argv.indexOf('--'+k);return i<0?f:argv[i+1];};
const matches=Number(get('matches','3'));
const robots=[...new Set(get('robots','4414,2910,4946').split(','))];
const opponent=get('opponent','defense');
const oppSkill=get('opponent-skill','champs');
const seedBase=Number(get('seed','70101'));
const fileV4=get('v4','runs/strategy-v4.json');
const fileV5=get('v5','runs/strategy-v5.json');
const outfile=get('out',`bench-v6-${opponent}-${Date.now()}.json`);
const starts=['rightTrench','leftTrench','hub'];
if (!Number.isInteger(matches)||matches<1||matches>40)throw Error('Use 1–40 matches.');
if(!Number.isInteger(seedBase))throw Error('Invalid --seed');
if(robots.some(r=>!ROBOT_ORDER.includes(r)))throw Error('Unsupported robot: '+robots.filter(r=>!ROBOT_ORDER.includes(r)).join(', '));
if(!['off','defense','scorer','hybrid'].includes(opponent))throw Error('Invalid opponent.');
if(!['rookie','regional','champs','trained'].includes(oppSkill))throw Error('Invalid skill.');
if(fs.existsSync(outfile))throw Error('Output exists: '+outfile);
function brainFrom(file) {
  const d=JSON.parse(fs.readFileSync(file,'utf8'));
  if(!d.brain||typeof d.brain.stageMargin!=='number')throw Error('Invalid brain file: '+file);
  return d.brain;
}
const b4=brainFrom(fileV4), b5=brainFrom(fileV5);
// Provisional model selection from the user's matched defense tests. Do not generalize from 5 matches.
function brain(mode,robot){
  const selected=mode==='v4'?b4:mode==='v5'?b5:(robot==='4414'?b5:b4);
  return mode==='v6'?{...selected,__v6:true}:{...selected};
}
function avg(arr,k){return +(arr.reduce((s,x)=>s+x[k],0)/arr.length).toFixed(2)}
async function play(robot,mode,i) {
  const seed=seedBase+i;
  const prevRandom=Math.random,prevSeed=globalThis.SIM_SEED;
  Math.random=mulberry32(seed);globalThis.SIM_SEED=seed;
  let world;
  try{
    world=await createWorld();
    const game=createGame(world,{matchMode:'1v1',alliance:BLUE,robot,climber:'none',preload:8,
      hp:'auto',auto:'best',start:starts[i%starts.length],customSide:'drawn',driver:'scorer',
      driverSkill:'champs',driverBrain:brain(mode,robot),opponent,oppRobot:robot,oppSkill});
    const tower=towerRect(BLUE),t=game.match;
    let blocked=0,streak=0,stageWaiting=0,towerTargetTime=0,step=0;
    while(!t.over&&step<30000){
      stepGame(game,world,PHYSICS_DT);
      if(t.isTeleop){
        const r=game.robot,cmd=r.cmd,vel=Math.hypot(r.vel.x,r.vel.z);
        const stalled=Math.hypot(cmd.vx,cmd.vz)>1&&vel<0.15;
        streak=stalled?streak+PHYSICS_DT:0;
        if(streak>=1.2)blocked+=PHYSICS_DT;
        if(!t.hubActive(BLUE)&&game.driverAI?.state==='score'&&vel<0.4)stageWaiting+=PHYSICS_DT;
        const b=game.driverAI?.ball;
        if(b&&b.state==='field'&&Math.abs(b.pos.x-tower.x)<tower.hx+1.2&&Math.abs(b.pos.z-tower.z)<tower.hz+1.2)towerTargetTime+=PHYSICS_DT;
      }
      if(++step%2===0)frameGame(game,2*PHYSICS_DT);
    }
    if(!t.over)throw Error('Match exceeded step limit');
    const r=game.robot, fouls=t.score[BLUE].fouls;
    return {robot,mode,seed,points:t.total(BLUE),opponentPoints:t.total(RED),fuel:t.fuelPoints(BLUE),
      auto:t.score[BLUE].autoFuel,shots:r.stats.shots,intaked:r.stats.intaked,passes:r.stats.passes,
      blockedSeconds:+blocked.toFixed(2),stageWaitingSeconds:+stageWaiting.toFixed(2),
      towerTargetSeconds:+towerTargetTime.toFixed(2),foulPoints:fouls.reduce((s,f)=>s+f.pts,0)};
  }finally{
    if(world?.physics?.world)world.physics.world.free();
    Math.random=prevRandom;globalThis.SIM_SEED=prevSeed;
  }
}
const rows=[], modes=['v4','v5','v6'];
console.log(`Matched V6 experiment: ${robots.join(', ')}; ${matches} matches each; opponent=${opponent}`);
for(const robot of robots)for(let i=0;i<matches;i++)for(const mode of modes){
  console.log(`Running ${robot} ${mode} seed ${seedBase+i}, ${i+1}/${matches}`);
  rows.push(await play(robot,mode,i));
  fs.writeFileSync(outfile,JSON.stringify({config:{robots,matches,opponent,oppSkill,seedBase,fileV4,fileV5},rows},null,2));
}
console.table(robots.flatMap(robot=>modes.map(mode=>{
  const a=rows.filter(r=>r.robot===robot&&r.mode===mode);
  return {robot,mode,points:avg(a,'points'),auto:avg(a,'auto'),intaked:avg(a,'intaked'),
    passed:avg(a,'passes'),fouls:avg(a,'foulPoints'),blocked:avg(a,'blockedSeconds'),
    stageWaiting:avg(a,'stageWaitingSeconds'),towerTarget:avg(a,'towerTargetSeconds'),
    wins:opponent==='off'?'n/a':a.filter(r=>r.points>r.opponentPoints).length+'/'+a.length};
})));
console.log('Saved '+outfile);
