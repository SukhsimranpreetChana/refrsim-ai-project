"""Offline RBRP v2 solo replay analysis. Raw candidate poses are NOT training actions."""
import argparse, collections, csv, json, math, struct
from pathlib import Path

def write_csv(p, rows):
    if not rows: return
    with p.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def analyze(src):
    with src.open('rb') as f:
        prefix=f.read(9)
        if prefix[:5]!=b'RBRP\x02': raise ValueError('Unsupported replay version')
        h=json.loads(f.read(struct.unpack_from('<I',prefix,5)[0])); m=h['meta']
        if len(h['start']['robots'])!=1 or m['kind']!='solo': raise ValueError('Only solo one-robot replays supported')
        r=m['robots'][0]; team=r['team']; alliance=r['alliance']; n=struct.unpack('<I',f.read(4))[0]
        meta=h['metas']; mi=0; state={}; poses=[]; frame_times=[]
        for i in range(n):
            l=struct.unpack('<I',f.read(4))[0]; b=f.read(l)
            if len(b)!=l: raise ValueError('Truncated packet')
            while mi<len(meta) and meta[mi][0]<=i:
                state.update(meta[mi][1]); mi+=1
            kind,_,tick,_,_,elapsed=struct.unpack_from('<HHIfff',b)
            if kind!=3: continue
            x,y,z,qx,qy,qz,qw=struct.unpack_from('<7h',b,26)
            norm=math.sqrt(qx*qx+qy*qy+qz*qz+qw*qw)/32767
            if not .99<norm<1.01: raise ValueError('Candidate quaternion invalid')
            sc=state['score'][alliance]; poses.append(dict(replay=src.name,team=team,frame=i,tick=tick,elapsed_s=round(elapsed,6),phase=state['phase'],hub_active=state['hubs'][alliance]['active'],score=sc['total'],auto_fuel=sc['autoFuel'],tele_fuel=sc['teleFuel'],inactive_fuel=sc['inactiveFuel'],raw_x=x,raw_y=y,raw_z=z,raw_qx=qx,raw_qy=qy,raw_qz=qz,raw_qw=qw))
        if f.read(1) or mi != len(meta): raise ValueError('Unexpected packet boundaries')
    events=[(t,e) for t,e in h['events'] if e['t']=='score' and e['alliance']==alliance]
    active=[(t,e) for t,e in events if e['points']>0]; ids=collections.Counter(e['fuel'] for _,e in active)
    score=state['score'][alliance]; total=sum(e['points'] for _,e in active)
    if total!=score['autoFuel']+score['teleFuel']: raise ValueError('Score events do not reconcile')
    summary=dict(replay=src.name,team=team,score=score['total'],auto_fuel=score['autoFuel'],tele_fuel=score['teleFuel'],inactive_fuel=score['inactiveFuel'],duration_s=h['durationMs']/1000,frames=n,keyframes=len(poses),field_fuel=h['start']['fuelCount'],distinct_scoring_fuel_ids=len(ids),repeat_scoring_events=len(active)-len(ids),max_scores_same_fuel=max(ids.values(),default=0))
    evrows=[dict(replay=src.name,team=team,time_ms=t,fuel_id=e['fuel'],points=e['points'],auto=e.get('auto',''),lane=e.get('lane','')) for t,e in events]
    return summary,poses,evrows

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('folder',type=Path); p.add_argument('output',type=Path); a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    summaries=[]; poses=[]; events=[]
    for src in sorted(a.folder.glob('*.frcreplay')):
        s,k,e=analyze(src); summaries.append(s); poses.extend(k); events.extend(e); print(s['team'],s['score'],src.name)
    if not summaries: raise SystemExit('No .frcreplay files found')
    write_csv(a.output/'replay_summary.csv',summaries); write_csv(a.output/'candidate_keyframes.csv',poses); write_csv(a.output/'scoring_events.csv',events)
    print(f'{len(summaries)} replays, {sum(s["frames"] for s in summaries)} frames, {len(poses)} candidate keyframes, {len(events)} scoring events')
if __name__=='__main__': main()
