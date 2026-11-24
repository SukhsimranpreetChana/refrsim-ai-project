"""Experimental FRSim RBRP v2 keyframe extractor, not a trainer converter.
Usage: python extract_expert_keyframes.py input.frcreplay output.csv
Only tested on the supplied single-robot replay; inferred pose fields use raw units.
"""
import argparse, csv, json, math, struct
from pathlib import Path


def extract(src, dest):
    data = Path(src).read_bytes()
    if data[:5] != b'RBRP\x02':
        raise ValueError('Expected RBRP version 2')
    size = struct.unpack_from('<I', data, 5)[0]
    pos = 9 + size
    header = json.loads(data[9:pos])
    if len(header['start']['robots']) != 1:
        raise ValueError('This experimental extractor supports one-robot replays only')
    count = struct.unpack_from('<I', data, pos)[0]
    pos += 4
    metas = iter(header['metas'])
    upcoming = next(metas, None)
    meta = None
    rows = []
    for i in range(count):
        length = struct.unpack_from('<I', data, pos)[0]
        pos += 4
        frame = data[pos:pos+length]
        if len(frame) != length:
            raise ValueError('Truncated frame')
        pos += length
        while upcoming is not None and upcoming[0] <= i:
            meta = upcoming[1]
            upcoming = next(metas, None)
        kind, _, tick, _, _, elapsed = struct.unpack_from('<HHIfff', frame)
        if kind != 3:
            continue
        if len(frame) != 15538:
            raise ValueError('Unexpected keyframe size; layout has not been verified')
        x, y, z, qx, qy, qz, qw = struct.unpack_from('<7h', frame, 26)
        norm = math.sqrt(qx*qx+qy*qy+qz*qz+qw*qw)/32767
        if not 0.99 < norm < 1.01:
            raise ValueError('Candidate orientation does not resemble a unit quaternion')
        rows.append(dict(frame=i, tick=tick, elapsed_s=round(elapsed,6), phase=meta['phase'],
                         blue_score=meta['score']['blue']['total'], blue_hub_active=meta['hubs']['blue']['active'],
                         candidate_x_raw=x,candidate_y_raw=y,candidate_z_raw=z,
                         candidate_qx_raw=qx,candidate_qy_raw=qy,candidate_qz_raw=qz,candidate_qw_raw=qw))
    if pos != len(data) or not rows:
        raise ValueError('Unexpected packet boundaries or no keyframes')
    with Path(dest).open('w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(f'Parsed {count} frames; exported {len(rows)} candidate pose keyframes to {dest}')
    print('Experimental raw pose fields, not verified physical units or controller actions.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replay'); parser.add_argument('output')
    args = parser.parse_args()
    extract(args.replay, args.output)
