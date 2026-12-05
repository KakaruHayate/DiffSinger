"""Build .ds project files from a dataset's transcriptions.csv.

The 50-speaker checkpoint was trained on these datasets directly, so this avoids
any phoneme remapping: the transcriptions already use the model's phoneme set.
Only the fields needed for variance/acoustic inference are copied (f0 and the
variance curves are intentionally left out, so the 1115_variance model predicts
them).
"""
import argparse
import csv
import json
from pathlib import Path


def build(csv_path: Path, names, out_path: Path):
    rows = {}
    with open(csv_path, encoding='utf-8') as f:
        for row in csv.DictReader(f):
            rows[row['name']] = row
    segments = []
    for name in names:
        row = rows.get(name)
        if row is None:
            raise KeyError(f'{name} not in {csv_path}')
        segments.append({
            'name': name,
            'offset': 0.0,
            'ph_seq': row['ph_seq'],
            'ph_dur': row['ph_dur'],
            'ph_num': row['ph_num'],
            'note_seq': row['note_seq'],
            'note_dur': row['note_dur'],
            'note_slur': row['note_slur'],
        })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(segments, ensure_ascii=False, indent=2), encoding='utf-8')
    total = sum(float(x) for seg in segments for x in seg['ph_dur'].split())
    print(f'{out_path}: {len(segments)} segment(s), {total:.2f}s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', type=Path, required=True)
    ap.add_argument('--names', nargs='+', required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    build(args.csv, args.names, args.out)
