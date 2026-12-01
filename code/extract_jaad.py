"""Extract one row per JAAD pedestrian: context attributes + behaviour before the decision point."""
import glob, os, csv, xml.etree.ElementTree as ET

DATA = os.environ.get('JAAD_PATH') or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', '..', 'JAAD')   # clone of github.com/ykotseruba/JAAD

def _sub(root, *names):
    """Annotation folder: official JAAD repo name first, then older local copies."""
    for n in names:
        if os.path.isdir(os.path.join(root, n)):
            return n
    return names[0]

PRE_GAP_FRAMES = 30   # features are read at least 1 s (30 frames) before the decision point
OUT = os.path.join(os.path.dirname(__file__), '..', 'results', 'jaad_pedestrians.csv')


def load_attributes():
    peds = {}
    for f in glob.glob(os.path.join(DATA, _sub(DATA, 'annotations_attributes', 'JAAD_attributes'), '*.xml')):
        video = os.path.basename(f)[:10]
        for p in ET.parse(f).getroot():
            d = dict(p.attrib)
            d['video'] = video
            peds[d['id']] = d
    return peds


def load_tracks():
    tracks = {}
    for f in glob.glob(os.path.join(DATA, _sub(DATA, 'annotations', 'JAAD_annotations'), '*.xml')):
        root = ET.parse(f).getroot()
        for tr in root.iter('track'):
            if tr.get('label') != 'pedestrian':
                continue
            frames = []
            pid = None
            for box in tr.iter('box'):
                if box.get('outside') == '1':
                    continue
                a = {x.get('name'): x.text for x in box.iter('attribute')}
                pid = a.get('id', pid)
                frames.append((int(box.get('frame')), a.get('look'), a.get('action'), a.get('cross')))
            if pid:
                tracks.setdefault(pid, []).extend(frames)
    return tracks


def main():
    peds, tracks = load_attributes(), load_tracks()
    rows = []
    for pid, d in peds.items():
        fr = sorted(tracks.get(pid, []))
        if not fr:
            continue
        first, last = fr[0][0], fr[-1][0]
        dp = int(d['decision_point']) if d['decision_point'] != '-1' else None
        cp = int(d['crossing_point']) if d['crossing_point'] != '-1' else None
        # observation window: everything before the decision point (or the whole track if no decision point)
        end = dp if dp is not None else last
        obs = [f for f in fr if f[0] <= end]
        n = max(len(obs), 1)
        looked = sum(1 for f in obs if f[1] == 'looking')
        standing = sum(1 for f in obs if f[2] == 'standing')
        first_cross = next((f[0] for f in fr if f[3] == 'crossing'), None)
        # strictly pre-decision window: frames at least 1 s before the decision point
        pre = [f for f in fr if dp is not None and f[0] <= dp - PRE_GAP_FRAMES]
        rows.append({
            **{k: d[k] for k in ['video', 'id', 'age', 'gender', 'crossing', 'designated', 'signalized',
                                 'intersection', 'group_size', 'num_lanes', 'motion_direction',
                                 'traffic_direction']},
            'first_frame': first, 'last_frame': last, 'decision_point': dp, 'crossing_point': cp,
            'first_cross_frame': first_cross,
            'obs_frames': len(obs), 'look_frac': round(looked / n, 3), 'looked_any': int(looked > 0),
            'stand_frac': round(standing / n, 3),
            'action_at_end': obs[-1][2] if obs else '',
            'pre_frames': len(pre),
            'action_pre': pre[-1][2] if pre else '',
            'crossing_before_pre_end': int(first_cross is not None and bool(pre) and first_cross <= pre[-1][0]),
        })
    with open(OUT, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} pedestrians -> {OUT}')


if __name__ == '__main__':
    main()
