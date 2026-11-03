"""Audit expanded-summary Gate 1; separate execution success from hypothesis."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from prepare_aloha import write
from vls_summary_features import MODES, permutation_seed


def summarize(root, phase='full', final=False):
    torch.set_num_threads(2)
    contract = json.loads((root/'CONTRACT.json').read_text())
    repo = Path(__file__).resolve().parent.parent
    for name, digest in contract['source_sha256'].items():
        assert hashlib.sha256((repo/name).read_bytes()).hexdigest() == digest, name
    rows = []; raw_hashes = {}
    for path in sorted(root.glob(f'{phase}_part*/gate1_summary.jsonl')):
        raw = path.read_bytes()
        if raw and not raw.endswith(b'\n'): raw = raw[:raw.rfind(b'\n')+1]
        rows.extend(json.loads(x) for x in raw.splitlines())
        raw_hashes[path.parent.name] = hashlib.sha256(raw).hexdigest()
    assert len(rows) == len({r['case_id'] for r in rows})
    indices = contract['smoke_indices'] if phase == 'smoke' else contract['indices']
    candidates = [0] if phase == 'smoke' else contract['candidates']
    members = [0] if phase == 'smoke' else contract['future_members']
    expected = {f'{i:04d}_c{c}_f{f}' for i in indices for c in candidates for f in members}
    assert {r['case_id'] for r in rows} <= expected
    if final:
        assert {r['case_id'] for r in rows} == expected
        for part in range(4):
            p = root/f'{phase}_part{part}'; cfg = json.loads((p/'CONFIG.json').read_text())
            assert json.loads((p/'EXIT.json').read_text())['passed']
            assert json.loads((p/'COMPLETE.json').read_text())['config_sha256'] == hashlib.sha256(
                json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    for row in rows:
        assert row['controls_passed'] and row['native_states_bit_exact']
        assert row['original_value_parity'] == 2 and row['verified_control_pairs'] == 8 and row['nfe'] == 458
        assert row['max_summary_drift64'] < 1e-10 and row['min_changed_fraction'] > .8
        assert [g['anchor_block'] for g in row['terminal']] == [0, 1]
        for group in row['terminal']:
            assert set(group['modes']) == set(MODES)
            for mode, (frames, grid) in MODES.items():
                variants = group['modes'][mode]
                assert [v['replicate'] for v in variants] == list(range(6))
                for v in variants:
                    assert v['permutation_seed'] == permutation_seed(row['index'], row['candidate'],
                        row['future_member'], group['anchor_block'], v['replicate'], mode)
                    assert v['preserved_groups'] == 16*len(frames)*grid*grid
                    assert v['group_size'] == (28//grid)**2
                    assert v['max_summary_drift64'] < 1e-10 and v['changed_fraction'] > .8
                for v in [group['baseline']] + variants:
                    assert all(np.isfinite(v[k]) for k in ['u', 'preclip', 'value', 'coordinate_std'])
                    assert 0 <= v['value'] <= 1
        if final:
            paths = list(root.glob(f'{phase}_part*/features/'+row['artifact'])); assert len(paths) == 1
            assert hashlib.sha256(paths[0].read_bytes()).hexdigest() == row['artifact_sha256']
            artifact = torch.load(paths[0], map_location='cpu', weights_only=False)
            assert artifact['case_id'] == row['case_id']
            assert artifact['original_state_sha256'] == row['original_state_sha256']
            assert len(artifact['initial_summaries']) == 2
            for anchor in artifact['initial_summaries']:
                for grid in [1, 2, 4]:
                    v = anchor[str(grid)]
                    assert v.shape == (96*grid*grid,) and torch.isfinite(v).all()
    out = dict(complete=final, phase=phase, updated=time.time(), cases=len(rows),
        expected_cases=len(expected), observations=len({r['index'] for r in rows}),
        raw_sha256=raw_hashes, controls_passed=all(r['controls_passed'] for r in rows),
        native_value_parity_count=sum(r['original_value_parity'] for r in rows),
        verified_control_pairs=sum(r['verified_control_pairs'] for r in rows),
        native_dit_nfe=sum(r['nfe'] for r in rows),
        max_summary_drift64=max((r['max_summary_drift64'] for r in rows), default=None), primary={})
    for mode in MODES:
        out['primary'][mode] = {}
        for metric in ['preclip', 'value']:
            byobs = {}; groups = []; contexts = []
            for row in rows:
                bounds = []
                for group in row['terminal']:
                    v = [group['baseline'][metric]] + [x[metric] for x in group['modes'][mode]]
                    bound = (max(v)-min(v))/2; groups.append(bound); bounds.append(bound)
                byobs.setdefault(row['index'], []).extend(bounds); contexts.append(max(bounds))
            maxima = np.array([max(v) for v in byobs.values()])
            if len(maxima):
                out['primary'][mode][metric] = dict(observations=len(maxima),
                    median_observation_max=float(np.median(maxima)), p95_observation_max=float(np.quantile(maxima,.95)),
                    maximum=float(max(maxima)), contexts_exceed_epsilon=sum(v>contract['epsilon'] for v in contexts),
                    anchor_groups_exceed_epsilon=sum(v>contract['epsilon'] for v in groups),
                    fraction_observations_exceed={str(e):float(np.mean(maxima>e)) for e in contract['epsilon_sweep']})
    if rows:
        fraction = out['primary']['joint_grid4']['value']['fraction_observations_exceed'][str(contract['epsilon'])]
        out['interpretation'] = dict(counterexamples_observed=fraction>0,
            widespread_counterexamples=fraction>contract['widespread_fraction'],
            scope='Same channel/spatial/auxiliary summaries, initial Gaussian permutations, native 5-step endpoint. Not proof of general sufficiency, fitted-law performance, latency or robot success.')
    write(root/('REPORT.json' if phase=='full' else 'SMOKE_REPORT.json'), out)
    return out


def smoke_audit(root):
    report = summarize(root, 'smoke', True)
    assert report['cases'] == 5 and report['controls_passed']
    worker = Path(__file__).with_name('vls_gate1_summary_aloha.py')
    audit = dict(passed=True, time=time.time(), cases=5,
                 source_sha256=hashlib.sha256(worker.read_bytes()).hexdigest(),
                 contract_sha256=hashlib.sha256((root/'CONTRACT.json').read_bytes()).hexdigest(),
                 raw_sha256=report['raw_sha256'],
                 original_value_parity_count=report['native_value_parity_count'],
                 verified_control_pairs=report['verified_control_pairs'],
                 max_summary_drift64=report['max_summary_drift64'])
    write(root/'SMOKE_AUDIT.json', audit)
    return audit


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, required=True)
    p.add_argument('--smoke', action='store_true'); p.add_argument('--final', action='store_true'); a = p.parse_args()
    r = smoke_audit(a.root) if a.smoke else summarize(a.root, final=a.final)
    print(json.dumps({k:r[k] for k in ['passed', 'complete', 'cases', 'observations'] if k in r}))
