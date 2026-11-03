"""Gate 1 rerun: hold channel/spatial/auxiliary summaries, alter residuals."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from prepare_aloha import write
from vls_gate1_aloha import GateStudy
from vls_summary_features import MODES, CONDITIONED, change, summaries, permutation_seed


class SummaryStudy(GateStudy):
    def case(self, item, template, payload, source, candidate, member, out, prior, prior_path):
        start = time.time(); before_nfe = self.nfe
        case_id = f"{item['index']:04d}_c{candidate}_f{member}"
        assert case_id == prior['case_id']
        assert hashlib.sha256(prior_path.read_bytes()).hexdigest() == prior['artifact_sha256']
        previous = torch.load(prior_path, map_location='cpu', weights_only=False)
        future = payload['future_paths'][candidate][member][[1, 3, 5][member]].cuda()
        seeds = [199 + candidate + 1000 * k for k in [0, 1]]
        anchors = [self.capture(template, future, seed) for seed in seeds]
        features = []; terminal = []; max_drift = 0.; min_changed = 1.
        for block, anchor in enumerate(anchors):
            expected = source['candidates'][candidate]['seed_blocks'][str(block)]['raw_values'][member * 5 + 4]
            assert anchor['value'] == expected == prior['native_values'][block]
            for step, state in enumerate(anchor['states']):
                assert torch.equal(state['x'].cpu(), previous['noisy_inputs'][block][step])
                assert torch.equal(state['clean'][:, :, -1].cpu(), previous['clean_value_frames'][block][step])
            state = anchor['states'][0]; x = state['x']; sigma = state['sigma']; fn = anchor['fn']
            assert torch.equal(fn(x.clone(), sigma.clone()), state['clean'])
            masked = x.clone(); masked[:, :, CONDITIONED] = 0
            assert not torch.equal(masked[:, :, CONDITIONED], x[:, :, CONDITIONED])
            assert torch.equal(fn(masked, sigma), state['clean'])
            shifted = []
            for sign in [-1, 1]:
                z = x.clone(); z[:, :, -1] += sign * float(sigma[0]) / 112.
                shifted.append(self.readout(fn(z, sigma)))
            y, baseline = self.replay(template, future, seeds[block], x)
            assert torch.equal(y, anchor['states'][-1]['clean'])
            masked_y, _ = self.replay(template, future, seeds[block], masked)
            assert torch.equal(y, masked_y)
            record = dict(anchor_block=block, baseline=baseline,
                          mean_shift_minus=shifted[0], mean_shift_plus=shifted[1], modes={})
            features.append({str(grid): summaries(x, grid).cpu() for grid in [1, 2, 4]})
            for mode in MODES:
                values = []
                for replicate in range(6):
                    seed = permutation_seed(item['index'], candidate, member, block, replicate, mode)
                    z, invariant = change(x, mode, seed)
                    _, result = self.replay(template, future, seeds[block], z)
                    values.append(dict(replicate=replicate, permutation_seed=seed, **invariant, **result))
                    max_drift = max(max_drift, invariant['max_summary_drift64'])
                    min_changed = min(min_changed, invariant['changed_fraction'])
                record['modes'][mode] = values
                write(out / 'HEARTBEAT.json', dict(case_id=case_id, stage=mode, anchor=block,
                                                  updated=time.time(), nfe=self.nfe))
            terminal.append(record)
        assert self.nfe - before_nfe == 458, (case_id, self.nfe - before_nfe)
        artifact = out / 'features' / f'{case_id}.pt'; artifact.parent.mkdir(exist_ok=True)
        tmp = artifact.with_suffix('.tmp')
        torch.save(dict(case_id=case_id, initial_summaries=features,
                        original_state_sha256=prior['artifact_sha256']), tmp)
        tmp.replace(artifact)
        return dict(case_id=case_id, index=item['index'], episode=item['episode'], frame=item['frame'],
                    task=item['task'], candidate=candidate, future_member=member, anchor_seeds=seeds,
                    native_values=[a['value'] for a in anchors], original_value_parity=2,
                    native_states_bit_exact=True, controls_passed=True, verified_control_pairs=8,
                    max_summary_drift64=max_drift, min_changed_fraction=min_changed,
                    terminal=terminal, nfe=self.nfe-before_nfe, row_wall_s=time.time()-start,
                    artifact=artifact.name, artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
                    original_state_sha256=prior['artifact_sha256'])


def main():
    p = argparse.ArgumentParser(); p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True); a = p.parse_args()
    spec = json.loads(a.config.read_text()); assets = json.loads(Path(spec['assets']).read_text())
    out = a.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    if (out / 'CONFIG.json').exists(): assert json.loads((out / 'CONFIG.json').read_text()) == spec
    write(out / 'CONFIG.json', spec)
    source = {}; prior = {}
    for file in Path(spec['source_run']).glob('full_part*/seed_values.jsonl'):
        for line in file.read_text().splitlines():
            r = json.loads(line); source[r['index']] = r
    for file in Path(spec['prior_gate1']).glob('full_part*/gate1.jsonl'):
        for line in file.read_text().splitlines():
            r = json.loads(line); prior[r['case_id']] = (r, file.parent / 'states' / r['artifact'])
    ids = spec['smoke_indices'] if spec['smoke'] else spec['indices']
    ids = [i for rank, i in enumerate(ids) if rank % 4 == spec['shard']]
    candidates = [0] if spec['smoke'] else spec['candidates']
    members = [0] if spec['smoke'] else spec['future_members']
    expected = {f'{i:04d}_c{c}_f{f}' for i in ids for c in candidates for f in members}
    path = out / 'gate1_summary.jsonl'; previous = []
    if path.exists():
        raw = path.read_bytes()
        if raw and not raw.endswith(b'\n'):
            raw = raw[:raw.rfind(b'\n')+1]; path.write_bytes(raw)
        previous = [json.loads(x) for x in raw.splitlines()]
    done = {r['case_id'] for r in previous}; assert len(done) == len(previous) and done <= expected
    gate = SummaryStudy(assets)
    bank = torch.load(assets['observation_bank'], map_location='cpu', weights_only=False)
    write(out / 'MODEL_READY.json', dict(pid=os.getpid(), gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), time=time.time()))
    start = time.time()
    with torch.inference_mode():
        for index in ids:
            todo = [(c, f) for c in candidates for f in members if f'{index:04d}_c{c}_f{f}' not in done]
            if not todo: continue
            item = bank[index]; row = source[index]
            artifact = next(Path(spec['source_run']).glob('full_part*/tensors/' + row['artifact']))
            assert hashlib.sha256(artifact.read_bytes()).hexdigest() == row['artifact_sha256']
            payload = torch.load(artifact, map_location='cpu', weights_only=False)
            template = gate.study.action(item, 195)
            assert hashlib.sha256(np.asarray(template['actions']).tobytes()).hexdigest() == row['candidates'][0]['action_sha256']
            for candidate, member in todo:
                old, old_path = prior[f'{index:04d}_c{candidate}_f{member}']
                result = gate.case(item, template, payload, row, candidate, member, out, old, old_path)
                with path.open('a') as stream:
                    stream.write(json.dumps(result, allow_nan=False) + '\n'); stream.flush(); os.fsync(stream.fileno())
                done.add(result['case_id']); elapsed = time.time() - start
                write(out / 'STATE.json', dict(done=len(done), total=len(expected), elapsed_s=elapsed,
                    eta_s=elapsed / max(len(done)-len(previous), 1) * (len(expected)-len(done)),
                    updated=time.time(), gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))
                print('CASE', result['case_id'], len(done), '/', len(expected), round(elapsed, 1), flush=True)
    assert done == expected
    write(out / 'COMPLETE.json', dict(cases=len(done), elapsed_s=time.time()-start,
        config_sha256=hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest(),
        peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9))


if __name__ == '__main__': main()
