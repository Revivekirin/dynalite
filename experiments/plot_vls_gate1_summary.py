"""CPU-only, paired-cohort plots of the completed expanded-summary Gate 1."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def load_run(root, filename):
    report = json.loads((root / 'REPORT.json').read_text())
    contract = json.loads((root / 'CONTRACT.json').read_text())
    assert report['complete'] and json.loads((root / 'FULL_COMPLETE.json').read_text())['passed']
    rows = {}
    for part, digest in report['raw_sha256'].items():
        raw = (root / part / filename).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest
        for line in raw.splitlines():
            row = json.loads(line)
            assert row['case_id'] not in rows
            rows[row['case_id']] = row
    assert len(rows) == 360 and len({r['index'] for r in rows.values()}) == 60
    return report, contract, rows


def observation_bounds(rows, mode, report):
    byobs = defaultdict(list)
    for row in rows.values():
        for group in row['terminal']:
            values = [group['baseline']] + group['modes'][mode]
            assert all(v['value'] == v['preclip'] for v in values)
            scores = [v['value'] for v in values]
            byobs[row['index']].append((max(scores) - min(scores)) / 2)
    result = np.array([max(v) for _, v in sorted(byobs.items())])
    target = report['primary'][mode]['value']
    assert np.median(result) == target['median_observation_max']
    assert np.quantile(result, .95) == target['p95_observation_max']
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--font', type=Path, required=True)
    a = p.parse_args()
    report, contract, rows = load_run(a.run, 'gate1_summary.jsonl')
    old_report, old_contract, old_rows = load_run(Path(contract['prior_gate1']), 'gate1.jsonl')
    assert old_contract['source_run'] == contract['source_run']
    assert old_report['raw_sha256'] == contract['prior_gate1_raw_sha256']
    assert rows.keys() == old_rows.keys()
    for case, row in rows.items():
        old = old_rows[case]
        for key in ['index', 'episode', 'frame', 'task', 'candidate', 'future_member']:
            assert row[key] == old[key]
        assert row['native_values'] == old['native_values'][:2]
        assert [g['baseline']['value'] for g in row['terminal']] == [g['baseline']['value'] for g in old['terminal']]
    bounds = {mode: observation_bounds(rows, mode, report) for mode in contract['modes']}
    old_bounds = observation_bounds(old_rows, 'joint', old_report)
    selected = [old_bounds, bounds['joint_grid2'], bounds['joint_grid4']]
    labels = ['평균 하나', '위치·채널·보조 요약\n큰 구역 (2×2)', '위치·채널·보조 요약\n작은 구역 (4×4)']
    colors = ['#87939d', '#4c8daa', '#317c73']
    eps = contract['epsilon']

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont(str(a.font))
    bold = a.font.with_name('NotoSansKR-Bold.ttf')
    if bold.exists(): font_manager.fontManager.addfont(str(bold))
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=a.font).get_name(),
        'font.size': 11, 'axes.unicode_minus': False, 'axes.spines.top': False,
        'axes.spines.right': False, 'figure.facecolor': 'white', 'savefig.facecolor': 'white',
        'svg.fonttype': 'path'})
    out = a.run / 'figures'; out.mkdir(exist_ok=True)
    def save(fig, name):
        for suffix in ['png', 'svg']:
            fig.savefig(out / f'{name}.{suffix}', dpi=190, bbox_inches='tight', pad_inches=.18)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.7))
    fig.subplots_adjust(left=.26, right=.97, bottom=.28, top=.80)
    arrays = [v / eps for v in selected]
    boxes = ax.boxplot(arrays, vert=False, positions=[3, 2, 1], widths=.37,
        patch_artist=True, showfliers=False, medianprops={'color': '#203442', 'linewidth': 2})
    rng = np.random.default_rng(61104)
    for y, values, color, box in zip([3, 2, 1], arrays, colors, boxes['boxes']):
        box.set_facecolor(color); box.set_alpha(.20)
        ax.scatter(values, y + rng.uniform(-.12, .12, len(values)), s=17, color=color, alpha=.65)
        ax.text(float(np.median(values)), y + .27, f'중앙값 {np.median(values):.2f}배',
                ha='center', color=color, fontsize=11)
    ax.axvline(1, color='#bd4242', linestyle='--', linewidth=1.7, label='사전 기준 (1배)')
    ax.set_yticks([3, 2, 1], labels)
    ax.set(xlim=(0, 18.5), ylim=(.55, 3.65),
        xlabel='요약만으로 맞출 때 피할 수 없는 오차 (사전 기준 대비)')
    ax.grid(axis='x', color='#e3e7eb'); ax.set_axisbelow(True)
    ax.legend(loc='upper right', frameon=False)
    fig.suptitle('정보를 더 남겨도, 기준을 넘는 차이가 남음',
                 x=.035, ha='left', y=.98, fontsize=19, fontweight='bold')
    fig.text(.035, .14, '각 점: 한 관측 안의 최대 오차 하한 R/2 · 관측 60개 · 사전 기준 0.0001', fontsize=10, color='#52606d')
    fig.text(.035, .085, '같은 관측·후보·미래·원본 경로 사용. 각 방식에서 요약을 보존하는 서로 다른 개입.', fontsize=10, color='#52606d')
    fig.text(.035, .03, '가속기 예측 오차·행동 실패율이 아닌 구조 검사. 방식 간 차이를 정보 추가의 순수 효과로 단정 불가.', fontsize=9.5, color='#52606d')
    save(fig, 'gate1_expanded_summary_comparison')

    fig, ax = plt.subplots(figsize=(10, 5.5))
    fig.subplots_adjust(left=.11, right=.97, bottom=.26, top=.78)
    tolerances = contract['epsilon_sweep']; x = np.arange(len(tolerances)); width = .24
    legend_labels = ['평균 하나', '확장 요약: 큰 구역', '확장 요약: 작은 구역']
    for j, (values, label, color) in enumerate(zip(selected, legend_labels, colors)):
        rates = np.array([np.mean(values > e) * 100 for e in tolerances])
        bars = ax.bar(x + (j - 1) * width, rates, width, color=color, label=label)
        for bar, rate in zip(bars, rates):
            ax.text(bar.get_x() + bar.get_width()/2, rate + 2, f'{rate:.1f}%', ha='center', fontsize=11)
    ax.set_xticks(x, ['0.0001\n사전 기준', '0.0005', '0.001'])
    ax.set(ylim=(0, 115), yticks=[0, 25, 50, 75, 100], xlabel='허용 오차', ylabel='반례가 하나 이상 있는 관측 (%)')
    ax.grid(axis='y', color='#e3e7eb'); ax.set_axisbelow(True)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.17), ncol=3, frameon=False, fontsize=10)
    fig.suptitle('허용 오차에 따라 결론의 범위도 달라짐',
                 x=.035, ha='left', y=.98, fontsize=19, fontweight='bold')
    fig.text(.035, .11, '관측별 최대 R/2가 허용 오차를 넘은 비율. 실제 행동 선택 실패율과는 별개.', fontsize=10, color='#52606d')
    fig.text(.035, .05, '느슨한 기준에서 반례가 적다는 것만으로, 가속기의 정확도나 로봇 성공을 보장하지 않음.', fontsize=10, color='#52606d')
    save(fig, 'gate1_expanded_summary_tolerances')
    data = dict(raw_sha256=report['raw_sha256'], prior_raw_sha256=old_report['raw_sha256'],
        observations=60, cases=360, matched_native_baselines=True, epsilon=eps,
        all_expanded_observation_bounds={m:v.tolist() for m,v in bounds.items()},
        prior_joint_observation_bounds=old_bounds.tolist(), primary=report['primary'],
        figures={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.png')},
        scope='Observed R/2 lower bounds under different summary-preserving interventions, not causal accuracy gains, a fitted accelerator, action error or success rate.')
    (out / 'FIGURE_DATA.json').write_text(json.dumps(data, indent=2) + '\n')
    print(json.dumps({'figures': list(data['figures']), 'matched_cases': len(rows),
                      'medians': [float(np.median(v)) for v in selected]}))


if __name__ == '__main__': main()
