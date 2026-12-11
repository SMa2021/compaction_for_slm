"""Refresh dev49 plots as checkpoint evaluations complete; no GPU inference."""
import argparse
import csv
import json
from pathlib import Path


def run(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    root = Path(root)
    manifest = json.loads((root/'manifest.json').read_text())
    result = json.loads((root/'results.json').read_text())
    baseline = json.loads((Path(manifest['baseline'])/'results.json').read_text())['summaries']['all']
    def point(method, n, s):
        return {'method': method, 'training_sources': n, 'reduction_pct': 100*s['aggregate_evidence_reduction'],
                'ppl': s['final_answer_ppl'], 'f1': s['f1'], 'mean_evidence_tokens': s['mean_evidence_tokens'],
                'memory_failures': s['memory_failures']}
    points = [point(p['method'], p['training_sources'], p['summary']) for p in result['points']]
    fixed = [point(c, 0, baseline[c]) for c in ('full_context', 'rag2048', 'rag1536', 'rag1024', 'rag512')]
    untrained = point('untrained', 0, baseline['base_memory_rag512'])
    data = {'panel': 'New passage-disjoint development49 (46 two-hop, 3 three-hop)', 'points': points,
        'retrieval_baselines': fixed, 'untrained': untrained, 'data_sha256': manifest['data_sha256'],
        'completed_checkpoints': len(points), 'planned_checkpoints': len(manifest['methods']),
        'definition': 'Evidence reduction includes actual memory plus R512 tokens; PPL is canonical final-answer NLL exponentiated after equal-question averaging.',
        'caution': 'Development data; no four-hop cases. Checkpoints follow the actual continued branches, with judge rule/NLL weighting changes after 500.'}
    (root/'frontier-data.json').write_text(json.dumps(data, indent=2)+'\n')
    with (root/'frontier-data.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(points[0])); w.writeheader(); w.writerows(points+fixed+[untrained])
    colors = {'qwen': '#0072B2', 'gpt': '#D55E00', 'nll': '#009E73'}
    names = {'qwen': 'Qwen judge', 'gpt': 'GPT judge', 'nll': 'NLL feedback'}
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), sharex=True)
    for ax, metric in zip(axes, ('ppl', 'f1')):
        ax.plot([p['reduction_pct'] for p in fixed], [p[metric] for p in fixed], color='#555555', marker='o', ms=4, lw=1.2)
        for p, name in zip(fixed, ('Full', 'R2048', 'R1536', 'R1024', 'R512')):
            ax.annotate(name, (p['reduction_pct'], p[metric]), textcoords='offset points', xytext=(5, -14), fontsize=8, color='#444444')
        ax.scatter(untrained['reduction_pct'], untrained[metric], marker='^', color='#8B5CA6', s=40)
        ax.annotate('Untrained + R512', (untrained['reduction_pct'], untrained[metric]), xytext=(-12, 15),
                    textcoords='offset points', fontsize=8, ha='right', color='#8B5CA6')
        for arm in colors:
            ps = sorted([p for p in points if p['method'] == arm], key=lambda p: p['training_sources'])
            if not ps: continue
            ax.plot([p['reduction_pct'] for p in ps], [p[metric] for p in ps], color=colors[arm], marker='D', ms=5, lw=1.7)
            for p in ps:
                if p['training_sources'] not in (ps[0]['training_sources'], ps[-1]['training_sources'], 750): continue
                off = (7, 8) if arm == 'qwen' else (7, -15) if arm == 'gpt' else (-29, 11)
                ax.annotate(str(p['training_sources']), (p['reduction_pct'], p[metric]), textcoords='offset points', xytext=off,
                            fontsize=8, color=colors[arm], arrowprops={'arrowstyle': '-', 'lw': .4, 'color': colors[arm]})
        ax.set_title('Reduction vs. '+metric.upper())
        ax.set_ylabel('Final-answer PPL (lower is better)' if metric == 'ppl' else 'Answer F1 (higher is better)')
        ax.set_xlabel('Evidence reduction (%) — memory + retrieval vs. original source')
        ax.grid(alpha=.18); ax.spines[['top', 'right']].set_visible(False); ax.margins(x=.12, y=.16)
    fig.suptitle(f"LoRA trajectories on new dev49 · {len(points)}/{len(manifest['methods'])} checkpoints complete", fontsize=15, y=.99)
    handles = [Line2D([0], [0], color=colors[a], marker='D', label=names[a]) for a in colors]
    handles += [Line2D([0], [0], color='#555555', marker='o', label='Retrieval / full context'),
                Line2D([0], [0], color='#8B5CA6', marker='^', linestyle='', label='Untrained summary')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .94), ncol=5, frameon=False, fontsize=9)
    fig.text(.5, .035, 'Labels = training sources; lines connect checkpoints in training order. Same frozen reader and R512 passages across all writers.\n'
        '46 two-hop + 3 three-hop cases; no four-hop cases. Failed memories retain fallback scores. Reduction excludes writer-generation overhead.',
        ha='center', fontsize=8.5, color='#444444')
    fig.tight_layout(rect=(0, .095, 1, .86), w_pad=3)
    for ext in ('png', 'svg', 'pdf'): fig.savefig(root/('lora-frontier.'+ext), dpi=185, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, required=True); run(p.parse_args().root)
