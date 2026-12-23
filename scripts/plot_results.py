"""Export compact plots from real training logs (no synthetic metrics)."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser()
    p.add_argument('run')
    args=p.parse_args();run=Path(args.run)
    rows=[json.loads(s) for s in (run/'metrics.jsonl').read_text().splitlines()]
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    for kind,label in [('train','Train (10-step mean)'),('val','Held-out trajectories')]:
        points=[r for r in rows if r['kind']==kind]
        axes[0].plot([r['step'] for r in points],[r['loss_total'] for r in points],label=label)
    axes[0].set(xlabel='Optimizer steps',ylabel='X-VLA action training loss',yscale='log')
    axes[0].legend();axes[0].grid(alpha=.2)
    for name in ['position_loss','rotate6D_loss','gripper_loss']:
        points=[r for r in rows if r['kind']=='val']
        axes[1].plot([r['step'] for r in points],[r[name] for r in points],label=name)
    axes[1].set(xlabel='Optimizer steps',ylabel='Held-out loss components',yscale='log')
    axes[1].legend();axes[1].grid(alpha=.2)
    fig.savefig(run/'learning_curves.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':main()
