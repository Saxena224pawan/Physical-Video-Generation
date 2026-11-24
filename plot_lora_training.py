"""Render an easy-to-read loss curve from a Wan LoRA metrics JSONL file."""
import argparse, json
from pathlib import Path

def main():
    p = argparse.ArgumentParser(); p.add_argument('metrics', type=Path); p.add_argument('output', type=Path); a = p.parse_args()
    rows = [json.loads(x) for x in a.metrics.read_text().splitlines() if x.strip()]
    import matplotlib.pyplot as plt
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.plot([r['step'] for r in rows], [r['loss'] for r in rows], color='#1769aa', alpha=.35, label='per-step loss')
    window = min(20, len(rows)); smooth = [sum(r['loss'] for r in rows[max(0,i-window+1):i+1])/min(i+1,window) for i in range(len(rows))]
    plt.plot([r['step'] for r in rows], smooth, color='#e65100', lw=2.5, label=f'{window}-step mean')
    plt.xlabel('training step'); plt.ylabel('flow-matching loss'); plt.title('Wan LoRA training progress'); plt.legend(); plt.tight_layout(); a.output.parent.mkdir(parents=True, exist_ok=True); plt.savefig(a.output, dpi=180)
if __name__ == '__main__': main()
