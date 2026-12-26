"""Recompute metrics from fieldbook probes, on any computer, using only Python 3."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median
import sys


def between(a, b, div):
    return None if a is None or b is None else (b-a)/div


def summarize(path):
    r = json.loads(path.read_bytes())
    marks = r['marks']
    if r['rc'] or len(marks)!=26 or [m[0] for m in marks[:2]]!=['main', 'ready']:
        raise ValueError(f'bad capture {path}')
    if not all(m[0].startswith('token_') for m in marks[2:]) or not all(
            a[1]<b[1] and a[2]<=b[2] for a,b in zip(marks, marks[1:])):
        raise ValueError(f'bad clock, callback or counters {path}')
    ready, first, last = marks[1], marks[2], marks[-1]
    for name,begin,end in [('init',r['launch'],ready[1]),('prefill',ready[1],first[1]),
                           ('decode',first[1],last[1])]:
        samples = [x for x in r['samples'] if begin<=x['ns']<end]
        if r['mode']=='sample' and len(samples)<2:
            raise ValueError(f'too few samples in {name}')
        elapsed=(end-begin)/1e6
        cpu={'init':None,'prefill':first[2]-ready[2],'decode':last[2]-first[2]}[name]
        row=dict(run=path.stem, engine=r['engine'], phase=name, wall_ms=elapsed,
                 ms_per_gap=elapsed/23 if name=='decode' else None,
                 cpu_cores=cpu/elapsed if cpu is not None else None,
                 n=len(samples),sample_span_ms=None, tick_cpu=None, sample_peak_mib=None,
                 dminor=None, dmajor=None, disk_read_mib=None, core0_pct=None, core1_pct=None,
                 scan_median_ms=None)
        if samples:
            a,b=samples[0],samples[-1]
            span=(b['ns']-a['ns'])/1e6
            row.update(sample_span_ms=span,tick_cpu=(b['ticks']-a['ticks'])*1000/span/r['clk_tck'],
                       sample_peak_mib=max(x['rss_kib'] for x in samples)/1024,
                       dminor=b['minflt']-a['minflt'],dmajor=b['majflt']-a['majflt'],
                       disk_read_mib=between(a['sectors'],b['sectors'],2048),
                       scan_median_ms=median(x['span_ns'] for x in samples)/1e6)
            loads = [x['npu'] for x in samples if x['npu'] is not None]
            if loads:
                row.update(core0_pct=mean(x[0] for x in loads),core1_pct=mean(x[1] for x in loads))
        yield {k:round(v,4) if isinstance(v,float) else v for k,v in row.items()}


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('captures',nargs='+',type=Path)
    ap.add_argument('--out',type=Path, help='write to a new CSV, default stdout')
    args=ap.parse_args()
    rows=[item for path in args.captures for item in summarize(path)]
    f=args.out.open('x',encoding='utf8',newline='') if args.out else sys.stdout
    try:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if args.out:
            f.close()
