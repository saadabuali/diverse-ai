#!/usr/bin/env python3
"""Copy one historical snapshot into local-runs/ and invoke its entry point.

No historical records are overwritten. Example:
python scripts/rerun.py 12 -- --task factorial --seeds 401 --models dense_matched,fused_orthinit --decoders stream --out smoke.csv --ms 100
"""
import argparse, shutil, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ENTRIES=['floating_phase_experiment.py','fpn_v02_experiment.py','fpn_v03_experiment.py','fpn_v04_experiment.py','fpn_v05_experiment.py','fpn_v06_experiment.py','rsn_v07_experiment.py','scn_v08_experiment.py','scn_v09_experiment.py','scn_v10_experiment.py','experiment.py','experiment.py','experiment13.py','experiment14.py','experiment15.py','experiment16.py']

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('experiment',type=int,choices=range(1,17));p.add_argument('args',nargs=argparse.REMAINDER);a=p.parse_args()
    name=f'exp{a.experiment:03}';stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');dest=ROOT/'local-runs'/f'{name}-{stamp}'
    shutil.copytree(ROOT/'experiments'/name,dest,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    args=a.args[1:] if a.args[:1]==['--'] else a.args
    print(f'Working copy: {dest}',flush=True)
    return subprocess.run([sys.executable,ENTRIES[a.experiment-1],*args],cwd=dest,check=False).returncode
if __name__=='__main__':sys.exit(main())
