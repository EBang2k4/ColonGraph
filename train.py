#!/usr/bin/env python3
"""Train ColonGraph with the shared continuous optimization protocol."""
import argparse
from pathlib import Path
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('-s','--source_path',type=Path,required=True);p.add_argument('-m','--model_path',type=Path,required=True)
    p.add_argument('--iterations',type=int,default=30000);p.add_argument('--save_iterations',type=int,nargs='*',default=[1000,30000])
    p.add_argument('--seed',type=int,default=0)
    p.set_defaults(smoke=False)
    args=p.parse_args();assert args.iterations==30000
    from baseline.training import train
    train(args)
