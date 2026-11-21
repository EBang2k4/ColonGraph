#!/usr/bin/env python3
"""Apply the same v5 evaluator to a v4 checkpoint using its own native loader."""
import argparse,importlib.util,sys
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--source-root',type=Path,required=True)
p.add_argument('-s','--source_path',type=Path,required=True)
p.add_argument('-m','--model_path',type=Path,required=True)
p.add_argument('--iteration',type=int,default=30000)
p.add_argument('--max_frames',type=int)
p.add_argument('--geometry',action='store_true')
p.add_argument('--tag',default='v5_comparison')
args=p.parse_args()
evaluator=Path(__file__).resolve().parents[1]/'baseline/evaluation.py'
sys.path.insert(0,str(args.source_root.resolve()))
spec=importlib.util.spec_from_file_location('unified_evaluator',evaluator)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.evaluate(args)
