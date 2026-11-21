#!/usr/bin/env python3
"""Two-GPU fresh training, exact cold reload, full TEST metrics, render, report."""
import argparse,concurrent.futures,hashlib,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--datasets',type=Path,default=ROOT.parent.parent/'colongraph_experiments/datasets');a=p.parse_args()
if not (Path(sys.prefix)/'conda-meta').is_dir():raise RuntimeError('Miniconda required')
import torch
if torch.cuda.device_count()<2:raise RuntimeError('Two GPUs required')
evidence=json.loads((ROOT/'docs/verification.json').read_text())
assert evidence['unit_tests_pass'] and all(x['cold_exact'] and x['metric_export'] for x in evidence['smoke'].values())
manifest=json.loads((ROOT/'SOURCE_MANIFEST.json').read_text())
for name,h in manifest['files'].items():
 if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=h:raise RuntimeError('Source manifest mismatch:'+name)
out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
def write(path,q):
 temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(q,indent=2)+'\n');temp.replace(path)
write(out/'source_lock.json',manifest)
write(out/'environment.json',dict(executable=sys.executable,prefix=sys.prefix,CONDA_PREFIX=os.environ.get('CONDA_PREFIX'),torch=torch.__version__,cuda=torch.version.cuda,GPUs=[torch.cuda.get_device_name(i) for i in range(2)]))
write(out/'pipeline_status.json',dict(state='RUNNING',protocol='SC16_v6_clean_plus'))
(out/'SOURCE_AUDIT.md').write_text((ROOT/'docs/v6_clean_plus_audit.md').read_text())
def job(scene,gpu,data):
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu);run=out/scene
 commands=[('train',['train.py','-s',str(data),'-m',str(run),'--seed','0']),
 ('cold',['scripts/preflight_sc16.py','--cold-only','--run-dir',str(run),'--dataset',str(data),'--iteration','30000','--output',str(out/(scene+'_cold.json'))]),
 ('metrics',['metrics.py','-s',str(data),'-m',str(run)]+(['--geometry'] if scene=='transverse' else [])),
 ('render',['render.py','-s',str(data),'-m',str(run),'--skip_video'])]
 for label,args in commands:
  write(out/(scene+'_pipeline.json'),dict(state='RUNNING',stage=label,gpu=gpu,started_unix=time.time()))
  with (out/(scene+'_'+label+'.log')).open('w') as f:code=subprocess.run([sys.executable,'-B','-u']+args,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
  if code:
   write(out/(scene+'_pipeline.json'),dict(state='FAILED',stage=label,returncode=code,gpu=gpu));return False
 write(out/(scene+'_pipeline.json'),dict(state='COMPLETE',gpu=gpu));return True
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
 jobs=[pool.submit(job,'transverse',0,a.datasets/'DynamicColon/data_transverse'),pool.submit(job,'sigmoid2',1,a.datasets/'coloncrafter/c1_sigmoid2_t4_v4')]
 results=[f.result() for f in jobs]
if all(results):results.append(subprocess.run([sys.executable,'-B','scripts/report_clean_plus.py',str(out)],cwd=ROOT).returncode==0)
write(out/'pipeline_status.json',dict(state='COMPLETE' if all(results) else 'FAILED',results=results))
raise SystemExit(0 if all(results) else 1)
