#!/usr/bin/env python3
"""Full TEST metrics, geometry targets and provenance-labelled prior comparisons."""
import csv,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline.unified import ema_rate
ROOT=Path(__file__).resolve().parents[1];root=Path(sys.argv[1]);rows=[]
for scene in ['transverse','sigmoid2']:
 q=json.loads((root/scene/'evaluation/iteration_30000_clean_plus/summary.json').read_text())
 r=json.loads((root/scene/'runtime.json').read_text());protocol=json.loads((root/scene/'protocol.json').read_text())
 assert not q['partial'] and q['frames']==q['total_TEST'] and r['fine_updates']==r['ema_updates']==30000
 assert r['total_updates']==30100 and r['geometry_backbone']==2000 and r['appearance_nodes']==2000 and r['harmonic_controllers']==150
 assert r['importance_nodes_added']==0 and r['EMA_rate']==ema_rate(r['gamma_auto']) and not r['anchor_overwrite']
 assert json.loads((root/(scene+'_cold.json')).read_text())['pass_']
 row=dict(scene=scene,**q['metrics'],FPS=q['FPS'],CUDA_FPS=q['CUDA_FPS'],peak_VRAM_MiB=q['peak_VRAM_MiB'],inference_peak_VRAM_MiB=q['inference_peak_VRAM_MiB'],training_wall_seconds=q['training_wall_seconds'],gamma_auto=q['gamma_auto'],depth_modality=q['depth_modality'])
 # Present the requested common columns, while retaining explicit prior labels.
 if scene=='sigmoid2':
  row['Depth_MSE_raw']=row['Prior_Depth_MSE_raw'];row['Fold_Depth_RMSE']=row['Prior_Fold_Depth_RMSE']
 row['TRAIN_TEST_PSNR_gap']=row['TRAIN_PSNR']-row['TEST_PSNR'];rows.append(row)
keys=['scene','TRAIN_PSNR','TEST_PSNR','TRAIN_TEST_PSNR_gap','Fold_RGB_PSNR','SSIM','LPIPS_A','LPIPS_V','Depth_MSE_raw','Depth_MSE_normalized','Fold_Depth_RMSE','Fold_Depth_RMSE_normalized','CH','CH_pred_to_GT','CH_GT_to_pred','HD95','HD95_pred_to_GT','HD95_GT_to_pred','FPS','CUDA_FPS','peak_VRAM_MiB','inference_peak_VRAM_MiB','training_wall_seconds','gamma_auto','depth_modality']
with (root/'results.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
geom_targets={'CH':.068,'CH_pred_to_GT':.014,'CH_GT_to_pred':.044,'HD95':.55,'HD95_pred_to_GT':.23,'Depth_MSE_raw':.025};trans=rows[0]
checks={k:dict(value=trans[k],target=v,operator='<=',passed=trans[k]<=v) for k,v in geom_targets.items()}

comparisons=[]
for label,folder in [('clean_unified','sc16_v6_clean_unified'),('v6.4 J8','sc16_v6_4'),('v6.7','sc16_v6_7'),('v6.8','sc16_v6_8'),('v6.9','sc16_v6_9'),('v6.10','sc16_v6_10_final'),('v6.11','sc16_v6_11')]:
 path=ROOT.parent/'experiments'/folder/'run_01/results.json'
 if not path.exists():path=ROOT/'docs/reports'/folder/'results.json'
 if path.exists():
  for r in json.loads(path.read_text())['rows']:comparisons.append(dict(version=label,source=str(path),provenance='measured historical full-run report',**r))
comparisons += [dict(version='v5_refine (task reference)',scene='transverse',provenance='user-provided historical values; original checkpoint unavailable',TEST_PSNR=34.1865,Fold_RGB_PSNR=29.2617,CH=.069200,HD95=.595228,HD95_pred_to_GT=.223943,FPS=107.32,peak_VRAM_MiB=990),
 dict(version='v5 (task reference)',scene='sigmoid2',provenance='user-provided historical values; original checkpoint unavailable',TEST_PSNR=29.2156,Fold_RGB_PSNR=30.5736,LPIPS_A=.347440,FPS=67.12,peak_VRAM_MiB=1757),
 dict(version='v6.2 (task reference)',scene='transverse',provenance='user-provided historical values; original checkpoint unavailable',TEST_PSNR=34.2926,CH=.070231,CH_pred_to_GT=.013801,HD95_pred_to_GT=.225096,Depth_MSE_raw=.024816,Depth_MSE_normalized=.000313),
 dict(version='v6.2 (task reference)',scene='sigmoid2',provenance='user-provided historical values; original checkpoint unavailable',TEST_PSNR=29.2173)]
(root/'comparison_sources.json').write_text(json.dumps(comparisons,indent=2)+'\n')
lines=['# SC16_v6_clean_plus — fresh seed0','', '100 completed coarse Adam updates +30000 fine updates. Miniconda, two GPUs, one gamma-controlled protocol. All final metrics use full TEST; TRAIN PSNR uses all TRAIN.','', '| Metric | transverse | sigmoid2 |','|---|---:|---:|']
for k in keys[1:]:lines.append('| '+k+' | '+' | '.join(str(r.get(k,'N/A')) for r in rows)+' |')
lines+=['','C3VD raw/fold depth columns measure an estimated prior; geometry CH/HD95 are unavailable there. Physical mm conversion is not verified. FPS and CUDA_FPS measure render only; peak_VRAM_MiB is training PyTorch peak allocation.','', '## Requested transverse geometry targets','', '| Metric | Measured | Target | Pass |','|---|---:|---:|---|']
for k,q in checks.items():lines.append(f"| {k} | {q['value']:.6f} | <= {q['target']} | {q['passed']} |")
lines+=['','## TEST / Fold RGB change against clean_unified','', '| Scene | Metric | Baseline | Current | Improved |','|---|---|---:|---:|---|']
rgb_checks=[]
for row in rows:
 old=next(r for r in comparisons if r['scene']==row['scene'] and r['version']=='clean_unified')
 for metric in ('TEST_PSNR','Fold_RGB_PSNR'):
  lines.append(f"| {row['scene']} | {metric} | {old[metric]:.6f} | {row[metric]:.6f} | {row[metric]>old[metric]} |")
  rgb_checks.append(dict(scene=row['scene'],metric=metric,baseline=old[metric],value=row[metric],delta=row[metric]-old[metric],improved=row[metric]>old[metric]))
lines+=['','## Historical comparisons','', '| Scene | Version | Metric | Prior | Clean plus | Delta | Provenance |','|---|---|---|---:|---:|---:|---|']
comparison_keys=[key for key in keys[1:] if key not in ('gamma_auto','depth_modality')]
for row in rows:
 for old in comparisons:
  if row['scene']!=old['scene']:continue
  for k in comparison_keys:
   if isinstance(row.get(k),(int,float)) and isinstance(old.get(k),(int,float)):
    lines.append(f"| {row['scene']} | {old['version']} | {k} | {old[k]:.6f} | {row[k]:.6f} | {row[k]-old[k]:+.6f} | {old['provenance']} |")
lines+=['','## Source and schedule audit','',(ROOT/'docs/v6_clean_plus_audit.md').read_text()]
(root/'REPORT_SC16_V6_CLEAN_PLUS.md').write_text('\n'.join(lines)+'\n')
(root/'results.json').write_text(json.dumps(dict(rows=rows,geometry_targets=checks,rgb_improvement_checks=rgb_checks),indent=2)+'\n')
print(root/'REPORT_SC16_V6_CLEAN_PLUS.md')
