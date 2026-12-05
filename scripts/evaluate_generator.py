"""Evaluate frozen checkpoints on the held-out test splits (Part 4).

Run after data generation and (optionally) train_part4_ablation. Evaluation uses
fresh noise, independent OU reference draws and depth 5 for every signature
metric. Existing Part 3 validation code/checkpoint selection remains unchanged.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from sigwgan_ou.baselines.ar1 import AR1Baseline
from sigwgan_ou.data import load_split, load_meta, OU_CONFIGS, simulate_ou
from sigwgan_ou.data.io import tensor_sha256
from sigwgan_ou.data.stats import marginal_mean, marginal_variance, empirical_acf
from sigwgan_ou.training import load_generator
from sigwgan_ou.training.metrics import correlation_matrix, path_summary
from sigwgan_ou.evaluation.metrics import TestReference, DISTANCES, numeric_summary, add_floor_ratios

SOURCE_COMMIT = 'baa5efd3d5bbbe3801b7c05801cfed70bd0573c9'


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def plot_payload(x, bins):
    x = x.double().squeeze(-1)
    out = {'paths': x[:40].numpy(), 'mean': marginal_mean(x).numpy(),
           'variance': marginal_variance(x).numpy(), 'acf': empirical_acf(x).numpy(),
           'correlation': correlation_matrix(x).numpy()}
    for n in (0,25,50):
        density, _ = np.histogram(x[:,n].numpy(), bins=bins, density=True)
        out[f'hist_{n}'] = density
    return out


def aggregate_rows(records):
    """Average sampling repetitions within training seed before seed-level SD."""
    groups = sorted({(r['config'],r['model']) for r in records})
    output = []
    for config, model in groups:
        rows = [r for r in records if r['config']==config and r['model']==model]
        seeds = sorted({r['train_seed'] for r in rows})
        seed_means = []
        for seed in seeds:
            selected = [r for r in rows if r['train_seed']==seed]
            stats = numeric_summary([{k:v for k,v in r.items() if k not in
                                      ('train_seed','sample_repeat','sample_seed','checkpoint_step')}
                                     for r in selected])
            seed_means.append({k:v['mean'] for k,v in stats.items()})
        summary = numeric_summary(seed_means)
        for metric, values in summary.items():
            output.append({'config':config,'model':model,'metric':metric,
                           'n_training_seeds':len(seeds) if model in ('tuned','default_loss') else 0,
                           'n_sampling_repeats':len(rows)//len(seeds),
                           'spread_unit':'training seed means' if model in ('tuned','default_loss') else 'sampling repeats',
                           **values})
        # Reference models have no training-seed axis; show their sampling SD.
        if model not in ('tuned','default_loss'):
            output = [r for r in output if (r['config'],r['model'])!=(config,model)]
            for metric, values in numeric_summary([{k:v for k,v in r.items() if k not in
                    ('train_seed','sample_repeat','sample_seed','checkpoint_step')} for r in rows]).items():
                output.append({'config':config,'model':model,'metric':metric,'n_training_seeds':0,
                               'n_sampling_repeats':len(rows),'spread_unit':'sampling repeats',**values})
    return output


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default='results/part4')
    p.add_argument('--configs',nargs='+',choices=['main','slow'],default=['main','slow'])
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--n-samples',type=int,default=10000)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--floor-repeats',type=int,default=5)
    p.add_argument('--calibration-repeats',type=int,default=100)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--include-ablation',action='store_true',help='require the six default-loss checkpoints')
    a=p.parse_args(argv)
    if min(a.n_samples,a.repeats,a.floor_repeats,a.calibration_repeats,a.threads)<1:
        p.error('sample counts, repetitions and threads must be positive')
    torch.set_num_threads(a.threads)
    out=Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'{out} is not empty; use a fresh output directory')
    # Freeze and hash all model inputs before inspecting any test tensor.
    checkpoints=[]
    for config in a.configs:
        for model in (['tuned','default_loss'] if a.include_ablation else ['tuned']):
            root=Path('models/part3') if model=='tuned' else Path('models/part4/default_loss')
            for seed in a.seeds:
                path=root/config/f'seed{seed}'/'best.pt'
                ckpt=torch.load(path,map_location='cpu',weights_only=True)
                cfg=ckpt['train_config']
                if cfg['data_config']!=config or cfg['seed']!=seed:
                    raise ValueError(f'{path}: metadata mismatch')
                hist=json.loads((path.parent/'history.json').read_text())['summary']
                for split in ('train','val'):
                    if tensor_sha256(load_split(config,split)) != hist['data_sha256'][split]:
                        raise ValueError(f'{path}: {split} checksum mismatch')
                checkpoints.append({'config':config,'model':model,'seed':seed,'path':str(path),
                                    'sha256':sha_file(path),'step':ckpt['step'],
                                    'training_device':hist['device_name'],
                                    'training_time_s':hist['train_time_s'],
                                    'training_config':cfg})
    out.mkdir(parents=True,exist_ok=True)
    protocol={'source_commit':SOURCE_COMMIT,'n_samples':a.n_samples,'sampling_repeats':a.repeats,
              'floor_repeats':a.floor_repeats,'calibration_repeats':a.calibration_repeats,
              'test_size':2000,'depth':5,'signature_value_scale':1.0,
              'signature_metrics':{'sigw1_d5_raw_full':{'normalise':False,'dyadic_levels':0},
                                  'sigw1_d5_factorial_dyadic3':{'normalise':True,'dyadic_levels':3}},
              'selection':'existing validation-selected best.pt; no test-based reselection',
              'sampling_seed_rule':'600000 + config_index*100000 + 1000*training_seed + repeat',
              'floor_seed_rule':'400000 + config_index*100000 + repeat',
              'oracle_seed_rule':'800000 + config_index*100000 + repeat',
              'ar1_seed_rule':'1000000 + config_index*100000 + repeat',
              'calibration_seed_rule':'1200000 + config_index*100000 + repeat',
              'include_ablation':a.include_ablation,'checkpoints':checkpoints,
              'environment':{'python':platform.python_version(),'torch':str(torch.__version__),
                             'device':'cpu','threads':a.threads,'platform':platform.platform()},
              'uncertainty':'seed SD is descriptive, not a confidence interval; sampling repeats are nested',
              'floor_definition':'mean distance of independent exact OU batches to the same test reference; matched sample sizes'}
    write_json(out/'protocol.json',protocol)
    records=[];floors_all={};calibration={};test_checks={}
    for config in a.configs:
        ci=['main','slow'].index(config);offset=100000*ci
        meta=load_meta(config);params=OU_CONFIGS[config];dt=meta['grid']['dt'];T=meta['grid']['T']
        test=load_split(config,'test');train=load_split(config,'train')
        if len(test)!=2000 or tensor_sha256(test)!=meta['splits']['test']['sha256']:
            raise ValueError(f'{config}: test specification/checksum mismatch')
        print(f'EVALUATE {config}: fixed depth 5; {len(test)} test paths',flush=True)
        reference=TestReference(test,params,dt=dt)
        test_checks[config]={'sha256':tensor_sha256(test),'meta':meta,
                             'summary':path_summary(test,dt)}
        floor_rows=[]
        for rep in range(a.floor_repeats):
            seed=400000+offset+rep
            real=simulate_ou(a.n_samples,params,T=T,dt=dt,seed=seed)
            vals=reference.measure(real)
            floor_rows.append({'repeat':rep,'seed':seed,**{k:vals[k] for k in DISTANCES}})
        floor_stats=numeric_summary([{k:r[k] for k in DISTANCES} for r in floor_rows])
        floors={k:v['mean'] for k,v in floor_stats.items()}
        floors_all[config]={'draws':floor_rows,'summary':floor_stats}
        base=AR1Baseline(T=T,dt=dt).fit(train)
        write_json(out/f'{config}_ar1_fit.json',base.fit_result.to_dict())
        bins=np.linspace(-4.5*params.stationary_std,4.5*params.stationary_std,61)
        payload={'times':np.arange(test.shape[1])*dt,'bins':bins}
        for k,v in plot_payload(test,bins).items():payload['test_'+k]=v
        config_ckpts=[c for c in checkpoints if c['config']==config]
        jobs=[(c['model'],c['seed'],c) for c in config_ckpts]+[('ar1',-1,None),('exact_ou',-1,None)]
        for model,train_seed,cp in jobs:
            generator=None
            if cp:
                generator,_=load_generator(cp['path'],'cpu')
            for rep in range(a.repeats):
                seed=(600000+offset+1000*train_seed+rep if cp else
                      (1000000 if model=='ar1' else 800000)+offset+rep)
                t0=time.perf_counter()
                if generator is not None:
                    fake=generator.sample(a.n_samples,seed=seed,chunk_size=1000)
                elif model=='ar1':fake=base.sample(a.n_samples,seed=seed)
                else:fake=simulate_ou(a.n_samples,params,T=T,dt=dt,seed=seed)
                elapsed=time.perf_counter()-t0
                vals=add_floor_ratios(reference.measure(fake),floors)
                rec={'config':config,'model':model,'train_seed':train_seed,'sample_repeat':rep,
                     'sample_seed':seed,'checkpoint_step':cp['step'] if cp else None,
                     'n_samples':len(fake),'sampling_seconds':elapsed,**vals}
                records.append(rec)
                print(f"  {model} seed={train_seed} repeat={rep}: W1={vals['marginal_w1_ratio']:.2f}x corr={vals['corr_mae_ratio']:.2f}x theta={vals['ar1_theta']}",flush=True)
                if rep==0 and (not cp or train_seed==0):
                    for k,v in plot_payload(fake,bins).items():payload[model+'_'+k]=v
        np.savez_compressed(out/f'{config}_plot_data.npz',**payload)
        cal=[]
        for rep in range(a.calibration_repeats):
            x=simulate_ou(a.n_samples,params,T=T,dt=dt,seed=1200000+offset+rep)
            s=path_summary(x,dt)
            cal.append({k:s[k] for k in ('ar1_theta','ar1_mu','ar1_sigma','var_t0')})
        calibration[config]={'n_paths':a.n_samples,'repetitions':a.calibration_repeats,
                             'summary':numeric_summary(cal)}
        write_json(out/'records.json',records)
        write_csv(out/'records.csv',records)
    write_json(out/'noise_floors.json',floors_all)
    write_json(out/'calibration.json',calibration)
    write_json(out/'test_reference.json',test_checks)
    write_json(out/'summary.json',aggregate_rows(records))
    write_csv(out/'summary.csv',aggregate_rows(records))
    # Completion marker only after every requested configuration is finished.
    write_json(out/'complete.json',{'protocol_sha256':sha_file(out/'protocol.json'),
                                   'n_records':len(records),'checkpoints':len(checkpoints)})
    return 0

if __name__=='__main__':
    raise SystemExit(main())
