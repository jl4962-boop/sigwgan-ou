"""Measure CPU sampling cost under a common protocol; no test data are used."""
import argparse
import json
import platform
import statistics
import time
from pathlib import Path
import torch
from sigwgan_ou.training import load_generator
from sigwgan_ou.baselines.ar1 import AR1Baseline
from sigwgan_ou.data import load_split, OU_CONFIGS, simulate_ou


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',default='results/part4/sampling_benchmark.json')
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args(argv);torch.set_num_threads(a.threads)
    protocol={'device':'cpu','threads':a.threads,'torch':str(torch.__version__),
              'python':platform.python_version(),'n_paths':2000,'warmups':2,'repetitions':7,
              'scope':'includes noise generation and tensor allocation; excludes checkpoint loading and evaluation'}
    rows=[]
    for config in ('main','slow'):
        jobs=[]
        for seed in range(3):
            model,_=load_generator(f'models/part3/{config}/seed{seed}/best.pt')
            jobs.append(('tuned',seed,model.sample))
        base=AR1Baseline().fit(load_split(config,'train'))
        jobs.append(('ar1',None,base.sample))
        jobs.append(('exact_ou',None,lambda n,seed:simulate_ou(n,OU_CONFIGS[config],seed=seed)))
        for name,seed,sample in jobs:
            for j in range(2):sample(2000,seed=2000000+j)
            durations=[]
            for j in range(7):
                start=time.perf_counter();sample(2000,seed=2100000+j);durations.append(time.perf_counter()-start)
            rows.append({'config':config,'model':name,'train_seed':seed,
                         'seconds':durations,'median_seconds':statistics.median(durations),
                         'mean_seconds':statistics.mean(durations),'std_seconds':statistics.stdev(durations)})
    path=Path(a.out);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps({'protocol':protocol,'runs':rows},indent=2)+'\n')
    return 0

if __name__=='__main__':raise SystemExit(main())
