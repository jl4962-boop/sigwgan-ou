"""Numerical contracts and protocol safeguards for the Part 4 evaluator."""
import math
import pytest
import torch
from sigwgan_ou.data import OU_CONFIGS, simulate_ou
from sigwgan_ou.evaluation.metrics import TestReference, signature_means, add_floor_ratios, DISTANCES
from sigwgan_ou.training.objective import SigWObjective
from sigwgan_ou.training.metrics import marginal_w1, correlation_mae
from scripts.evaluate_generator import aggregate_rows


def test_depth_five_streaming_matches_existing_objective():
    real=simulate_ou(18,OU_CONFIGS['main'],seed=31,dtype=torch.float64)
    fake=simulate_ou(23,OU_CONFIGS['main'],seed=32,dtype=torch.float64)
    ref=TestReference(real,OU_CONFIGS['main'],dt=.02,chunk_size=7)
    result=ref.measure(fake)
    for normalise,q,key in [(False,0,'sigw1_d5_raw_full'),(True,3,'sigw1_d5_factorial_dyadic3')]:
        objective=SigWObjective.from_paths(real,depth=5,normalise=normalise,dyadic_levels=q)
        assert result[key]==pytest.approx(objective(fake).item(),abs=1e-12)
    torch.testing.assert_close(signature_means(fake,chunk_size=1),signature_means(fake,chunk_size=100))


def test_same_sample_has_zero_distances_and_zero_floor_is_undefined():
    x=simulate_ou(24,OU_CONFIGS['slow'],seed=55)
    ref=TestReference(x,OU_CONFIGS['slow'],dt=.02)
    metrics=ref.measure(x)
    for k in DISTANCES:assert metrics[k]==pytest.approx(0,abs=1e-12)
    ratios=add_floor_ratios(metrics,{k:0.0 for k in DISTANCES})
    assert all(ratios[k+'_ratio'] is None for k in DISTANCES)


def test_correlation_cannot_detect_scale_error_but_marginal_metric_can():
    x=simulate_ou(80,OU_CONFIGS['main'],seed=20).double()
    y=2*x
    assert correlation_mae(x,y).item()<1e-12
    assert marginal_w1(x,y).mean().item()>.1


def test_wasserstein_unequal_sample_sizes_matches_known_example():
    x=torch.tensor([[0.,0.],[2.,2.]])
    y=torch.tensor([[0.,0.],[1.,1.],[2.,2.]])
    torch.testing.assert_close(marginal_w1(x,y),torch.full((2,),1/3,dtype=torch.float64))


def test_nested_repeats_are_not_independent_training_seeds():
    rows=[]
    for seed,values in [(0,[1.,3.]),(1,[5.,7.]),(2,[9.,11.])]:
        for repeat,v in enumerate(values):
            rows.append(dict(config='main',model='tuned',train_seed=seed,
                             sample_repeat=repeat,sample_seed=100+repeat,metric=v))
    row=next(r for r in aggregate_rows(rows) if r['metric']=='metric')
    assert row['n']==3
    assert row['mean']==6
    assert row['std']==4  # SD of 2,6,10, not SD over all six draws
    assert row['n_sampling_repeats']==2


def test_invalid_ar1_is_recorded_without_nonstandard_nan():
    gen=torch.Generator().manual_seed(44)
    x=torch.randn(100,51,1,generator=gen)
    # Deliberately negative one-step dependence is incompatible with OU.
    x[:,1::2]=-x[:,:25*2:2][:,:25]
    ref=TestReference(simulate_ou(20,OU_CONFIGS['main'],seed=3),OU_CONFIGS['main'],dt=.02)
    metrics=ref.measure(x)
    assert metrics['ar1_fit_valid'] is False
    assert metrics['ar1_theta'] is None


def test_bad_grid_or_nonfinite_paths_rejected():
    x=simulate_ou(10,OU_CONFIGS['main'],seed=8)
    ref=TestReference(x,OU_CONFIGS['main'],dt=.02)
    with pytest.raises(ValueError):ref.measure(x[:,:40])
    with pytest.raises(ValueError):ref.measure(torch.zeros_like(x))
    x[0,0,0]=math.nan
    with pytest.raises(ValueError):ref.measure(x)


def test_signature_reporting_labels_cannot_hide_changed_depth():
    x=simulate_ou(10,OU_CONFIGS['main'],seed=8)
    with pytest.raises(ValueError):TestReference(x,OU_CONFIGS['main'],dt=.02,depth=3)
    with pytest.raises(ValueError):TestReference(x,OU_CONFIGS['main'],dt=.02,dyadic_levels=0)
