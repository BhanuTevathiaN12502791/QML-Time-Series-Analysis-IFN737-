"""Run the notes' LSTM percentage-error detector and classical Schetakis models.

Each serial worker is a fresh CPU process. Protocol fingerprints prevent stale
result reuse. All percentage thresholds are fitted on validation inspector 1.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from core import read_data
from forecast_anomaly import percentage_error, select_threshold, evaluate_scores
from learning_forecast import forecast_arrays, _forecast_metrics

ROOT = Path(__file__).resolve().parent
MODELS = ['current_lstm', 'schetakis_dense', 'schetakis_lstm']
SEEDS = [17, 42, 91]
DAYS = [7, 14, 28, 56, 84, 112, 140]
CODE = ['lstm_anomaly_study.py', 'lstm_anomaly_models.py', 'forecast_anomaly.py',
        'learning_forecast.py', 'core.py']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def trial_id(site, kind, days, seed):
    return f'{site}_{kind}_{days}d_seed{seed}'


def build_protocol(args):
    registry = json.loads((ROOT/'protocol.json').read_text())['sites']
    final = sorted([r['site'] for r in registry if r['role']=='final'],
                   key=lambda site: hashlib.sha256(('notes-method-v1:'+site).encode()).hexdigest())
    sites = [args.site] + final[:args.extra_sites]
    if args.site in final:
        raise ValueError('Learning-history example must use a development section')
    return dict(version=1, primary_site=args.site, extra_sites=sites[1:], seeds=SEEDS,
        training_days=DAYS, models=MODELS, current_epochs=args.epochs, paper_epochs=args.paper_epochs,
        latent=4, window=20, split=[.7,.85,1.], code_sha256={name:sha(ROOT/name) for name in CODE},
        sources={site:sha(ROOT/'data'/f'{site}.csv') for site in sites},
        user_notes_sha256=args.notes_sha256,
        source_paper={'title':'Quantum neural networks with data re-uploading for urban traffic time series forecasting',
                      'doi':'10.1038/s41598-025-04546-8', 'figures':[5,6,8]},
        evaluation='Exploratory historical AnoLT evaluation. One fixed 70/15/15 chronology per section; both original label sets. Previously examined data, not a new external test.',
        selected_extra_sites='First eight final-role sites in SHA256(notes-method-v1:site) order by default; chosen independently of new model results.',
        history_study='Seven predeclared calendar lookbacks on 0185-E, ending at fixed70%boundary; same future targets for all models and histories.',
        multisite_study='Additional final-role sections use all observations in their first70%; one chronology and three seeds; not the original full117-site/threefold benchmark.',
        score='100*abs(prediction-observation)/observation; equality to integer X in1..100 is flagged.',
        zero_policy='Observed=0,predicted=0 gives0%; observed=0,predicted>0 gives+infinity and flags at every finite X. Zero counts are retained.',
        threshold='Maximise pointwise validation F1 on inspector1, then minimise FP, then choose larger X; freeze before test and reuse for inspector2.',
        confusion='TP=label1andflag; FP=label0andflag; FN=label1andnotflag; TN=label0andnotflag. Normal correct readings never increment FN.',
        current_model='LSTM(1,32)->Linear(32,1), Adam.001,batch64,40epoch budget by default; choose best validationMSE checkpoint. Existing architecture; fixed epoch budget replaces prior patience7 stopping.',
        paper_models='Encoder LSTM32->Linear(Nq=4), pretrain reconstruction then freeze. Encoder seed=seed+10000 independently of head, matched across both regressors; head seed=seed+20000. ScenarioA:Linear(4,16)->ReLU->Linear(16,1). ScenarioB:reshape embedding as4scalar timesteps->LSTM(1,4)->Linear(4,1). Adam.0005,batch32,20epochs each stage.',
        reconstruction='Figure6 decoder Linear(4,4), repeat code20steps,LSTM(4,32),Linear(32,1). Reconstruction readout/repetition and hidden ReLU are explicit choices where implementation is underspecified.',
        adaptation='Melbourne15minute counts and chronologicalsplit/train-onlyzscaling replace Athens1.5minute data and fivefoldGapKFold. Architecture reproduction, not reproduction of Athens scores. No quantum layer/data re-uploading.',
        target_validity='Twenty observed quarter-hour lags must be consecutive; no target value is an input; no imputation. Lagged observations from earlier test intervals are available for rolling one-step prediction.',
        epochs='Loss curves are training/validation only. Test evaluates the best-validation checkpoint once; test errors do not choose epochs/history/architecture.',
        timing='Fresh single-thread serial CPU processes; imports and source loading excluded. Training includes preparation, model fit, autoencoder pretraining, encoder transformation and validation threshold calibration; final test inference/file I/O excluded. RSS sampled every2ms includes libraries.',
        platform=platform.platform(), python=platform.python_version())


def worker(a):
    from threadpoolctl import threadpool_limits
    from learning_forecast import configure_torch
    from learning_curves import RAMMonitor
    from lstm_anomaly_models import fit_forecaster, infer
    threadpool_limits(1)
    torch = configure_torch(a.seed)
    protocol = json.loads((a.out/'protocol.json').read_text())
    data = read_data(ROOT/'data'/f'{a.site}.csv')
    nf, nv = int(len(data)*.7), int(len(data)*.85)
    start = (data.Date.iloc[nf-1]-pd.Timedelta(days=a.days)) if a.days>0 else data.Date.iloc[0]-pd.Timedelta(minutes=15)
    with RAMMonitor() as ram:
        began = time.perf_counter()
        arrays = forecast_arrays(data, start, nf, nv)
        model, history, info = fit_forecaster(arrays, a.kind, a.seed, protocol['current_epochs'], protocol['paper_epochs'], protocol['latent'])
        validation = arrays['validation']
        prediction_v = np.maximum(0, infer(model, torch.from_numpy(arrays['x'][validation]))*arrays['std']+arrays['mean'])
        index_v = arrays['indices'][validation]
        score_v = percentage_error(arrays['actual'][validation], prediction_v)
        x, sweep = select_threshold(score_v, data.label_set_1.to_numpy()[index_v])
        training_seconds = time.perf_counter()-began
        training_peak = ram.snapshot()
    began = time.perf_counter()
    test = arrays['test']
    prediction = np.maximum(0, infer(model, torch.from_numpy(arrays['x'][test]))*arrays['std']+arrays['mean'])
    inference_seconds = time.perf_counter()-began
    actual, indices = arrays['actual'][test], arrays['indices'][test]
    scores = percentage_error(actual, prediction)
    name = trial_id(a.site,a.kind,a.days,a.seed)
    folder = a.out/'trials';folder.mkdir(exist_ok=True)
    state = dict(state_dict=model.state_dict(),kind=a.kind,latent=protocol['latent'],window=20,
        mean=arrays['mean'],std=arrays['std'],threshold_pct=int(x),site=a.site,
        training_start_exclusive=str(start),fit_end=str(data.Date.iloc[nf-1]),validation_end=str(data.Date.iloc[nv-1]))
    torch.save(state, folder/f'{name}.pt')
    packed = dict(validation_indices=index_v,validation_actual=arrays['actual'][validation],validation_prediction=prediction_v,
                  test_indices=indices,test_actual=actual,test_prediction=prediction)
    np.savez_compressed(folder/f'{name}.npz',**packed)
    pd.DataFrame(history).to_csv(folder/f'{name}_history.csv',index=False)
    pd.DataFrame(sweep).to_csv(folder/f'{name}_threshold_sweep.csv',index=False)
    result=dict(site=a.site,model=a.kind,training_days=a.days,seed=a.seed,threshold_pct=x,
        protocol_sha256=sha(a.out/'protocol.json'),npz_sha256=sha(folder/f'{name}.npz'),state_sha256=sha(folder/f'{name}.pt'),
        training_rows=arrays['training_observations'],training_windows=arrays['training_windows'],validation_windows=arrays['validation_windows'],test_windows=arrays['test_windows'],
        training_start_exclusive=str(start),fit_last=str(data.Date.iloc[nf-1]),validation_first=str(data.Date.iloc[nf]),validation_last=str(data.Date.iloc[nv-1]),test_first=str(data.Date.iloc[nv]),test_last=str(data.Date.iloc[-1]),
        training_seconds=training_seconds,inference_seconds=inference_seconds,training_peak_rss_mib=training_peak,
        extra_training_rss_mib=max(0,training_peak-ram.baseline/1024**2),zero_actual_test=int((actual==0).sum()),
        **info,**_forecast_metrics(actual,prediction,arrays['persistence'][test]))
    for split,score,index in [('validation',score_v,index_v),('test',scores,indices)]:
        for label in [1,2]:
            values=evaluate_scores(score,data[f'label_set_{label}'].to_numpy()[index],x)
            result.update({f'{split}_{key}_set{label}':value for key,value in values.items()})
    json_write(folder/f'{name}.json',result)
    print(f'{name}: MAE={result["mae"]:.3f} F1={result["test_f1_set1"]:.3f} X={x}% train={training_seconds:.2f}s',flush=True)


def collect(out):
    rows=[json.loads(p.read_text()) for p in (out/'trials').glob('*.json')]
    frame=pd.DataFrame(rows).sort_values(['site','model','training_days','seed'])
    frame.to_csv(out/'runs.csv',index=False)
    numeric=['mae','rmse','wape_pct','training_seconds','training_peak_rss_mib','extra_training_rss_mib','threshold_pct',
             'best_epoch','test_f1_set1','test_precision_set1','test_recall_set1','test_fp_set1','test_fn_set1',
             'test_f1_set2','test_precision_set2','test_recall_set2','test_average_precision_set1']
    summary=frame.groupby(['site','model','training_days'])[numeric].agg(['mean','min','max']).reset_index()
    summary.columns=['_'.join(c).rstrip('_') if isinstance(c,tuple) else c for c in summary.columns]
    summary.to_csv(out/'summary.csv',index=False)
    selected=frame[(frame.training_days==140)|(frame.training_days==0)]
    selected.groupby('model')[numeric].mean().to_csv(out/'multisite_summary.csv')
    # Keep all100X calibration points in a compact public CSV, without labels or states.
    sweeps=[]
    for r in frame.itertuples():
        path=out/'trials'/f'{trial_id(r.site,r.model,r.training_days,r.seed)}_threshold_sweep.csv'
        tab=pd.read_csv(path);tab['site']=r.site;tab['model']=r.model;tab['training_days']=r.training_days;tab['seed']=r.seed
        sweeps.append(tab)
    pd.concat(sweeps,ignore_index=True).to_csv(out/'threshold_sweeps.csv',index=False)
    histories=[]
    for r in frame.itertuples():
        tab=pd.read_csv(out/'trials'/f'{trial_id(r.site,r.model,r.training_days,r.seed)}_history.csv')
        tab['site']=r.site;tab['model']=r.model;tab['training_days']=r.training_days;tab['seed']=r.seed;histories.append(tab)
    pd.concat(histories,ignore_index=True).to_csv(out/'training_histories.csv',index=False)
    return frame


def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    protocol=build_protocol(a)
    path=a.out/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=protocol:
        raise ValueError('Different protocol or source/code; choose a new output directory')
    json_write(path,protocol)
    jobs=[(a.site,kind,day,seed) for kind in MODELS for day in DAYS for seed in SEEDS]
    jobs += [(site,kind,0,seed) for site in protocol['extra_sites'] for kind in MODELS for seed in SEEDS]
    random.Random(20261119).shuffle(jobs)
    json_write(a.out/'execution_order.json',jobs)
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MPLBACKEND':'Agg'}
    for i,(site,kind,day,seed) in enumerate(jobs,1):
        existing=a.out/'trials'/f'{trial_id(site,kind,day,seed)}.json'
        if existing.exists():
            r=json.loads(existing.read_text())
            if r['protocol_sha256']!=sha(path):raise ValueError('Stale trial')
            for suffix,key in [('.npz','npz_sha256'),('.pt','state_sha256')]:
                if sha(existing.with_suffix(suffix))!=r[key]:raise ValueError('Changed trial output')
            continue
        command=[sys.executable,__file__,'--worker','--site',site,'--kind',kind,'--days',str(day),'--seed',str(seed),'--out',str(a.out)]
        result=subprocess.run(command,check=True,capture_output=True,text=True,env=env)
        print(f'{i}/{len(jobs)} {result.stdout.strip()}',flush=True)
    collect(a.out)
    print('Completed all',len(jobs),'neural forecast/anomaly trials.',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results/lstm_anomaly')
    p.add_argument('--site',default='0185-E');p.add_argument('--extra-sites',type=int,default=8)
    p.add_argument('--epochs',type=int,default=40);p.add_argument('--paper-epochs',type=int,default=20)
    p.add_argument('--notes-sha256',default='unspecified')
    p.add_argument('--worker',action='store_true');p.add_argument('--kind',choices=MODELS)
    p.add_argument('--days',type=int,default=140);p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if min(a.epochs,a.paper_epochs)<1 or not 0<=a.extra_sites<=117:raise ValueError('Invalid budget/site count')
    worker(a) if a.worker else run(a)


if __name__=='__main__':main()
