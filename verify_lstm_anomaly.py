"""Independently recompute calibration, classification and saved neural predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from core import read_data

ROOT=Path(__file__).resolve().parent


def ratio(actual,prediction):
    r=np.zeros(len(actual),float)
    positive=actual>0
    r[positive]=100*np.abs(prediction[positive]-actual[positive])/actual[positive]
    r[~positive & (prediction!=0)]=np.inf
    return r


def counts(y,flag):
    tp=int(np.sum((y==1)&flag));fp=int(np.sum((y==0)&flag))
    fn=int(np.sum((y==1)&~flag));tn=int(np.sum((y==0)&~flag))
    return dict(n=len(y),tp=tp,fp=fp,fn=fn,tn=tn,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
        precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/(tp+fn) if tp+fn else 0.,
        accuracy=(tp+tn)/len(y),false_positive_rate=fp/(fp+tn) if fp+tn else 0.,
        false_alert_intervals_per_equivalent_day=fp/(len(y)/96))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results/lstm_anomaly')
    a=parser.parse_args();out=a.out
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    import torch
    from lstm_anomaly_models import ForecastModel,infer
    torch.set_num_threads(1)
    protocol=json.loads((out/'protocol.json').read_text())
    runs=pd.read_csv(out/'runs.csv')
    checks=dict(source_and_code_hashes=True,trial_grid=True,array_targets_and_gaps=True,scaling_training_only=True,
        thresholds_validation_only=True,confusion_and_forecast_metrics=True,saved_states_reproduce=True,
        matched_paper_encoders=True,training_histories_have_promised_epochs=True)
    digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    for name,value in protocol['code_sha256'].items():checks['source_and_code_hashes'] &= digest(ROOT/name)==value
    for site,value in protocol['sources'].items():checks['source_and_code_hashes'] &= digest(ROOT/'data'/f'{site}.csv')==value
    grid={(protocol['primary_site'],m,d,s) for m in protocol['models'] for d in protocol['training_days'] for s in protocol['seeds']}
    grid|={(site,m,0,s) for site in protocol['extra_sites'] for m in protocol['models'] for s in protocol['seeds']}
    checks['trial_grid']=set(zip(runs.site,runs.model,runs.training_days,runs.seed))==grid and len(runs)==len(grid)
    sources={site:read_data(ROOT/'data'/f'{site}.csv') for site in protocol['sources']}
    coverage=[]
    for site,source in sources.items():
        nfit,nval=int(len(source)*.7),int(len(source)*.85)
        r=dict(site=site,rows=len(source),fit_rows=nfit,validation_rows=nval-nfit,test_rows=len(source)-nval,
               first=str(source.Date.iloc[0]),last=str(source.Date.iloc[-1]))
        for label in [1,2]:
            r[f'validation_anomalies_set{label}']=int(source[f'label_set_{label}'].iloc[nfit:nval].sum())
            r[f'test_anomalies_set{label}']=int(source[f'label_set_{label}'].iloc[nval:].sum())
        coverage.append(r)
    pd.DataFrame(coverage).to_csv(out/'section_coverage.csv',index=False)
    encoders={};zero_rows=[]
    for row in runs.itertuples():
        prefix=out/'trials'/f'{row.site}_{row.model}_{row.training_days}d_seed{row.seed}'
        metadata=json.loads(prefix.with_suffix('.json').read_text());state=torch.load(prefix.with_suffix('.pt'),map_location='cpu',weights_only=True)
        checks['source_and_code_hashes'] &= metadata['protocol_sha256']==digest(out/'protocol.json') and metadata['npz_sha256']==digest(prefix.with_suffix('.npz')) and metadata['state_sha256']==digest(prefix.with_suffix('.pt'))
        source=sources[row.site];nfit,nval=int(len(source)*.7),int(len(source)*.85)
        dates=source.Date.to_numpy();values=source.Volume.to_numpy(float)
        starts=pd.Timestamp(row.training_start_exclusive)
        fitting_values=values[(np.arange(len(source))<nfit)&(dates>starts.to_datetime64())]
        checks['scaling_training_only'] &= np.isclose(state['mean'],fitting_values.mean()) and np.isclose(state['std'],max(1.,fitting_values.std()))
        allowed=np.arange(20,len(source))[np.lib.stride_tricks.sliding_window_view(np.diff(dates)==np.timedelta64(15,'m'),20).all(axis=1)]
        with np.load(prefix.with_suffix('.npz')) as packed:
            for split,mask in [('validation',(allowed>=nfit)&(allowed<nval)),('test',allowed>=nval)]:
                indices=packed[f'{split}_indices'];actual=packed[f'{split}_actual'];prediction=packed[f'{split}_prediction']
                checks['array_targets_and_gaps'] &= np.array_equal(indices,allowed[mask]) and np.array_equal(actual,values[indices])
                # Independently construct only past input readings and apply the saved training scaler.
                inputs=((np.stack([values[i-20:i] for i in indices])-state['mean'])/state['std']).astype(np.float32)[:,:,None]
                model=ForecastModel(row.model,protocol['latent']);model.load_state_dict(state['state_dict'])
                rebuilt=np.maximum(0,infer(model,torch.tensor(inputs))*state['std']+state['mean'])
                checks['saved_states_reproduce'] &= np.allclose(rebuilt,prediction,rtol=1e-6,atol=1e-5)
                score=ratio(actual,prediction)
                if split=='validation':
                    label=source.label_set_1.to_numpy()[indices]
                    candidates=[dict(threshold=x,**counts(label,score>=x)) for x in range(1,101)]
                    selected=max(candidates,key=lambda c:(c['f1'],-c['fp'],c['threshold']))['threshold']
                    checks['thresholds_validation_only'] &= selected==row.threshold_pct==state['threshold_pct']
                    saved_sweep=pd.read_csv(str(prefix)+'_threshold_sweep.csv')
                    checks['thresholds_validation_only'] &= all(int(saved_sweep.iloc[i].threshold_pct)==c['threshold'] and all(np.isclose(saved_sweep.iloc[i][k],v) for k,v in c.items() if k!='threshold') for i,c in enumerate(candidates))
                for label_id in [1,2]:
                    y=source[f'label_set_{label_id}'].to_numpy()[indices]
                    expected=counts(y,score>=row.threshold_pct)
                    ranking=score.copy();finite=ranking[np.isfinite(ranking)]
                    ranking[np.isinf(ranking)]=np.nextafter(max(1.,float(finite.max()) if len(finite) else 1.),np.inf)
                    expected['average_precision']=float(average_precision_score(y,ranking)) if np.any(y) else 0.
                    checks['confusion_and_forecast_metrics'] &= all(np.isclose(v,getattr(row,f'{split}_{key}_set{label_id}')) for key,v in expected.items())
                if split=='test':
                    checks['confusion_and_forecast_metrics'] &= np.isclose(np.abs(prediction-actual).mean(),row.mae) and np.isclose(np.sqrt(((prediction-actual)**2).mean()),row.rmse)
                    checks['confusion_and_forecast_metrics'] &= np.isclose(100*abs(prediction-actual).sum()/actual.sum(),row.wape_pct)
                    denominator=((actual-actual.mean())**2).sum()
                    checks['confusion_and_forecast_metrics'] &= np.isclose(1-((prediction-actual)**2).sum()/denominator,row.r2)
                    zero=actual==0;flag=score>=row.threshold_pct;y=source.label_set_1.to_numpy()[indices]
                    zero_rows.append(dict(site=row.site,model=row.model,training_days=row.training_days,seed=row.seed,
                        observed_zero_intervals=int(zero.sum()),flagged_zero_intervals=int((zero&flag).sum()),
                        false_positive_zero_intervals=int((zero&flag&(y==0)).sum()),all_false_positives=int((flag&(y==0)).sum())))
        history=pd.read_csv(str(prefix)+'_history.csv')
        checks['training_histories_have_promised_epochs'] &= len(history[history.stage=='forecast'])==int(row.epochs_run)
        forecast_history=history[history.stage=='forecast']
        checks['training_histories_have_promised_epochs'] &= int(forecast_history.loc[forecast_history.validation_mse.idxmin(),'epoch'])==row.best_epoch
        if row.model!='current_lstm':
            checks['training_histories_have_promised_epochs'] &= len(history[history.stage=='autoencoder'])==int(row.autoencoder_epochs_run)
            encoder={k:v for k,v in state['state_dict'].items() if k.startswith('encoder.')}
            key=row.site,row.training_days,row.seed
            if key in encoders:
                checks['matched_paper_encoders'] &= all(torch.equal(v,encoders[key][k]) for k,v in encoder.items())
            else:encoders[key]=encoder
    pd.DataFrame(zero_rows).to_csv(out/'zero_count_diagnostics.csv',index=False)
    result=dict(trials=len(runs),sections=len(sources),prediction_arrays_checked=len(runs)*2,
        checks={k:bool(v) for k,v in checks.items()},passed=all(checks.values()),
        interpretation='Saved model replay and independently recomputed arithmetic/chronology; not new external validation.')
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2));assert result['passed']


if __name__=='__main__':main()
