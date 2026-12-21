"""Plot the notes-method results and package a validation-selected detector."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import read_data
from forecast_anomaly import percentage_error,select_threshold,evaluate_scores

ROOT=Path(__file__).resolve().parent
NAMES={'current_lstm':'Current LSTM','schetakis_dense':'AE + dense (paper A)','schetakis_lstm':'AE + LSTM (paper B)'}
COLORS={'current_lstm':'#26748f','schetakis_dense':'#dd7a32','schetakis_lstm':'#6e5aa6'}


def save(fig,path):
    fig.tight_layout()
    fig.savefig(path,dpi=180,bbox_inches='tight')
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results/lstm_anomaly');a=p.parse_args();out=a.out
    runs=pd.read_csv(out/'runs.csv');protocol=json.loads((out/'protocol.json').read_text());primary=protocol['primary_site']
    curves=runs[runs.site==primary]
    plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False})
    fields=[('test_f1_set1','Anomaly F1, inspector 1'),('test_precision_set1','Precision, inspector 1'),
            ('test_recall_set1','Recall, inspector 1'),('mae','Forecast MAE (counts)'),
            ('training_seconds','Training + calibration (seconds)'),('training_peak_rss_mib','Peak process RAM (MiB)')]
    fig,axs=plt.subplots(3,2,figsize=(10,10))
    for ax,(field,label) in zip(axs.flat,fields):
        for model,g in curves.groupby('model'):
            v=g.groupby('training_days')[field].agg(['mean','min','max'])
            ax.plot(v.index,v['mean'],'.-',color=COLORS[model],label=NAMES[model]);ax.fill_between(v.index,v['min'],v['max'],color=COLORS[model],alpha=.12)
        ax.set(xlabel='Training history T (calendar days)',ylabel=label);ax.grid(alpha=.18)
        if field in ['test_f1_set1','test_precision_set1','test_recall_set1']:ax.set_ylim(0,min(1,max(.1,curves[field].max()*1.15)))
    axs.flat[0].legend(fontsize=10);fig.suptitle(f'{primary}: percentage-error detection; mean and range of three seeds',fontsize=13)
    save(fig,out/'method_learning_curves.png')
    histories=pd.read_csv(out/'training_histories.csv')
    h=histories[(histories.site==primary)&(histories.training_days==140)]
    fig,axs=plt.subplots(1,2,figsize=(10,3.8))
    for model,g in h[h.stage=='forecast'].groupby('model'):
        v=g.groupby('epoch')[['training_mse','validation_mse']].mean()
        for ax,field in zip(axs,['training_mse','validation_mse']):ax.plot(v.index,v[field],color=COLORS[model],label=NAMES[model])
    for ax,title in zip(axs,['Training convergence','Validation convergence']):
        ax.set(title=title,xlabel='Forecast-training epoch',ylabel='MSE (training-standardised counts)',yscale='log');ax.grid(alpha=.18)
    axs[0].legend(fontsize=10);save(fig,out/'epoch_convergence.png')
    sweep=pd.read_csv(out/'threshold_sweeps.csv');s=sweep[(sweep.site==primary)&(sweep.training_days==140)&(sweep.seed==42)]
    fig,axs=plt.subplots(1,2,figsize=(10,3.8))
    for model,g in s.groupby('model'):
        axs[0].plot(g.threshold_pct,g.f1,color=COLORS[model],label=NAMES[model])
        axs[1].plot(g.threshold_pct,g.fp,color=COLORS[model],label=NAMES[model])
        best=curves[(curves.model==model)&(curves.training_days==140)&(curves.seed==42)].iloc[0]
        axs[0].scatter(best.threshold_pct,best.validation_f1_set1,color=COLORS[model],s=30)
    for ax,label in zip(axs,['Validation F1','Validation false positives (intervals)']):
        ax.set(xlabel='X threshold (%)',ylabel=label);ax.grid(alpha=.18)
    axs[0].legend(fontsize=10);save(fig,out/'validation_thresholds.png')
    # Baseline uses the identical source targets and the identical calibration rule.
    baseline=[];source={site:read_data(ROOT/'data'/f'{site}.csv') for site in protocol['sources']}
    chosen=runs[(runs.seed==42)&((runs.training_days==140)|(runs.training_days==0))]
    for site in protocol['sources']:
        row=chosen[chosen.site==site].iloc[0]
        prefix=out/'trials'/f'{row.site}_{row.model}_{row.training_days}d_seed42'
        with np.load(prefix.with_suffix('.npz')) as z:
            d=source[site];vi,ti=z['validation_indices'],z['test_indices'];actual=d.Volume.to_numpy(float)
            x,_=select_threshold(percentage_error(actual[vi],actual[vi-1]),d.label_set_1.to_numpy()[vi])
            score=percentage_error(actual[ti],actual[ti-1]);r=dict(site=site,model='persistence',threshold_pct=x,
                mae=float(abs(actual[ti]-actual[ti-1]).mean()),wape_pct=float(100*abs(actual[ti]-actual[ti-1]).sum()/actual[ti].sum()))
            for label in [1,2]:r.update({f'test_{k}_set{label}':v for k,v in evaluate_scores(score,d[f'label_set_{label}'].to_numpy()[ti],x).items()})
            baseline.append(r)
    pd.DataFrame(baseline).to_csv(out/'persistence_baseline.csv',index=False)
    # Primary history experiments are descriptive. This checkpoint selection sees
    # only validation scores and uses a fixed seed, avoiding best-test/seed choice.
    candidates=curves[curves.seed==42].copy()
    selected=candidates.sort_values(['validation_f1_set1','validation_fp_set1','parameter_count','model','training_days'],ascending=[False,True,True,True,True]).iloc[0]
    prefix=out/'trials'/f'{selected.site}_{selected.model}_{selected.training_days}d_seed42'
    destination=ROOT/'models/lstm_anomaly'/primary;destination.mkdir(parents=True,exist_ok=True)
    shutil.copy2(prefix.with_suffix('.pt'),destination/'model.pt')
    selection=dict(site=primary,model=selected.model,training_days=int(selected.training_days),seed=42,
        threshold_pct=int(selected.threshold_pct),validation_f1=float(selected.validation_f1_set1),
        validation_fp=int(selected.validation_fp_set1),test_f1_set1=float(selected.test_f1_set1),
        test_mae=float(selected.mae),model_path=str(destination.relative_to(ROOT)/'model.pt'),
        rule='Seed42; highest validation inspector1 F1, fewer FP, fewer parameters, model name, then shorter history. Test metrics are descriptive after selection.')
    (out/'deployment.json').write_text(json.dumps(selection,indent=2)+'\n')
    (destination/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    # Show final test predictions and anomaly decisions for the selected detector.
    with np.load(prefix.with_suffix('.npz')) as z:
        d=source[primary];indices=z['test_indices'];actual=z['test_actual'];pred=z['test_prediction']
        score=percentage_error(actual,pred);labels=d.label_set_1.to_numpy()[indices]
        from lstm_anomaly_detect import detect
        replay=detect(destination/'model.pt',ROOT/'data'/f'{primary}.csv')
        replay=replay[replay.after_calibration]
        checks=dict(target_count=len(replay)==len(indices),observations=np.array_equal(replay.observed.to_numpy(),actual),
            predictions=np.allclose(replay.predicted.to_numpy(),pred,rtol=1e-6,atol=1e-5),
            decisions=np.array_equal(replay.is_anomaly.to_numpy(),score>=selected.threshold_pct))
        verified=dict(checks={k:bool(v) for k,v in checks.items()},passed=all(checks.values()))
        (out/'deployment_verification.json').write_text(json.dumps(verified,indent=2)+'\n')
        if not verified['passed']:raise ValueError('Packaged detector does not reproduce its reported test predictions')
        prediction=pd.DataFrame(dict(timestamp=d.Date.iloc[indices].to_numpy(),observed=actual,predicted=pred,
            percentage_error=score,label_set_1=labels,label_set_2=d.label_set_2.to_numpy()[indices],
            threshold_pct=selected.threshold_pct,is_anomaly=score>=selected.threshold_pct))
        prediction.to_csv(out/'selected_test_predictions.csv.gz',index=False,compression='gzip')
        # A predeclared final seven-calendar-day display avoids choosing an attractive event.
        t=pd.to_datetime(prediction.timestamp);mask=t>t.max()-pd.Timedelta(days=7)
        fig,axs=plt.subplots(2,1,figsize=(10,5.2),sharex=True)
        axs[0].plot(t[mask],actual[mask],label='Observed',lw=1)
        axs[0].plot(t[mask],pred[mask],label='Predicted',lw=.9)
        flags=(score>=selected.threshold_pct)&mask.to_numpy();truth=(labels==1)&mask.to_numpy()
        axs[0].scatter(t[flags],actual[flags],s=12,c='#c85d26',label='Detector flag',zorder=4)
        axs[0].scatter(t[truth],actual[truth],s=35,facecolors='none',edgecolors='black',label='Inspector 1 anomaly',zorder=5)
        axs[0].set_ylabel('Counts / 15 minutes');axs[0].legend(fontsize=10,ncol=2)
        shown=score.copy();shown[np.isinf(shown)]=200
        axs[1].plot(t[mask],np.minimum(shown[mask],200),lw=.7)
        axs[1].axhline(selected.threshold_pct,c='red',ls='--',label=f'Frozen X={int(selected.threshold_pct)}%')
        axs[1].set_ylabel('Error % (capped at 200)');axs[1].legend(fontsize=10)
        for ax in axs:ax.grid(alpha=.18)
        fig.autofmt_xdate();save(fig,out/'selected_detection_example.png')
    print(json.dumps(selection,indent=2))


if __name__=='__main__':main()
