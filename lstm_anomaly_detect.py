"""Score an observed section with a saved validation-calibrated LSTM detector."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from core import read_data
from forecast_anomaly import percentage_error

ROOT=Path(__file__).resolve().parent


def detect(model_path,history_path,site=None):
    import torch
    from lstm_anomaly_models import ForecastModel,infer
    torch.set_num_threads(1)
    state=torch.load(model_path,map_location='cpu',weights_only=True)
    known={r['site'] for r in json.loads((ROOT/'protocol.json').read_text())['sites']}
    inferred=Path(history_path).stem if Path(history_path).stem in known else None
    if site is None and inferred is None:raise ValueError('Pass --site for a generically named history')
    if any(value!=state['site'] for value in [site,inferred] if value is not None):raise ValueError('Section mismatch; fit/calibrate a separate section model')
    d=read_data(history_path,labels=False);width=state['window'];v=d.Volume.to_numpy(float)
    if len(d)<=width:raise ValueError('Need more than20 observations')
    ends=np.arange(width,len(d));valid=np.lib.stride_tricks.sliding_window_view(np.diff(d.Date.to_numpy())==np.timedelta64(15,'m'),width).all(axis=1)
    ends=ends[valid]
    if not len(ends):raise ValueError('No consecutive observed forecast windows')
    inputs=np.lib.stride_tricks.sliding_window_view(v,width+1)[valid,:-1]
    x=((inputs-state['mean'])/state['std']).astype(np.float32)[:,:,None]
    model=ForecastModel(state['kind'],state['latent']);model.load_state_dict(state['state_dict'])
    predicted=np.maximum(0,infer(model,torch.tensor(x))*state['std']+state['mean'])
    scores=percentage_error(v[ends],predicted)
    return pd.DataFrame(dict(site=state['site'],timestamp=d.Date.iloc[ends].to_numpy(),observed=v[ends],predicted=predicted,
        percentage_error=scores,threshold_pct=state['threshold_pct'],is_anomaly=scores>=state['threshold_pct'],
        after_calibration=d.Date.iloc[ends].to_numpy()>pd.Timestamp(state['validation_end']).to_datetime64()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,default=ROOT/'models/lstm_anomaly/0185-E/model.pt')
    p.add_argument('--history',type=Path,default=ROOT/'data/0185-E.csv');p.add_argument('--site')
    p.add_argument('--out',type=Path);a=p.parse_args()
    frame=detect(a.model,a.history,a.site)
    if a.out:frame.to_csv(a.out,index=False)
    displayed=frame.tail(5).copy()
    displayed['percentage_error']=displayed.percentage_error.map(lambda value:'infinity' if np.isposinf(value) else value)
    print(displayed.to_json(orient='records',date_format='iso',indent=2))


if __name__=='__main__':main()
