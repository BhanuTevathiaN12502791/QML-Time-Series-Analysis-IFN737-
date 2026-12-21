"""Classical neural forecasts for the notes-driven residual anomaly study.

The Schetakis models reproduce the published layer topology in PyTorch on
Melbourne data, with documented choices where the paper omits implementation
details. No quantum layer or data re-uploading is involved.
"""
import copy
import time
import numpy as np
import torch
from torch import nn
from learning_forecast import configure_torch


class Encoder(nn.Module):
    def __init__(self, latent=4):
        super().__init__()
        self.lstm = nn.LSTM(1, 32, batch_first=True)
        self.fc = nn.Linear(32, latent)

    def forward(self, x):
        return self.fc(self.lstm(x)[1][0][-1])


class Autoencoder(nn.Module):
    def __init__(self, latent=4, window=20):
        super().__init__()
        self.window = window
        self.encoder = Encoder(latent)
        # Figure 6: FC(Nq) -> LSTM(32). Repeating the decoded code for
        # w steps and the scalar readout are explicit reconstruction choices.
        self.decoder_fc = nn.Linear(latent, latent)
        self.decoder_lstm = nn.LSTM(latent, 32, batch_first=True)
        self.readout = nn.Linear(32, 1)

    def forward(self, x):
        z = self.decoder_fc(self.encoder(x)).unsqueeze(1).expand(-1, self.window, -1)
        return self.readout(self.decoder_lstm(z)[0])


class ForecastModel(nn.Module):
    def __init__(self, kind='current_lstm', latent=4):
        super().__init__()
        self.kind, self.latent = kind, latent
        if kind == 'current_lstm':
            self.lstm = nn.LSTM(1, 32, batch_first=True)
            self.head = nn.Linear(32, 1)
        elif kind in ['schetakis_dense', 'schetakis_lstm']:
            self.encoder = Encoder(latent)
            if kind == 'schetakis_dense':
                self.head = nn.Sequential(nn.Linear(latent, 2**latent), nn.ReLU(), nn.Linear(2**latent, 1))
            else:
                self.lstm = nn.LSTM(1, latent, batch_first=True)
                self.head = nn.Linear(latent, 1)
        else:
            raise ValueError(f'Unknown model: {kind}')

    def forward(self, x):
        if self.kind == 'current_lstm':
            return self.head(self.lstm(x)[1][0][-1]).squeeze(-1)
        return self.predict_embedding(self.encoder(x))

    def predict_embedding(self, z):
        if self.kind == 'schetakis_dense':
            return self.head(z).squeeze(-1)
        return self.head(self.lstm(z.unsqueeze(-1))[1][0][-1]).squeeze(-1)


def infer(model, x, batch_size=512):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(batch) for batch in x.split(batch_size)]).numpy()


def _fit(model, x, y, vx, vy, epochs, batch_size, lr, seed, stage, forward=None):
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=lr)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=batch_size,
        shuffle=True, generator=torch.Generator().manual_seed(seed), num_workers=0)
    best, state, best_epoch = float('inf'), None, 0
    history = []
    start = time.perf_counter()
    prediction = model if forward is None else forward
    for epoch in range(1, epochs+1):
        model.train()
        summed = 0.
        for bx, by in loader:
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(prediction(bx), by)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1.)
            optimizer.step()
            summed += float(loss.detach())*len(bx)
        model.eval()
        with torch.no_grad():
            # Chunking bounds validation memory, including reconstruction tensors.
            total = sum(float(nn.functional.mse_loss(prediction(bx), by, reduction='sum'))
                        for bx, by in zip(vx.split(512), vy.split(512)))
            val_loss = total/vy.numel()
        history.append(dict(stage=stage, epoch=epoch, training_mse=summed/len(x),
                            validation_mse=val_loss, cumulative_fit_seconds=time.perf_counter()-start))
        if val_loss < best:
            best, state, best_epoch = val_loss, copy.deepcopy(model.state_dict()), epoch
    model.load_state_dict(state)
    model.eval()
    return history, best_epoch


def fit_forecaster(arrays, kind, seed, current_epochs=40, paper_epochs=20, latent=4):
    configure_torch(seed)
    a = arrays
    x, y = torch.from_numpy(a['x']), torch.from_numpy(a['y'])
    fit, val = a['fit'], a['validation']
    start = time.perf_counter()
    model = ForecastModel(kind, latent)
    history, ae_epoch = [], 0
    if kind == 'current_lstm':
        # Same architecture/optimizer as the existing companion LSTM. A fixed
        # epoch budget permits convergence curves; best validation MSE is used.
        h, best_epoch = _fit(model, x[fit], y[fit], x[val], y[val], current_epochs, 64, .001, seed, 'forecast')
        history.extend(h)
    else:
        # Both paper regressors must receive the identical pretrained encoder
        # for a given section/history/seed, regardless of head parameter count.
        configure_torch(seed+10000)
        ae = Autoencoder(latent)
        h, ae_epoch = _fit(ae, x[fit], x[fit], x[val], x[val], paper_epochs, 32, .0005, seed, 'autoencoder')
        history.extend(h)
        configure_torch(seed+20000)
        model = ForecastModel(kind, latent)
        model.encoder.load_state_dict(ae.encoder.state_dict())
        for parameter in model.encoder.parameters():
            parameter.requires_grad_(False)
        model.encoder.eval()
        with torch.no_grad():
            zfit = torch.cat([model.encoder(batch) for batch in x[fit].split(512)])
            zval = torch.cat([model.encoder(batch) for batch in x[val].split(512)])
        h, best_epoch = _fit(model, zfit, y[fit], zval, y[val], paper_epochs, 32, .0005,
                            seed+1, 'forecast', forward=model.predict_embedding)
        history.extend(h)
    fitting_seconds = time.perf_counter()-start
    return model, history, dict(fit_seconds=fitting_seconds, best_epoch=best_epoch,
        autoencoder_best_epoch=ae_epoch, epochs_run=current_epochs if kind=='current_lstm' else paper_epochs,
        autoencoder_epochs_run=0 if kind=='current_lstm' else paper_epochs,
        parameter_count=sum(p.numel() for p in model.parameters()),
        trainable_forecast_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
