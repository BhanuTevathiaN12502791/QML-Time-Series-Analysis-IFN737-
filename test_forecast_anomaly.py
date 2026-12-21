import importlib.util
import unittest
import tempfile
from pathlib import Path
import numpy as np
from forecast_anomaly import percentage_error, confusion_metrics, select_threshold, threshold_sweep


class ForecastAnomalyTests(unittest.TestCase):
    def test_observed_is_denominator_and_threshold_is_percent(self):
        np.testing.assert_allclose(percentage_error([20, 100], [30, 90]), [50, 10])

    def test_zero_observations_have_explicit_extended_ratio(self):
        result = percentage_error([0, 0, 5], [0, .1, 5])
        self.assertEqual(result[0], 0)
        self.assertTrue(np.isposinf(result[1]))
        self.assertEqual(result[2], 0)

    def test_missed_anomalies_exclude_correct_normal_predictions(self):
        r = confusion_metrics([1, 1, 0, 0], [True, False, True, False])
        self.assertEqual([r[k] for k in ['tp', 'fn', 'fp', 'tn']], [1, 1, 1, 1])
        self.assertEqual(r['f1'], .5)

    def test_grid_uses_inclusive_equation_boundary(self):
        rows = threshold_sweep([10., 0.], [1, 0])
        self.assertEqual(len(rows), 100)
        self.assertEqual(rows[9]['tp'], 1)
        self.assertEqual(rows[10]['fn'], 1)

    def test_validation_selection_and_deterministic_tie_break(self):
        x, rows = select_threshold([80., 20., 0., 0.], [1, 1, 0, 0])
        self.assertEqual(x, 20)
        self.assertEqual(rows[x-1]['f1'], 1.)

    def test_invalid_counts_rejected(self):
        for observed, predicted in [([-1], [1]), ([1], [float('nan')]), ([1], [-1])]:
            with self.assertRaises(ValueError):
                percentage_error(observed, predicted)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch required')
    def test_classical_shapes_and_frozen_encoder(self):
        import torch
        from lstm_anomaly_models import Autoencoder, ForecastModel
        torch.set_num_threads(1)
        x = torch.ones(3, 20, 1)
        ae = Autoencoder(4)
        self.assertEqual(tuple(ae(x).shape), (3, 20, 1))
        for kind in ['current_lstm', 'schetakis_dense', 'schetakis_lstm']:
            model = ForecastModel(kind, 4)
            self.assertEqual(tuple(model(x).shape), (3,))
            if kind != 'current_lstm':
                for p in model.encoder.parameters():p.requires_grad_(False)
                model(x).sum().backward()
                self.assertTrue(all(p.grad is None for p in model.encoder.parameters()))

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch required')
    def test_paper_heads_receive_identical_pretrained_encoder(self):
        import torch
        from lstm_anomaly_models import fit_forecaster
        rng=np.random.default_rng(7)
        arrays=dict(x=rng.normal(size=(24,20,1)).astype(np.float32),
                    y=rng.normal(size=24).astype(np.float32),
                    fit=np.arange(24)<16,validation=np.arange(24)>=16)
        dense,_,_=fit_forecaster(arrays,'schetakis_dense',42,current_epochs=1,paper_epochs=1)
        recurrent,_,_=fit_forecaster(arrays,'schetakis_lstm',42,current_epochs=1,paper_epochs=1)
        self.assertTrue(all(torch.equal(v,recurrent.encoder.state_dict()[k]) for k,v in dense.encoder.state_dict().items()))
        self.assertTrue(all(not p.requires_grad for p in recurrent.encoder.parameters()))

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch required')
    def test_saved_detector_handles_zero_counts_and_rejects_wrong_section(self):
        import pandas as pd
        import torch
        from lstm_anomaly_models import ForecastModel
        from lstm_anomaly_detect import detect
        model=ForecastModel('current_lstm')
        for parameter in model.parameters():parameter.data.zero_()
        state=dict(state_dict=model.state_dict(),kind='current_lstm',latent=4,window=20,
                   mean=5.,std=1.,threshold_pct=10,site='0185-E',validation_end='2025-01-01 06:00')
        with tempfile.TemporaryDirectory() as directory:
            checkpoint=Path(directory)/'model.pt';torch.save(state,checkpoint)
            history=Path(directory)/'0185-E.csv'
            pd.DataFrame(dict(Date=pd.date_range('2025-01-01',periods=50,freq='15min'),Volume=[5.]*49+[0.])).to_csv(history,index=False)
            frame=detect(checkpoint,history)
            self.assertEqual(len(frame),30)
            self.assertEqual(frame.predicted.iloc[-1],5.)
            self.assertTrue(np.isposinf(frame.percentage_error.iloc[-1]))
            self.assertTrue(frame.is_anomaly.iloc[-1])
            self.assertFalse(frame.is_anomaly.iloc[0])
            with self.assertRaises(ValueError):detect(checkpoint,history,site='0185-W')


if __name__ == '__main__':
    unittest.main()
