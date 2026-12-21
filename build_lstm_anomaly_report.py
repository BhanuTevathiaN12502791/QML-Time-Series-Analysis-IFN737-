"""Build the completed notes-method report from verified experiment outputs."""
import argparse
import html
import json
import re
from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak

ROOT=Path(__file__).resolve().parent
NAMES={'current_lstm':'Current LSTM','schetakis_dense':'AE + dense (paper A)',
       'schetakis_lstm':'AE + LSTM (paper B)','persistence':'Persistence error detector'}
PAGE_W,PAGE_H=A4
W=PAGE_W-34*mm
STYLES=getSampleStyleSheet()
STYLES.add(ParagraphStyle(name='Text',fontName='Helvetica',fontSize=9.2,leading=12.5,spaceAfter=7,textColor=colors.HexColor('#233c4b')))
STYLES.add(ParagraphStyle(name='Fine',parent=STYLES['Text'],fontSize=8,leading=10.4,spaceAfter=5))
STYLES.add(ParagraphStyle(name='Cell',parent=STYLES['Fine'],fontSize=7.7,leading=9.5,spaceAfter=0))
STYLES['Heading1'].fontName='Helvetica';STYLES['Heading1'].fontSize=17;STYLES['Heading1'].leading=21
STYLES['Heading2'].fontName='Helvetica';STYLES['Heading2'].fontSize=11.5;STYLES['Heading2'].leading=15


def esc(x):return html.escape(str(x))
def P(text,small=False):
    # Keep generated numeric phrases readable without altering hyperlink targets.
    parts=re.split(r'(<[^>]+>)',text)
    parts=[part if part.startswith('<') else re.sub(r'(?<=[a-z])(?=\d)|(?<=\d)(?=[A-Za-z])',' ',part) for part in parts]
    return Paragraph(''.join(parts),STYLES['Fine' if small else 'Text'])
def T(headers,rows,widths=None):
    body=[[Paragraph(re.sub(r'(?<=[a-z])(?=\d)|(?<=\d)(?=[A-Za-z])',' ',esc(v)),STYLES['Cell']) for v in row] for row in [headers]+rows]
    table=Table(body,colWidths=widths or [W/len(headers)]*len(headers),repeatRows=1,hAlign='LEFT')
    table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#eaf0f4')),
        ('GRID',(0,0),(-1,-1),.35,colors.HexColor('#c4d0d9')),('VALIGN',(0,0),(-1,-1),'TOP'),
        ('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),
        ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
    return table


def footer(canvas,doc):
    canvas.saveState();canvas.setFont('Helvetica',7)
    canvas.setFillColor(colors.HexColor('#526570'))
    canvas.drawString(17*mm,12*mm,'IFN737 - LSTM forecast-error anomaly detection')
    canvas.drawRightString(PAGE_W-17*mm,12*mm,str(doc.page));canvas.restoreState()


def create(out,folder):
    required=['verification.json','protocol.json','runs.csv','summary.csv','deployment.json',
              'zero_count_diagnostics.csv','persistence_baseline.csv','test_results.json','deployment_verification.json']
    for name in required:
        if not (folder/name).is_file():raise FileNotFoundError(folder/name)
    audit=json.loads((folder/'verification.json').read_text());tests=json.loads((folder/'test_results.json').read_text())
    if not audit['passed'] or not tests['passed']:raise ValueError('Verification and tests must pass')
    if not json.loads((folder/'deployment_verification.json').read_text())['passed']:raise ValueError('Packaged detector verification must pass')
    protocol=json.loads((folder/'protocol.json').read_text());deploy=json.loads((folder/'deployment.json').read_text())
    runs=pd.read_csv(folder/'runs.csv');summary=pd.read_csv(folder/'summary.csv');zeros=pd.read_csv(folder/'zero_count_diagnostics.csv')
    baseline=pd.read_csv(folder/'persistence_baseline.csv')
    main=runs[(runs.site==protocol['primary_site'])&(runs.training_days==140)]
    selected=runs[(runs.site==deploy['site'])&(runs.model==deploy['model'])&(runs.training_days==deploy['training_days'])&(runs.seed==42)].iloc[0]
    primary_summary=main.groupby('model').mean(numeric_only=True)
    multi=runs[(runs.training_days==140)|(runs.training_days==0)]
    macro=multi.groupby('model').mean(numeric_only=True)
    story=[]
    def page(title):
        if story:story.append(PageBreak())
        story.append(Paragraph(esc(title),STYLES['Heading1']))
    def add(text,small=False):story.append(P(text,small))
    def heading(text):story.append(Paragraph(esc(text),STYLES['Heading2']))
    def figure(name,height=105*mm):
        from PIL import Image as PILImage
        p=folder/name
        with PILImage.open(p) as im:iw,ih=im.size
        scale=min(W/iw,height/ih);story.append(Image(str(p),width=iw*scale,height=ih*scale));story.append(Spacer(1,3*mm))

    page('LSTM forecast-error anomaly detection')
    add('Completed implementation and evaluation following the supplied notes. Bhanu Tevathia - IFN737.')
    add('The requested detector now forecasts the next Melbourne traffic count from 20 past observations, calculates its percentage error after the count is observed, and applies a threshold calibrated against AnoLT anomaly labels. The existing LSTM and both classical Schetakis architectures are implemented and evaluated.')
    rows=[['Experiment',f'{audit["trials"]} neural trials across {audit["sections"]} sections, three models and three seeds.'],
          ['History study','0185-E: 7, 14, 28, 56, 84, 112 and 140 trailing calendar days.'],
          ['Additional sections','Eight predetermined final-role sections; all fitting-period observations.'],
          ['Validation',f'All {len(audit["checks"])} independent checks passed; {tests["tests_run"]} local tests passed.'],
          ['Selected deployable detector',f'{NAMES[deploy["model"]]}, T={deploy["training_days"]} days, fixed seed42, X={deploy["threshold_pct"]}%.'],
          ['Selected detector results',f'Validation F1 {deploy["validation_f1"]:.3f}; later test inspector1 F1 {deploy["test_f1_set1"]:.3f}; forecast MAE {deploy["test_mae"]:.3f}.']]
    story.append(T(['Evidence','Completed result'],rows,[48*mm,W-48*mm]))
    heading('Observed model performance')
    rows=[]
    for model,r in macro.iterrows():rows.append([NAMES[model],f'{r.mae:.3f}',f'{r.wape_pct:.2f}',f'{r.test_f1_set1:.3f}',f'{r.test_f1_set2:.3f}',f'{r.training_seconds:.2f}'])
    rows.append([NAMES['persistence'],f'{baseline.mae.mean():.3f}',f'{baseline.wape_pct.mean():.2f}',f'{baseline.test_f1_set1.mean():.3f}',f'{baseline.test_f1_set2.mean():.3f}','No fitting'])
    story.append(T(['Method','MAE','WAPE %','F1 set1','F1 set2','Train sec'],rows,[60*mm,22*mm,26*mm,22*mm,22*mm,W-152*mm]))
    add('Means first average seeds within section and then weight the nine sections equally. The primary section uses T=140; the other eight use full fitting history. These are exploratory historical results, not the original full117-section/threefold benchmark. The persistence detector uses the same percentage-error calibration rule.',True)
    add('The remaining pages document the implemented method and its measured results. When this document is combined with the earlier final report, the earlier benchmark and event studies follow as historical supporting material. Quantum work remains a later phase.',True)

    page('1. Exact anomaly decision and calibration')
    add('<b>Score (%) = 100 x |predicted count - observed count| / observed count.</b> A reading is flagged when score is greater than or equal to X. X is scanned over the integer percentages1 through100.')
    story.append(T(['Observed','Predicted','Score','Decision at X=20%'],[['100','130','30%','Flag'],['100','110','10%','No flag'],['0','0','0% (defined extension)','No flag'],['0','Positive','Positive infinity','Flag']],[30*mm,30*mm,62*mm,W-122*mm]))
    heading('Operationalising the notes')
    add('The requested balance between correct anomaly detections, false alerts and missed anomalies is implemented by maximising validation F1. Ties prefer fewer false positives, then a larger threshold. Inspector1 validation labels alone determine X. Test labels never determine X; inspector2 uses the identical frozen threshold.')
    add('The notes contain both an inclusive equation and a strict illustrative pseudocode condition. This implementation consistently uses the inclusive equation. Correctly unflagged normal points count as true negatives; they are not counted as missed anomalies. These boundary and confusion-count choices have regression tests.')
    heading('Chronological inputs')
    add('Each section is split70% fitting,15% validation and15% testing. The 20 inputs are observations strictly before the target. Scaling is fitted on fitting observations only. Every input/target interval must be consecutive at15minute resolution; no missing value is filled. Earlier observed test readings are available for the next rolling one-step forecast.')
    heading('Calibration curves at T=140, seed42')
    figure('validation_thresholds.png',84*mm)
    add('Only validation F1 and false positives are plotted during threshold selection. A threshold at100% is at the edge of the requested grid; it does not establish that a larger threshold would be worse. Reusing validation counts for checkpoint selection and labels for calibration can make validation results optimistic; later tests remain separate.',True)

    page('2. Classical architecture reproduction')
    story.append(T(['Model','Implemented topology','Training'],[
        ['Current LSTM','20 past counts -> LSTM(32) -> linear scalar','Adam0.001, batch64,40epochs; best validation MSE'],
        ['Shared paper encoder','20 past counts -> LSTM(32) -> dense(4)','Reconstruction pretraining; identical encoder for both heads; frozen afterwards'],
        ['Paper scenario A','Encoder -> dense(16) -> ReLU -> linear scalar','Adam0.0005, batch32,20forecast epochs'],
        ['Paper scenario B','Encoder -> 4scalar timesteps -> LSTM(4) -> linear scalar','Adam0.0005, batch32,20forecast epochs']],[37*mm,82*mm,W-119*mm]))
    add('The autoencoder decoder follows Figure6: dense(4), then LSTM(32). This implementation repeats its code for20 output steps and uses a scalar linear readout to reconstruct the input sequence. Reconstruction uses mean squared error,20epochs and validation-based best-weight restoration.')
    add('Encoder seeds are independent of head size, ensuring the dense and recurrent heads see exactly the same pretrained representation for a given section/history/seed. The verifier checks equality of the saved encoder weights. No quantum layer or repeated quantum data encoding is used.')
    heading('Reproduced and adapted details')
    add('The layer topology follows Schetakis et al. (2025), Figures5,6 and8. Its paper uses Athens data at1.5minute resolution, whereas this study uses Melbourne counts at15minutes. The paper\'s fivefold GapKFold evaluation is replaced by a past-to-future chronology. Training-only z-scaling, decoder repetition/readout and hidden dense ReLU are declared implementation choices where the article does not specify full executable details.')
    add('This is a classical architecture reproduction on a new dataset, not a reproduction of the Athens numerical scores. The current LSTM keeps its existing architecture/optimizer but uses a fixed40epoch budget instead of the earlier patience7 stopping, so complete convergence histories are available.')
    heading('Primary source')
    add('<link href="https://doi.org/10.1038/s41598-025-04546-8" color="#165d7c">Schetakis et al., Quantum neural networks with data re-uploading for urban traffic time series forecasting, Scientific Reports15:19400 (2025).</link> Figures5,6 and8 provide the topology; the training section specifies Adam0.0005 and20point windows.')

    page('3. History, detection quality and compute cost')
    figure('method_learning_curves.png',176*mm)
    add('Section0185-E; fixed future validation/test targets at every T. Lines are means across seeds17,42,91; shading is the observed minimum-to-maximum range, not a confidence interval. F1, precision and recall use inspector1 labels. MAE measures count prediction. Lower forecast error does not guarantee better anomaly F1.',True)
    rows=[]
    for model,r in primary_summary.iterrows():rows.append([NAMES[model],f'{r.mae:.3f}',f'{r.test_f1_set1:.3f}',f'{r.test_precision_set1:.3f}',f'{r.test_recall_set1:.3f}'])
    story.append(T(['At T=140','MAE','F1','Precision','Recall'],rows,[68*mm,28*mm,25*mm,25*mm,W-146*mm]))
    add('T is a calendar lookback; gaps reduce observed training rows. Changing T also changes the age and seasonal composition of the fitting data, so this is not a pure causal sample-size effect. Model settings are fixed before these test curves; test performance does not choose T.',True)

    page('4. Epoch convergence and measured resources')
    figure('epoch_convergence.png',98*mm)
    add('Forecast-stage histories at T=140, averaged across three seeds. Values are MSE in training-standardised count units. The autoencoder reconstruction stage is saved separately in training_histories.csv and is included in paper-model training cost. Only validation MSE selects a checkpoint; test errors do not select an epoch.',True)
    rows=[]
    for model,g in main.groupby('model'):
        rows.append([NAMES[model],f'{g.best_epoch.mean():.1f}',f'{g.training_seconds.mean():.2f}',f'{g.training_peak_rss_mib.mean():.1f}',f'{g.extra_training_rss_mib.mean():.1f}',str(int(g.parameter_count.iloc[0]))])
    story.append(T(['Model','Best epoch','Train sec','Peak MiB','Extra MiB','Parameters'],rows,[58*mm,24*mm,25*mm,25*mm,25*mm,W-157*mm]))
    add('Training time includes feature/scaling preparation, fitting, validation prediction and threshold calibration. Paper models include their independent reconstruction training and embedding preparation. Library imports, final test prediction and file writes are excluded. Workers run serially, each in a fresh single-thread CPU process.')
    add('RAM is sampled process RSS every2ms. Absolute peaks include loaded libraries; extra MiB is the increase above the loaded baseline. Brief peaks can be missed. The paper heads have frozen encoders during regression. Parameter counts describe the deployed forecaster, including its encoder; the reconstruction decoder has additional training-only parameters. Timings describe this machine/run, not a universal speed ranking.')
    add('The models have different prescribed budgets:40current-LSTM epochs versus20reconstruction plus20forecast epochs for the paper models. Each paper trial includes independent encoder pretraining; the matched encoder is not reused to reduce its recorded cost. Across135trials there are90reconstruction stages and135forecast stages. Compare end-to-end costs alongside quality; training time is a cost rather than a traffic input.')

    page('5. Nine-section detection comparison')
    rows=[]
    for (site,model),g in multi.groupby(['site','model']):
        rows.append([site,NAMES[model],f'{g.mae.mean():.2f}',f'{g.test_f1_set1.mean():.3f}',f'{g.test_f1_set2.mean():.3f}',f'{g.threshold_pct.min():.0f}-{g.threshold_pct.max():.0f}'])
    story.append(T(['Section','Model','MAE','F1 set1','F1 set2','X range %'],rows,[23*mm,65*mm,21*mm,23*mm,23*mm,W-155*mm]))
    add('Each row averages three seeds. The X range is the selected validation threshold across those seeds.0185-E is the development history example at T=140; the other eight use full fitting history. Labels from the two inspectors can disagree, and the inspector2 threshold is not recalibrated.',True)
    add('Additional sections are fixed by SHA256(notes-method-v1:sectionID) ordering among the prior final-role allocation. No section is chosen by its new result. This small, previously examined historical sample cannot establish citywide or future-season generalisation.',True)

    page('6. Packaged detector and observed decisions')
    add(f'The packaged detector is <b>{esc(NAMES[deploy["model"]])}</b>, section{esc(deploy["site"])}, T={deploy["training_days"]}days, seed42, X={deploy["threshold_pct"]}%. Selection used validation F1, fewer validation false positives, fewer parameters and deterministic name/history ties. The test results below were read after that selection.')
    figure('selected_detection_example.png',111*mm)
    add('Predeclared display: the final seven calendar days of the test period, regardless of where labelled anomalies occur. Error values above200%, including infinity, are capped only for plotting. All numerical decisions use the uncapped scores.',True)
    rows=[]
    for label in [1,2]:rows.append([f'Inspector{label}']+[f'{selected[f"test_{metric}_set{label}"]:.0f}' for metric in ['tp','fp','fn','tn']]+[f'{selected[f"test_{metric}_set{label}"]:.3f}' for metric in ['precision','recall','f1']])
    story.append(T(['Labels','TP','FP','FN','TN','Precision','Recall','F1'],rows,[34*mm]+[(W-34*mm)/7]*7))
    z=zeros[(zeros.site==deploy['site'])&(zeros.model==deploy['model'])&(zeros.training_days==deploy['training_days'])&(zeros.seed==42)].iloc[0]
    add(f'The selected test has{int(z.observed_zero_intervals)}zero-count intervals;{int(z.flagged_zero_intervals)}are flagged, including{int(z.false_positive_zero_intervals)}false positives. These contribute to{int(z.all_false_positives)}total false positives. Full zero-count diagnostics are provided for every trial.',True)
    add('A high percentage error marks disagreement with the forecast. It does not identify a crash cause. Nonzero fractional predictions on a normal zero-count interval produce an infinite score under the stated rule; the reported counts expose this limitation.')

    page('7. Verification and running the project')
    add(f'The independent verifier replayed all{audit["trials"]}saved neural states and checked{audit["prediction_arrays_checked"]}validation/test arrays across{audit["sections"]}sections. Every check passed.')
    rows=[[key.replace('_',' '),'PASS' if value else 'FAIL'] for key,value in audit['checks'].items()]
    story.append(T(['Independent check','Outcome'],rows,[W-30*mm,30*mm]))
    add(f'The complete local synthetic regression suite passed{tests["tests_run"]}tests. Tests cover zero denominators, the inclusive threshold boundary, correct confusion counts, identical pretrained encoders, saved detector replay and wrong-section rejection. The packaged detector also reproduces its archived test predictions and decisions through the inference entry point. Source/protocol and saved-output hashes guard the saved run.')
    heading('VS Code and commands')
    add('Open the prepared project workspace. Run/Debug now includes the LSTM percentage-error detector, a fresh notes-method study and the method report. The selected model is installed in models/lstm_anomaly/0185-E/model.pt. Use the same .venv interpreter as the existing project.')
    for command in ['python lstm_anomaly_detect.py','python verify_lstm_anomaly.py','python analyse_lstm_anomaly.py','python build_lstm_anomaly_report.py --out results/lstm_anomaly_report.pdf']:
        add('<font name="Courier" size="8">'+esc(command)+'</font>',True)
    heading('Limits and sources')
    add('There is one chronology per section, three seeds and nine sections; some directions may be geographically related. Validation is reused for count-based checkpoint selection and label-based calibration. The1%-100%grid is finite; zero counts have the explicit infinite-error extension. Test periods are historical and have been examined before. The old117-section anomaly benchmark and2025unlabelled holiday/weather study are distinct experiments. No new quantum or verified-crash result is claimed.',True)
    add('<link href="https://doi.org/10.1038/s41598-025-04546-8" color="#165d7c">Schetakis architecture paper</link>; <link href="https://github.com/imaantaheri/AnoLT/tree/d2e927425b40235d881905ba6881112bcc017e43" color="#165d7c">pinned AnoLT source data</link>; <link href="https://github.com/BhanuTevathiaN12502791/QML-Time-Series-Analysis-IFN737-" color="#165d7c">project code and protocols</link>. OpenAI Codex assisted implementation, execution, verification and reporting.',True)
    out.parent.mkdir(parents=True,exist_ok=True)
    SimpleDocTemplate(str(out),pagesize=A4,rightMargin=17*mm,leftMargin=17*mm,topMargin=18*mm,bottomMargin=20*mm,
        title='LSTM forecast-error anomaly detection - notes method',author='Bhanu Tevathia').build(story,onFirstPage=footer,onLaterPages=footer)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=ROOT/'results/lstm_anomaly')
    p.add_argument('--out',type=Path,default=ROOT/'results/lstm_anomaly_report.pdf');a=p.parse_args()
    create(a.out,a.results);print(a.out)


if __name__=='__main__':main()
