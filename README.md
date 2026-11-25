# CricPredict AI
Python 3.11 recommended. Download JSON ZIP archives from https://cricsheet.org/downloads/ (international and domestic competitions; coverage varies). Start with a single format archive. Do not extract it. 

Windows PowerShell:
```
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py data.zip
streamlit run app.py
```
Multiple archives: `python train.py odi.zip t20.zip test.zip`. Use only trusted model.joblib files. Keep archive data out of Git. Model and history are created locally, not included. For Streamlit Community Cloud, upload source and a trained model.joblib to a GitHub repository (check file size limits and data license), select app.py at https://share.streamlit.io. Use identical dependency versions from `pip freeze` for deployment. For large artifacts use a private object store or a server with persistent disk. No live deployment is included.

Training uses prior bowling volume to estimate five bowlers from the historical opposition XI, not actual future deliveries. Inference accepts five user-selected bowlers. Alphabetical slot ordering is consistent but imperfect; improve with permutation-invariant aggregation and known pre-match lineups. Names are not canonical IDs; resolve aliases using Cricsheet registry before production. Venue mean is a proxy, not observed pitch. Weather, bowling style, actual pitch, home/away and forecast uncertainty are extension tasks, not implemented. No claimed accuracy until training. Test split is chronological; matches ending on or after prediction day are excluded from features. Test innings predictions may use earlier completed test matches, matching rolling deployment. Final model refits all data. Batting position is reconstructed from appearance order; expected position must be supplied at inference. DNB excluded. No live score or odds. 
