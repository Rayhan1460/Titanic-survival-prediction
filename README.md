# Titanic Passenger Survival Prediction — CIS313

MD Rayhan Parvaz · 242-16-007

An upgraded multi-page local dashboard based on the supplied 32-cell Kaggle notebook. The frontend is HTML, CSS and JavaScript. The backend is Python's standard HTTP server with Pandas and Scikit-learn. No Flask, Node.js, API key, account, or external web service is required.

## Windows / VS Code — চালানোর নিয়ম

1. ZIP extract করো। `Titanic_Website` folder-টি VS Code → File → Open Folder দিয়ে খোলো।
2. Python 3.12 install থাকতে হবে (নতুন environment তৈরির জন্য)। প্রথমবার package install করতে internet লাগবে।
3. VS Code → Terminal → New Terminal। নিচের command চালাও (PowerShell বা CMD):

   ```powershell
   .\START_WINDOWS.bat
   ```

4. Browser automatically open হবে। না হলে `http://127.0.0.1:8000` browser-এ খোলো।
5. Website বন্ধ করতে terminal-এ Ctrl+C চাপো। পরেরবার একই command দিলে packages আবার install হবে না।

Alternative manual setup (Windows PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

macOS / Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

If port 8000 is in use, run `python app.py --port 8001` with your virtual environment's Python. Open the matching URL. Do not open index.html directly for predictions; use the Python server. For F5 in VS Code, install Microsoft's Python extension and select the `.venv` interpreter.

## Presentation / viva walkthrough

- Dashboard: explain the binary target and seven features.
- Live prediction: use the default passenger, click Predict, see Survived (1). Change one input and compare. The displayed vote share is the fraction of five neighbors, **not a calibrated real-world survival probability**.
- Dataset Analysis: view head, tail, describe, missing values, dtypes and the three original charts.
- Dataset Analysis / Preprocessing: numerical median + scaling; categorical most-frequent + one-hot encoding.
- Model Performance: KNN, Decision Tree, Random Forest; validation metrics, CV, confusion matrices and class reports.
- Hyperparameter Tuning: compare all 18 experiments, and explain why the original K=5 model was kept despite K=17 winning CV.
- Responsible AI: compare male/female recall; view KNN permutation importance and separate original Random Forest feature importance.
- System Architecture: show how the website form calls the actual trained model.
- About Project / Final submission: explain the sample Kaggle CSV and notebook source.
- Notebook & Resources: inspect the original source and saved outputs by cell number.

## Dashboard v2 upgrade

- Nine dedicated feature views with browser history navigation, responsive layout, saved light/dark theme, and a wider Viva mode.
- Model metric selector, dashboard summary, real prediction with five-neighbor vote visualization and two sample input presets.
- Kaggle notebook link supplied by the student: https://www.kaggle.com/code/rayhan24216007/titanic-survival-prediction-simple-ml-pipeline (public access not verified).
- Existing installation: stop the old server with Ctrl+C, then replace only the old `static` folder with the upgraded `static` folder. Keep your working `.venv` and run `.\.venv\Scripts\python.exe app.py`. Alternatively extract the complete upgraded ZIP into a new folder and use the updated START_WINDOWS.bat.
- Model, dataset, original notebook and experiment JSON are unchanged from the prior project ZIP.

## Reproducibility and data provenance

- `notebook/original_titanic.ipynb` is the exact supplied notebook, unchanged. Its Kaggle paths require Kaggle's original environment and data if run directly.
- `data/train.csv` is a locally available copy of the public Titanic training CSV shipped as example data with Gradio (`gradio/media_assets/data/titanic.csv`). It has 891 rows and 12 columns. Its head/tail, missing counts, model accuracy, CV, AUC, 18 grid-search scores and example prediction were verified against the supplied notebook. It is not claimed to be a byte-for-byte copy of the user's original Kaggle file (which was not attached).
- Original dataset: https://www.kaggle.com/competitions/titanic/data
- `train.py` reproduces all three model experiments, tuning and the two additional responsible-AI analyses. Run with the virtual environment Python to regenerate `static/results.json`. It may take a little time because of cross-validation and grid search. The bundled results were generated with scikit-learn 1.8.0, pandas 2.2.3 and numpy 2.3.5. See the JSON for SHA-256 of the bundled CSV.
- `app.py` fits the final KNN pipeline on all 891 records on startup. The website makes actual predictions; the summary dashboard uses precomputed experiment results. It does not require Kaggle or internet at runtime after setup.
- The latest uploaded notebook contains 32 cells. Gender-wise evaluation and KNN permutation importance appeared in later screenshots, not this file; these analyses are reproduced in `train.py` using the validation-fit KNN. RF feature importance and original plot images are separately preserved.
- The official 418-row Kaggle test.csv was not attached and is not bundled. To recreate a full submission, download it from Kaggle and run `python submission.py path/to/test.csv` using the venv interpreter. The site includes the original saved five-row preview, not fabricated test results. The public leaderboard score is not saved in this notebook; the website does not claim it as verified.
- Model selection uses the same validation set that is reported, so the results are not an independent final test. Historic patterns, sample imbalance and limited data restrict generalization. For education/research, not emergency decisions.
- Website implementation was created with ChatGPT assistance; disclose that assistance according to your instructor's requirements.

## Main files

```
app.py                       local web server and prediction API
model.py                     model and preprocessing definitions
train.py                     reproduce metrics, tuning, fairness and explanations
submission.py                optional official test.csv prediction export
requirements.txt             pinned Python packages
START_WINDOWS.bat            first-time setup and launch
static/                      website frontend, results and evidence plots
data/train.csv               verified matching training dataset copy
notebook/original_titanic.ipynb  supplied notebook unchanged
```

## Validation performed

- Recomputed the experiment metrics and matched the uploaded notebook.
- Python compilation and JavaScript syntax checks passed.
- Local HTTP API tested: sample passenger returns Survived, alternate passenger returns Not Survived, optional missing values are handled, and invalid negative age is rejected. Static resources and downloads returned HTTP 200.
- Full interactive browser testing could not be completed in the build environment because its browser blocks local-server navigation. Open the website in your own browser to check the layout and interactions.

## V2 validation

- Python HTTP server started successfully. Static resources and notebook/CSV downloads returned HTTP 200.
- Real API predictions verified for both input presets: Survived (5/5 votes) and Not Survived (0/5 votes).
- All nine navigation targets, HTML IDs, image paths and JavaScript syntax checked. Model, data, experiment outputs and backend files are byte-identical to v1.
- Interactive browser testing was attempted but localhost browser navigation is blocked by the build environment. Windows launcher was revised but not executed on Windows here.
