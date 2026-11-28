# LAB 6 – Turning ML Models into Apps Using Streamlit: Step by Step

**Goal:** turn the trained Lab 5 models into an interactive web app.

## Setup (once)
1. Open a terminal **inside this `lab6` folder**.
2. Create and activate a virtual environment: `python -m venv venv`, then Windows `venv\Scripts\activate` / Mac-Linux `source venv/bin/activate`
3. Install: `pip install -r requirements.txt`

## Steps
1. **Prepare the models.** Lab 5 saved them with `joblib.dump(model, "models/regression_model.pkl")` (and the classification one). This folder already has copies in `models/` and `outputs/`. If you re-ran Lab 5 or changed the dataset, copy `../lab5/models/*` and `../lab5/outputs/*` here again.
   (For a TensorFlow model the lab uses `model.save("model.keras")` – that is what Lab 7 does.)
2. **Look at `app.py`.** The flow is: load the model → show inputs (`st.number_input`, `st.selectbox`) → on `st.button("Predict")` call `model.predict()` → show the result. The input form is built automatically from `models/*_schema.json`.
3. **Run locally:** `streamlit run app.py` and open http://localhost:8501 (if `streamlit` isn't found: `python -m streamlit run app.py`).
4. **Test it.** In each tab change the inputs, click **Predict**, and open "Model performance". Take screenshots for your report.
5. **Deploy to Streamlit Cloud (optional)**
   1. Create a public GitHub repository.
   2. Upload `app.py`, `requirements.txt`, `models/`, `outputs/`. In `requirements.txt` pin your scikit-learn version (check with `pip show scikit-learn`, e.g. `scikit-learn==1.5.2`) so the `.pkl` files load.
   3. Go to https://share.streamlit.io → sign in with GitHub → **Create app** → pick the repo, branch `main`, main file `app.py` → **Deploy**.
   4. Share the `.streamlit.app` URL in your presentation.

## Troubleshooting
- "Model files not found" → run the Lab 5 scripts and copy `models/` and `outputs/` here.
- Error loading the `.pkl` after a scikit-learn upgrade → re-run Lab 5 and copy again.
- Port busy → `streamlit run app.py --server.port 8502`
