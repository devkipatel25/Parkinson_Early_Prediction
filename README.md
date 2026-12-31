# Parkinson's Detection from Voice Measurements

A machine learning project that classifies whether a person has Parkinson's disease using voice measurements (jitter, shimmer, pitch variation, and more). It includes a Streamlit web app so the model can be tried in the browser without running any code.

**Live demo:** [paste your streamlit.app link here after deploying]

> This is a learning project, not a medical or diagnostic tool.

## Dataset
- UCI Oxford Parkinson's Disease dataset (Little et al., 2007)
- 195 voice recordings, 22 voice features
- 147 recordings labelled Parkinson's, 48 healthy

## Method
1. Explored the data and checked the class balance
2. Split into 80% training (156 rows) and 20% test (39 rows)
3. Standardized the features with `StandardScaler`
4. Trained an SVM classifier (linear kernel)
5. Combined the scaler and the model into one scikit-learn `Pipeline` and saved it with `joblib`

## Results
| | Accuracy |
|---|---|
| Train | 88.5% |
| Test | 87.2% |

For reference, always predicting "Parkinson's" would give about 75% on this dataset, so the model is better than that baseline, but not by a huge margin.

## Streamlit app
The app has three tabs:
- **Dataset sample:** pick one of the 39 test rows the model never saw and compare its prediction with the true label
- **Manual input:** type your own values for the 22 features
- **Upload CSV:** predict many rows at once and download the results

## Run it locally
```
pip install -r requirements.txt
python -m streamlit run app.py
```

## Files
- `app.py`: Streamlit app
- `pd_model.joblib`: trained pipeline (scaler + SVM)
- `parkinsons_data.csv`: dataset

## Limitations
- The dataset is small (195 rows from only a few dozen people), so results can change a lot depending on the split.
- Each person has several recordings, and I used a random split, so recordings from the same person may appear in both train and test. This can make the accuracy look better than it would be on new people.
- The results are not clinically validated.

## Next steps
- Evaluate with a split by patient so no person appears in both train and test
- Compare against a published study that uses the same dataset
- Try other models and report more metrics (precision, recall, ROC-AUC)

## Credits
- Dataset: Little, M.A., McSharry, P.E., Roberts, S.J., Costello, D.A.E., Moroz, I.M. (2007). *Exploiting Nonlinear Recurrence and Fractal Scaling Properties for Voice Disorder Detection.* BioMedical Engineering OnLine, 6:23.
- Baseline workflow followed from [name of the YouTube tutorial and channel, with link]; extended with a pipeline, saved model and Streamlit app.
