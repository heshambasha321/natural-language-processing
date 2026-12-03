# COVID-19 Tweet Sentiment (RNN, BiLSTM, DistilBERT)

## Files
- `NLP_Sentiment_Analysis.ipynb` - full notebook (data, preprocessing, 3 models, evaluation, saving)
- `app.py` - Streamlit app
- `requirements.txt`
- `saved_models/` - created by the notebook (also zipped as `saved_models.zip`)

## How to run
1. Put `Corona_NLP_train.csv` and `Corona_NLP_test.csv` in the same folder as the notebook.
2. `pip install -r requirements.txt`
3. Run the notebook top to bottom. DistilBERT is slow on CPU, so use a GPU (e.g. Google Colab) if you can.
   Set `QUICK_RUN = True` in the first cell to test everything on a small sample.
4. Start the app from the same folder:
   `streamlit run app.py`
5. Take a screenshot of the app for the submission.
