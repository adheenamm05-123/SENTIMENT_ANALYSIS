# Social Media Sentiment Analysis

A small Streamlit app and Jupyter notebook for exploring a social media sentiment dataset and classifying text as Positive, Negative, or Neutral.

## Run the Streamlit app

1. Install Python 3.9 or later.
2. Open a terminal in this project folder.
3. Install dependencies and launch the app:

   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```

The app expects `sentimentdataset.csv` beside `app.py`. It displays dataset summaries, baseline model scores, and a text prediction. Dataset labels are mapped to three polarity groups; labels outside that mapping are excluded from training. Direct word cues handle common short inputs, with a TF-IDF/Multinomial Naive Bayes model used otherwise.

## Notebook

Open `sentiment.ipynb` in Jupyter to explore the dataset and inspect the original-label baseline workflow.

## Project files

- `app.py` — Streamlit application
- `sentiment.ipynb` — exploratory notebook
- `sentimentdataset.csv` — input dataset
- `requirements.txt` — Python dependencies
