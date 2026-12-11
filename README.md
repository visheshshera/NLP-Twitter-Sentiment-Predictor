# Tweet Sentiment Analysis

A multiclass NLP project that classifies tweets into **Negative, Neutral, or Positive** sentiment using text preprocessing, TF-IDF, and traditional machine learning models.

## Dataset

- **Source:** [MTEB Tweet Sentiment Extraction](https://huggingface.co/datasets/mteb/tweet_sentiment_extraction) on Hugging Face
- **Total records:** 30,164 tweets
- **Training set:** 26,732 tweets
- **Test set:** 3,432 tweets
- **Classes:** Negative (28.68%), Neutral (40.02%), Positive (31.30%) in the training set

## Project Structure

```text
.
├── app.py
├── notebook.ipynb
├── requirements.txt
├── sentiment_pipeline.pkl
├── stopwords.json
└── README.md
```

| File                     | Purpose                                                       |
| ------------------------ | ------------------------------------------------------------- |
| `app.py`                 | Application for sentiment prediction                          |
| `notebook.ipynb`         | EDA, preprocessing, model training, comparison and evaluation |
| `requirements.txt`       | Project dependencies                                          |
| `sentiment_pipeline.pkl` | Saved TF-IDF and Logistic Regression pipeline                 |
| `stopwords.json`         | Custom stopword list used during preprocessing                |

## Workflow

1. **EDA:** Inspect class distribution, tweet lengths and frequent words.
2. **Text cleaning:** Lowercase text; remove URLs, mentions and HTML entities; normalize repeated characters; remove stopwords; apply Porter stemming.
3. **Negation handling:** Preserve negation terms such as `no`, `not`, and `never` during stopword removal.
4. **Feature extraction:** TF-IDF with `max_features=3000` and `ngram_range=(1, 2)` (unigrams and bigrams).
5. **Model comparison:** Logistic Regression, Linear SVC and Multinomial Naive Bayes.
6. **Tuning:** Tune the best baseline model using `RandomizedSearchCV`.
7. **Evaluation:** Evaluate the tuned model once on the held-out test set.

TF-IDF is included inside the scikit-learn pipeline, so it is fitted within each cross-validation training fold rather than before cross-validation.

## Model Evaluation

Baseline models were compared using **5-fold Stratified Cross-Validation**. Macro F1 was the primary selection metric.

### Baseline cross-validation results

| Model                   | Accuracy | Macro F1 |
| ----------------------- | -------: | -------: |
| Logistic Regression     |   0.6976 |   0.6990 |
| Linear SVC              |   0.6881 |   0.6902 |
| Multinomial Naive Bayes |   0.6484 |   0.6452 |

Logistic Regression achieved the highest baseline Macro F1 and was selected for tuning.

### Hyperparameter tuning

`RandomizedSearchCV` tested 20 parameter configurations with 5-fold stratified cross-validation (100 fits).

- Best `C`: `0.3725`
- Best `class_weight`: `balanced`
- Best cross-validation Macro F1: **0.7040**

### Final test results

| Metric          |      Score |
| --------------- | ---------: |
| Accuracy        | **0.7136** |
| Macro Precision |     0.7177 |
| Macro Recall    |     0.7182 |
| Macro F1        | **0.7176** |
| Weighted F1     |     0.7139 |

Per-class test F1:

| Class    | F1-score | Support |
| -------- | -------: | ------: |
| Negative |     0.71 |     983 |
| Neutral  |     0.67 |   1,375 |
| Positive |     0.77 |   1,074 |

## Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/visheshshera/NLP-Twitter-Sentiment-Predictor
cd NLP-Twitter-Sentiment-Predictor
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\\Scripts\\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the application

```bash
python app.py
```

Keep `sentiment_pipeline.pkl` and `stopwords.json` in the expected locations configured in `app.py`.

## Tech Stack

Python · pandas · NumPy · NLTK · scikit-learn · Matplotlib · Seaborn · WordCloud · Hugging Face Datasets

## Key Learnings

- Text normalization and stemming for short, informal social-media text.
- TF-IDF feature extraction with unigram and bigram features.
- Comparing linear and probabilistic classifiers for text classification.
- Stratified cross-validation and Macro F1-based model selection.
- Hyperparameter tuning and evaluation on a separate test set.
- Saving and reusing a fitted scikit-learn pipeline.
