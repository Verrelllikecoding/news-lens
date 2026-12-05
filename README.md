# NewsLens

Final project for COMP6140001 Data Mining (Group 4).

NewsLens sorts English news articles into four desks: World, Sports, Business, and Sci/Tech. We follow the KDD process on the AG News dataset, compare seven models, and turn the best one into a small Streamlit app. The case study is a fictional news site called WartaHub that wants to stop sorting articles by hand.

The app does not just give a category. It also gives a confidence score. If the score is high enough the article is filed automatically, and if not it goes to an editor. Our question was: which model works best, and how many articles can we file automatically while still being right at least 95% of the time?

## Team

| Name | Student ID |
|---|---|
| Adrian Marcello Budiman | 2802407300 |
| Hans Ewaldo Kristiawan | 2802406443 |
| Christian Verrell | 2802407080 |
| Raynald Arvan Lim | 2802404583 |
| Kenneth Sean Ternadi | 2802422245 |

## Folder structure

```
news-lens/
├── notebooks/
│   ├── newslens.ipynb      # EDA, preprocessing, TF-IDF, 6 classical models, evaluation, routing
│   └── distilbert.ipynb    # DistilBERT fine-tuning (needs a GPU)
├── models/                 # saved models used by the app
├── results/                # CSV results exported from the notebooks
├── samples/                # example CSV files for the batch feature
├── app.py                  # Streamlit app
├── preprocessing.py        # clean_text(), same function as in the notebooks
└── requirements.txt
```

## Dataset

AG News (Zhang, Zhao & LeCun, 2015), loaded from Hugging Face: https://huggingface.co/datasets/fancyzhx/ag_news

- 120,000 training articles and 7,600 test articles
- 4 balanced classes (30,000 per class in the training set)
- each article is a title plus a short description

Cleaned dataset (Google Drive): **(https://drive.google.com/drive/folders/1CUUqwe1q-KLLGiLXDxsT6PQkAcLKuQfO?usp=sharing)**

## Evaluation metrics

Our question has two parts, so we use metrics for each part.

**Part 1: Which model classifies best?**

| Metric | What it tells us | Why we use it |
|---|---|---|
| Macro-F1 (primary) | Average of the F1-score of each desk, every desk weighted equally | Used to rank models. It stays fair if real news is not balanced across desks. |
| Accuracy | Share of articles placed in the correct desk | Meaningful here because AG News is balanced (25% per class). On this test set it is almost equal to Macro-F1. |
| Precision (macro) | Of the articles sent to a desk, how many belong there | Shows how clean each desk's feed is. |
| Recall (macro) | Of the articles that belong to a desk, how many reach it | Shows which desks lose articles to other desks. |
| Confusion matrix | Which desks get mixed up | Used for error analysis (e.g. Business vs Sci/Tech). |

**Part 2: How much manual work can be removed safely?**

| Metric | What it tells us | Why we use it |
|---|---|---|
| Log-loss | How well predicted probabilities match reality (lower is better) | Routing relies on the confidence score, so the score must be trustworthy. |
| ROC-AUC (one-vs-rest) | How well the model ranks the correct desk above the others | Confidence must separate right from wrong predictions. |
| Coverage | % of test articles auto-filed (confidence ≥ threshold) | The amount of editorial work removed. |
| Auto-filed accuracy | Accuracy on auto-filed articles only | Must stay ≥ 95%. |

The 95% target is an assumption for the WartaHub case study, not a standard
value. The threshold for each model is the lowest one that keeps
auto-filed accuracy ≥ 95% **on the validation set**. It is then applied
unchanged to the test set.

**Deployment cost:** model size (MB), prediction time per article (ms), and
training time (s), because the best model on paper is not useful if the
newsroom cannot run it.

## What we did

1. **Data selection & EDA.** Class balance, text length, common words, and noise. We found that news-agency tags are not spread evenly (Reuters shows up in 18.5% of Business articles but only 4.8% of Sports articles) and that URLs appear almost only in Business and Sci/Tech. A model could learn these instead of the actual topic, so we removed them.
2. **Preprocessing.** `clean_text()` fixes HTML entities, removes HTML tags, URLs, emails and agency tags (Reuters, AP, AFP), then lowercases the text. After cleaning we removed 578 duplicates, 70 groups of identical texts with different labels, and 53 training articles that also appear in the test set. The test set was not changed.
3. **Transformation.** 90/10 stratified split into fit and validation sets (107,369 / 11,930). TF-IDF with 50,000 features (unigrams and bigrams), fitted on the fit set only. DistilBERT uses its own tokenizer with a max length of 128 tokens.
4. **Data mining.** Multinomial NB, Logistic Regression, Linear SVC, KNN, Decision Tree, Random Forest, and DistilBERT. Hyperparameters were tuned on the validation set. The test set was only used once at the end.
5. **Evaluation.** We evaluate on three levels, matching the two halves of our
   research question (which model is best, and how much editorial work can be
   removed safely): classification quality, probability quality, and
   deployment cost. See "Evaluation metrics" below for what each metric means
   and why we chose it.

## Results (test set)

| Model | Macro-F1 | Accuracy | Log-loss | ROC-AUC | Threshold | Auto-filed | Accuracy on auto-filed | ms / article | Size |
|---|---|---|---|---|---|---|---|---|---|
| DistilBERT | 0.938 | 0.938 | 0.215 | 0.991 | 0.70 | 97.4% | 94.9% | 0.67 (GPU) | 255 MB |
| Linear SVC | 0.918 | 0.918 | n/a | n/a | n/a | n/a | n/a | 0.0005 | 1.5 MB |
| Linear SVC (Calibrated) | 0.916 | 0.916 | 0.268 | 0.982 | 0.70 | 90.2% | 95.0% | 0.003 | 4.6 MB |
| Logistic Regression | 0.912 | 0.912 | 0.299 | 0.981 | 0.65 | 87.7% | 94.9% | 0.001 | 1.5 MB |
| Multinomial NB | 0.906 | 0.906 | 0.362 | 0.978 | 0.85 | 86.8% | 94.8% | 0.001 | 3.1 MB |
| KNN | 0.905 | 0.905 | 0.509 | 0.980 | 0.65 | 86.8% | 94.7% | 10.63 | 33 MB |
| Random Forest | 0.886 | 0.887 | 0.401 | 0.976 | 0.70 | 75.0% | 95.4% | 0.48 | 471 MB |
| Decision Tree | 0.812 | 0.812 | 6.758 | 0.875 | n/a | n/a | n/a | 0.004 | 2.1 MB |

**How to read this table**
- Macro-F1 ranks classification quality. DistilBERT is best.
- Linear SVC has no probability output (n/a), so it cannot be used for
  routing. That is why a calibrated version was added.
- Decision Tree's log-loss is very high because it almost always predicts
  probability 1.0, so its confidence cannot separate certain from uncertain
  articles. It never reached 95% at any threshold.
- DistilBERT is not chosen even though it has the best Macro-F1: its
  auto-filed accuracy (94.9%) is just below the 95% target, it is ~170x
  larger than Linear SVC, and it needs a GPU for speed.

The thresholds were picked on the validation set and then used as is on the test set. Linear SVC has no probability output, so it can't be used for routing (that is why we also made a calibrated version). Decision Tree never got to 95% accuracy at any threshold.

DistilBERT has the best Macro-F1, but it is about 170 times bigger than Linear SVC and needs a GPU to be fast. Our pick for WartaHub is **Linear SVC (Calibrated) with a 0.70 threshold**: it files about 90% of articles automatically at 95% accuracy and runs fine on a normal laptop.

Full numbers are in `results/final_comparison.csv`.

### Per-class results (DistilBERT)

| Desk | Precision | Recall | F1 |
|---|---|---|---|
| World | 0.964 | 0.926 | 0.944 |
| Sports | 0.979 | 0.990 | 0.984 |
| Business | 0.907 | 0.901 | 0.904 |
| Sci/Tech | 0.904 | 0.935 | 0.919 |

Sports is easy (distinct vocabulary). Business and Sci/Tech are the hardest
pair, since many stories fit both (e.g. tech company earnings).

## Running the notebooks

Both notebooks were made in Google Colab.

1. Run `notebooks/newslens.ipynb` first (Runtime > Run all). It saves the models and CSV files to Google Drive. The Random Forest tuning takes a while (around 30-45 minutes in total).
2. Then run `notebooks/distilbert.ipynb` with a T4 GPU. It reads `final_summary.csv` from the first notebook and adds DistilBERT to the final table.

## Running the app

Tested with Python 3.13 on Windows.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

If you use PowerShell, activate with `.\.venv\Scripts\Activate.ps1` instead.

Two model files are too big for GitHub (Random Forest and DistilBERT), so they are not in this repo. Download them from Google Drive and put them in the `models/` folder:

- `random_forest.joblib`: **(https://drive.google.com/drive/folders/1CUUqwe1q-KLLGiLXDxsT6PQkAcLKuQfO?usp=sharing)**
- `distilbert-agnews/` (whole folder): **https://drive.google.com/drive/folders/1CUUqwe1q-KLLGiLXDxsT6PQkAcLKuQfO?usp=sharing**

The app still works without them. Only those two options in the model list will show a "model file not found" message.

**In the app you can:**
- paste one article and see the predicted desk, the confidence score, and whether it would be auto-filed or sent to an editor
- upload a CSV (column `text`, or `title` + `description`) to classify many articles at once and download the results. If the CSV has a `label` column, the app also shows accuracy and a confusion matrix. There are example files in `samples/`.

## Limitations

- AG News is from 2004 and English only, so newer topics and other languages may not work well.
- Each article gets exactly one desk, even when a story fits two (for example tech company earnings).
- A threshold chosen on validation data is not guaranteed on new data. Logistic Regression, NB and KNN all went slightly under 95% on the test set.
- The 95% accuracy target is an assumed business requirement. A different
  newsroom may need a stricter or looser one.
- Macro-F1 and accuracy are almost identical on AG News because it is
  balanced. We report Macro-F1 for robustness, and results on imbalanced real
  news may differ.

## Links

- Presentation slides: **[add link here]**
- Demo video: **[add link here]**
