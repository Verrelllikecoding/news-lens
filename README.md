# NewsLens

Final project for COMP6140001 Data Mining (Group 4), Odd Semester 2026/2027.

NewsLens sorts English news articles into four desks: World, Sports, Business, and Sci/Tech. We follow the KDD process on the AG News dataset, compare seven models, and turn the best one into a small Streamlit app. The case study is a fictional news site called WartaHub that wants to stop sorting articles by hand.

The app does not just give a category. It also gives a confidence score. If the score is high enough the article is filed automatically, and if not it goes to an editor. Our question was: which model works best, and how many articles can we file automatically while still being right at least 95% of the time?

## Links

| What | Link |
|---|---|
| Presentation slides | https://docs.google.com/presentation/d/1EeQe5Phev06bf23n_xJUw6EGgC6cUK4uwY69JlZ0q8I/edit?usp=sharing |
| Demo video | https://drive.google.com/file/d/1VhOu--wh8bZvKwDUR5RMbM-5PYZ6v7Ps/view?usp=sharing |
| Live app (Streamlit Cloud) | https://news-lens-deployed.streamlit.app/ |
| Source code | https://github.com/Verrelllikecoding/news-lens |
| Dataset (original) | https://huggingface.co/datasets/fancyzhx/ag_news |
| Cleaned dataset | https://drive.google.com/drive/folders/1CUUqwe1q-KLLGiLXDxsT6PQkAcLKuQfO?usp=sharing |
| Big model files | https://huggingface.co/CVerrell/news-lens-models |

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

## How to run the app

Tested with Python 3.13 on Windows. The online version on Streamlit Cloud uses Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

If you use PowerShell, activate with `.\.venv\Scripts\Activate.ps1` instead. On Mac or Linux use `source .venv/bin/activate`.

Then open http://localhost:8501 in the browser.

**About the big models.** Random Forest (about 106 MB) and DistilBERT (about 255 MB) are too big for GitHub, so they are not in this repo. They are stored in our Hugging Face repo (https://huggingface.co/CVerrell/news-lens-models). You don't need to download them by hand: the first time you pick one of these models in the app, it downloads them automatically (needs internet, can take a minute). After that they are cached. The other models are already in `models/` and work offline.

**In the app you can:**
- paste one article (or click an example) and see the predicted desk, the confidence score, the probability of each desk, and whether the article would be auto-filed or sent to an editor
- change the model and the confidence threshold in the sidebar
- upload a CSV (column `text`, or `title` + `description`, max 5,000 rows) to classify many articles at once and download the results. If the CSV has a `label` column, the app also shows accuracy and a confusion matrix. There are example files in `samples/`.
- compare all models in the "Model comparison" tab

## How to run the notebooks

Both notebooks were made in Google Colab.

1. Run `notebooks/newslens.ipynb` first (Runtime > Run all). It saves the models and CSV files to Google Drive. The Random Forest tuning takes a while (around 30-45 minutes in total).
2. Then run `notebooks/distilbert.ipynb` with a T4 GPU. It reads `final_summary.csv` from the first notebook and adds DistilBERT to the final table.

## Dataset

AG News (Zhang, Zhao & LeCun, 2015), loaded from Hugging Face: https://huggingface.co/datasets/fancyzhx/ag_news

- 120,000 training articles and 7,600 test articles
- 4 balanced classes (30,000 per class in the training set)
- each article is a title plus a short description, in English, from around 2004

**License and usage.** AG News was collected by the ComeToMyHead academic news search engine and is shared for research and non-commercial use. We only use it for this course project. It contains public news text, no personal data.

## What we did (KDD process)

1. **Data selection & EDA.** Class balance, text length, common words, and noise. We found that news-agency tags are not spread evenly (Reuters shows up in 18.5% of Business articles but only 4.8% of Sports articles) and that URLs appear almost only in Business and Sci/Tech. A model could learn these instead of the actual topic, so we removed them.
2. **Preprocessing.** `clean_text()` fixes HTML entities, removes HTML tags, URLs, emails and agency tags (Reuters, AP, AFP), then lowercases the text. After cleaning we removed 578 duplicates, 70 groups of identical texts with different labels, and 53 training articles that also appear in the test set. Train went from 120,000 to 119,299 articles. The test set was not changed.
3. **Transformation.** 90/10 stratified split into fit and validation sets (107,369 / 11,930). TF-IDF with 50,000 features (unigrams and bigrams, English stop words removed), fitted on the fit set only. DistilBERT uses its own tokenizer with a max length of 128 tokens.
4. **Data mining.** Multinomial NB, Logistic Regression, Linear SVC, KNN, Decision Tree, Random Forest, and DistilBERT. Hyperparameters were tuned on the validation set. The test set was only used once at the end.
5. **Evaluation.** Classification quality, probability quality, confidence-based routing, and deployment cost. See the metrics below.

## Evaluation metrics

Our question has two parts, so we use metrics for each part.

**Part 1: Which model classifies best?**

| Metric | What it tells us | Why we use it |
|---|---|---|
| Macro-F1 (primary) | Average of the F1-score of each desk, every desk weighted equally | Used to rank models. It stays fair if real news is not balanced across desks. |
| Accuracy | Share of articles placed in the correct desk | Meaningful here because AG News is balanced (25% per class). |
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

The 95% target is an assumption for the WartaHub case study, not a standard value. The threshold for each model is the lowest one that keeps auto-filed accuracy ≥ 95% **on the validation set**. It is then applied unchanged to the test set.

**Deployment cost:** model size (MB), prediction time per article (ms), and training time (s), because the best model on paper is not useful if the newsroom cannot run it.

## Baseline and tuning

As baseline we first trained every classical model with simple default settings. A random guess would get 25% because the four classes are balanced. Tuning was done on the validation set (Macro-F1):

| Model | Baseline (default) | After tuning | Best setting |
|---|---|---|---|
| Linear SVC | 0.915 | 0.918 | C = 0.5 |
| Logistic Regression | 0.916 | 0.916 | C = 1 |
| Multinomial NB | 0.908 | 0.909 | alpha = 0.1 |
| KNN | 0.899 | 0.907 | k = 25, cosine, weights = distance |
| Random Forest | 0.828 | 0.888 | 100 trees |
| Decision Tree | 0.654 | 0.811 | no max depth |

DistilBERT (`distilbert-base-uncased`) was fine-tuned for 3 epochs, learning rate 2e-5, batch size 16, on a T4 GPU. The best epoch was picked by validation Macro-F1.

## Results (test set)

| Model | Macro-F1 | Accuracy | Log-loss | ROC-AUC | Threshold | Auto-filed | Accuracy on auto-filed | ms / article | Size |
|---|---|---|---|---|---|---|---|---|---|
| DistilBERT | 0.938 | 0.938 | 0.215 | 0.991 | 0.70 | 97.4% | 94.9% | 0.67 (GPU) | 255 MB |
| Linear SVC | 0.918 | 0.918 | n/a | n/a | n/a | n/a | n/a | 0.0005 | 1.5 MB |
| **Linear SVC (Calibrated)** | 0.916 | 0.916 | 0.268 | 0.982 | 0.70 | 90.2% | 95.0% | 0.003 | 4.6 MB |
| Logistic Regression | 0.912 | 0.912 | 0.299 | 0.981 | 0.65 | 87.7% | 94.9% | 0.001 | 1.5 MB |
| Multinomial NB | 0.906 | 0.906 | 0.362 | 0.978 | 0.85 | 86.8% | 94.8% | 0.001 | 3.1 MB |
| KNN | 0.905 | 0.905 | 0.509 | 0.980 | 0.65 | 86.8% | 94.7% | 10.63 | 33 MB |
| Random Forest | 0.886 | 0.887 | 0.401 | 0.976 | 0.70 | 75.0% | 95.4% | 0.48 | 471 MB |
| Decision Tree | 0.812 | 0.812 | 6.758 | 0.875 | n/a | n/a | n/a | 0.004 | 2.1 MB |

**How to read this table**
- Macro-F1 ranks classification quality. DistilBERT is best.
- Linear SVC has no probability output (n/a), so it cannot be used for routing. That is why we also made a calibrated version (sigmoid calibration, 3-fold, on the fit set only).
- Decision Tree's log-loss is very high because it almost always predicts probability 1.0, so its confidence cannot separate certain from uncertain articles. It never reached 95% at any threshold.
- Logistic Regression, NB, KNN and DistilBERT reached 95% on validation but went slightly under 95% on the test set. A threshold from validation is an estimate, not a guarantee.

**Our pick for WartaHub is Linear SVC (Calibrated) with a 0.70 threshold.** It files about 90% of articles automatically at 95% accuracy, it is only 4.6 MB, and it runs fine on a normal laptop. DistilBERT has the best Macro-F1, but it is about 55 times bigger than the calibrated Linear SVC, needs a GPU to be fast, and its auto-filed accuracy (94.9%) is just below the target.

Full numbers are in `results/final_comparison.csv` and `results/routing_results.csv`.

### Per-class results (DistilBERT)

| Desk | Precision | Recall | F1 |
|---|---|---|---|
| World | 0.964 | 0.926 | 0.944 |
| Sports | 0.979 | 0.990 | 0.984 |
| Business | 0.907 | 0.901 | 0.904 |
| Sci/Tech | 0.904 | 0.935 | 0.919 |

Sports is easy (distinct vocabulary). Business and Sci/Tech are the hardest pair, since many stories fit both (e.g. tech company earnings). Linear SVC shows the same pattern.

## Limitations

- AG News is from 2004 and English only, so newer topics and other languages may not work well.
- Each article gets exactly one desk, even when a story fits two (for example tech company earnings).
- A threshold chosen on validation data is not guaranteed on new data.
- The 95% accuracy target is an assumed business requirement. A different newsroom may need a stricter or looser one.
- Macro-F1 and accuracy are almost identical on AG News because it is balanced. Results on imbalanced real news may differ.

## References

- Zhang, X., Zhao, J., & LeCun, Y. (2015). Character-level convolutional networks for text classification. *Advances in Neural Information Processing Systems 28*. (AG News dataset)
- Fayyad, U., Piatetsky-Shapiro, G., & Smyth, P. (1996). From data mining to knowledge discovery in databases. *AI Magazine, 17*(3), 37-54.
- Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. *arXiv:1910.01108*.
- Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. *Advances in Large Margin Classifiers*, 61-74.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830.
- Wolf, T., et al. (2020). Transformers: State-of-the-art natural language processing. *Proceedings of EMNLP 2020: System Demonstrations*, 38-45.

We used these libraries and models as they are: scikit-learn, pandas, NumPy, Matplotlib, Hugging Face `datasets` and `transformers`, the pretrained `distilbert-base-uncased` model, PyTorch, Streamlit, and Altair. The cleaning rules, the routing policy, the evaluation and the app are our own work.
