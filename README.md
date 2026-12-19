# Heart Disease Prediction

Can routine clinical tests predict heart disease, and which tests matter most? I used LASSO logistic regression to answer both. It gets 85% accuracy on the test set using 10 of the 13 measurements.

Python · scikit-learn · pandas · matplotlib · Imperial College London, Year 1 data-science coursework

![Training and validation accuracy as C is varied, with the selected C = 0.3 marked](docs/img/fig1_accuracy_vs_c.png)

## At a glance

| Test set (60 patients) | Score |
|---|---|
| Accuracy | **0.850** |
| Recall (diseased patients correctly caught) | **0.821** |
| Precision | **0.852** |

- The public dataset had two serious problems: 70% of its rows were duplicates, which inflates every score, and its disease labels were the wrong way round. I fixed both before training.
- The model is tuned for recall, because missing a sick patient is much worse than a false alarm.
- LASSO dropped 3 of the 13 measurements, and the strongest predictors left (blocked arteries, stress-test results) match what's already known in cardiology.
- Running the code reproduces the report's results exactly, to three decimal places.

## How it works

- Data: the UCI Cleveland Heart Disease dataset from Kaggle. Removing exact duplicates and out-of-range codes took it from 1,025 rows to 296, and I swapped the inverted labels back.
- Split: 60/20/20 stratified train/validation/test (177/59/60 patients) with a fixed seed, and features standardised on the training set only.
- Tune: logistic regression with an L1 penalty, sweeping C from 0.01 to 10 and scoring accuracy and recall on the validation set. C = 0.3 was the smallest value that did well on both.
- Test: the model was refitted at C = 0.3 and evaluated once on the held-back test set.

More on the cleaning, the method, the full results and every coefficient in [docs/DETAILS.md](docs/DETAILS.md).

## Limitations

- The test set contains only 60 patients, so the performance estimates carry real uncertainty and could shift with a different split.
- A recall of 0.821 still means roughly one diseased patient in five would be missed. That could help a doctor, but it's well short of what you'd need to use it on its own in a clinic.
- The dataset omits major risk factors such as smoking and family history, which limits how far the findings generalise.

## Run it

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python src/prepare_data.py     # data/heart.csv -> data/heart_cleaned.csv (296 rows)
python src/lasso_pipeline.py   # tuning curves + final test metrics
```

## About

Year 1 group coursework for MEng Design Engineering at Imperial College London. The group compared four models (LASSO logistic regression, decision tree, SVM, random forest) on the same cleaned data. This repository reproduces the LASSO section, which was my part.

Dataset: [Heart Disease (Cleveland), UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/45/heart+disease) (Detrano et al.), obtained through Kaggle.

---

<sub>Built by <b>Mustafa Suleman</b>, MEng Design Engineering, Imperial College London · <a href="https://github.com/Mustafa-OS">More projects</a> · <a href="https://www.linkedin.com/in/mustafaosuleman/">LinkedIn</a></sub>
