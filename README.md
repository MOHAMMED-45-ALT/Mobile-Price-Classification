# Mobile Price Classification

Data Mining course project. The goal is to predict the price range of a phone (0 Low, 1 Medium, 2 High, 3 Very high) from its specs like RAM, battery power, screen size, etc.

## Dataset

Mobile Price Classification from Kaggle: https://www.kaggle.com/datasets/iabhishekofficial/mobile-price-classification

I used `train.csv`: 2,000 phones, 20 features and the target `price_range`. There are 500 phones in each class, with no missing values and no duplicates.

## What I did

1. Loaded the data and checked missing values, duplicates and class counts
2. Split it 80% train (1600) and 20% test (400) with `stratify=y` and `random_state=42`
3. Scaled the features with MinMaxScaler (fit on the training data only)
4. Trained 10 algorithms with default settings and compared them
5. Tuned every algorithm with GridSearchCV (cv=5, scoring=accuracy)
6. Picked the best model by its cross-validation score (training data only)
7. Used the test set only for the final evaluation of all models and of the best one

Algorithms: Logistic Regression, SVM, KNN, Decision Tree, Random Forest, Gradient Boosting, AdaBoost, Naive Bayes, LDA, MLP

## Results

### Scores after tuning (test set, 400 phones)

| Model               | Accuracy | Precision | Recall | F1     | CV accuracy |
| ------------------- | -------- | --------- | ------ | ------ | ----------- |
| Logistic Regression | 98.25%   | 98.30%    | 98.25% | 98.25% | 96.25%      |
| SVM                 | 96.75%   | 96.75%    | 96.75% | 96.75% | 95.94%      |
| MLP                 | 96.00%   | 96.07%    | 96.00% | 96.01% | 94.25%      |
| LDA                 | 95.50%   | 95.56%    | 95.50% | 95.52% | 93.44%      |
| Gradient Boosting   | 93.00%   | 92.98%    | 93.00% | 92.99% | 89.75%      |
| Random Forest       | 87.75%   | 87.71%    | 87.75% | 87.73% | 87.06%      |
| Decision Tree       | 83.00%   | 83.19%    | 83.00% | 83.02% | 82.87%      |
| Naive Bayes         | 81.25%   | 81.34%    | 81.25% | 81.27% | 80.00%      |
| AdaBoost            | 74.75%   | 74.30%    | 74.75% | 74.04% | 73.75%      |
| KNN                 | 47.50%   | 47.80%    | 47.50% | 47.07% | 42.81%      |

### Best model: Logistic Regression (C = 1000)

It got the highest cross-validation accuracy (96.25%) and 98.25% accuracy on the test set (393 of 400 phones are right). All 7 mistakes are between neighbouring price ranges.

Before tuning the best model on the test set was LDA (95.50%). After tuning, Logistic Regression is the best. Tuning helped AdaBoost (49.00% to 74.75%), SVM (86.00% to 96.75%) and MLP (93.50% to 96.00%) the most. KNN stays the weakest.

## Files

- `milestone2.py` - the code (data check, 10 algorithms, tuning, best model, charts)
- `milestone3_results.csv` - scores of all models before and after tuning
- `requirements.txt` - libraries needed

## How to run

1. Download `train.csv` from the Kaggle link and put it in the same folder as the code
2. Install the libraries:

   ```
   pip install -r requirements.txt
   ```

3. Run:

   ```
   python milestone2.py
   ```

The charts (confusion matrix and the results bar chart) are shown on the screen when the code runs. They are not saved as files.
