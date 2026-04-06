"""
src/training/train_churn.py
-----------------------------
End-to-end training pipeline for customer churn prediction.

Dataset : data/customer_churn.csv
         500 rows | 9 columns | 10.6% churn rate

Run
---
  python src/training/train_churn.py

Output
------
  artefacts/churn_model.pkl
  artefacts/churn_preprocessor.pkl
"""

import logging
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data_processing.churn_preprocessor import ChurnPreprocessor, load_churn_data
from src.models.churn_model import (
    build_churn_model,
    evaluate_churn_model,
    feature_importances,
    save_model,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DATA_PATH             = "data/customer_churn.csv"
MODEL_SAVE_PATH       = "artefacts/churn_model.pkl"
PREPROCESSOR_SAVE_PATH = "artefacts/churn_preprocessor.pkl"

TEST_SIZE   = 0.20    # 80/20 split → 400 train / 100 test
RANDOM_SEED = 42
CV_FOLDS    = 5       # Stratified K-Fold cross-validation


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def main() -> None:
    logger.info("=== Churn Model Training Pipeline ===")

    # 1. Load data ---------------------------------------------------------
    df = load_churn_data(DATA_PATH)
    logger.info(
        "Churn rate: %.1f%% (%d out of %d customers)",
        df["Churn"].mean() * 100,
        df["Churn"].sum(),
        len(df),
    )

    # 2. Split BEFORE preprocessing (prevents data leakage) ---------------
    from sklearn.model_selection import train_test_split
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        stratify=df["Churn"],
        random_state=RANDOM_SEED,
    )
    logger.info("Split: %d train / %d test", len(train_df), len(test_df))

    # 3. Preprocess --------------------------------------------------------
    preprocessor = ChurnPreprocessor()
    X_train, y_train = preprocessor.fit_transform(train_df)
    X_test           = preprocessor.transform(test_df)
    y_test           = test_df["Churn"].to_numpy(dtype=np.int32)

    logger.info("Feature matrix shape: %s", X_train.shape)
    logger.info("Features: %s", preprocessor.feature_names)

    # 4. Cross-validation --------------------------------------------------
    model = build_churn_model("random_forest")
    cv    = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")

    logger.info(
        "Cross-validation ROC-AUC: %.3f ± %.3f",
        cv_scores.mean(),
        cv_scores.std(),
    )

    # 5. Final fit on full training set ------------------------------------
    model.fit(X_train, y_train)

    # 6. Test set evaluation -----------------------------------------------
    metrics = evaluate_churn_model(model, X_test, y_test)

    logger.info("Test Accuracy : %.3f", metrics["accuracy"])
    logger.info("Test ROC-AUC  : %.3f", metrics["roc_auc"])

    # 7. Feature importances -----------------------------------------------
    importances = feature_importances(model, preprocessor.feature_names)
    logger.info("Top 5 feature importances:")
    for item in importances[:5]:
        logger.info("  %-22s %.4f", item["feature"], item["importance"])

    # 8. Save artefacts ----------------------------------------------------
    save_model(model, MODEL_SAVE_PATH)
    import pickle
    Path(PREPROCESSOR_SAVE_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(PREPROCESSOR_SAVE_PATH, "wb") as f:
        pickle.dump(preprocessor, f)

    logger.info("Artefacts saved. Training complete.")


if __name__ == "__main__":
    main()
