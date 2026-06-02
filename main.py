import warnings

warnings.filterwarnings("ignore") # silence this if making big changes

#------------------------------------------------------------------------
# Libraries for preprocessing
#------------------------------------------------------------------------

import os
import random
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import mode
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

DATA_DIR = "../data/"
RESULTS_DIR = "../results/3_class/"
ZSFG_TABULAR_FILE = "pt_demographics_final_v2_binerized.csv"
TABULAR_FEATURES = ["age_of_arrest", "Gender", "OHCA", "shockable_rhythm"]

sys.path.insert(0, DATA_DIR)
sys.path.insert(0, RESULTS_DIR)

from preprocessing_functions_Sophie import ds_prep, join_fields, lemma

#------------------------------------------------------------------------
# Libraries for modeling
#------------------------------------------------------------------------

from modeling_functions import (
    ngram,
    filter_features,
    plot__scores,
    modeling,
    modeling_fnc,
    perf,
    plt_importance,
    plt_importance2,
    train_test_encode,
    plot_calibration_curve,
    new_data_encode,
    highlight_shap,
    note_density,
)

random.seed(42)

#------------------------------------------------------------------------
# Column / field names (single source of truth)
#------------------------------------------------------------------------

NOTE_COL = "deid_note"
SUBJECT_COL = "ptid"
FIELD_ALL = "Allfields"
LEMMA_COL = "lemma"
FEATURE_COL = LEMMA_COL  # text column used in vectorization / modeling helpers

#------------------------------------------------------------------------
# Patient-level aggregation (reuse full-notes and first-24 pipelines)
#------------------------------------------------------------------------

AGG_BY_PATIENT = {
    "deid_note": lambda texts: " ".join(texts),
    "cpc_at_discharge": lambda xs: mode(xs)[0][0],
}


def cpc_to_binary_group(cpc):
    """Map raw CPC score to coarse outcome labels used in this analysis."""
    if cpc in [1, 2, 3]:
        return "CPC1-3"
    if cpc in [4, 5]:
        return "CPC4-5"
    return None


def remove_punctuation_spaces(df, column):
    """Lowercase, strip punctuation, collapse whitespace for one text column."""
    df[column] = df[column].astype(str).str.lower()
    df[column] = (
        df[column]
        .apply(lambda x: re.sub("[^A-Za-z0-9]+", " ", x))
        .apply(lambda x: " ".join(x.split()))
    )
    return df


def preprocess_to_lemma_frame(df, note_col, subject_col):
    """Discharge-prep, join fields, lemmatize; return ptid + lemma only."""
    df = remove_punctuation_spaces(df, note_col)
    df_ds = ds_prep(df, col=note_col)
    df_prep = join_fields(df_ds, FIELD_ALL, flag="noDD")  # flag: no discharge disposition
    df_prep = lemma(df_prep, FIELD_ALL, LEMMA_COL)
    return df_prep[[subject_col, LEMMA_COL]]


def resolve_outcome_labels(outcome, n_patterns, cpc_split):
    """
    Return (labels, outcome_filename, C) for the selected outcome and grouping.
    Mirrors the historical if/elif structure from earlier script versions.
    """
    if outcome == "GOS":
        labels = ["GOS 1", "GOS 3", "GOS 4", "GOS 5"]
        return labels, "gos.csv", 0.05

    if outcome == "MRS":
        if n_patterns == 7:
            labels = ["mRS 0", "mRS 1", "mRS 2", "mRS 3", "mRS 4", "mRS 5", "mRS 6"]
            return labels, "mrs.csv", 0.05
        if n_patterns == 4:
            labels = ["mRS 0-1", "mRS 2-4", "mRS 5", "mRS 6"]
            return labels, "mrs_4patterns.csv", 0.06
        if n_patterns == 3:
            labels = ["mRS 0-2", "mRS 3-5", "mRS 6"]
            return labels, "mrs_3patterns.csv", 0.08
        if n_patterns == 2:
            labels = ["mRS 0-5", "mRS 6"]
            return labels, "mrs_2patterns.csv", 0.09
        raise ValueError(f"Unsupported n_patterns={n_patterns} for outcome MRS")

    # CPC (default)
    if n_patterns == 5:
        labels = ["CPC 1", "CPC 2", "CPC 3", "CPC 4", "CPC 5"]
        return labels, "cpc_5patterns.csv", 0.06
    if n_patterns == 4:
        labels = ["CPC 1", "CPC 2", "CPC 3", "CPC 4"]
        return labels, "cpc_4patterns.csv", 0.06
    if n_patterns == 3:
        labels = ["CPC1-2", "CPC3-4", "CPC5"]
        if cpc_split == "iv":
            labels = ["CPC1-2", "CPC3", "CPC4-5"]
        return labels, "cpc_3patterns.csv", 0.09
    if n_patterns == 2:
        labels = None
        if cpc_split == "ii":
            labels = ["CPC1-4", "CPC5"]
        if cpc_split == "iii":
            labels = ["CPC1-3", "CPC4-5"]
        if cpc_split == "v":
            labels = ["CPC1-2", "CPC3-5"]
        if labels is None:
            raise ValueError(
                f"CPC 2-pattern split requires cpc_split in ('ii','iii','v'); got {cpc_split!r}"
            )
        return labels, "cpc_2patterns.csv", 0.05

    raise ValueError(f"Unsupported n_patterns={n_patterns} for outcome {outcome!r}")


def build_ngram_feature_matrices(X_train, X_test, feature_col, n_gram_combinations):
    """
    Stack TF-IDF blocks for each n-gram range, drop duplicate columns, binarize.
    Shared by full-notes and first-24 test matrices.
    """
    train_parts = []
    test_parts = []
    for ngram_range in n_gram_combinations:
        x_tr_i, x_te_i = ngram(X_train, X_test, feature_col, ngram_range)
        train_parts.append(x_tr_i)
        test_parts.append(x_te_i)
    x_tr = pd.concat(train_parts, axis=1)
    x_te = pd.concat(test_parts, axis=1)
    x_train = x_tr.loc[:, ~x_tr.columns.duplicated()]
    x_test = x_te.loc[:, ~x_te.columns.duplicated()]
    x_train[x_train > 0] = 1
    x_test[x_test > 0] = 1
    return x_train, x_test

def bootstrap_binary_metrics(y_true, y_pred, prob_pos, n_boot=100, seed=42):
    rng = np.random.default_rng(seed)

    metrics = {
        "accuracy": [],
        "balanced_accuracy": [],
        "f1": [],
        "roc_auc": [],
    }

    n = len(y_true)

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)

        y_b = y_true[idx]
        yhat_b = y_pred[idx]
        prob_b = prob_pos[idx]

        metrics["accuracy"].append(
            accuracy_score(y_b, yhat_b)
        )

        metrics["balanced_accuracy"].append(
            balanced_accuracy_score(y_b, yhat_b)
        )

        metrics["f1"].append(
            f1_score(y_b, yhat_b, average="binary")
        )

        # ROC-AUC requires both classes present
        if len(np.unique(y_b)) == 2:
            metrics["roc_auc"].append(
                roc_auc_score(y_b, prob_b)
            )

    ci = {}

    for metric, values in metrics.items():
        ci[metric] = (
            np.percentile(values, 2.5),
            np.percentile(values, 97.5),
        )

    return ci

def _binary_classification_metrics(y_true, y_pred, prob_positive_class):
    """Accuracy, balanced accuracy, F1, ROC-AUC for encoded binary labels."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, average="binary"),
    }
    try:
        metrics["roc_auc"] = roc_auc_score(y_true, prob_positive_class)
    except ValueError:
        metrics["roc_auc"] = float("nan")
    return metrics


def print_nlp_vs_zsfg_tabular_baseline(
    zsfg_csv_path,
    y_test_nlp,
    y_pred_nlp,
    probs_nlp,
    outcome,
    n_patterns,
    labels,
    data_dir=None,
    results_dir=None,
    random_state=42,
):
    """
    Print test-set metrics for the NLP model vs baselineogistic regression
    on age, sex, and ohca. CPC class bins match ``cpc_to_binary_group`` (same as main NLP).

    When the baseline runs, saves tabular outputs alongside the NLP artifacts:
    ``boot_all_*`` / ``boot_label_*`` (via ``perf``), ``full_frame_*``, ``modelCPC2_*``-style CSVs.
    """
    data_dir = data_dir or DATA_DIR
    results_dir = results_dir or RESULTS_DIR
    bar = "=" * 78

    if outcome != "CPC" or n_patterns != 2:
        print(
            "Skipping ZSFG baseline: only runs for binary CPC (outcome='CPC', n_patterns=2).\n"
        )
        return

    probs_nlp = np.asarray(probs_nlp)
    if probs_nlp.ndim != 2 or probs_nlp.shape[1] < 2:
        print("NLP: unexpected predict_proba shape; skipping comparison metrics.\n")
        return


    nlp_metrics = _binary_classification_metrics(
        y_test_nlp, y_pred_nlp, probs_nlp[:, 1]
    )
    print("NLP model:")
    print(f"  accuracy:           {nlp_metrics['accuracy']:.4f}")
    print(f"  balanced accuracy:  {nlp_metrics['balanced_accuracy']:.4f}")
    print(f"  ROC-AUC:            {nlp_metrics['roc_auc']:.4f}")
    print(f"  F1 (binary):        {nlp_metrics['f1']:.4f}")

    if not os.path.isfile(zsfg_csv_path):
        print(f"\nZSFG baseline: file not found ({zsfg_csv_path}); skipped.\n")
        return

    zsfg = pd.read_csv(
        zsfg_csv_path,
        usecols=["ptid", "age_of_arrest", "Gender", "OHCA", "shockable_rhythm", "cpc_at_discharge"],
    )
    zsfg["cpc_score"] = zsfg["cpc_at_discharge"].apply(cpc_to_binary_group)

    #print("cpc_at_discharge values:")
    #print(zsfg["cpc_at_discharge"])


    zsfg = zsfg.dropna(subset=["cpc_score"])
    for col in TABULAR_FEATURES:
        zsfg[col] = pd.to_numeric(zsfg[col], errors="coerce")
    zsfg = zsfg.dropna(subset=TABULAR_FEATURES) #NEED to adjust the file with all the demographic values to be 1's or 0's
    zsfg = zsfg.drop_duplicates(subset=["ptid"], keep="first")

    print("number of unique cpc_score groups:")
    print(zsfg["cpc_score"].nunique())

    if zsfg["cpc_score"].nunique() < 2:
        print(
            "\nZSFG baseline: need two CPC outcome groups after mapping; skipped.\n"
        )
        return

    if len(zsfg) < 10:
        print(f"\nZSFG baseline: insufficient rows after cleaning (n={len(zsfg)}); skipped.\n")
        return

    try:
        train_df, test_df = train_test_split(
            zsfg,
            test_size=0.3,
            random_state=random_state,
            stratify=zsfg["cpc_score"],
        )
    except ValueError as exc:
        print(f"\nZSFG baseline: train/test split failed ({exc}); skipped.\n")
        return

    label_enc = LabelEncoder()
    y_train = label_enc.fit_transform(train_df["cpc_score"])
    y_test = label_enc.transform(test_df["cpc_score"])
    X_train = train_df[TABULAR_FEATURES].to_numpy(dtype=float)
    X_test = test_df[TABULAR_FEATURES].to_numpy(dtype=float)

    zsfg_model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "lr",
                LogisticRegression(max_iter=5000, random_state=random_state),
            ),
        ]
    )
    zsfg_model.fit(X_train, y_train)
    probs_z = zsfg_model.predict_proba(X_test)
    y_hat = zsfg_model.predict(X_test)
    base_metrics = _binary_classification_metrics(y_test, y_hat, probs_z[:, 1])

    ci = bootstrap_binary_metrics(
        y_test,
        y_hat,
        probs_z[:, 1],
        n_boot=1000
    )

    lr = zsfg_model.named_steps["lr"]
    coefs = np.ravel(lr.coef_)

    print(
        f"\nBaseline: logistic regression, "
        f"n={len(zsfg)} patients (train={len(train_df)}, test={len(test_df)})"
    )
    print(f"  Outcome classes (label order): {list(label_enc.classes_)}")
    print(f"  accuracy:           {base_metrics['accuracy']:.4f}")
    print(f"  balanced accuracy:  {base_metrics['balanced_accuracy']:.4f}")
    print(f"  ROC-AUC:            {base_metrics['roc_auc']:.4f}")
    print(f"  F1 (binary):        {base_metrics['f1']:.4f}")
    #print(f"  recall:        {base_metrics['recall']:.4f}")
    print("  Coefficients (standardized age, gender, ohca, shockable rhythm):")
    for name, c in zip(TABULAR_FEATURES, coefs):
        print(f"    {name}: {c:+.4f}")
    print(f"  intercept: {float(lr.intercept_[0]):+.4f}\n")

    print("inside base_metrics")
    print(base_metrics)


    ################### Printing out the clnical logistical model results ############
    print(
        f"  accuracy:           {base_metrics['accuracy']:.4f} "
        f"(95% CI {ci['accuracy'][0]:.4f}-{ci['accuracy'][1]:.4f})"
    )

    print(
        f"  balanced accuracy:  {base_metrics['balanced_accuracy']:.4f} "
        f"(95% CI {ci['balanced_accuracy'][0]:.4f}-{ci['balanced_accuracy'][1]:.4f})"
    )

    print(
        f"  ROC-AUC:            {base_metrics['roc_auc']:.4f} "
        f"(95% CI {ci['roc_auc'][0]:.4f}-{ci['roc_auc'][1]:.4f})"
    )

    print(
        f"  F1 (binary):        {base_metrics['f1']:.4f} "
        f"(95% CI {ci['f1'][0]:.4f}-{ci['f1'][1]:.4f})"
    )

    # same boot as NLP model
    title_zsfg = "zsfg_tabular_"
    boot_all_zsfg, boot_label_zsfg = perf(
        y_test, y_hat, probs_z, labels, plot_title=title_zsfg
    )
    boot_all_zsfg.to_csv(os.path.join(data_dir, "boot_all_zsfg_tabular.csv"))
    boot_label_zsfg.to_csv(os.path.join(data_dir, "boot_label_zsfg_tabular.csv"))

    zsfg_full_frame = test_df[["ptid"]].copy()
    zsfg_full_frame["cpc_score"] = test_df["cpc_score"].values
    zsfg_full_frame["y_test_encoded"] = y_test
    zsfg_full_frame["y_pred_encoded"] = y_hat
    zsfg_full_frame = pd.concat(
        [zsfg_full_frame, pd.DataFrame(probs_z).add_prefix("prob_")],
        axis=1,
    )
    zsfg_full_frame.to_csv(
        os.path.join(data_dir, "full_frame_zsfg_tabular.csv"), index=False
    )

    model_zsfg = pd.DataFrame(y_hat, columns=["y_pred"])
    model_zsfg["y_test_full"] = y_test
    model_zsfg = pd.concat([model_zsfg, pd.DataFrame(probs_z)], axis=1)
    model_zsfg.to_csv(
        os.path.join(results_dir, "modelCPC2_zsfg_tabular.csv"), sep=",", index=False
    )

    coef_rows = pd.DataFrame(
        {"feature": TABULAR_FEATURES + ["intercept"], "coefficient": list(coefs) + [float(lr.intercept_[0])]}
    )
    coef_rows.to_csv(
        os.path.join(results_dir, "modelCPC2_zsfg_tabular_coefficients.csv"),
        sep=",",
        index=False,
    )

#------------------------------------------------------
# MAIN preprocessing — load notes and build modeling frame
#------------------------------------------------------

df = pd.read_csv(os.path.join(DATA_DIR, "harmonized_no_ds.csv"))
len_before_filter = len(df)
df = df[~df["note_type"].fillna("").str.contains("ischarge")]
df = df[~df["note_type"].str.contains("expired")]
len_after_filter = len(df)
print(
    f"\nDf before dropping discharge and death: {len_before_filter} rows.\n"
    f"Df after dropping: {len_after_filter}\n"
)

print("Note density analysis (full notes):")
note_density(df, NOTE_COL, SUBJECT_COL, "cpc_at_discharge", cpc_to_binary_group)
print("===============")

df = df.groupby("ptid").agg(AGG_BY_PATIENT).reset_index()
df = df.dropna(subset=["cpc_at_discharge"])
df = df.drop_duplicates(subset=["deid_note"])
n_patients = len(df)
print(f"\nNumber of patients in analysis: {n_patients}")

# desired CPC groupings for 2-class CPC: 'ii' survival/death, 'iii' favorable/non, 'v' other
cpc_split = "iii"

df["cpc_score"] = df["cpc_at_discharge"].apply(cpc_to_binary_group)
print(df["cpc_at_discharge"].value_counts())
cpc_group_counts = df["cpc_score"].value_counts()
n_by_group = [
    cpc_group_counts.get("CPC1-3", 0),
    cpc_group_counts.get("CPC4-5", 0),
]
print(f"Patients in:\nCPC1-3: {n_by_group[0]}\nCPC4-5: {n_by_group[1]}\n")

df.to_csv(os.path.join(DATA_DIR, "notes_for_modeling.csv"))

df_modeling = preprocess_to_lemma_frame(df, NOTE_COL, SUBJECT_COL)
df_modeling.to_csv(
    os.path.join(RESULTS_DIR, "notes_sample_preprocessed.csv"), sep=",", index=False
)

print(f"\n\nDF_modeling:\n\n{df_modeling}\n")

#-------------------------------------------
# df_72 = pd.read_csv(path+'bt_72_168.csv')
# ... (historical 72h block retained in repo history)
#--------------------------------------------

###########################################################################

#------------------------------------------------------
# MAIN modeling
#------------------------------------------------------

outcome = "CPC"  # or 'GOS' user defined
n_patterns = 2  # number of patterns for MRS and CPC — user defined
feature = FEATURE_COL

#------------------------------------------------------------------------
# Outcome labels and regularization C
#------------------------------------------------------------------------

labels, outcome_name, C = resolve_outcome_labels(outcome, n_patterns, cpc_split)

#------------------------------------------------------
# Create train and test sets
#------------------------------------------------------

df_modeling["CPC"] = df["cpc_score"]
X_train, X_test, y_train, y_test = train_test_encode(df_modeling, outcome, feature)
df_modeling.to_csv(os.path.join(DATA_DIR, "df_modeling.csv"))

# -------------------------------------------------------------------
# First 24 h notes — align with test-fold patients for held-out encoding
# -------------------------------------------------------------------
first_24_df = pd.read_csv(os.path.join(DATA_DIR, "first_24.csv"))

print("Note density analysis (24 hours):")
note_density(first_24_df, NOTE_COL, SUBJECT_COL, "cpc_at_discharge", cpc_to_binary_group)
print("===============")


first_24_df = first_24_df.groupby("ptid").agg(AGG_BY_PATIENT).reset_index()
first_24_df = first_24_df.dropna(subset=["cpc_at_discharge"])
first_24_df["cpc_score"] = first_24_df["cpc_at_discharge"].apply(cpc_to_binary_group)

df_modeling_24 = preprocess_to_lemma_frame(first_24_df, NOTE_COL, SUBJECT_COL)
df_modeling_24["CPC"] = first_24_df["cpc_score"]
print(f"\ndf modeling 24:\n{df_modeling_24}\n\n")

test_fold_ptid_mask = df_modeling_24["ptid"].isin(df_modeling.loc[X_test.index]["ptid"])
df_modeling_24 = df_modeling_24[test_fold_ptid_mask]

ptids_24 = set(df_modeling_24["ptid"])
ptids_full = set(df_modeling["ptid"])
common_ptids = ptids_24.intersection(ptids_full)
print(f"\n\nIntersection:\n{common_ptids}\n\nLen of intersection: {len(common_ptids)}")

df_modeling_24 = df_modeling_24[df_modeling_24["ptid"].isin(common_ptids)]

print(f"\n\ndf_modeling_24 going into new data encode:\n{df_modeling_24}\n")
df_modeling_24.to_csv(os.path.join(DATA_DIR, "df_modeling_24.csv"))
# -------------------------------------------------------------------

X_train = pd.DataFrame(X_train).reset_index(drop=True)
X_test = pd.DataFrame(X_test).reset_index(drop=True)
print(f"X_test:\n{X_test}")
X_test.to_csv(os.path.join(DATA_DIR, "X_test.csv"))

pd.DataFrame(y_train).to_csv("y_train_" + outcome_name, sep=",", index=False)
pd.DataFrame(y_test).to_csv("y_test_" + outcome_name, sep=",", index=False)

new_dat, new_labels = new_data_encode(df_modeling_24, outcome, feature)
new_dat_24 = pd.DataFrame(new_dat).reset_index(drop=True)
print(f"new_dat_24:\n{new_dat_24}")

get_ptids = X_test.merge(df_modeling, on="lemma")
get_ptids.to_csv(os.path.join(DATA_DIR, "get_ptids.csv"))

get_24_ptids = new_dat_24.merge(df_modeling_24, on="lemma")
get_24_ptids.to_csv(os.path.join(DATA_DIR, "get_24_ptids.csv"))

# Train fold for 24 h: patients not in the 24 h test encode set
df_modeling_24_train = df_modeling[~df_modeling["ptid"].isin(get_24_ptids["ptid"])]
X_train_24, y_train_24 = new_data_encode(df_modeling_24_train, outcome, feature)

#------------------------------------------------------------------------
# Remove misrepresented features in train
#------------------------------------------------------------------------

print(f"X_train: {X_train}")
print(f"y_train: {y_train}")

X_train, X_test, y_train, y_test = filter_features(
    X_train, X_test, y_train, y_test, outcome, feature
)

X_train_24 = pd.DataFrame(X_train_24)
print(f"X_train_24: {X_train_24}")
print(f"y_train_24: {y_train_24}")

X_train_24, X_test_24, y_train_24, y_test_24 = filter_features(
    X_train_24, new_dat_24, y_train_24, new_labels, outcome, feature
)

#------------------------------------------------------------------------
# Vectorization — n-gram combinations
#------------------------------------------------------------------------

n_gram_comb = [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)]

x_train, x_test = build_ngram_feature_matrices(
    X_train, X_test, feature, n_gram_comb
)

x_train.to_csv("x_train_" + outcome_name, sep=",", index=False)
x_test.to_csv("x_test_" + outcome_name, sep=",", index=False)

x_train_24, x_test_24 = build_ngram_feature_matrices(
    X_train_24, X_test_24, feature, n_gram_comb
)

first_24_x_test = x_test_24

#------------------------------------------------------------------------
#  Modeling — full notes
#------------------------------------------------------------------------

random_search_full = modeling(x_train, y_train, C)
clf = random_search_full.best_estimator_

#------------------------------------------------------------------------
# Performance — predictions on full test set and first-24 test set
#------------------------------------------------------------------------
print(f"\nx_test:\n{x_test}")
probs = clf.predict_proba(x_test)
y_pred = np.argmax(probs, axis=1)
print("\n\n\n")
print(f"y_pred: \n\n{y_pred}")
print("\n\n\n")

preds = pd.DataFrame()
preds["y_pred_full"] = y_pred

full_frame = pd.concat(
    [
        get_ptids,
        pd.DataFrame(y_test, columns=["y_test"]),
        pd.DataFrame(y_pred, columns=["y_pred"]),
    ],
    axis=1,
)
full_frame.to_csv(os.path.join(DATA_DIR, "full_frame.csv"))

print("\n\n\n")
print(f"y_test: \n\n{y_test}")
print("\n\n\n")

print(f"first_24_x_test:\n{first_24_x_test}")
probs_24 = clf.predict_proba(first_24_x_test)
y_pred_24 = np.argmax(probs_24, axis=1)

full_frame_24 = pd.concat(
    [
        get_24_ptids,
        pd.DataFrame(y_test_24, columns=["y_test"]),
        pd.DataFrame(y_pred_24, columns=["y_pred"]),
    ],
    axis=1,
)
full_frame_24.to_csv(os.path.join(DATA_DIR, "full_frame_24.csv"))

preds["y_pred_24"] = y_pred_24
preds["real_cpc"] = y_test
print(f"\npreds:\n{preds}\n\n")

preds.to_csv(os.path.join(DATA_DIR, "predictions_new.csv"))

# 24hr--------------
title_24hr = "24hr_"
print("\n\nPerf function for 24 hours:\n")
boot_all, boot_label = perf(
    y_test_24, y_pred_24, probs_24, labels, plot_title=title_24hr
)

print("\n\n\n")
print(boot_all)
print("\n\n\n")
print(boot_label)
print("\n\n\n")

boot_all.to_csv(os.path.join(DATA_DIR, "boot_all_24hr.csv"))
boot_label.to_csv(os.path.join(DATA_DIR, "boot_label_24hr.csv"))

# full----------------
title_full = "all_"
print("\n\nPerf function for full:\n")
boot_all, boot_label = perf(y_test, y_pred, probs, labels, plot_title=title_full)

print("\n\n\n")
print(boot_all)
print("\n\n\n")
print(boot_label)
print("\n\n\n")

boot_all.to_csv(os.path.join(DATA_DIR, "boot_all_full.csv"))
boot_label.to_csv(os.path.join(DATA_DIR, "boot_label_full.csv"))

print_nlp_vs_zsfg_tabular_baseline(
    os.path.join(DATA_DIR, ZSFG_TABULAR_FILE),
    y_test,
    y_pred,
    probs,
    outcome,
    n_patterns,
    labels,
    data_dir=DATA_DIR,
    results_dir=RESULTS_DIR,
)

#------------------------------------------------------------------------
# Save model results
#------------------------------------------------------------------------

model = pd.DataFrame(y_pred, columns=["y_pred"])
model24 = pd.DataFrame(y_pred_24, columns=["y_pred_24"])

model["y_test_full"] = y_test
model24["y_test_24"] = y_test_24

model = pd.concat([model, pd.DataFrame(probs)], axis=1)
model24 = pd.concat([model24, pd.DataFrame(probs_24)], axis=1)

if outcome == "GOS":
    model.to_csv(os.path.join(RESULTS_DIR, "modelGOS.csv"), sep=",", index=False)
elif outcome == "MRS":
    if n_patterns == 7:
        model.to_csv(os.path.join(RESULTS_DIR, "modelMRS.csv"), sep=",", index=False)
    if n_patterns == 4:
        model.to_csv(os.path.join(RESULTS_DIR, "modelMRS4.csv"), sep=",", index=False)
    if n_patterns == 3:
        model.to_csv(os.path.join(RESULTS_DIR, "modelMRS3.csv"), sep=",", index=False)
    if n_patterns == 2:
        model.to_csv(os.path.join(RESULTS_DIR, "modelMRS2.csv"), sep=",", index=False)
else:
    if n_patterns == 5:
        model.to_csv(os.path.join(RESULTS_DIR, "modelCPC5.csv"), sep=",", index=False)
    if n_patterns == 2:
        model.to_csv(os.path.join(RESULTS_DIR, "modelCPC2.csv"), sep=",", index=False)
        model24.to_csv(os.path.join(RESULTS_DIR, "modelCPC2_24.csv"), sep=",", index=False)

#------------------------------------------------------------------------
# Feature importance estimates - plot
#------------------------------------------------------------------------

features = x_train.columns
class_labels_binary = [0, 1]
N = 15

plt_importance(clf, class_labels_binary, probs, features, N, title=title_full)

print(clf)
plt_importance2(
    clf,
    class_labels_binary,
    probs,
    features,
    n_patterns,
    N=15,
    title=title_full,
    n_pts=n_by_group,
)

#####
print(f"x_train modeling: {x_train}")
print(f"y_train modeling: {y_train}")
title_24_only = "split_" + str(cpc_split) + "_" + "color_change_24_ONLY_"
features_24 = x_train_24.columns

print(f"x_train_24 modeling: {x_train_24}")
print(f"y_train_24 modeling: {y_train_24}")
random_search_24 = modeling(x_train_24, y_train_24, C)
clf24 = random_search_24.best_estimator_
print(clf24)

plt_importance2(
    clf24,
    class_labels_binary,
    probs_24,
    features_24,
    n_patterns,
    N=15,
    title=title_24hr,
    n_pts=n_by_group,
)

# Calibration curves
print('Calibration curve for full notes')
plot_calibration_curve(y_test, probs, title=title_full, class_labels=labels, n_classes=2, n_bins=10)
print('Calibration curve for 24hrs of notes')
plot_calibration_curve(y_test_24, probs_24, title=title_24hr, class_labels=labels, n_classes=2, n_bins=10)


#------------------------------------------------------------------------
# Number of uni, bi and tri-grams in the set of features
#------------------------------------------------------------------------

# from nltk.tokenize import word_tokenize
# top_features['n'] = top_features.Features.astype(str).apply(lambda x: len(word_tokenize(x)))
# ...
