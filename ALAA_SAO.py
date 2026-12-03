#!/usr/bin/env python3
"""Projet supervision - prediction du prix Airbnb a New York."""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "AB_NYC_2019.csv"
OUTPUT_DIR = BASE_DIR / "resultats"
MODELS_DIR = OUTPUT_DIR / "modeles"
FIGURES_DIR = OUTPUT_DIR / "figures"


def load_data():
    df = pd.read_csv(DATA_PATH)
    original_shape = df.shape

    # Bornes justifiees: prix observes > 0, cap a 1000 USD pour exclure les extremes
    # atypiques tout en conservant 99 % du volume; minimum de nuit limite a un an;
    # coordonnees restreintes aux limites de l'agglomeration new-yorkaise.
    df = df[
        df["price"].between(10, 1000)
        & df["minimum_nights"].between(1, 365)
        & df["latitude"].between(40.50, 40.92)
        & df["longitude"].between(-74.25, -73.70)
    ].copy()
    return df, original_shape


def save_eda(df):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    numeric = df.select_dtypes(include=np.number)

    numeric.describe().T.to_csv(OUTPUT_DIR / "statistiques_numeriques.csv")
    missing = (df.isna().mean() * 100).sort_values(ascending=False)
    pd.DataFrame({"taux_manquant_pct": missing}).to_csv(
        OUTPUT_DIR / "taux_valeurs_manquantes.csv"
    )

    distribution_features = [
        "price",
        "latitude",
        "longitude",
        "minimum_nights",
        "number_of_reviews",
        "reviews_per_month",
        "calculated_host_listings_count",
        "availability_365",
    ]
    columns = 3
    rows = int(np.ceil(len(distribution_features) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(15, 4 * rows))
    axes = np.asarray(axes).reshape(-1)
    for ax, feature in zip(axes, distribution_features):
        sns.histplot(df[feature], bins=40, ax=ax)
        ax.set_title(f"Distribution de {feature}")
    for ax in axes[len(distribution_features):]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "distributions.png", dpi=160)
    plt.close(fig)

    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(11, 8))
    sns.heatmap(corr, annot=False, cmap="vlag", center=0, ax=ax)
    ax.set_title("Matrice de correlation")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "correlation.png", dpi=160)
    plt.close(fig)

    median_borough = (
        df.groupby("neighbourhood_group")["price"].median().sort_values(ascending=False)
    )
    median_borough.to_csv(OUTPUT_DIR / "prix_median_arrondissement.csv", header=["median_price"])

    top10 = (
        df.groupby("neighbourhood")["price"]
        .median()
        .sort_values(ascending=False)
        .head(10)
    )
    top10.to_csv(OUTPUT_DIR / "top10_quartiers.csv", header=["median_price"])

    fig, ax = plt.subplots(figsize=(9, 7))
    sample = df.sample(n=min(len(df), 15000), random_state=42)
    sc = ax.scatter(
        sample["longitude"], sample["latitude"], c=np.log1p(sample["price"]),
        cmap="viridis", s=8, alpha=0.45
    )
    fig.colorbar(sc, ax=ax, label="log(1 + prix)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Localisation coloree par prix")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "carte_prix.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    top10.sort_values().plot(kind="barh", ax=ax)
    ax.set_xlabel("Prix median ($)")
    ax.set_title("Top 10 des quartiers les plus chers")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "top10_quartiers.png", dpi=160)
    plt.close(fig)
    return missing, numeric.describe().T, median_borough, top10


def make_preprocessor():
    numeric_features = [
        "latitude", "longitude", "minimum_nights", "number_of_reviews",
        "reviews_per_month", "calculated_host_listings_count", "availability_365",
    ]
    categorical_features = [
        "neighbourhood_group", "neighbourhood", "room_type",
    ]
    text_features = "name"

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    text_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True, max_features=3000, ngram_range=(1, 2),
            strip_accents="unicode", sublinear_tf=True,
        )),
        ("svd", TruncatedSVD(n_components=32, random_state=42)),
        ("scaler", StandardScaler()),
    ])
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
            ("text_name", text_pipeline, text_features),
        ],
        sparse_threshold=0.0,
    )


def inverse_target(pred_log):
    return np.expm1(pred_log)


def neg_mae_dollars(estimator, X, y_log):
    return -mean_absolute_error(inverse_target(y_log), inverse_target(estimator.predict(X)))


def neg_rmse_dollars(estimator, X, y_log):
    return -np.sqrt(
        mean_squared_error(inverse_target(y_log), inverse_target(estimator.predict(X)))
    )


def r2_dollars(estimator, X, y_log):
    return r2_score(inverse_target(y_log), inverse_target(estimator.predict(X)))


def train_models(df):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    features = [
        "name", "neighbourhood_group", "neighbourhood", "room_type",
        "latitude", "longitude", "minimum_nights", "number_of_reviews",
        "reviews_per_month", "calculated_host_listings_count", "availability_365",
    ]
    X = df[features].copy()
    X["name"] = X["name"].fillna("listing sans nom")
    X["reviews_per_month"] = X["reviews_per_month"].fillna(0.0)
    y = np.log1p(df["price"].values)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    if len(X_train) > 30000:
        train_idx = np.random.default_rng(42).choice(len(X_train), 30000, replace=False)
        X_train_model = X_train.iloc[train_idx]
        y_train_model = y_train[train_idx]
    else:
        X_train_model, y_train_model = X_train, y_train

    models = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=10.0),
        "Lasso": Lasso(alpha=0.001, max_iter=3000),
        "ElasticNet": ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=3000),
        "RandomForest": RandomForestRegressor(
            n_estimators=70, max_depth=18, min_samples_leaf=2,
            n_jobs=-1, random_state=42,
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=70, max_depth=18, min_samples_leaf=2,
            n_jobs=-1, random_state=42,
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=120, learning_rate=0.05, max_depth=3, random_state=42,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            learning_rate=0.08, max_iter=150, max_depth=8, l2_regularization=1.0,
            random_state=42,
        ),
        "KNN": KNeighborsRegressor(n_neighbors=12, weights="distance", n_jobs=-1),
        "SVR": SVR(C=10.0, epsilon=0.1, kernel="rbf"),
    }

    results = []
    for name, estimator in models.items():
        pipeline = Pipeline([
            ("preprocessor", make_preprocessor()),
            ("model", estimator),
        ])
        fit_X = X_train_model
        fit_y = y_train_model
        if name == "SVR" and len(fit_X) > 8000:
            idx = np.random.default_rng(42).choice(len(fit_X), 8000, replace=False)
            fit_X, fit_y = fit_X.iloc[idx], fit_y[idx]

        pipeline.fit(fit_X, fit_y)
        joblib.dump(pipeline, MODELS_DIR / f"{name}.joblib")
        pred = inverse_target(pipeline.predict(X_test))
        true = inverse_target(y_test)
        mae = mean_absolute_error(true, pred)
        rmse = np.sqrt(mean_squared_error(true, pred))
        r2 = r2_score(true, pred)
        results.append({"Modele": name, "MAE": mae, "RMSE": rmse, "R2": r2})
        print(f"{name}: MAE={mae:.2f}, RMSE={rmse:.2f}, R2={r2:.4f}")

    comparison = pd.DataFrame(results).sort_values("RMSE")
    comparison.to_csv(OUTPUT_DIR / "comparaison_modeles.csv", index=False)

    best_name = comparison.iloc[0]["Modele"]
    tuning_limit = 5000 if best_name == "SVR" else 20000
    tune_X = X_train_model.iloc[:tuning_limit]
    tune_y = y_train_model[:tuning_limit]
    tuned_pipeline = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("model", models[best_name]),
    ])
    tuning_spaces = {
        "LinearRegression": {"model__fit_intercept": [True, False]},
        "Ridge": {"model__alpha": [0.1, 1.0, 10.0, 50.0, 100.0]},
        "Lasso": {
            "model__alpha": [0.0001, 0.001, 0.01, 0.1],
            "model__max_iter": [3000, 6000],
        },
        "ElasticNet": {
            "model__alpha": [0.0001, 0.001, 0.01, 0.1],
            "model__l1_ratio": [0.2, 0.5, 0.8],
        },
        "RandomForest": {
            "model__n_estimators": [60, 100, 140],
            "model__max_depth": [12, 18, 24, None],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", 0.7, 1.0],
        },
        "ExtraTrees": {
            "model__n_estimators": [60, 100, 140],
            "model__max_depth": [12, 18, 24, None],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", 0.7, 1.0],
        },
        "GradientBoosting": {
            "model__n_estimators": [80, 120, 160],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_depth": [2, 3, 4],
            "model__min_samples_leaf": [2, 4, 8],
        },
        "HistGradientBoosting": {
            "model__max_iter": [80, 120, 160],
            "model__learning_rate": [0.03, 0.08, 0.1],
            "model__max_leaf_nodes": [15, 31, 63],
            "model__l2_regularization": [0.0, 1.0, 5.0],
        },
        "KNN": {
            "model__n_neighbors": [5, 12, 20, 35],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2],
        },
        "SVR": {
            "model__C": [1.0, 10.0, 30.0],
            "model__epsilon": [0.05, 0.1, 0.2],
            "model__gamma": ["scale", "auto"],
        },
    }
    search = RandomizedSearchCV(
        tuned_pipeline,
        tuning_spaces[best_name],
        n_iter=min(16, np.prod([
            len(values) for values in tuning_spaces[best_name].values()
        ])),
        scoring=neg_rmse_dollars,
        cv=3,
        random_state=42,
        n_jobs=1,
    )
    search.fit(tune_X, tune_y)
    optimal = search.best_estimator_
    optimal.fit(X_train_model, y_train_model)
    joblib.dump(optimal, MODELS_DIR / "Modele_optimal.joblib")
    pd.DataFrame([search.best_params_]).to_csv(
        OUTPUT_DIR / "hyperparametres_optimaux.csv", index=False
    )

    pred = inverse_target(optimal.predict(X_test))
    true = inverse_target(y_test)
    test_scores = {
        "MAE": mean_absolute_error(true, pred),
        "RMSE": np.sqrt(mean_squared_error(true, pred)),
        "R2": r2_score(true, pred),
    }
    train_pred = inverse_target(optimal.predict(X_train_model))
    train_true = inverse_target(y_train_model)
    train_scores = {
        "MAE": mean_absolute_error(train_true, train_pred),
        "RMSE": np.sqrt(mean_squared_error(train_true, train_pred)),
        "R2": r2_score(train_true, train_pred),
    }

    cv = KFold(n_splits=3, shuffle=True, random_state=42)
    cv_scores = cross_validate(
        optimal,
        tune_X,
        tune_y,
        cv=cv,
        scoring={
            "MAE": neg_mae_dollars,
            "RMSE": neg_rmse_dollars,
            "R2": r2_dollars,
        },
        n_jobs=1,
    )
    reliability = {
        "CV_MAE_mean": float(-cv_scores["test_MAE"].mean()),
        "CV_MAE_std": float(cv_scores["test_MAE"].std()),
        "CV_RMSE_mean": float(-cv_scores["test_RMSE"].mean()),
        "CV_RMSE_std": float(cv_scores["test_RMSE"].std()),
        "CV_R2_mean": float(cv_scores["test_R2"].mean()),
        "CV_R2_std": float(cv_scores["test_R2"].std()),
    }
    pd.DataFrame([reliability]).to_csv(
        OUTPUT_DIR / "scores_validation.csv", index=False
    )
    pd.DataFrame([test_scores]).to_csv(
        OUTPUT_DIR / "scores_final_model.csv", index=False
    )

    residuals = true - pred
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(pred, true, s=8, alpha=0.25)
    maxv = max(pred.max(), true.max())
    ax.plot([0, maxv], [0, maxv], "r--")
    ax.set_xlabel("Predictions")
    ax.set_ylabel("Valeurs reelles")
    ax.set_title("Predictions vs sorties reelles")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "predictions_reelles.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(residuals, bins=50, kde=True, ax=ax)
    ax.axvline(0, color="red", linestyle="--")
    ax.set_xlabel("Residuel ($)")
    ax.set_title("Histogramme des residus")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "residus.png", dpi=160)
    plt.close(fig)

    importance_sample = X_test.sample(n=min(1000, len(X_test)), random_state=42)
    y_test_series = pd.Series(y_test, index=X_test.index)
    importance_result = permutation_importance(
        optimal,
        importance_sample,
        y_test_series.loc[importance_sample.index],
        n_repeats=3,
        random_state=42,
        scoring=neg_rmse_dollars,
        n_jobs=1,
    )
    imp = pd.Series(
        importance_result.importances_mean,
        index=features,
    ).sort_values(ascending=False).head(15)
    imp.to_csv(OUTPUT_DIR / "importances.csv", header=["importance"])
    fig, ax = plt.subplots(figsize=(9, 6))
    imp.sort_values().plot(kind="barh", ax=ax)
    ax.set_title("15 caracteristiques les plus importantes")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "importances.png", dpi=160)
    plt.close(fig)

    model_plot_sample = X_test.sample(n=min(1000, len(X_test)), random_state=42)
    display = PartialDependenceDisplay.from_estimator(
        optimal,
        model_plot_sample,
        features=[("latitude", "longitude")],
        grid_resolution=20,
    )
    display.axes_[0, 0].set_title("Dependance partielle latitude-longitude")
    fig = display.figure_
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "structure_modele.png", dpi=140)
    plt.close(fig)

    joblib.dump({
        "features": features,
        "test_scores": test_scores,
        "train_scores": train_scores,
        "reliability": reliability,
        "best_initial_name": best_name,
        "best_params": search.best_params_,
    }, MODELS_DIR / "metadonnees.joblib")
    return (
        optimal,
        X_test,
        y_test,
        comparison,
        test_scores,
        train_scores,
        reliability,
        best_name,
        search.best_params_,
    )


def predict_price(
    name="Comfortable apartment",
    neighbourhood_group="Manhattan",
    neighbourhood="Midtown",
    room_type="Entire home/apt",
    latitude=40.7580,
    longitude=-73.9855,
    minimum_nights=3,
    number_of_reviews=20,
    reviews_per_month=1.0,
    calculated_host_listings_count=2,
    availability_365=180,
):
    """Infere le prix en utilisant les arguments nommes du modele optimal."""
    model = joblib.load(MODELS_DIR / "Modele_optimal.joblib")
    row = pd.DataFrame([{
        "name": name,
        "neighbourhood_group": neighbourhood_group,
        "neighbourhood": neighbourhood,
        "room_type": room_type,
        "latitude": latitude,
        "longitude": longitude,
        "minimum_nights": minimum_nights,
        "number_of_reviews": number_of_reviews,
        "reviews_per_month": reviews_per_month,
        "calculated_host_listings_count": calculated_host_listings_count,
        "availability_365": availability_365,
    }])
    pred_log = model.predict(row)[0]
    return float(np.expm1(pred_log))


def save_inference_plot(df, model):
    defaults = {
        "name": "Comfortable apartment",
        "neighbourhood_group": "Manhattan",
        "neighbourhood": "Midtown",
        "room_type": "Entire home/apt",
        "latitude": 40.7580,
        "longitude": -73.9855,
        "minimum_nights": 3,
        "number_of_reviews": 20,
        "reviews_per_month": 1.0,
        "calculated_host_listings_count": 2,
        "availability_365": 180,
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, category in zip(axes, ["room_type", "neighbourhood_group"]):
        observed = df.groupby(category)["price"].median()
        preds = []
        for value in observed.index:
            row = defaults.copy()
            row[category] = value
            frame = pd.DataFrame([row])
            preds.append(np.expm1(model.predict(frame)[0]))
        x = np.arange(len(observed))
        width = 0.38
        ax.bar(x - width/2, observed.values, width, label="Mediane observee")
        ax.bar(x + width/2, preds, width, label="Prediction")
        ax.set_xticks(x, [str(v) for v in observed.index], rotation=25, ha="right")
        ax.set_ylabel("Prix ($)")
        ax.set_title(category.replace("_", " ").title())
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "inferer_categories.png", dpi=160)
    plt.close(fig)


def latex_escape(value):
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(char, char) for char in str(value))


def make_report(original_shape, filtered_shape, missing, stats, median_borough, top10,
                comparison, test_scores, train_scores, reliability, best_name,
                best_params, price_p95):
    retained_pct = filtered_shape[0] / original_shape[0] * 100
    price_stats = stats.loc["price"]
    params = ", ".join(
        f"{key.removeprefix('model__')}={value}"
        for key, value in best_params.items()
    )
    rmse_ratio = test_scores["RMSE"] / max(train_scores["RMSE"], 1e-12)

    missing_rows = "\n".join(
        f"{latex_escape(column)} & {value:.2f}\\% \\\\"
        for column, value in missing.head(5).items()
    )
    summary_features = [
        "price", "latitude", "longitude", "minimum_nights",
        "number_of_reviews", "reviews_per_month",
        "calculated_host_listings_count", "availability_365",
    ]
    summary_rows = "\n".join(
        f"{latex_escape(feature)} & {stats.loc[feature, 'mean']:.2f} & "
        f"{stats.loc[feature, '50%']:.2f} & "
        f"{stats.loc[feature, 'std']:.2f} \\\\"
        for feature in summary_features
    )
    model_rows = "\n".join(
        f"{latex_escape(row['Modele'])} & {row['MAE']:.2f} & "
        f"{row['RMSE']:.2f} & {row['R2']:.4f} \\\\"
        for _, row in comparison.iterrows()
    )

    report = rf"""\documentclass[10pt,a4paper]{{article}}
\usepackage[utf8]{{inputenc}}
\usepackage[T1]{{fontenc}}
\usepackage[french]{{babel}}
\usepackage[margin=1.6cm]{{geometry}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\setlength{{\parindent}}{{0pt}}
\title{{Prediction du prix journalier des logements Airbnb a New York}}
\author{{ALAA SAO}}
\date{{\today}}
\begin{{document}}
\maketitle

\section{{Donnees et analyse exploratoire}}
Le jeu contient {original_shape[0]} observations et {original_shape[1]} colonnes.
Le filtrage conserve {filtered_shape[0]} lignes ({retained_pct:.2f}\%).
Le prix median est {price_stats['50%']:.2f}\$, la moyenne est
{price_stats['mean']:.2f}\$ et le 95e percentile est {price_p95:.2f}\$.

\begin{{center}}
\begin{{tabular}}{{lr}}
\toprule Colonne & Valeurs manquantes \\
\midrule
{missing_rows}
\bottomrule
\end{{tabular}}
\end{{center}}

\begin{{center}}
\begin{{tabular}}{{lrrr}}
\toprule Attribut & Moyenne & Mediane & Ecart-type \\
\midrule
{summary_rows}
\bottomrule
\end{{tabular}}
\end{{center}}

\begin{{figure}}[h]
\centering
\includegraphics[width=.47\textwidth]{{resultats/figures/distributions.png}}
\includegraphics[width=.47\textwidth]{{resultats/figures/correlation.png}}
\caption{{Distributions et matrice de correlation.}}
\end{{figure}}

\section{{Pretraitement}}
Les prix sont compris entre 10 et 1000 dollars, les durees entre 1 et 365 nuits,
et les coordonnees sont restreintes a la region de New York.
Les variables numeriques sont imputees par la mediane puis normalisees.
Les categories sont imputees par le mode et encodees en indicatrices.
Le nom du logement est traite par TF-IDF, reduit a 32 composantes par TruncatedSVD,
puis normalise. La cible est transformee par log(1+y).

\section{{Comparaison des modeles}}
\begin{{center}}
\begin{{tabular}}{{lrrr}}
\toprule Modele & MAE (\$) & RMSE (\$) & R2 \\
\midrule
{model_rows}
\bottomrule
\end{{tabular}}
\end{{center}}
Le meilleur modele initial est {latex_escape(best_name)}.
Les hyperparametres optimaux sont : {latex_escape(params)}.

\section{{Validation}}
Sur le jeu test, MAE = {test_scores['MAE']:.2f}\$,
RMSE = {test_scores['RMSE']:.2f}\$ et R2 = {test_scores['R2']:.4f}.
Sur l'ensemble d'entrainement, MAE = {train_scores['MAE']:.2f}\$,
RMSE = {train_scores['RMSE']:.2f}\$ et R2 = {train_scores['R2']:.4f}.
La validation croisee a trois plis donne RMSE =
{reliability['CV_RMSE_mean']:.2f}\$ (+/- {reliability['CV_RMSE_std']:.2f}\$)
et R2 = {reliability['CV_R2_mean']:.4f}
(+/- {reliability['CV_R2_std']:.4f}). Le ratio RMSE(test)/RMSE(train) est
{rmse_ratio:.2f}.

\begin{{figure}}[h]
\centering
\includegraphics[width=.47\textwidth]{{resultats/figures/predictions_reelles.png}}
\includegraphics[width=.47\textwidth]{{resultats/figures/residus.png}}
\caption{{Predictions reelles et residus.}}
\end{{figure}}

\section{{Caracteristiques importantes et inference}}
\begin{{figure}}[h]
\centering
\includegraphics[width=.47\textwidth]{{resultats/figures/importances.png}}
\includegraphics[width=.47\textwidth]{{resultats/figures/structure_modele.png}}
\caption{{Importance des variables et dependance geographique.}}
\end{{figure}}
La fonction predict\_price() accepte les onze caracteristiques avec des valeurs
par defaut. La commande python3 ALAA\_SAO.py --demo recharge le modele optimal
sauvegarde sans reentraInement.
\end{{document}}
"""
    report_path = BASE_DIR / "ALAA_SAO.tex"
    report_path.write_text(report, encoding="utf-8")
    return report_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true",
                        help="Recharger le modele optimal sans entraInement")
    parser.add_argument("--report-only", action="store_true",
                        help="Regenerer le rapport LaTeX depuis les resultats existants")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df, original_shape = load_data()

    if args.report_only:
        missing = pd.read_csv(
            OUTPUT_DIR / "taux_valeurs_manquantes.csv", index_col=0
        )["taux_manquant_pct"]
        stats = pd.read_csv(OUTPUT_DIR / "statistiques_numeriques.csv", index_col=0)
        median_borough = pd.read_csv(
            OUTPUT_DIR / "prix_median_arrondissement.csv", index_col=0
        ).iloc[:, 0]
        top10 = pd.read_csv(OUTPUT_DIR / "top10_quartiers.csv", index_col=0).iloc[:, 0]
        comparison = pd.read_csv(OUTPUT_DIR / "comparaison_modeles.csv")
        test_scores = pd.read_csv(
            OUTPUT_DIR / "scores_final_model.csv"
        ).iloc[0].to_dict()
        metadata = joblib.load(MODELS_DIR / "metadonnees.joblib")
        report_path = make_report(
            original_shape,
            df.shape,
            missing,
            stats,
            median_borough,
            top10,
            comparison,
            test_scores,
            metadata["train_scores"],
            metadata["reliability"],
            metadata["best_initial_name"],
            metadata["best_params"],
            float(df["price"].quantile(0.95)),
        )
        print(f"Rapport LaTeX: {report_path}")
        return

    if args.demo:
        model = joblib.load(MODELS_DIR / "Modele_optimal.joblib")
        print(json.dumps({
            "price_example": predict_price(),
            "scores": pd.read_csv(OUTPUT_DIR / "scores_final_model.csv").to_dict("records")[0],
        }, indent=2))
        save_inference_plot(df, model)
        return

    missing, stats, median_borough, top10 = save_eda(df)
    (
        model,
        X_test,
        y_test,
        comparison,
        test_scores,
        train_scores,
        reliability,
        best_name,
        best_params,
    ) = train_models(df)
    save_inference_plot(df, model)
    report_path = make_report(
        original_shape, df.shape, missing, stats, median_borough, top10,
        comparison, test_scores, train_scores, reliability, best_name, best_params,
        float(df["price"].quantile(0.95)),
    )
    print(f"Rapport LaTeX: {report_path}")
    print(f"Modele optimal: {MODELS_DIR / 'Modele_optimal.joblib'}")
    print(json.dumps(test_scores, indent=2))


if __name__ == "__main__":
    main()
