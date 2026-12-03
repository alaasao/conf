Consignes importantes.
4) Tout résultat final d’un processus incluant l'entraînement (modèle, optimisation d'hyperparamètres,
validation croisée, etc) doit être sauvegardé sur le disque et rechargé lors de la démonstration (sans
réentraïnement. afin d’éviter la lenteur d'un entraïnement).
5) La durée de la présentation ne doit pas dépasser 5 minutes. Tout dépassement entraîne une pénalité.
6) Les livrables sont constitués du code Python et d'un rapport écrit présentant l'implémentation
technique et les approches appliquées, le rapport ne devant pas dépasser 10 pages. Le code doit être
nommé NOM_PRENOM.py et le rapport NOM_PRENOM.pdf, le code et le rapport doivent tous deux être
déposés sur Moodle, à l'emplacement « Projet / Livrables », au plus tard le vendredi 04/12/2026 à 9h00.
L'objectif de ce projet est de construire un modèle supervisé prédisant le prix de location par jour d'un logement
Airbnb à partir de ses caractéristiques. Le travail consiste à mettre en œuvre un pipeline complet
d'apprentissage automatique : analyse exploratoire, prétraitement, modélisation, validation et inférence. Le
dataset utilisé est AB NYC 2019.csv, disponible dans Moodle/Projet.
Voici les étapes du projet :
1) Analyse exploratoire
a) Analyser la distribution des caractéristiques numériques ainsi que celle de la variable cible.
b) Calculer les statistiques descriptives par attribut numérique.
c) Calculer le taux de valeurs manquantes par colonne et interpréter les résultats.
d) Visualiser la matrice de corrélation des attributs.
e) Réaliser l'analyse géographique : calculer le prix médian par arrondissement, identifier le top 10 des
quartiers les plus chers selon le prix médian, et tracer la carte latitude/longitude colorée par le prix.
2) Prétraitement
a) Filtrer les outliers et justifier chaque borne.
b) Imputer les données manquantes.
c) Normaliser les attributs.
d) Encoder les variables textuelles courtes en variables adaptées.
e) Encoder les variables textuelles longues (TF-IDF), puis réduire leur dimension et les intégrer comme
caractéristiques dans le modèle.
3) Modélisation
a) Entraîner 10 modèles différents et sauvegarder les versions finales sur le disque.
b) Evaluer 3 métriques pour chaque modèle et les afficher dans un tableau comparatif.
c) Optimiser les hyperparamètres du meilleur modèle obtenu précédemment et sauvegarder les
valeurs optimales finales sur le disgue.
d) Produire les visualisations suivantes :
• Tracer les prédictions et les sorties réelles.
• Tracer l'histogramme des résidus.
• Déterminer et afficher les caractéristiques importantes.
• Tracer la représentation graphique du modèle.
4) Validation
a) Mesurer la fiabilité du modèle optimal, sauvegarder ses scores finaux de performance sur disque, et
les afficher.
b) Diagnostiquer le surapprentissage.
c) Proposer une solution au surapprentissage.
d) Estimer l'erreur de généralisation.
5) Inférence
a) Implémenter une fonction de prédiction avec des arguments nommés et des valeurs par défaut pour
tous les attributs.
b)Visualiser les prédictions en fonction de la médiane observée par catégorie sur 2 attributs clés.


def make_report(original_shape, filtered_shape, missing, stats, median_borough, top10,
                comparison, test_scores, train_scores, reliability, best_name,
                best_params, price_p95):
    retained_pct = filtered_shape[0] / original_shape[0] * 100
    missing_rows = "\n".join(
        f"{latex_escape(column)} & {value:.2f}\\% \\\\"
        for column, value in missing.head(5).items()
    )
    summary_features = [
        "price",
        "latitude",
        "longitude",
        "minimum_nights",
        "number_of_reviews",
        "reviews_per_month",
        "calculated_host_listings_count",
        "availability_365",
    ]
    summary_rows = "\n".join(
        f"{latex_escape(feature.replace('_', ' '))} & "
        f"{stats.loc[feature, 'mean']:.2f} & "
        f"{stats.loc[feature, '50%']:.2f} & "
        f"{stats.loc[feature, 'std']:.2f} \\\\"
        for feature in summary_features
    )
    borough_rows = "\n".join(
        f"{latex_escape(name)} & {value:.2f}\\$ \\\\"
        for name, value in median_borough.items()
    )
    top10_rows = "\n".join(
        f"{latex_escape(name)} & {value:.2f}\\$ \\\\"
        for name, value in top10.items()
    )
    model_rows = "\n".join(
        f"{latex_escape(row['Modele'])} & {row['MAE']:.2f} & "
        f"{row['RMSE']:.2f} & {row['R2']:.4f} \\\\"
        for _, row in comparison.iterrows()
    )
    params = ", ".join(
        f"{key.removeprefix('model__')}={value}"
        for key, value in best_params.items()
    )
    price_stats = stats.loc["price"]
    rmse_ratio = test_scores["RMSE"] / max(train_scores["RMSE"], 1e-12)
    if rmse_ratio > 1.5:
        overfit_summary = (
            "L'erreur test est nettement superieure a l'erreur d'entrainement, "
            "ce qui suggere un surapprentissage."
        )
    else:
        overfit_summary = (
            "Les erreurs d'entrainement et de test restent relativement proches; "
            "les scores ne montrent pas un ecart important de generalisation."
        )

    template = r"""\documentclass[10pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[french]{babel}
\usepackage[margin=1.6cm]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{hyperref}
\usepackage{caption}
\setlength{\parskip}{3pt}
\setlength{\parindent}{0pt}
\title{Prediction du prix journalier des logements Airbnb a New York}
\author{ALAA SAO}
\date{\today}
\begin{document}
\maketitle

\section{Donnees et analyse exploratoire}
Le jeu \texttt{AB\_NYC\_2019.csv} contient @@INITIAL_ROWS@@ observations et
@@INITIAL_COLS@@ colonnes. Le filtrage conserve @@FILTERED_ROWS@@ lignes
(@@RETAINED_PCT@@\%). La cible est le prix journalier en dollars. Apres filtrage,
son prix median est @@PRICE_MEDIAN@@\$, sa moyenne @@PRICE_MEAN@@\$, et son
95e percentile @@PRICE_P95@@\$; la distribution est fortement asymetrique.

Les principales proportions de valeurs manquantes, mesurees avant imputation,
sont presentees ci-dessous. Le nom manquant est remplace par un libelle
explicite; les attributs numeriques utilises par le modele sont imputes par la
mediane dans le pipeline. \texttt{reviews\_per\_month} est impute a zero:
100\% des annonces ou cette valeur manque ont zero avis. \texttt{last\_review}
et \texttt{host\_name} ne sont pas utilises comme variables explicatives.
\begin{center}
\begin{tabular}{lr}
\toprule Colonne & Valeurs manquantes \\
\midrule
@@MISSING_ROWS@@
\bottomrule
\end{tabular}
\end{center}
Les statistiques completes des attributs numeriques sont sauvegardees en CSV;
le tableau ci-dessous resume les variables numeriques utilisees et la cible.
\begin{center}
\small
\begin{tabular}{lrrr}
\toprule Attribut & Moyenne & Mediane & Ecart-type \\
\midrule
@@SUMMARY_ROWS@@
\bottomrule
\end{tabular}
\end{center}
\begin{figure}[h]
\centering
\includegraphics[width=.47\textwidth,height=.34\textheight,keepaspectratio]{resultats/figures/distributions.png}
\includegraphics[width=.47\textwidth,height=.34\textheight,keepaspectratio]{resultats/figures/correlation.png}
\caption{Distributions de la cible et de variables numeriques; matrice de correlation.}
\end{figure}

\clearpage
\section{Analyse geographique}
Le prix median varie selon les arrondissements. La carte est coloriee par
\(\log(1+\text{prix})\) pour rendre les differences de prix visibles.
\begin{center}
\begin{minipage}{.38\textwidth}
\centering
\begin{tabular}{lr}
\toprule Arrondissement & Prix median \\
\midrule
@@BOROUGH_ROWS@@
\bottomrule
\end{tabular}

\vspace{4pt}
\begin{tabular}{lr}
\toprule Top 10 des quartiers & Prix median \\
\midrule
@@TOP10_ROWS@@
\bottomrule
\end{tabular}
\end{minipage}\hfill
\begin{minipage}{.58\textwidth}
\centering
\includegraphics[width=\textwidth,height=.66\textheight,keepaspectratio]{resultats/figures/carte_prix.png}
\end{minipage}
\end{center}
\begin{center}
\includegraphics[width=.80\textwidth,height=.25\textheight,keepaspectratio]{resultats/figures/top10_quartiers.png}
\end{center}

\clearpage
\section{Pretraitement et comparaison des modeles}
Les valeurs aberrantes sont filtrees par des bornes interpretable: prix entre
10 et 1000 dollars (prix positif et exclusion des tarifs extremes), sejour
minimum entre 1 et 365 nuits (valeurs admissibles jusqu'a un an), et coordonnees
dans la zone de New York (latitude 40.50--40.92, longitude -74.25-- -73.70).
Ces filtres gardent @@RETAINED_PCT@@\% des annonces. Les variables numeriques
sont imputees par la mediane puis standardisees; les variables categorielles
sont imputees par le mode et encodees en indicatrices. Le champ textuel
\texttt{name} est vectorise par TF--IDF (jusqu'a 3000 termes, unigrammes et
bigrammes), puis reduit a 32 composantes par TruncatedSVD. La cible est
transformee par \(\log(1+y)\) pendant l'apprentissage; les predictions sont
reconverties en dollars pour le calcul des metriques.

\begin{center}
\small
\begin{tabular}{lrrr}
\toprule Modele & MAE (\$) & RMSE (\$) & \(R^2\) \\
\midrule
@@MODEL_ROWS@@
\bottomrule
\end{tabular}
\end{center}
Les dix modeles sont compares sur le meme jeu test independant (20\% des
donnees). Le modele classe premier par RMSE est @@BEST_MODEL@@; ses
hyperparametres ont ete recherches par validation croisee a trois plis. Pour
limiter le cout, les modeles sont ajustes sur un maximum de 30000 observations
(8000 pour SVR); la recherche utilise au plus 12000 observations et le modele
final est re-ajuste sur les 30000 observations d'entrainement.
\begin{center}
\includegraphics[width=.78\textwidth,height=.30\textheight,keepaspectratio]{resultats/figures/predictions_reelles.png}
\end{center}

\clearpage
\section{Validation, fiabilite et surapprentissage}
Le modele optimal retenu est \texttt{@@BEST_MODEL@@}, avec les hyperparametres
@@BEST_PARAMS@@. Il est ensuite ajuste sur l'ensemble d'entrainement. Sur le
jeu test, MAE = @@TEST_MAE@@\$, RMSE = @@TEST_RMSE@@\$ et \(R^2\) =
@@TEST_R2@@. Les scores d'entrainement sont MAE = @@TRAIN_MAE@@\$,
RMSE = @@TRAIN_RMSE@@\$ et \(R^2\) = @@TRAIN_R2@@.

La validation croisee sur un sous-ensemble de la partie d'entrainement estime MAE =
@@CV_MAE@@\$\(\pm\)@@CV_MAE_STD@@\$, RMSE = @@CV_RMSE@@\$\(\pm\)@@CV_RMSE_STD@@\$
et \(R^2\) = @@CV_R2@@\(\pm\)@@CV_R2_STD@@. Le jeu test independant fournit
l'estimation finale de l'erreur de generalisation: RMSE = @@TEST_RMSE@@\$.
@@OVERFIT_SUMMARY@@ La recherche explore des hyperparametres qui controlent la
complexite du modele (par exemple nombre de feuilles ou regularisation pour
HistGradientBoosting); la validation croisee guide la selection et le jeu test
reste reserve a l'evaluation finale. Le ratio RMSE(test)/RMSE(train) est
@@RMSE_RATIO@@.
\begin{center}
\includegraphics[width=.75\textwidth,height=.35\textheight,keepaspectratio]{resultats/figures/residus.png}
\end{center}

\clearpage
\section{Caracteristiques importantes, representation et inference}
L'importance est estimee par permutation sur un echantillon du jeu test; les
valeurs positives indiquent les attributs dont la permutation degrade le plus
le RMSE. La dependance partielle illustre l'effet moyen de la latitude et de
la longitude sur la prediction, les autres variables etant moyennees. La fonction Python
\texttt{predict\_price()} accepte les onze attributs avec valeurs par defaut et
le mode \texttt{--demo} recharge le modele sauvegarde sans le reentrainer.
\begin{center}
\includegraphics[width=.47\textwidth,height=.32\textheight,keepaspectratio]{resultats/figures/importances.png}
\includegraphics[width=.47\textwidth,height=.32\textheight,keepaspectratio]{resultats/figures/structure_modele.png}

\includegraphics[width=.82\textwidth,height=.28\textheight,keepaspectratio]{resultats/figures/inferer_categories.png}
\end{center}
Les artefacts (dix modeles de comparaison, modele optimal, hyperparametres,
metadonnees, scores, tableaux et figures) sont sauvegardes dans
\texttt{resultats/}.
\end{document}
"""
    replacements = {
        "@@INITIAL_ROWS@@": str(original_shape[0]),
        "@@INITIAL_COLS@@": str(original_shape[1]),
        "@@FILTERED_ROWS@@": str(filtered_shape[0]),
        "@@RETAINED_PCT@@": f"{retained_pct:.2f}",
        "@@PRICE_MEDIAN@@": f"{price_stats['50%']:.2f}",
        "@@PRICE_MEAN@@": f"{price_stats['mean']:.2f}",
        "@@PRICE_P95@@": f"{price_p95:.2f}",
        "@@MISSING_ROWS@@": missing_rows,
        "@@SUMMARY_ROWS@@": summary_rows,
        "@@BOROUGH_ROWS@@": borough_rows,
        "@@TOP10_ROWS@@": top10_rows,
        "@@MODEL_ROWS@@": model_rows,
        "@@BEST_MODEL@@": latex_escape(best_name),
        "@@BEST_PARAMS@@": latex_escape(params),
        "@@TEST_MAE@@": f"{test_scores['MAE']:.2f}",
        "@@TEST_RMSE@@": f"{test_scores['RMSE']:.2f}",
        "@@TEST_R2@@": f"{test_scores['R2']:.4f}",
        "@@TRAIN_MAE@@": f"{train_scores['MAE']:.2f}",
        "@@TRAIN_RMSE@@": f"{train_scores['RMSE']:.2f}",
        "@@TRAIN_R2@@": f"{train_scores['R2']:.4f}",
        "@@CV_MAE@@": f"{reliability['CV_MAE_mean']:.2f}",
        "@@CV_MAE_STD@@": f"{reliability['CV_MAE_std']:.2f}",
        "@@CV_RMSE@@": f"{reliability['CV_RMSE_mean']:.2f}",
        "@@CV_RMSE_STD@@": f"{reliability['CV_RMSE_std']:.2f}",
        "@@CV_R2@@": f"{reliability['CV_R2_mean']:.4f}",
        "@@CV_R2_STD@@": f"{reliability['CV_R2_std']:.4f}",
        "@@OVERFIT_SUMMARY@@": overfit_summary,
        "@@RMSE_RATIO@@": f"{rmse_ratio:.2f}",
    }
    for token, value in replacements.items():
        template = template.replace(token, value)

    report_path = BASE_DIR / "ALAA_SAO.tex"
    report_path.write_text(template, encoding="utf-8")
    return report_path

