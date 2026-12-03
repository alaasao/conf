1. Chargement des données
Code : DATA_PATH et load_data()

DATA_PATH indique l’emplacement du fichier CSV.
pd.read_csv(DATA_PATH) charge les données.
Les filtres éliminent les prix, durées et coordonnées aberrants.
À expliquer :

« Le fichier est chargé avec pandas. Les filtres définissent les données utilisées pour l’apprentissage. »


#########################
2. Analyse exploratoire
Code : save_eda()

Ce bloc calcule :

les statistiques : lignes 67–69
les valeurs manquantes : lignes 70–73
les distributions : lignes 75–91
la matrice de corrélation : lignes 93–99
les prix médians géographiques : lignes 101–116
##################################
3. Prétraitement
Code : make_preprocessor()

données numériques : lignes 152–154
variables catégorielles : lignes 155–158
traitement du nom : lignes 159–166
assemblage des données transformées : lignes 168–174
À expliquer :

« Les variables numériques sont complétées puis normalisées, les catégories sont transformées en indicateurs et le nom est traité par TF-IDF. »
######################################""
4. Transformation du prix
Code : inverse_target()

Le programme applique log(1 + prix) avant l’entraînement dans train_models(), puis reconvertit les prédictions en dollars.

« Cette transformation permet au modèle de mieux gérer les prix très élevés. »

###########################################

5. Séparation des données
Code : ligne 207


À expliquer :

80 % pour entraîner ;
20 % pour tester ;
aucune réponse du test n’est utilisée pour l’apprentissage.
#####################################
6. Comparaison des modèles
Code : dictionnaire des dix modèles et boucle d’entraînement

Les dix modèles sont entraînés dans une même boucle. Après chaque modèle :

la prédiction est réalisée ;
la MAE, le RMSE et le R² sont calculés ;
le modèle est sauvegardé avec joblib.dump() : ligne 254.
La comparaison finale est créée à ligne 263.
###############################################
7. Optimisation du meilleur modèle
Code : RandomizedSearchCV

Les meilleurs paramètres sont sauvegardés à ligne 334.

« Après avoir identifié HistGradientBoosting, j’ai recherché ses meilleurs hyperparamètres. »

#################################""""
8. Validation
Code : scores test et validation croisée

scores finaux : MAE, RMSE, R² ;
validation croisée à trois plis ;
scores moyens et écarts enregistrés.
Montrez scores_validation.csv.

###############################
# 9. Diagnostics graphiques
Code :

prédictions réelles : ligne 382
résidus : ligne 382
importance des variables : ligne 405
dépendance géographique : ligne 428


###############################
10. Inférence
Code : predict_price()

Cette fonction :

reçoit les caractéristiques d’un logement ;
recharge le modèle sauvegardé ;
effectue une prédiction ;
reconvertit le résultat en dollars.
La démonstration est activée à ligne 587 :