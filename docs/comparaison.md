# Comparaison des modèles et normalisations

## Résultats PR AUC (validation croisée sur le train)

| Modèle | StandardScaler | RobustScaler | MinMaxScaler | Meilleur réglage |
| :--- | :---: | :---: | :---: | :--- |
| **logreg** | 0,390 | 0,390 | 0,390 | `C = 1.0` |
| **hgb** | 0,430 | 0,430 | 0,430 | `learning_rate = 0.05`, `max_depth = None` |
| **rf** | 0,417 | 0,417 | 0,417 | `max_depth = None`, `min_samples_leaf = 5` |
| **knn** | 0,337 | 0,317 | 0,351 | `n_neighbors = 100` (standard/minmax) ou `50` (robust) |

## Analyse

1. **Quel modèle la normalisation ne change-t-elle pas ? Lequel change-t-elle le plus ? Pourquoi (seuils, poids, distances) ?**
   * **Modèles insensibles (`hgb` et `rf`) :** Ce sont des modèles basés sur des arbres de décision qui coupent chaque variable selon des seuils (`age <= 30`). Multiplier ou décaler une colonne ne change pas l'ordre des valeurs ni les coupures : les scores sont strictement identiques.
   * **Modèle le plus sensible (`knn`) :** KNN calcule des distances géométriques (euclidiennes) entre clients. Changer l'échelle des variables modifie directement le calcul des distances et donc les plus proches voisins trouvés. 

2. **Pourquoi `knn` est-il le moins bon avec `RobustScaler`?**
   * `RobustScaler` divise par l'écart interquartile ($Q_3 - Q_1$). Or, sur des variables très asymétriques avec beaucoup de valeurs identiques comme `pdays` (où plus de 80 % des clients valent `-1`), $Q_1 = -1$ et $Q_3 = -1$, donc $Q_3 - Q_1 = 0$[cite: 44]. Le scaler ne peut pas diviser par 0 et laisse les valeurs brutes (jusqu'à 871), ce qui donne un poids colossal à `pdays` dans le calcul des distances de KNN et écrase toutes les autres variables.

3. **En `standard`, le meilleur k de knn est 100, le bord de la grille. Que faire ?**
   * Lorsque le meilleur hyperparamètre atteint la borne supérieure de la grille (`100`), cela indique que le modèle bénéficierait peut-être d'un k encore plus grand. Il faut **élargir la grille** vers le haut (par exemple tester `[100, 150, 200, 300]`) pour vérifier si le score continue de progresser.

4. **Pourquoi chercher sur le train seulement, jamais sur la validation ni le test ?**
   * Le jeu de `validation` doit rester vierge pour choisir objectivement le modèle final et son seuil métier, tandis que le jeu de `test` sert uniquement à estimer la performance réelle en production. Si l'on réglait les hyperparamètres sur la validation ou le test, il y aurait une fuite d'information (*data leakage*) et le score final serait artificiellement optimiste.



## Choix du modèle final (MLflow)

| Modèle (`standard`) | Seuil optimal | PR AUC (CV) | Coût validation (`cout_val`) | Coût test (`cout_test`) |
| :--- | :---: | :---: | :---: | :---: |
| **hgb** | 0,10 | 0,428 | 28 395 € | 28 650 € |
| **rf** | 0,10 | 0,418 | 29 685 € | 29 890 € |
| **logreg** | 0,10 | 0,390 | 32 185 € | 31 330 € |
| **knn** | 0,10 | 0,332 | 32 620 € | 33 120 € |

1. **Quel modèle choisissez-vous, et pourquoi ?**
   * Nous choisissons `hgb` (`HistGradientBoostingClassifier`) avec `StandardScaler` et le seuil de décision `0,10`. C'est le modèle qui minimise le coût métier sur le jeu de validation, tout en obtenant la meilleure PR AUC.

2. **Pourquoi choisir sur `cout_val` et pas sur `cout_test` ?**
   * Le jeu de `validation` sert à comparer les modèles et à fixer le seuil de décision. Si l'on choisissait le modèle en regardant `cout_test`, le jeu de test participerait à la sélection : il perdrait son rôle d'arbitre indépendant et l'estimation du coût futur en production serait biaisée. `cout_test` sert uniquement à annoncer la performance attendue du modèle déjà retenu.