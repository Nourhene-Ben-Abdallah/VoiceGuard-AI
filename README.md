# Vishing Detection

## 1. Présentation du projet

Le **vishing** (*voice phishing*) est une forme de fraude qui utilise les appels téléphoniques pour tromper les victimes et obtenir des informations personnelles ou bancaires.

Ce projet vise à développer un système capable de détecter les appels frauduleux à partir de fichiers audio.

Le système utilise des techniques de traitement audio, de reconnaissance vocale et de machine learning pour distinguer deux catégories :

- **Legitimate :** appel normal.
- **Vishing :** appel frauduleux.

Deux branches sont étudiées et comparées :

- une branche **audio** (embeddings Wav2Vec2 XLS-R + Logistic Regression) ;
- une branche **texte** (transcription Whisper, puis TF-IDF ou XLM-R fine-tuné).

Le projet étudie également les données multilingues afin de pouvoir travailler avec différentes langues et dialectes.

> **État des connaissances en une phrase.** Sur VISHGUARD, les deux branches obtiennent des scores très élevés (95,4 % pour l'audio, 99 à 100 % pour le texte), mais ces scores mesurent surtout la facilité à séparer deux classes de données synthétiques. Les tests sur de vrais appels (robocalls FTC) et sous dégradation du signal montrent que ces scores ne se transfèrent pas de façon mesurable au réel : voir les sections 6.5 à 6.8 et 8.

## 2. Objectifs

- Collecter et analyser des datasets audio.
- Vérifier la qualité des données et des labels.
- Préparer les fichiers audio pour l'entraînement.
- Extraire des caractéristiques à partir des signaux audio et des transcriptions.
- Entraîner et comparer plusieurs modèles de machine learning.
- Évaluer les performances des modèles, y compris hors de leur domaine d'entraînement.
- Mesurer la robustesse au canal téléphonique et au bruit, et identifier les raccourcis du dataset.
- Améliorer la détection des appels frauduleux.
- Préparer le modèle pour une future utilisation dans une application.

## 3. Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python | Développement du projet |
| Git et GitHub | Gestion du code et collaboration |
| Apache Spark / PySpark | Préparation et traitement des données |
| Librosa, SciPy, SoundFile | Traitement audio, MFCC, indicateurs de bruit, dégradations du signal |
| Scikit-learn | Entraînement et évaluation des modèles (Logistic Regression, TF-IDF) |
| PyTorch | Extraction des embeddings audio, fine-tuning |
| Wav2Vec2 XLS-R 300M | Extraction des caractéristiques audio |
| Whisper `large-v3` (Hugging Face `transformers`) | Transcription des appels |
| XLM-RoBERTa base (Hugging Face `transformers`) | Classification des transcriptions (multilingue) |
| Kaggle | Utilisation du GPU pour les expériences |
| DVC | Gestion du pipeline et versionnement des données |
| MLflow | Suivi des expériences et des résultats |

## 4. Architecture du repository

Les éléments marqués **(nouveau)** correspondent aux expériences menées dans les notebooks 01 à 09 et à intégrer au dépôt.

```text
vishing-detection/
├── configs/
├── docs/
│   ├── architecture.md
│   ├── resultats.md                      (nouveau) résultats détaillés et tableaux complets
│   ├── limites.md                        (nouveau) limites, hypothèses et décisions
│   └── datasets.md                       (nouveau) sources, licences, citations (VISHGUARD, FTC Robocalls)
├── data/
│   ├── raw/
│   ├── external/                         (nouveau) données publiques téléchargées à l'exécution (non versionnées)
│   │   └── ftc_robocalls/
│   ├── interim/
│   ├── processed/
│   │   └── transcripts/                  (nouveau) transcripts.parquet (propre), transcripts_noisy_10db.parquet
│   ├── features/                         embeddings VISHGUARD, copies dégradées (caches .npz / .parquet)
│   └── metadata/
├── notebooks/
│   └── kaggle/                           notebooks 01 à 09 tels qu'exécutés
├── scripts/                              scripts utilitaires, lancés à la main
│   ├── test_all_models.py                rejoue les modèles sauvegardés sur le test (rapport : reports/test_models/)
│   ├── mfcc_baseline.py                  baseline MFCC
│   ├── make_transcripts.py
│   ├── check_lots.py
│   └── check_ftc_words.py
├── tools/
│   └── sync_check.py
├── src/
│   └── vishing_detection/
│       ├── data/
│       │   └── robocalls.py              (nouveau) téléchargement, doublons, campagnes
│       ├── audio/
│       │   ├── augment.py                existant : à étendre (bande étroite, µ-law, bruit coloré, égalisation)
│       │   └── indicators.py             (nouveau) indicateurs de bruit et de spectre
│       ├── text/                         (nouveau)
│       │   ├── classify.py               TF-IDF, XLM-R, troncature à 25 mots
│       │   ├── evaluate.py               métriques texte (build_metrics_text), validation par lot
│       │   └── finetune.py               fine-tuning XLM-R
│       ├── spark/
│       ├── models/
│       ├── evaluation/                   (nouveau)
│       │   ├── stats.py                  Wilson, bootstrap par campagne, McNemar
│       │   ├── robustness.py             évaluation sous dégradations
│       │   └── real_world.py             évaluation sur les robocalls
│       ├── tracking/
│       └── pipeline/                     run_stage, run_new_stage et new_stages.py (étapes issues des notebooks, dont la transcription Whisper)
├── kaggle/                               métadonnées des datasets Kaggle utilisés
├── tests/                                (à compléter) dégradations, statistiques, segmentation
├── models/                               xlmr_full/, xlmr_trunc/, head_audio_reference.joblib, head_audio_augmentee.joblib (via DVC)
├── reports/
│   ├── metrics/                          (nouveau) tous les metrics_*.json et scores_*.csv
│   ├── test_models/                      test_all_models.json (rejeu des modèles sauvegardés)
│   └── figures/
├── deployment/
├── .github/workflows/
├── dvc.yaml
├── params.yaml
├── requirements.txt
└── README.md
```

Les gros fichiers (audio, modèles, embeddings) ne sont pas versionnés dans Git : ils passent par DVC ou sont téléchargés à l'exécution.

## 5. Pipeline de traitement

Le projet utilise plusieurs étapes pour préparer les données et entraîner les modèles.

### 5.1. Collecte et préparation des données

Plusieurs datasets ont été étudiés :

- KorCCVi
- FTC Robocalls
- TeleAntiFraud-28k
- VISHGUARD

Le dataset **VISHGUARD** a été choisi pour les premières expériences.

Il contient des appels en anglais et en français, avec deux catégories : fraude et appel légitime.

Au total, 2 061 appels ont été utilisés.

Le dataset **FTC Robocalls** (Robocall Audio Dataset de NCSU, enregistrements publiés par la FTC) est utilisé comme **jeu de test hors domaine** : il n'est jamais utilisé pour l'entraînement (voir 6.5).

### 5.2. Validation des données

Une première étape avec PySpark permet de vérifier :

- Les fichiers audio.
- Les durées des appels.
- Les labels.
- Les doublons.
- Les ensembles d'entraînement, de validation et de test.

### 5.3. Préparation audio

Les fichiers audio sont préparés et découpés en segments de 10 secondes, avec un chevauchement de 5 secondes.

Les fichiers sont rééchantillonnés à 16 kHz.

### 5.4. Extraction des caractéristiques audio

Deux approches ont été testées :

**Approche 1 : MFCC**

Les caractéristiques audio MFCC et d'autres informations acoustiques sont extraites avec Librosa et PySpark.

**Approche 2 : Wav2Vec2 XLS-R**

Le modèle pré-entraîné Wav2Vec2 XLS-R 300M est utilisé pour extraire des embeddings audio (moyenne de `last_hidden_state` sur chaque segment, en fp32).

L'extraction est réalisée sur Kaggle avec un GPU.

### 5.5. Entraînement des modèles

Plusieurs approches ont été testées :

- Classe majoritaire.
- Classification basée sur la durée de l'appel.
- MFCC avec Logistic Regression.
- Embeddings Wav2Vec2 avec Logistic Regression (score d'appel = moyenne des scores de segments).
- Transcription Whisper `large-v3`, puis TF-IDF + Logistic Regression ou XLM-R base fine-tuné.
- Variante texte **tronquée aux 25 premiers mots** (le plus court appel en compte 26) pour supprimer l'indice de longueur.
- Tête audio **augmentée** : Logistic Regression entraînée sur les embeddings propres et sur des copies dégradées (bruit, bande téléphonique, égalisation) avec une dégradation tirée au hasard indépendamment du label.

Les résultats sont comparés pour identifier l'approche la plus intéressante.

### 5.6. Évaluation

Les modèles sont évalués à l'aide de plusieurs métriques :

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Matrice de confusion
- Taux de détection (rappel) à seuil 0,5 sur les jeux sans classe légitime (robocalls)
- Intervalles de Wilson à 95 %, bootstrap par campagne et test de McNemar apparié quand les mêmes appels sont comparés

Une analyse supplémentaire est également réalisée pour vérifier l'influence de la durée des appels sur les résultats.

### 5.7. Évaluation hors domaine et robustesse

Trois familles de tests complètent l'évaluation sur VISHGUARD :

1. **Appels réels (FTC Robocalls)** : taux de détection des têtes audio et des modèles texte, calculé sur les transcriptions uniques et en moyenne par campagne.
2. **Dégradations contrôlées** : sur 150 appels légitimes et 150 appels frauduleux du test VISHGUARD, l'audio est dégradé (bruit blanc, rose ou brun, bande téléphonique 300-3 400 Hz à 8 kHz, µ-law, égalisation, babillage) et les faux positifs sur les appels légitimes sont mesurés.
3. **Audit acoustique** : indicateurs de bruit et de spectre calculés par appel, AUC de chaque indicateur seul, comparaison avec les robocalls.

## 6. Résultats préliminaires

Toutes les valeurs ci-dessous sont des résultats d'expériences sur des données **synthétiques** (VISHGUARD) ou sur des robocalls **sans classe légitime** (FTC). Elles ne valident pas le système sur des appels réels.

### 6.1. Informations sur les données

| Élément | Valeur |
|---|---|
| Dataset | VISHGUARD |
| Langues | Anglais et français |
| Nombre d'appels | 2 061 |
| Entraînement | 1 442 |
| Validation | 206 |
| Test | 413 |
| Durée des segments | 10 secondes |
| Chevauchement | 5 secondes |

Les données sont séparées en trois ensembles : entraînement, validation et test.

La séparation est réalisée au niveau de l'appel afin d'éviter que des segments d'un même appel soient présents dans plusieurs ensembles.

Le manifest contient 30 lots d'environ 67 appels, chacun mélangeant les deux classes et les deux langues. Chaque lot est réparti entre entraînement, validation et test.

### 6.2. Comparaison des modèles sur VISHGUARD

Les résultats obtenus sur les 413 appels de test sont les suivants :

| Modèle | Accuracy | F1-score | AUC |
|---|---:|---:|---:|
| Classe majoritaire | 49,9 % | - | - |
| Durée de l'appel (seuil à 18,9 s) | 95,6 % | - | - |
| Durée de l'appel (Logistic Regression) | 94,2 % | - | 0,993 |
| MFCC + Logistic Regression | 85,0 % | 0,861 | 0,936 |
| Wav2Vec2 XLS-R 300M + Logistic Regression (tête de référence) | 95,4 % | 0,956 | 0,994 |
| Wav2Vec2 XLS-R 300M + Logistic Regression (tête augmentée) | 95,9 % | - | 0,994 |
| Texte : nombre de mots de la transcription seul | 95,2 % | 0,951 | 0,992 |
| Texte : TF-IDF + Logistic Regression | 100 % | 1,000 | 1,000 |
| Texte : XLM-R base fine-tuné | 100 % | 1,000 | 1,000 |
| Texte tronqué à 25 mots : TF-IDF + Logistic Regression | 99,0 % | 0,990 | 0,9999 |
| Texte tronqué à 25 mots : XLM-R base fine-tuné | 99,3 % | 0,993 | 0,9998 |

Pour la tête audio de référence, l'étape `evaluate` du pipeline donne une précision de 0,923 et un rappel de 0,990 : 17 faux positifs (appels légitimes signalés comme fraude) et 2 faux négatifs sur 413 appels. Le rejeu de la tête sauvegardée (`scripts/test_all_models.py`) et le recalcul sur Kaggle (embeddings recalculés, fp32) donnent 95,2 % d'accuracy, soit un appel de moins que le pipeline (393 bonnes réponses contre 394) ; l'AUC est identique (0,994).

Les lignes texte du tableau sont celles du notebook 02, calculées sur les transcriptions Whisper (dataset Kaggle `transcripts`, colonnes `sample_id`, `text`, `n_words`). `scripts/test_all_models.py` rejoue ces modèles sur le fichier désigné par `paths.transcripts` dans `params.yaml` (`data/processed/transcripts/transcripts.parquet`), qui contient les scripts d'origine et non les transcriptions Whisper (voir 6.4). Il retrouve l'accuracy du notebook pour tous les modèles texte sauf « nombre de mots », qui recompte les mots du texte lu : 93,9 % d'accuracy (AUC 0,988) contre 95,2 % (AUC 0,992), soit 5 appels d'écart, probablement dus à ce changement de texte. L'AUC du XLM-R tronqué passe aussi de 0,9998 à 0,9999.

La validation croisée par lot (`lot_cv`, sur les 2 061 appels) du TF-IDF + Logistic Regression donne 99,95 % d'accuracy (1 appel mal classé sur 2 061) et 99,66 % sur les textes tronqués à 25 mots (7 appels sur 2 061), avec une AUC de 1,000 dans les deux cas.

**Lecture.** Sur VISHGUARD, TF-IDF atteint le même score que XLM-R, y compris sur les textes tronqués. Le gain d'un modèle de langage sur un simple sac de mots est donc nul : les classes se distinguent par leur vocabulaire. Ce résultat reflète la facilité de la tâche sur ce corpus, pas une compréhension du sens.

### 6.3. Analyse de la durée des appels

Une limite importante a été identifiée pendant les expériences.

Les appels frauduleux sont généralement plus longs que les appels légitimes dans le dataset utilisé.

La durée seule permet donc d'obtenir une accuracy de 95,6 %.

Pour mieux comprendre ce problème, une analyse supplémentaire a été réalisée sur 90 appels dont la durée est proche du seuil de 18,9 secondes.

Les résultats sont les suivants :

| Approche | AUC |
|---|---:|
| Durée seule | 0,883 |
| Nombre de mots de la transcription seul | 0,916 |
| Wav2Vec2 + Logistic Regression | 0,979 |
| Texte : TF-IDF (complet / tronqué à 25 mots) | 1,000 / 0,999 |
| Texte : XLM-R (complet / tronqué à 25 mots) | 1,000 / 0,9985 |

Cette expérience montre que les modèles utilisent d'autres informations que la durée. Pour le texte, il s'agit du vocabulaire : le nombre de mots est constant après troncature, et le score reste à 99 %.

Cependant, cette analyse reste préliminaire, car elle repose sur un nombre limité d'appels.

### 6.4. Transcription Whisper

- 2 061 appels transcrits avec Whisper `large-v3` (pipeline Hugging Face, décodage glouton), environ 70 minutes sur GPU T4, aucune transcription vide.
- Nombre de mots par appel (transcriptions Whisper, notebook 01) : 44,5 en moyenne pour les appels légitimes (écart-type 5,5) et 65,7 pour les appels frauduleux (écart-type 7,3). La corrélation entre le nombre de mots et la durée est de 0,934.
- Attention : le fichier `data/processed/transcripts/transcripts.parquet` du dépôt ne contient pas ces transcriptions. Il est produit par `scripts/make_transcripts.py` à partir du champ `script` de VISHGUARD, c'est-à-dire le texte d'origine utilisé pour générer les voix. Sur ce fichier, la moyenne est de 44,5 mots (légitimes, écart-type 5,5) et 65,3 mots (frauduleux, écart-type 7,4). La sortie Whisper, utilisée par les notebooks, est dans le dataset Kaggle `transcripts` et reste à rapatrier dans le dépôt.

### 6.5. Test sur de vrais robocalls (FTC)

**Le jeu de données.** Robocall Audio Dataset (NCSU) : 1 432 appels, dont 1 378 en anglais et 54 en mandarin, issus de 31 campagnes. Ce sont tous des appels **suspectés illégaux** : il n'existe **aucune classe légitime**. Les transcriptions fournies (Whisper *medium*) sont utilisées pour le texte. Environ 41 % des transcriptions anglaises sont des doublons exacts (808 uniques sur 1 378). Une partie des appels n'est pas du vishing au sens strict (appels marketing, appels « test »), et ce sont des messages préenregistrés, pas des conversations en direct.

**Conséquence.** On ne mesure qu'un **taux de détection** à seuil 0,5. Ni faux positifs, ni précision, ni AUC ne sont calculables : un modèle qui répondrait « fraude » à tout audio hors domaine obtiendrait 100 %.

**Modèles texte** (entraînés sur VISHGUARD, 808 transcriptions anglaises uniques) :

| Modèle | Taux de détection | IC95 (Wilson) | Moyenne par campagne |
|---|---:|---|---:|
| XLM-R complet | 6,7 % | 5,2 à 8,6 % | 5,4 % |
| XLM-R tronqué à 25 mots | 32,1 % | 28,9 à 35,4 % | 29,9 % |
| TF-IDF complet | 6,2 % | 4,7 à 8,1 % | 7,0 % |
| TF-IDF tronqué à 25 mots | 47,4 % | 44,0 à 50,9 % | 44,8 % |

En mandarin (54 appels), XLM-R détecte 0 % (complet) et 13 % (tronqué) : les modèles n'ont vu que de l'anglais et du français. Les modèles texte ne généralisent pas aux scripts réels, et XLM-R ne fait pas mieux que TF-IDF.

**Têtes audio** (808 anglais uniques, notebook 04) : la tête de référence signale **99,1 %** des appels (moyenne des segments), 98,6 % avec le seul premier segment, 99,4 % avec le maximum des segments. En mandarin, 100 %.

**Têtes audio de référence et augmentée** (398 appels échantillonnés, notebook 08, recalcul sur 306 transcriptions uniques) :

| Tête | Appels signalés (tous) | Transcriptions uniques | IC95 par campagne (bootstrap) |
|---|---:|---:|---|
| Référence | 99,5 % | 99,3 % | 98,3 à 100 % |
| Augmentée | 77,6 % | 79,1 % | 73,7 à 84,3 % |

Sur les 306 appels uniques, 62 passent de « fraude » à « non-fraude » avec l'augmentation et aucun dans l'autre sens (test de McNemar exact, p de l'ordre de 10⁻¹⁹). Les scores de la tête augmentée sont peu tranchés : 36,6 % tombent entre 0,3 et 0,7 et 4,2 % seulement sont sous 0,2. Le taux de 79 % dépend donc fortement du seuil de 0,5.

### 6.6. Robustesse de la tête audio aux dégradations (VISHGUARD, 150 + 150 appels)

**Tête de référence** (notebook 05) :

| Condition | Détection fraude | Faux positifs (légitimes) | AUC |
|---|---:|---:|---:|
| Propre | 98,7 % | 8,7 % | 0,995 |
| Bande téléphonique 8 kHz | 95,3 % | 13,3 % | 0,972 |
| 8 kHz + µ-law | 93,3 % | 10,7 % | 0,971 |
| Bruit blanc 15 dB | 100 % | **98,7 %** | 0,938 |
| Téléphone + µ-law + bruit blanc 15 dB | 100 % | **96,7 %** | 0,892 |

Le filtre téléphonique et la compression coûtent environ 4 points d'accuracy, mais un bruit blanc à 15 dB fait passer 148 appels légitimes sur 150 pour des fraudes. L'AUC reste élevée : le classement est en grande partie conservé, c'est le seuil de 0,5 qui est décalé.

**Tête de référence contre tête augmentée** (notebook 07, valeurs du résumé du notebook, à vérifier dans les fichiers de métriques) :

| Condition | Faux positifs, référence | Faux positifs, augmentée |
|---|---:|---:|
| Bruit blanc 15 dB | 98,7 % | 7,3 % |
| Téléphone + bruit blanc 15 dB | 95,3 % | 8,7 % |
| 8 kHz + µ-law | 48,7 % | 10,7 % |
| Babillage 10 dB (inédit) | 50,0 % | 5,3 % |
| Passe-bas 2,5 kHz (inédit) | 90,0 % | 15,3 % |
| Bruit blanc 0 dB (hors plage d'entraînement) | non rapporté | 54,7 % (AUC 0,838) |
| Pente −8 dB/octave (hors plage d'entraînement) | non rapporté | 32,7 % (AUC 0,951) |

Sur audio propre, la tête augmentée garde la même qualité (AUC 0,994 contre 0,995). L'augmentation est efficace sur les dégradations qu'elle couvre et partiellement sur deux conditions inédites ; elle échoue au-delà des plages d'entraînement. L'implémentation de la compression µ-law diffère entre les notebooks 05 et 07 (7 : 48,7 % de faux positifs pour la référence, 5 : 10,7 %) : ces deux lignes ne sont pas comparables.

### 6.7. Audit acoustique de VISHGUARD et des robocalls

**Le bruit n'est pas un raccourci du dataset** (notebook 06, valeurs du résumé du notebook, à vérifier) :

- Les appels frauduleux sont légèrement plus propres que les légitimes : plancher de bruit médian −43,8 dB (fraude) contre −41,8 dB (légitime), AUC 0,43.
- Pris un par un, sur tous les segments, les indicateurs de bruit sont faibles (AUC : plancher 0,57, hautes fréquences 0,58, dynamique 0,55). Seuls le pic (0,79) et le niveau (0,73) ressortent : ce sont des mesures de niveau, pas de bruit. La régression sur les 8 indicateurs atteint 0,907, mais ce chiffre mélange l'effet de la durée.
- Sur le premier segment plein de 10 s (un segment par appel, longueur identique), les indicateurs de bruit restent faibles (plancher 0,56, silences numériques 0,52, dynamique 0,54), le pic (0,77) et le niveau (0,69) ressortent, et la régression sur les 8 indicateurs reste à 0,846 d'AUC (IC95 0,811 à 0,880). Il existe donc un profil acoustique propre à chaque classe, qui n'est pas un profil de bruit (niveau, équilibre spectral).
- Les indicateurs apportent un peu au-delà de la durée (0,982 contre 0,955), mais l'écart est suggestif, pas démontré.

**Les robocalls sont à bande étroite, pas bruités** (notebooks 08 et 09, médianes) :

| Indicateur | VISHGUARD légitime | VISHGUARD fraude | Robocalls FTC |
|---|---:|---:|---:|
| Plancher de bruit (dB) | −41,8 | −43,8 | −57,9 |
| Énergie au-dessus de 4 kHz (dB) | −25,9 | −27,0 | −47,1 |
| Part de l'énergie dans 300-3 400 Hz | 0,27 | 0,27 | 0,49 |
| Platitude spectrale | 0,038 | 0,028 | 0,003 |
| Pic | 0,98 | 0,93 | 0,52 |

Le bruit blanc simulé du notebook 05 n'est donc pas un bon modèle des robocalls réels : ceux-ci sont plus propres que VISHGUARD, mais à bande étroite.

### 6.8. Test « bande étroite » calibré (notebook 09)

Un filtre Butterworth (150-3 400 Hz, ordre 4), choisi automatiquement parmi 40 combinaisons pour rapprocher les indicateurs des robocalls (sans ajouter de bruit), est appliqué aux appels légitimes de VISHGUARD. **La calibration est partielle** : après filtrage, l'énergie au-dessus de 4 kHz est de −42,9 dB (cible −47,1), la part de la bande 300-3 400 Hz de 0,34 (cible 0,49) et le plancher de bruit de −44,3 dB (cible −57,9).

| Condition | FP, référence (IC95) | FP, augmentée (IC95) |
|---|---|---|
| Propre | 11,3 % (7,2 à 17,4) | 10,0 % (6,2 à 15,8) |
| Calibré | 46,7 % (38,9 à 54,6) | 12,7 % (8,3 à 18,9) |
| Plus large (coupure × 1,25) | 33,3 % (26,3 à 41,2) | 8,0 % (4,6 à 13,5) |
| Plus étroit (coupure × 0,8) | 54,7 % (46,7 à 62,4) | 17,3 % (12,1 à 24,2) |
| **Robocalls signalés (notebook 08)** | **99,5 %** | **77,6 %** |

La détection de fraude reste à 99,3 à 100 % et l'AUC à 0,975 ou plus dans toutes ces conditions.

**Lecture, avec prudence :**

- La tête de référence est sensible à la bande passante : ses faux positifs passent de 11 % à 33-55 % selon le filtre. Cela explique une partie, mais pas la totalité, de son taux de 99,5 % sur les robocalls (environ 36 points sur les 88 qui séparent 11,3 % de 99,5 %). Le reste peut venir d'écarts non couverts par la calibration (plancher de bruit, part de la bande 300-3 400 Hz), de la voix réelle contre TTS, ou du contenu : ces causes ne sont pas séparées.
- La tête augmentée reste proche de 8 à 17 % de faux positifs sur audio à bande étroite, alors qu'elle signale 78 % des robocalls. L'écart (environ 65 points) est un **indice** qu'elle réagit à autre chose que le spectre. Ce n'est pas une preuve : les appels légitimes sont synthétiques, les recettes d'augmentation incluaient déjà la bande téléphonique (la tête est robuste par construction), et il manque des légitimes réels.

### 6.9. Ce que ces résultats permettent d'affirmer

- Sur VISHGUARD, les scores élevés reflètent la séparabilité des classes (vocabulaire des scripts, durée, profil acoustique du générateur), pas une capacité démontrée à détecter le vishing réel.
- Un modèle texte entraîné sur VISHGUARD ne détecte que 6 à 47 % des scripts de robocalls réels.
- Une tête audio entraînée sur de l'audio TTS propre bascule vers « fraude » dès que l'audio sort de son domaine (bruit, bande étroite) : son taux de 99 % sur des robocalls n'a aucune valeur de détection.
- L'augmentation de données corrige la plupart de ces bascules sur données simulées. Son effet sur de vrais appels légitimes n'est pas mesuré.
- Sans appels légitimes réels étiquetés, aucune de ces valeurs ne permet de conclure sur la qualité de détection en conditions réelles.

## 7. État actuel du projet

Plusieurs étapes importantes ont déjà été réalisées :

- Étude et sélection du dataset VISHGUARD.
- Préparation des données et création du manifest.
- Vérification de la qualité des fichiers audio.
- Création des ensembles Train, Validation et Test.
- Traitement des données avec Apache Spark.
- Extraction des caractéristiques MFCC.
- Création de modèles de référence.
- Extraction des embeddings avec Wav2Vec2 XLS-R 300M sur Kaggle.
- Entraînement de Logistic Regression.
- Évaluation et comparaison des modèles.
- Analyse de l'influence de la durée des appels.
- Transcription Whisper et classification texte (TF-IDF, XLM-R).
- Évaluation sur de vrais robocalls (texte et audio).
- Tests de robustesse au bruit et au canal téléphonique, entraînement d'une tête audio augmentée.
- Audit acoustique des raccourcis (durée, niveau, spectre).
- Intégration des étapes dans le pipeline du projet : 8 étapes historiques et 4 étapes sur les données externes (`run_stage`), et 11 étapes issues des notebooks (`run_new_stage`), toutes déclarées dans `dvc.yaml`. Leur reproduction des valeurs des notebooks reste à valider.
- Restructuration du dépôt (notebooks dans `notebooks/kaggle/`, scripts dans `scripts/`) et script de rejeu des modèles `scripts/test_all_models.py`.
- Suivi des expériences avec MLflow.
- Collaboration avec Git et GitHub.

Le meilleur résultat obtenu **en domaine** est de **95,4 % d'accuracy** pour l'audio (Wav2Vec2 XLS-R 300M et Logistic Regression) et de 99 à 100 % pour le texte. Ces valeurs ne sont pas un résultat de détection sur de vrais appels (voir 6.9).

## 8. Limites et prochaines étapes

Malgré les bons résultats en domaine, plusieurs améliorations sont nécessaires.

### Limites actuelles

- Le dataset contient uniquement des appels en anglais et en français.
- Les appels sont simulés avec des voix synthétiques.
- Une seule voix est utilisée pour chaque langue.
- Les scripts sont écrits par les mêmes auteurs.
- La durée et le vocabulaire des scripts séparent déjà les classes : TF-IDF égale XLM-R, y compris sur les textes tronqués à 25 mots.
- Un profil acoustique propre à chaque classe existe (niveau, équilibre spectral), en plus de la durée.
- Aucun appel légitime réel : les robocalls FTC ne contiennent que des appels suspects, dont certains ne sont pas du vishing, et ce sont des messages préenregistrés. Aucun taux de faux positifs ni AUC n'est mesurable sur du réel.
- La calibration du test « bande étroite » est partielle (plancher de bruit et part de la bande 300-3 400 Hz non appariés).
- Les dégradations sont simulées (filtre, µ-law, bruit blanc, rose, brun) : pas de codecs réels, pertes de paquets ni écho.
- Une seule graine, un seul découpage, 150 appels légitimes par test (intervalle de Wilson d'environ ± 8 points).
- Les notebooks 05 et 07 n'implémentent pas la µ-law de la même façon ; certaines valeurs ne sont pas comparables.
- Les résultats des notebooks 06 à 08 ont été repris des résumés d'exécution : ils doivent être vérifiés dans les fichiers de métriques avant publication.
- L'analyse à durée contrôlée repose sur seulement 90 appels.
- Les modèles sauvegardés (`.joblib`) ont été sérialisés avec scikit-learn 1.6.1 et sont rechargés avec la version 1.9.1 en local (avertissements `InconsistentVersionWarning`). Les scores rejoués correspondent aux notebooks, sauf pour le modèle « nombre de mots » (voir 6.2) ; la version de scikit-learn doit être figée dans `requirements.txt`.
- Le `transcripts.parquet` du dépôt contient les scripts d'origine, alors que les notebooks ont utilisé la sortie Whisper. Le pipeline local (`paths.transcripts` de `params.yaml`) évalue donc les modèles texte sur du texte exact, et le modèle « nombre de mots » ne retrouve pas son score de notebook (93,9 % contre 95,2 %). Les sorties Whisper (`transcripts_noisy` de `params.yaml` comprise) ne sont pas dans le dépôt : à rapatrier, puis à rejouer `scripts/test_all_models.py` pour confirmer que l'écart disparaît.

### Prochaines étapes

1. **Négatifs réels** : constituer ou obtenir des appels légitimes réels étiquetés, idéalement des messages automatisés légitimes (rappels de rendez-vous, alertes bancaires), en plus de conversations téléphoniques (CABank CallHome et CallFriend sur TalkBank, avec compte et conditions d'usage ; CALLHOME au LDC). Les conversations entre proches ne sont que des négatifs faciles.
2. **Split par lot** : le test par lot du TF-IDF est rapporté en 6.2 (99,95 % ; 99,66 % tronqué à 25 mots). Reste à rapporter la liste des mots discriminants du TF-IDF, implémentée dans le notebook 02 mais dont les résultats ne sont pas encore rapportés.
3. **Fusion texte + audio** : implémentée dans le notebook 02, non exécutée à ce jour.
4. **Statistiques appariées** : test de McNemar sur les conditions de dégradation (mêmes 300 appels) et comparaison avec plusieurs copies augmentées par segment.
5. **Diversifier les dégradations** (bruits de fond réels, babillage, codecs) et élargir les plages d'entraînement avec de nouvelles conditions inédites pour ne pas régler sur le test.
6. **Valider les étapes migrées** : les notebooks sont déjà portés dans `src/vishing_detection/pipeline/new_stages.py` et déclarés dans `dvc.yaml` (`transcribe`, `transcribe_noisy`, `train_text`, `eval_robocalls_text`, `audit_acoustic`, `augment_train`, `train_audio_augmented`, `eval_robocalls_audio`, `eval_robocalls_audio_sample`, `eval_robustness`, `eval_narrowband`). Reste à vérifier qu'elles reproduisent les valeurs des notebooks, comme pour le texte avec `scripts/test_all_models.py`, et à rapatrier les sorties Whisper dans le dépôt.
7. Étendre les langues et les dialectes (français tunisien, arabe), avec des données réelles.

## 9. Collaboration et versionnement

Le projet est développé en équipe avec Git et GitHub.

- La branche `main` contient la version stable du projet.
- Chaque nouvelle fonctionnalité est développée dans une branche séparée.
- Les modifications sont intégrées avec des Pull Requests.
- Les fichiers volumineux ne sont pas ajoutés directement dans Git.
- DVC est utilisé pour organiser les étapes du pipeline et gérer les paramètres.

Le stockage distant DVC reste à configurer pour partager les données et les modèles entre les membres de l'équipe.

## 10. Démarrage rapide

### Prérequis

- Python 3.11 ou 3.12
- Java 17 ou une version supérieure
- Git

### Installation

```bash
python -m venv .venv
```

Sous Windows :

```bash
.venv\Scripts\activate
```

Installer les dépendances :

```bash
pip install -r requirements.txt
pip install -e .
```

Lancer les tests :

```bash
pytest -q
```

### Exécution du pipeline

Pour lancer une étape :

```bash
python -m vishing_detection.pipeline.run_stage <etape>
```

Étapes disponibles :

- `validate`
- `prepare`
- `features_handcrafted`
- `baselines`
- `embeddings`
- `train`
- `evaluate`
- `analyse_duree`
- `ingest_robocalls`, `embeddings_external`, `external_eval`, `bootstrap_duree` (données externes, d'après `dvc.yaml`)

Les étapes issues des notebooks se lancent avec `run_new_stage` :

```bash
python -m vishing_detection.pipeline.run_new_stage <etape>
```

Étapes : `transcribe`, `transcribe_noisy`, `train_text`, `eval_robocalls_text`, `audit_acoustic`, `augment_train`, `train_audio_augmented`, `eval_robocalls_audio`, `eval_robocalls_audio_sample`, `eval_robustness`, `eval_narrowband`.

Pour exécuter le pipeline avec DVC :

```bash
dvc repro
```

Les étapes d'extraction des embeddings et de transcription Whisper nécessitent en pratique un environnement avec GPU, comme Kaggle.

### Rejouer les modèles sauvegardés

```bash
python scripts\test_all_models.py
```

Le script rejoue sur le test (413 appels) les têtes audio de référence et augmentée, à partir des embeddings de `data/features/` (`embeddings.parquet` et `vishguard_embeddings.parquet` donnent des résultats identiques), ainsi que les modèles texte. Il compare les scores à ceux des notebooks et écrit `reports/test_models/test_all_models.json`.

La baseline MFCC se relance avec `python scripts\mfcc_baseline.py`.

### Notebooks Kaggle

Les expériences de texte, de robustesse et de test hors domaine sont réalisées dans les notebooks suivants, versionnés dans `notebooks/kaggle/` (GPU et Internet activés sur Kaggle). Chacun a une étape correspondante dans `dvc.yaml` (voir sous le tableau).

| N° | Notebook | Objectif | Entrées | Sorties principales |
|---|---|---|---|---|
| 01 | `01_whisper_transcription` | Transcription des 2 061 appels (et version bruitée du test) | archive, audio VISHGUARD | `transcripts.parquet`, `transcripts_noisy_10db.parquet` |
| 02 | `02_finetune_xlmr` | TF-IDF et XLM-R, version tronquée, split par lot, mots discriminants, fusion | archive, transcripts, embeddings | `xlmr_full/`, `xlmr_trunc/`, `metrics_text.json` |
| 03 | `03_robocall_eval` | Modèles texte sur les robocalls FTC | archive, transcripts, sortie du 02 | `metrics_robocall.json`, `robocall_predictions.csv` |
| 04 | `04_robocall_audio_eval` | Tête audio sur les robocalls FTC | archive, audio, (embeddings) | `metrics_robocall_audio.json`, `robocall_embeddings.npz` |
| 05 | `05_robustesse_canal_audio` | Robustesse de la tête audio (bruit, bande téléphonique) | archive, audio, embeddings | `metrics_channel_robustness.json` |
| 06 | `06_audit_bruit_vishguard` | Audit acoustique : indicateurs de bruit et de spectre, contrôle de la durée | archive, audio | indicateurs par appel, métriques d'audit |
| 07 | `07_tete_audio_augmentee` | Tête audio augmentée : réentraînement avec augmentation, évaluation sous dégradations | archive, audio, embeddings | `head_audio_reference.joblib`, `head_audio_augmentee.joblib` |
| 08 | `08_robocalls_ftc_reels` | Robocalls réels, deux têtes : taux de détection des têtes de référence et augmentée, indicateurs des robocalls | têtes du 07 | `08_scores_robocalls.csv` |
| 09 | `09_bande_etroite_calibree` | Test « bande étroite » calibré sur les robocalls | archive, audio, têtes du 07 | `metrics_calibrated_narrowband.json`, `calibration_grid.csv` |

Correspondance avec les étapes de `dvc.yaml`, d'après leurs sorties (celles du 04 et du 08 sont déduites des noms) : 01 → `transcribe`, `transcribe_noisy` ; 02 → `train_text` ; 03 → `eval_robocalls_text` ; 04 → `eval_robocalls_audio` ; 05 → `eval_robustness` ; 06 → `audit_acoustic` ; 07 → `augment_train`, `train_audio_augmented` ; 08 → `eval_robocalls_audio_sample` ; 09 → `eval_narrowband`.

Les notebooks 06 à 08 versionnés dans le dépôt doivent être exactement ceux qui ont été exécutés, avec leurs fichiers de sortie.

Pour plus de détails sur l'architecture et l'organisation du projet, consultez [docs/architecture.md](docs/architecture.md).

## 11. Données externes et références

- **VISHGUARD** : voir `docs/datasets.md` pour la source et la licence.
- **FTC Robocalls** : Robocall Audio Dataset (NCSU), dépôt GitHub `wspr-ncsu/robocall-audio-dataset`, rapport technique NCSU TR-2023-1 (Prasad et Reaves). Les fichiers audio sont téléchargés à l'exécution et **ne sont pas redistribués** avec ce dépôt. Vérifier la licence du dépôt avant toute redistribution ou citation.
- **TalkBank / CABank (CallHome, CallFriend)** et **LDC** : sources envisagées pour des négatifs réels, non utilisées à ce jour. Les conditions d'usage de chaque corpus doivent être respectées.

## 12. Avertissement

Ce projet est réalisé dans un cadre académique et de recherche en cybersécurité.

Les résultats dépendent de la qualité et des caractéristiques des données utilisées.

Le système ne garantit pas une détection parfaite de toutes les tentatives de vishing et nécessite des tests supplémentaires sur des appels réels, avec des appels légitimes réels étiquetés, avant toute utilisation pratique.