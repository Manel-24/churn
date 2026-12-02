# Guide de validation : quoi montrer, où, et quoi dire

Ce guide suit les 8 points de la validation. Pour chacun : **ce qu'on montre**, **où c'est dans le code**,
**les phrases clés** et **les questions probables**.

> Avant la soutenance : `make up`, attendre ~1 min, vérifier que `docker compose ps` montre tout en *Up*,
> puis ouvrir dans des onglets : Airflow :8080, MLflow :5001, Swagger :8000/docs, Grafana :3000, Prometheus :9090/alerts.

---

## 1. Présentation générale du projet

**Idée** : prédire la résiliation (churn) des clients télécom pour que l'équipe de fidélisation appelle d'abord les
clients les plus à risque. Il s'agit de classification binaire sur données tabulaires (IBM Telco, 7 043 clients, 26,5 % de churn).

**Métriques de succès** : ROC-AUC ≥ 0,80, F1 ≥ 0,55, recall ≥ 0,50 (*quality gate* dans `params.yaml`).
On privilégie le **recall** : rater un client qui part coûte plus cher qu'un appel inutile.

**Montrer** : le schéma Mermaid du `README.md` (rendu sur GitHub) ou `docs/architecture.md`.

**Phrase clé** : « Le cycle complet est automatisé. Une donnée arrive, elle est validée et versionnée (DVC). Le modèle est
réentraîné, tracé (MLflow), comparé au modèle en production, déployé seulement s'il est meilleur, puis surveillé.
Si la donnée dérive, le réentraînement se relance tout seul. »

---

## 2. Versioning du code et des données

| Quoi | Outil | Où |
|---|---|---|
| Code, params, pipeline | Git (`main` / `develop` / `feature/*`) | tout le repo |
| Données brutes | DVC | `data/raw/telco_churn.csv.dvc` (hash md5 + taille) |
| Sorties du pipeline | DVC | `dvc.lock` (hash exact de chaque entrée/sortie de chaque stage) |
| Remote | DVC remote local | `.dvc/config` → `../ci-cd-proj-dvc-remote` (S3/MinIO en 2 commandes, voir deployment guide) |
| Modèles | MLflow Model Registry | voir point 4 |

**Démo** :
```bash
cat data/raw/telco_churn.csv.dvc        # le pointeur versionné dans git
dvc dag                                 # validate -> preprocess -> train -> evaluate
dvc status                              # tout est à jour
dvc params diff                         # après modification de params.yaml
dvc repro                               # ne relance QUE les stages impactés
dvc metrics show
```
Astuce démo : changer `n_estimators` dans `params.yaml`, puis `dvc repro`. On voit que `validate` et `preprocess` sont
*skipped* et que seuls `train` et `evaluate` tournent. Ensuite `dvc metrics diff`.

**Lien données ↔ modèle** : chaque run MLflow porte le tag `data_md5` et un *dataset input* (onglet *Datasets* du run),
et chaque version du registry a le tag `data_md5`. On sait donc exactement sur quelle version de données un modèle a été entraîné.
L'ingestion Airflow crée elle-même une nouvelle version DVC (`dvc add` + `dvc push`, tâche `version_dataset`).

**Questions probables**
- *Pourquoi ne pas mettre les données dans git ?* Git n'est pas fait pour les gros binaires. DVC stocke un hash dans git et le contenu dans le remote.
- *Comment revenir à une ancienne version des données ?* `git checkout <commit> data/raw/telco_churn.csv.dvc && dvc checkout`.

---

## 3. Expérimentations avec MLflow

**Montrer** (MLflow :5001 → expérience `churn-prediction`) :
- Un **run parent** `training-<date>` par entraînement, et un **run enfant** par algorithme candidat
  (logistic_regression, random_forest, gradient_boosting).
- **Paramètres** : `model_type`, tous les hyper-paramètres (`hp_*`), `cv_folds`, `engineered_features`, `n_train`, `n_test`.
- **Métriques** : `cv_<metric>_mean/std` (validation croisée 5-fold stratifiée), `test_*`, et `holdout_*` sur le modèle sélectionné.
- **Artefacts** : modèle sklearn + signature + input example, et `evaluation/` (matrice de confusion, ROC, PR, importance des features).
- **Compare** : sélectionner les 3 runs enfants → *Compare* → graphe parallel coordinates sur `cv_f1_mean`.
- Expérience `churn-baselines` (notebook 02) : DummyClassifier (F1 0 / 0,27) vs modèles, avec et sans feature engineering.

**Code** : `src/churn/models/train.py` (`train_candidate`, `run`), `src/churn/models/evaluate.py`.

**Résultats** : RF CV F1 0,644 ± 0,020 (sélectionné), LR 0,633, GB 0,596 (meilleur ROC-AUC mais recall de 0,54 seulement).
Hold-out RF : ROC-AUC 0,827, F1 0,595, recall 0,702.

**Questions probables**
- *Pourquoi F1 et pas accuracy ?* 26,5 % de positifs, donc un modèle qui prédit toujours « reste » fait 73 % d'accuracy et sert à rien (cf. dummy).
- *Pourquoi le gradient boosting n'est pas choisi malgré le meilleur AUC ?* Au seuil 0,5, son recall est de 0,54 : il rate la moitié des churners.

---

## 4. Model Registry

**Montrer** (MLflow → *Models* → `churn-model`) :
- Les versions v1…v5, chacune avec ses **tags** (`model_type`, `data_md5`, `git_commit`, `holdout_f1`, `holdout_roc_auc`, `status`)
  et sa description.
- Les **alias** : `@staging` (dernier modèle qui a passé le quality gate), `@production` (champion servi), `@previous_production` (cible de rollback).
  *On utilise les alias car les stages Staging/Production sont dépréciés depuis MLflow 2.9.*

**Cycle de vie** (`src/churn/models/registry.py`) :
1. `register()` : refuse si le quality gate a échoué (`QualityGateError`), puis enregistre et pose `@staging`.
2. `promote()` : **champion / challenger**. Les deux modèles sont *re-scorés sur le même jeu de test actuel*, et
   le challenger est promu seulement s'il est **strictement meilleur**. L'ancien champion passe en `@previous_production`.
3. `rollback()` : `@production` ← `@previous_production`.

```bash
export MLFLOW_TRACKING_URI=http://localhost:5001
python -m churn.models.registry status
python -m churn.models.registry rollback && curl -X POST localhost:8000/admin/reload
curl localhost:8000/model-info            # la version servie a changé, sans redémarrer le conteneur
```

**Histoire à raconter (évolution réelle des versions)** :
- v3 vient d'un réentraînement déclenché par **drift**, et v4 d'un réentraînement sur **nouvelles données**. v4 a été **refusée**
  (F1 0,639 < 0,682) : l'API n'a pas bougé.
- En analysant ça, on a trouvé une **fuite de données** : le split aléatoire mettait dans le nouveau test des clients sur
  lesquels le champion avait été entraîné. Correction : split déterministe par hash de `customerID`. v5 est la baseline
  propre, et le tag `note` de la version l'explique. Détails dans `docs/monitoring_report.md` §3.

---

## 5. Orchestration (Airflow :8080)

**Montrer l'UI** : les 3 DAGs, la vue *Grid* (historique des runs), la vue *Graph* de `churn_training_pipeline`
(branche quality gate, branche rollback), les *logs* d'une tâche, *Admin → Variables* (`churn_last_retrain_trigger`).

| DAG | Planif. | Rôle |
|---|---|---|
| `churn_data_ingestion` | @hourly | sensor sur `data/incoming/` → validation → ajout → `dvc add/push` → déclenche l'entraînement |
| `churn_training_pipeline` | @weekly + déclenchements | validate → preprocess → train → evaluate → quality gate → register → promote → reload API → smoke test → rollback si échec |
| `churn_monitoring` | @hourly | drift + performance live → Pushgateway → réentraînement si besoin |

**Gestion des erreurs, à expliquer dans le code** (`airflow/dags/churn_dag_utils.py` puis les DAGs) :
1. **Erreurs transitoires** (réseau, MLflow qui redémarre, API pas prête) : `retries` + `retry_exponential_backoff`
   + `max_retry_delay`. Plus de retries sur les tâches réseau (`reload_production_api` : 5, `register_model` : 3).
2. **Erreurs déterministes** (données invalides) : `AirflowFailException`, échec immédiat **sans retry** (réessayer ne
   rendra pas la donnée valide). `validate_data` a `retries=0`. Le batch invalide est déplacé en `data/quarantine/`.
3. **`execution_timeout`** sur chaque tâche et `dagrun_timeout` sur le DAG : une tâche bloquée ne bloque pas tout.
4. **Branchements** : `BranchPythonOperator` pour le quality gate (register **ou** notify_rejection) et pour la décision de réentraînement.
5. **Reprise après échec de déploiement** : `rollback_model` a `trigger_rule=ONE_FAILED`, il ne tourne que si
   `reload_production_api` ou `smoke_test_production` a échoué. Il remet l'alias précédent et recharge l'API.
6. **Sensor** `mode="reschedule"` (libère le worker) et `soft_fail=True` : s'il n'y a pas de données, le run passe en *skipped*, pas en échec.
7. **`on_failure_callback`** : alerte JSON structurée dans les logs et métrique Prometheus `churn_pipeline_task_failure_timestamp`,
   qui déclenche l'alerte `ChurnPipelineTaskFailed`. `on_retry_callback` trace chaque retry.
8. **`max_active_runs=1`** (pas deux entraînements simultanés) et un **cooldown de 6 h** contre les boucles de réentraînement.
9. **Imports paresseux** dans les callables : le parsing des DAGs reste rapide et ne casse pas si une lib ML manque.

**Démo d'échec contrôlé** (optionnel) : `python scripts/simulate_new_data.py --rows 50` puis casser le fichier
(ex. mettre `tenure` à 999 sur une ligne). L'ingestion échoue sur `validate_batch` **sans retry** et le batch part en quarantaine.

**Questions probables**
- *Différence retry / AirflowFailException ?* Voir points 1 et 2.
- *Comment reprendre un run échoué ?* Dans *Grid*, sélectionner la tâche → *Clear* : elle et ses dépendances sont relancées, pas le DAG entier.

---

## 6. Intégration continue (CI) : `.github/workflows/ci.yml`

À chaque push / PR sur `main`, `develop`, `feature/**` :

| Job | Contenu |
|---|---|
| `lint` | `ruff check` + `ruff format --check` |
| `unit-tests` | `tests/unit` + couverture : validation des données (règles bloquantes vs warnings), nettoyage, ingestion, split stable, feature engineering (catégorie inconnue, NaN, tenure = 0), les 3 modèles, reproductibilité, métriques, quality gate, drift |
| `integration-tests` | `tests/integration/test_api.py` : endpoints, contrat du payload, 422 (enum, plage, type, champ manquant, batch vide), 503 sans modèle, logs de prédiction, feedback, `/metrics`, OpenAPI, **budget de latence p95 < 200 ms**. `test_pipeline_registry.py` : pipeline complet + register → promote → rollback sur un MLflow temporaire, et quality gate bloquant |
| `dag-validation` | Airflow 2.10.3 (contraintes officielles) : DAGs sans erreur d'import, structure, retries / callbacks / timeouts présents |
| `docker-build` | build des images API + training et démarrage du conteneur (`/health`) |

```bash
make test        # en local : ruff + 51 tests
```

Les tests utilisent des **données synthétiques générées** (`tests/conftest.py`) : la CI ne dépend ni de DVC ni du réseau.

---

## 7. CD et CT

**CD** (`.github/workflows/cd.yml`, déclenché quand la CI passe sur `main` ou sur un tag `v*`) :
build → push sur **GHCR** (tags `sha-xxxx`, `staging`, semver) → **staging** (conteneur + smoke tests `tests/smoke`)
→ **production** (environnement GitHub `production` avec *required reviewers*, donc **approbation manuelle**)
→ smoke tests → **rollback automatique** vers l'image `production-previous` si échec.

**Local** : `scripts/deploy.sh` avec la registry Docker locale (:5050), health check, prédiction test et rollback auto
vers le tag précédent (`make deploy-staging`, `make deploy-prod`, `scripts/deploy.sh prod --rollback`).

**Environnements** : dev (local), staging (`api-staging` :8001, sert `@staging`), prod (`api-prod` :8000, sert `@production`),
configurés par `configs/*.env`.

**CT** (deux niveaux) :
1. **Airflow** : nouvelles données → ingestion → entraînement ; drift (> 30 % des features) **ou** F1 live < 0,5 → entraînement.
   Chaque modèle passe : quality gate → champion/challenger → smoke test → rollback.
2. **GitHub `ct.yml`** : sur changement de `data/raw/*.dvc`, `params.yaml` ou du code ML, chaque semaine, à la main,
   ou via `repository_dispatch` (`retrain`, par ex. depuis une alerte). Il fait `dvc pull` → `dvc repro` → `dvc metrics diff main`
   dans le résumé du job → quality gate `--strict` → register/promote si `MLFLOW_TRACKING_URI` est configuré.

---

## 8. Monitoring

**Grafana** (:3000 → dossier *Churn MLOps*), dashboard versionné et généré par `scripts/build_grafana_dashboard.py` :

| Niveau système | Niveau modèle |
|---|---|
| modèle chargé, version servie | data drift share (Evidently), drift détecté |
| requêtes/s par endpoint et code | score de drift par feature |
| latence p50 / p95 / p99 | p-value du KS sur les probabilités servies (prediction drift) |
| taux d'erreur 5xx, erreurs par type | F1 / precision / recall / accuracy / ROC-AUC **live** (via `/feedback`) |
| CPU / RAM du process API, CPU / RAM de l'hôte | mix de prédictions, probabilité moyenne, distribution |

**Prometheus** (:9090/alerts) : 11 règles (`monitoring/prometheus/alert_rules.yml`), dont API down, latence, erreurs,
modèle non chargé, data drift, prediction drift, F1 dégradé, monitoring périmé, tâche Airflow en échec, CPU / RAM.

**Drift des concepts** : le label réel arrive plus tard (le client part ou non). L'API l'accepte via `POST /feedback`,
et `churn.monitoring.performance` joint prédictions et labels sur `request_id` pour calculer le F1 en production.

### Scénario de démo live (≈ 10 min, ingestion → entraînement → déploiement → prédiction → monitoring)

```bash
# 1. Prédiction sur l'API de prod (ou via Swagger :8000/docs)
curl localhost:8000/model-info

# 2. Trafic normal + feedback, puis lancer churn_monitoring dans Airflow -> pas de drift
python scripts/simulate_traffic.py --n 300 --drift none

# 3. Trafic dérivé -> relancer churn_monitoring -> drift détecté -> trigger_retraining (Grid view)
python scripts/simulate_traffic.py --n 500 --drift severe
#    Grafana : drift share ~30 %, features en rouge, F1 live en baisse
#    Prometheus /alerts : ChurnDataDriftDetected = firing

# 4. Nouvelles données -> churn_data_ingestion (validate -> ingest -> dvc add/push -> training)
python scripts/simulate_new_data.py --rows 800 --drift moderate
cat data/raw/telco_churn.csv.dvc        # nouveau hash md5 = nouvelle version des données

# 5. MLflow : nouveaux runs + nouvelle version du registry (promue ou refusée, avec la raison dans les logs de promote_model)
```

Pour repartir d'un état propre après la démo : `git checkout data/raw/telco_churn.csv.dvc && dvc checkout`,
puis supprimer `logs/predictions/*.jsonl`.

---

## Justification des choix techniques (réponses courtes)

- **Airflow plutôt que Prefect** : DAG explicite, UI Grid/Graph, sensors, trigger rules (rollback), branching. Standard du marché.
- **Pipeline sklearn complet sérialisé** : le feature engineering est dans le modèle, donc l'API reçoit les données brutes et il n'y a pas de *training/serving skew*.
- **Fallback de chargement du modèle** : si la registry est indisponible, l'API sert le dernier modèle connu ou le fichier local. On dégrade, on ne plante pas.
- **Pushgateway** : les métriques de drift viennent d'un job batch court (Airflow), pas d'un service qui se fait scraper.
- **Image API multi-stage, non-root, mlflow-skinny, healthcheck** : plus légère et plus sûre.
- **Split par hash d'ID + promotion stricte** : comparaison champion/challenger sans fuite, pas de redéploiement inutile.
