# Equipment failure classifier: AI4I 2020 on AWS SageMaker

IT7207 Cloud ML Fundamentals capstone. A prototype for a workshop where a technician enters
six machine readings and gets back a predicted **failure class** (1 = failure, 0 = no failure).
The model was trained on the synthetic UCI AI4I 2020 dataset and is served from AWS SageMaker.

> Status: complete. Run end to end in the AWS Academy sandbox on 13 Dec 2026 (us-east-1):
> SageMaker training job, real-time endpoint, Batch Transform, evaluation, recreation and
> cleanup. Final results are below; raw evidence is in `reports/results/`.

## Problem

- **Users:** workshop technicians entering readings from a machine.
- **Inputs:** product Type (L/M/H), air temperature [K], process temperature [K],
  rotational speed [rpm], torque [Nm], tool wear [min]. See [docs/data_dictionary.md](docs/data_dictionary.md).
- **Output:** predicted class and model version, plus a model score in [0, 1]. The score is a
  ranking value from XGBoost's logistic output. It is **not** a calibrated probability.
- The dataset labels whether *this reading* coincided with a failure. It does **not** forecast
  failures days ahead.

## Dataset

Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset*. UCI Machine Learning Repository.
https://doi.org/10.24432/C5HS5C. Licence: CC BY 4.0.
File `data/ai4i2020.csv`, SHA-256 `DC6630CD9B1F0F853922FAD78A1B6436570D3F1EC863F1DD5C4340AC56BC8A8E`.

## Repository layout

```
src/config.py          settings: paths, seed, features, hyperparameters, AWS placeholders
src/preprocessing.py   input validation + feature preparation (shared by training and client)
src/data_prep.py       checksum, inspection, plots, stratified 70/15/15 split
src/train_select.py    baseline, XGBoost, controlled change, selection, packaging
src/metrics.py         accuracy / precision / recall / F1 for class 1
src/model_io.py        load the saved model bundle (no retraining)
src/aws.py             boto3 helpers; account values come from env vars
src/sagemaker_train.py SageMaker training job (built-in XGBoost 1.7-1)
src/deploy.py          SageMaker model + real-time endpoint, or Batch Transform
src/client.py          technician client: validate -> preprocess -> invoke endpoint
src/evaluate.py        whole test set through the deployed model; metrics, consistency, latency
src/cleanup.py         delete endpoints, configs, models; verify endpoints are gone
model/                 selected model v1.0.0: xgboost-model, model.tar.gz, model_metadata.json
model/sagemaker_job/   the training job's model.tar.gz, the artifact actually deployed
notebooks/             run_in_sagemaker.ipynb, the runner notebook with its cloud outputs
reports/figures/       labelled plots and the pipeline diagram
reports/results/       inspection, selection, training job, endpoint, batch, evaluation, cleanup
tools/                 upload ZIP builder, pipeline diagram script
examples/              valid and invalid example inputs
tests/                 pytest tests
docs/                  data dictionary
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS or Linux, run `source .venv/bin/activate` instead. Download the dataset ZIP from UCI
and place `ai4i2020.csv` in `data/`. The data prep step checks its checksum.

## Run

```powershell
python -m src.data_prep        # inspect, plot, split
python -m src.train_select     # baseline + 2 XGBoost candidates, select and package
python -m pytest -q            # tests (offline; the endpoint is faked)
python -m src.client --run-test-cases --local   # client against the saved model, no AWS
```

## Results

### Model selection (validation set, n = 1,500, 51 failures)

| Model | Accuracy | Precision (1) | Recall (1) | F1 (1) |
|---|---|---|---|---|
| Majority-class baseline | 0.966 | 0.000 | 0.000 | 0.000 |
| XGBoost, six inputs | 0.983 | 0.821 | 0.627 | 0.711 |
| **XGBoost + power & temperature-gap features (selected)** | **0.986** | **0.826** | **0.745** | **0.784** |

The baseline reaches 96.6 % accuracy while detecting no failures at all, so accuracy alone is
misleading on this imbalanced data. Models are compared on F1 for class 1. The test set was not
touched until the model had been chosen.

### Deployed model (held-out test set, n = 1,500, 51 failures)

| Served by | Accuracy | Precision (1) | Recall (1) | F1 (1) | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|
| Real-time endpoint | 0.989 | 0.889 | 0.784 | 0.833 | 40 | 5 | 11 | 1,444 |
| Batch Transform | 0.989 | 0.889 | 0.784 | 0.833 | 40 | 5 | 11 | 1,444 |
| Majority-class baseline | 0.966 | 0.000 | 0.000 | 0.000 | 0 | 0 | 51 | 1,449 |

Endpoint, Batch Transform and the saved model scored locally agree on every test row
(class agreement 1.0, largest score difference 0.0). Misclassified rows are in
`reports/results/errors_endpoint.csv`; most missed failures have tool wear of 198–246 min.

### AWS run (13 Dec 2026, us-east-1, all on ml.m5.large)

| Step | Result | Evidence file |
|---|---|---|
| Training job `ai4i-failure-xgb-20261213-134416` | Completed, 124 s billable, 181 s incl. startup | `sagemaker_training.json` |
| Endpoint (first deployment) | InService after 211 s | `endpoint_deployments.json` |
| Client test cases | 6 valid predicted correctly, 5 invalid rejected before AWS | `client_test_cases_endpoint.json` |
| Endpoint latency | 20 single requests: median 11.8 ms, p95 14.0 ms | `deployed_evaluation_endpoint.json` |
| Recreation from the saved artifact | new model + endpoint InService, same predictions | `endpoint_deployments.json` |
| Batch Transform `ai4i-failure-xgb-batch-20261213-140008` | 1,500 records, 291 s total, 123 s processing | `batch_transform.json` |
| Cleanup | both endpoints and configs deleted; console showed Endpoints (0) | `cleanup_log.json` |

The deployed model file (`model/sagemaker_job/xgboost-model`) has SHA-256
`84853009c40d56ef642a7923207e70ff26d6976a2cce83a551165f1bb237528e`. `src/model_io.py` refuses to
score with a different file, so a later run cannot silently use an outdated model.

The runner notebook ran 28 tests in the cloud. Four were added afterwards (outdated-model
guard and cleanup verification), so `pytest` now runs 32.

## AWS deployment (AWS Academy sandbox)

### Easiest path: the runner notebook

1. Start the lab, open **SageMaker AI → Notebooks → MyNotebook → Open JupyterLab**.
2. Upload `capstone_upload.zip` (build it with `python tools/make_upload_zip.py`). Then, in a
   JupyterLab terminal, run:
   `cd ~/SageMaker && unzip -o capstone_upload.zip -d it7207-capstone`
3. Open `it7207-capstone/notebooks/run_in_sagemaker.ipynb` with the **conda_python3** kernel and
   run the cells in order. The notebook finds the region, the default bucket and the execution
   role itself. It then runs every step below, with cleanup, recreation and export at the end.

### Manual path: terminal commands

Run these from a terminal in the repository folder. The repo
includes `data/processed/` and `model/` already, or you can re-run the two local steps first.
Account values are read from environment variables and are never hard-coded. Anything
account-specific (bucket, role, S3 URIs) is written to `private/aws_state.json`, which git ignores.

```bash
export AWS_REGION=us-east-1                       # the approved region
export CAPSTONE_S3_BUCKET="your-permitted-bucket"  # e.g. the SageMaker default bucket
export CAPSTONE_S3_PREFIX=it7207-capstone
export SAGEMAKER_ROLE_ARN="your-supplied-role-arn" # optional inside SageMaker (auto-detected)
# optional: TRAIN_INSTANCE_TYPE / ENDPOINT_INSTANCE_TYPE / BATCH_INSTANCE_TYPE (default ml.m5.large)

python -m src.sagemaker_train                 # 1. training job, downloads + checks its model
python -m src.deploy endpoint                 # 2. SageMaker model + real-time endpoint
python -m src.client --run-test-cases         # 3. 6 valid + 5 invalid cases via the endpoint
python -m src.evaluate --source endpoint      # 4. whole test set, metrics, consistency, latency
python -m src.cleanup                         # 5. delete endpoint, config, model
python -m src.deploy endpoint                 # 6. recreate from the same saved artifact
python -m src.client --file examples/valid_inputs.json   #    ...and predict again
python -m src.cleanup                         # 7. final cleanup, then export files and End Lab
```

If endpoints are blocked, use batch inference instead of steps 2–4:
`python -m src.deploy batch`, then `python -m src.evaluate --source batch`.
If training jobs are not permitted, add `--model-source local` to `src.deploy` to host the
locally packaged `model/model.tar.gz`. Check with your tutor before doing this.

**AWS Academy sandbox restrictions found during the run (13 Dec 2026, us-east-1):**
- `sagemaker:AddTags` is denied. Resources are therefore created without tags. The model
  version is carried in the SageMaker model names (`ai4i-failure-xgb-v1-0-0-…`), in
  `model_metadata.json` and in every client response; endpoint, config and job names carry
  a timestamp. Set `CAPSTONE_USE_TAGS=1` where tagging is allowed.
- `sagemaker:DeleteModel` and `sagemaker:ListEndpoints` are denied. Cleanup deletes endpoints
  and endpoint configs, then calls DescribeEndpoint on every endpoint the project ever created
  until AWS reports it gone. The three SageMaker model definitions could not be deleted; they
  are metadata only, with no compute and no charge. Each run is appended to
  `reports/results/cleanup_history.json`.
- The `conda_python3` kernel has no scikit-learn or matplotlib. `requirements-sagemaker.txt`
  installs them and pins numpy and cloudpickle so the preinstalled SageMaker SDK keeps working.

**Input checks** happen in the client, before any AWS call. Missing fields, a Type other than
L/M/H, non-numeric values, non-finite values and physically impossible values are rejected.
Values that are valid but outside the training range are accepted with a warning.

**Model score:** the endpoint returns XGBoost's logistic output. The client turns it into a
class using the saved threshold of 0.5. The score ranks records by risk. It has not been
calibrated, so it should not be read as a probability of failure.

Each step writes evidence to `reports/results/`. These files contain names, timings and
metrics only, with no account IDs or ARNs.

## Limitations

- AI4I 2020 is synthetic, with rule-based failures. The test F1 of 0.833 shows the pipeline
  works; it is not an estimate of accuracy on real machines.
- The model misses about one failure in five (11 of 51), mostly tool-wear failures, which occur
  at a random point in a wear window that six readings cannot pin down.
- The threshold (0.5) was not tuned to real workshop costs, and the score is not calibrated.
- A random split may put related records (the same tool at different wear levels) in both
  train and test, which can flatter the test score.
- No authentication, prediction logging or drift monitoring. Treat "no failure" as advice.

## Cleanup

`python -m src.cleanup` deletes the project's endpoints and endpoint configs and waits until
AWS confirms each endpoint is gone. S3 data, the model artifact and batch output are kept
(add `--s3` to delete them). Training and transform jobs cannot be deleted and cost nothing
once finished. Export your files, then click **End Lab**.

## Acknowledgements

The workflow is adapted from the IT7207 Module 3 SageMaker XGBoost labs (not redistributed here).
Code was written with assistance from Claude (Anthropic) with tutor approval. All decisions
are documented in the report.
