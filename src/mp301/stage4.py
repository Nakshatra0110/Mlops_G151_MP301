"""MP301 Stage 4 monitoring, chronological retraining, and promotion."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

from .checks_ml import run_all_checks
from .cleaning_ml import clean_train, normalise_categories, prepare_xy
from .config_ml import REPO_ROOT, load_params, resolve
from .model import predict_frame

HOSTELS = ("Boys Hostel 1", "Boys Hostel 2", "Girls Hostel")


def verify_dvc_csv(path: Path) -> str:
    """Verify original data bytes against the adjacent DVC pointer."""
    pointer = yaml.safe_load(path.with_suffix(".csv.dvc").read_text(encoding="utf-8"))
    expected, = pointer["outs"]
    data = path.read_bytes()
    if len(data) != expected["size"] or hashlib.md5(data).hexdigest() != expected["md5"]:
        raise ValueError(f"{path.name} does not match its DVC pointer")
    return hashlib.sha256(data).hexdigest()


def population_stability_index(reference: pd.Series, observed: pd.Series) -> tuple[float, dict]:
    """Use ten equal-width reference bins and omit non-finite values from both samples."""
    samples = [pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
               for series in (reference, observed)]
    train, later = (sample[np.isfinite(sample)] for sample in samples)
    if not len(train) or not len(later):
        raise ValueError(f"PSI requires finite values in both samples for {reference.name}")
    low, high = train.min(), train.max()
    if low == high:
        # Center the reference value in a bin, so movement above and below it is visible.
        low, high = low - 0.55, high + 0.45
    edges = np.linspace(low, high, 11)
    edges[0], edges[-1] = -np.inf, np.inf
    fractions = []
    for sample in (train, later):
        fraction = np.histogram(sample, bins=edges)[0] / len(sample)
        fraction = np.maximum(fraction, 1e-6)
        fractions.append(fraction / fraction.sum())
    expected, actual = fractions
    psi = float(np.sum((actual - expected) * np.log(actual / expected)))
    return psi, {"train": len(reference) - len(train), "later": len(observed) - len(later)}


def chronological_split(later: pd.DataFrame, date_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.to_datetime(later[date_col], format="%Y-%m-%d", errors="raise")
    if len(later) != 300 or dates.isna().any():
        raise ValueError("Expected 300 later records with valid dates")
    ordered = later.iloc[dates.argsort(kind="stable").to_numpy()]
    return ordered.iloc[:210], ordered.iloc[210:]


def meets_promotion_rule(mae_v1: float, mae_v2: float) -> bool:
    return mae_v2 <= 0.88 * mae_v1


def evaluate(params: dict, v1, train: pd.DataFrame, later: pd.DataFrame, holdout: pd.DataFrame):
    cfg = params["data"]
    fit_later, check = chronological_split(later, cfg["date_col"])
    checks = run_all_checks(train, fit_later, holdout, params)
    train = clean_train(train, checks, params, later=fit_later)
    later = normalise_categories(later, checks, params, reference=fit_later)
    fit_later, check = chronological_split(later, cfg["date_col"])

    # Monitor the shared numeric columns in the cleaned Stage 2 frame, including
    # the target and the post-event measurement. prepare_xy excludes both from fitting.
    numeric = [col for col in train.select_dtypes(include="number") if col in later]
    psi, missing = {}, {}
    for col in numeric:
        psi[col], missing[col] = population_stability_index(train[col], later[col])

    X_later, y_later = prepare_xy(later, params)
    preds_v1 = v1.predict(X_later)
    groups = later[cfg["group_col"]]
    if set(groups) != set(HOSTELS):
        raise ValueError("The later dataset must contain the three specified hostels")
    mae_by_group = {
        hostel: float(mean_absolute_error(y_later[groups == hostel], preds_v1[groups == hostel]))
        for hostel in HOSTELS
    }

    X_fit, y_fit = prepare_xy(pd.concat([train, fit_later], ignore_index=True), params)
    X_check, y_check = prepare_xy(check, params)
    v2 = clone(v1).fit(X_fit, y_fit)
    mae_v1 = float(mean_absolute_error(y_check, v1.predict(X_check)))
    mae_v2 = float(mean_absolute_error(y_check, v2.predict(X_check)))

    monitoring = {
        "psi": psi,
        "most_drifted_feature": max(psi, key=psi.get),
        "mae_by_group": mae_by_group,
        "worst_served_group": max(mae_by_group, key=mae_by_group.get),
        "mae_v1_on_check": mae_v1,
        "mae_v2_on_check": mae_v2,
        "decision": "promote_v2" if meets_promotion_rule(mae_v1, mae_v2) else "keep_v1",
    }
    details = {
        "psi_missing_excluded": missing,
        "cleaned_train_rows": len(train),
        "later_fit_rows": len(fit_later),
        "check_rows": len(check),
        "fit_last_date": str(fit_later[cfg["date_col"]].iloc[-1]),
        "check_first_date": str(check[cfg["date_col"]].iloc[0]),
        "v1_mae_all_later": float(mean_absolute_error(y_later, preds_v1)),
    }
    return v2, X_check, monitoring, details


def record_results(params, sha, v1_run, v2, X_check, monitoring, details):
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature

    from .train import _log_model_compat

    db = resolve(params["paths"]["mlflow_db"])
    if not db.is_file():
        raise FileNotFoundError(db)
    uri = f"sqlite:///{db.as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = mlflow.MlflowClient()
    name, alias = (params["model"][key] for key in ("registered_name", "alias"))
    registered = client.get_model_version_by_alias(name, alias)
    versions = client.search_model_versions(f"name = '{name}'")
    if (
        int(registered.version) != 1
        or registered.run_id != v1_run
        or {int(version.version) for version in versions} != {1}
    ):
        raise ValueError("Expected the original v1 champion and no previously registered v2")
    if client.get_run(v1_run).data.params["data_sha256"] != sha:
        raise ValueError("The original training data SHA-256 differs from the v1 run")

    experiment_name = f"mp301-{params['problem']['group_id']}-v2"
    experiment = client.get_experiment_by_name(experiment_name)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(
        experiment_name, artifact_location=(REPO_ROOT / "mlruns" / experiment_name).as_uri()
    )
    metrics = {key: monitoring[key] for key in ("mae_v1_on_check", "mae_v2_on_check")}
    metrics["mae_v1_all_later"] = details["v1_mae_all_later"]
    metrics.update({f"mae_v1_{key.lower().replace(' ', '_')}": value
                    for key, value in monitoring["mae_by_group"].items()})
    with mlflow.start_run(experiment_id=experiment_id, run_name="v2-chronological") as run:
        mlflow.log_params({
            "data_sha256": sha,
            "v1_run_id": v1_run,
            "later_fit_rows": details["later_fit_rows"],
            "check_rows": details["check_rows"],
            "promotion_decision": monitoring["decision"],
        })
        mlflow.log_metrics(metrics)
        sample = X_check.head(5)
        artifact = _log_model_compat(v2, "model", infer_signature(sample, v2.predict(sample)))
    stored = mlflow.sklearn.load_model(artifact.model_uri)
    np.testing.assert_allclose(stored.predict(X_check), v2.predict(X_check), rtol=0, atol=0)
    version = mlflow.register_model(artifact.model_uri, name)
    if int(version.version) != 2 or version.run_id != run.info.run_id:
        raise ValueError("The registered candidate did not resolve to v2 and its run")
    return client, name, alias, version


def promote(client, name: str, alias: str, model_path: Path, v2, X_check) -> None:
    backup = model_path.with_name("model_v1.joblib")
    if backup.exists():
        if backup.read_bytes() != model_path.read_bytes():
            raise ValueError(f"{backup} does not match the original v1")
    else:
        shutil.copy2(model_path, backup)
    with TemporaryDirectory(dir=model_path.parent) as tmp:
        candidate = Path(tmp) / model_path.name
        joblib.dump(v2, candidate)
        np.testing.assert_allclose(
            joblib.load(candidate).predict(X_check), v2.predict(X_check), rtol=0, atol=0
        )
        os.replace(candidate, model_path)
        try:
            client.set_registered_model_alias(name, alias, "2")
        except Exception:
            shutil.copy2(backup, candidate)
            os.replace(candidate, model_path)
            raise


def run_stage4(evaluate_only: bool = False) -> dict:
    params = load_params()
    paths = {key: resolve(value) for key, value in params["paths"].items()}
    sha = verify_dvc_csv(paths["train_csv"])
    verify_dvc_csv(paths["later_csv"])
    summary = json.loads((REPO_ROOT / "reports/stage2_summary.json").read_text(encoding="utf-8"))
    if sha != summary["data_sha256"]:
        raise ValueError("Training input differs from the original Stage 2 data")
    train, later, holdout = (pd.read_csv(paths[key], dtype={"record_id": str})
                              for key in ("train_csv", "later_csv", "holdout_csv"))
    ids = holdout[params["data"]["id_col"]]
    if len(ids) != 250 or ids.isna().any() or not ids.is_unique:
        raise ValueError("Expected 250 unique, non-missing holdout IDs")

    original = paths["model_out"].with_name("model_v1.joblib")
    v1 = joblib.load(original if original.exists() else paths["model_out"])
    v2, X_check, monitoring, details = evaluate(params, v1, train, later, holdout)
    if not np.isclose(details["v1_mae_all_later"], summary["best_mae_later"], rtol=0, atol=1e-9):
        raise ValueError("Frozen v1 did not reproduce its recorded MAE on later.csv")
    result = {"monitoring": monitoring, **details}
    if evaluate_only:
        return result

    promote_v2 = monitoring["decision"] == "promote_v2"
    predictions = predict_frame(v2 if promote_v2 else v1, holdout, params)
    if predictions.shape != (250,) or not np.isfinite(predictions).all():
        raise ValueError("Expected 250 finite holdout predictions")
    findings = yaml.safe_load(paths["findings"].read_text(encoding="utf-8"))
    client, name, alias, version = record_results(
        params, sha, summary["champion_run_id"], v2, X_check, monitoring, details
    )
    if promote_v2:
        promote(client, name, alias, paths["model_out"], v2, X_check)
    champion = client.get_model_version_by_alias(name, alias)
    expected = 2 if promote_v2 else 1
    if int(champion.version) != expected:
        raise ValueError(f"Expected champion version {expected}, got {champion.version}")
    served_predictions = predict_frame(joblib.load(paths["model_out"]), holdout, params)
    np.testing.assert_allclose(served_predictions, predictions, rtol=0, atol=0)

    pd.DataFrame({"record_id": ids, "prediction": predictions}).to_csv(paths["predictions"], index=False)
    findings["monitoring"] = monitoring
    champion_run = client.get_run(champion.run_id)
    findings["tracking"].update({
        "experiment_name": client.get_experiment(champion_run.info.experiment_id).name,
        "best_run_id": champion.run_id,
        "champion_version": int(champion.version),
    })
    findings_yaml = yaml.safe_dump(findings, sort_keys=False)
    paths["findings"].write_text(findings_yaml, encoding="utf-8")
    (REPO_ROOT / "findings.yaml").write_text(findings_yaml, encoding="utf-8")
    return {**result, "v2_run_id": version.run_id, "champion_version": int(champion.version)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-only", action="store_true", help="Print results without writing artifacts")
    print(json.dumps(run_stage4(parser.parse_args().evaluate_only), indent=2))

