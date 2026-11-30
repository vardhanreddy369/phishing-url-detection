"""Reproducible fixed-parameter phishing URL experiments. No live URLs fetched."""

from features import *
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, average_precision_score
from pathlib import Path
import platform, time


def models():
    return {
        "LR": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
        ),
        "RF": RandomForestClassifier(
            n_estimators=100,
            max_depth=16,
            min_samples_leaf=2,
            n_jobs=2,
            random_state=42,
        ),
        "XGB": XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=2,
            random_state=42,
        ),
    }


def main():
    import sklearn, xgboost

    d = pd.read_csv("work/PhiUSIIL_Phishing_URL_Dataset.csv", usecols=["URL", "label"])
    raw = len(d)
    d = d.dropna().drop_duplicates("URL").reset_index(drop=True)
    X = np.array([features(u) for u in d.URL], dtype=float)
    y = 1 - d.label.to_numpy()
    hosts = np.array([urlsplit(u).hostname for u in d.URL])
    ix = np.arange(len(y))
    pool, test = train_test_split(ix, test_size=0.2, stratify=y, random_state=42)
    ga, gb = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(
            pool, y[pool], hosts[pool]
        )
    )
    splits = {"random_test": (pool, test), "hostname_holdout": (pool[ga], pool[gb])}
    out = {
        "raw": raw,
        "clean": len(d),
        "sha256": hashlib.sha256(
            Path("work/PhiUSIIL_Phishing_URL_Dataset.csv").read_bytes()
        ).hexdigest(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "experiments": {},
    }
    for setting, (a, b) in splits.items():
        for variant, cols in [
            ("all", np.arange(13)),
            ("no_https", np.array([i for i in range(13) if i != 7])),
        ]:
            key = setting + "_" + variant
            result = {
                "train": len(a),
                "evaluation": len(b),
                "phishing": int(y[b].sum()),
                "legitimate": int((1 - y[b]).sum()),
                "host_overlap": len(set(hosts[a]) & set(hosts[b])),
                "models": {},
            }
            for name, m in models().items():
                start = time.perf_counter()
                m.fit(X[a][:, cols], y[a])
                fit = time.perf_counter() - start
                prob = m.predict_proba(X[b][:, cols])[:, 1]
                pred = (prob >= 0.5).astype(int)
                tn, fp, fn, tp = map(int, confusion_matrix(y[b], pred).ravel())
                result["models"][name] = {
                    "accuracy": accuracy_score(y[b], pred),
                    "precision": precision_score(y[b], pred),
                    "recall": recall_score(y[b], pred),
                    "f1": f1_score(y[b], pred),
                    "fpr": fp / (fp + tn),
                    "roc_auc": roc_auc_score(y[b], prob),
                    "average_precision": average_precision_score(y[b], prob),
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                    "tp": tp,
                    "fit_seconds": fit,
                }
                if name == "RF":
                    result["importance"] = dict(
                        zip(np.array(names)[cols], map(float, m.feature_importances_))
                    )
                print(key, name, result["models"][name], flush=True)
            out["experiments"][key] = result
            Path("final_results.json").write_text(json.dumps(out, indent=2))
    out["scheme_by_class"] = {
        str(c): {"n": int((y == c).sum()), "https": int(X[y == c, 7].sum())}
        for c in (0, 1)
    }
    Path("final_results.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
