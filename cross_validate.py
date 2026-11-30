"""Five-fold development-pool validation; the final test set is excluded."""

from evaluate import *
from sklearn.model_selection import StratifiedKFold


def main():
    d = (
        pd.read_csv("work/PhiUSIIL_Phishing_URL_Dataset.csv", usecols=["URL", "label"])
        .dropna()
        .drop_duplicates("URL")
    )
    X = np.array([features(u) for u in d.URL], float)
    y = 1 - d.label.to_numpy()
    ix = np.arange(len(y))
    pool, _ = train_test_split(ix, test_size=0.2, stratify=y, random_state=42)
    out = {name: [] for name in models()}
    for fold, (a, b) in enumerate(
        StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(pool, y[pool])
    ):
        a, b = pool[a], pool[b]
        for name, m in models().items():
            m.fit(X[a], y[a])
            p = (m.predict_proba(X[b])[:, 1] >= 0.5).astype(int)
            tn, fp, fn, tp = map(int, confusion_matrix(y[b], p).ravel())
            out[name].append(
                {
                    "fold": fold + 1,
                    "n": len(b),
                    "accuracy": accuracy_score(y[b], p),
                    "precision": precision_score(y[b], p),
                    "recall": recall_score(y[b], p),
                    "f1": f1_score(y[b], p),
                    "fpr": fp / (fp + tn),
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                    "tp": tp,
                }
            )
            print(fold + 1, name, out[name][-1]["accuracy"], flush=True)
        Path("cv_results.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
