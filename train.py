
import argparse
import json
import zipfile
import joblib
import time
import pickle
import gc
import os

from pathlib import Path
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from core import History
from tqdm import tqdm


# Safe model saving

def safe_save(obj, filename):

    filename = Path(filename)
    temp_file = filename.with_name(filename.name + ".tmp")

    joblib.dump(obj, temp_file)

    os.replace(temp_file, filename)

    print(f"Successfully saved: {filename}")


# Parse cricket matches

def parse(m):

    info = m['info']

    f = info['match_type']
    v = info.get('venue', 'Unknown')
    date = str(info['dates'][0])

    rows = []
    ds = []

    for j, inn in enumerate(m['innings'], 1):

        if inn.get('super_over'):
            continue

        team = inn['team']

        o = next(
            (t for t in info['teams'] if t != team),
            'Unknown'
        )

        lineup = sorted(
            info.get('players', {}).get(o, [])
        )

        runs = {}

        for over in inn.get('overs', []):

            for d in over['deliveries']:

                p, b = d['batter'], d['bowler']

                runs.setdefault(p, 0)
                runs.setdefault(d['non_striker'], 0)

                r = d['runs']['batter']
                runs[p] += r

                e = d.get('extras', {})

                ball = int('wides' not in e)

                legal = int(
                    'wides' not in e
                    and 'noballs' not in e
                )

                w = int(any(
                    k['player_out'] == p
                    and k['kind'] in [
                        'bowled',
                        'caught',
                        'caught and bowled',
                        'lbw',
                        'stumped',
                        'hit wicket'
                    ]
                    for k in d.get('wickets', [])
                ))

                ds.append((
                    p,
                    b,
                    f,
                    r,
                    ball,
                    w,
                    int(ball and r == 0),
                    int(
                        r in [4, 6]
                        and not d['runs'].get('non_boundary')
                    ),
                    d['runs']['total']
                    - e.get('byes', 0)
                    - e.get('legbyes', 0)
                    - e.get('penalty', 0),
                    legal
                ))

        for pos, (p, r) in enumerate(runs.items(), 1):

            rows.append((
                p, f, v, o, lineup,
                date, pos, j, r
            ))

    return date, str(info['dates'][-1]), rows, ds


def main():

    start = time.time()

    print("=" * 60)
    print("CRICPREDICT AI - MODEL TRAINING")
    print("=" * 60)

    # Check serialization before training

    print("\nChecking History serialization...")

    h = History()

    try:

        pickle.loads(pickle.dumps(h))

        print("History serialization test PASSED.")

    except Exception as e:

        print("Serialization test FAILED.")
        print(e)
        print("Please correct core.py before training.")

        raise

    # Command-line arguments

    ap = argparse.ArgumentParser()

    ap.add_argument('archives', nargs='+')

    ap.add_argument(
        '--out',
        default='model.joblib'
    )

    args = ap.parse_args()

    matches = []
    seen = set()

    # ==========================================
    # STAGE 1: Dataset processing
    # ==========================================

    print("\n[1/6] Reading cricket dataset...")

    stage = time.time()

    for path in args.archives:

        if not Path(path).exists():
            raise FileNotFoundError(
                f"Dataset not found: {path}"
            )

        with zipfile.ZipFile(path) as z:

            for n in tqdm(
                z.namelist(),
                desc="Processing matches"
            ):

                if (
                    n.endswith('.json')
                    and Path(n).name not in seen
                ):

                    seen.add(Path(n).name)

                    matches.append(
                        parse(json.loads(z.read(n)))
                    )

    if not matches:
        raise ValueError("No cricket matches found.")

    print(f"Total matches: {len(matches):,}")

    print(
        f"Completed in "
        f"{time.time() - stage:.2f} seconds"
    )

    # ==========================================
    # STAGE 2: Feature engineering
    # ==========================================

    print("\n[2/6] Generating player features...")

    stage = time.time()

    matches.sort(key=lambda m: m[0])

    data = []
    pending = []

    for date, end, rows, ds in tqdm(
        matches,
        desc="Feature engineering"
    ):

        ready = [
            m for m in pending if m[0] < date
        ]

        pending = [
            m for m in pending if m[0] >= date
        ]

        for _, rr, dd in ready:

            h.update(rr, dd)

        for p, f, v, o, lineup, dt, pos, inn, r in rows:

            bs = sorted(
                sorted(
                    lineup,
                    key=lambda b: (
                        -h.bowl[b, f][1], b
                    )
                )[:5]
            )

            data.append(dict(
                h.features(
                    p, f, v, o, bs,
                    date, pos, inn
                ),
                target=r,
                date=date
            ))

        pending.append((end, rows, ds))

    for _, rr, dd in pending:

        h.update(rr, dd)

    asof = max(m[1] for m in matches)

    print(f"Feature rows: {len(data):,}")

    print(
        f"Completed in "
        f"{time.time() - stage:.2f} seconds"
    )

    # Verify populated history before expensive training

    print("\nVerifying populated History object...")

    pickle.dumps(h)

    print("History verification PASSED.")

    # Release unnecessary memory

    del matches
    del pending
    del seen
    del ready
    del rows
    del ds
    del rr
    del dd

    gc.collect()

    # ==========================================
    # STAGE 3: Data preparation
    # ==========================================

    print("\n[3/6] Preparing training data...")

    stage = time.time()

    df = pd.DataFrame(data)

    del data
    gc.collect()

    dates = sorted(df.date.unique())

    if len(dates) < 2:
        raise ValueError(
            "At least two unique match dates are required."
        )

    cut = dates[int(len(dates) * 0.8)]

    tr = df.date < cut
    te = ~tr

    X = df.drop(columns=['target', 'date'])
    y = df.target

    cats = [
        'format',
        'venue',
        'opposition'
    ]

    nums = [
        c for c in X if c not in cats
    ]

    prep = ColumnTransformer([

        (
            'cat',
            OneHotEncoder(
                handle_unknown='ignore'
            ),
            cats
        ),

        (
            'num',
            SimpleImputer(
                strategy='constant',
                fill_value=-1
            ),
            nums
        )
    ])

    model = make_pipeline(

        prep,

        RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=8,
            n_jobs=-1,
            random_state=42,
            verbose=2
        )
    )

    print(f"Training rows: {tr.sum():,}")
    print(f"Testing rows: {te.sum():,}")
    print(f"Total features: {len(X.columns)}")

    print(
        f"Completed in "
        f"{time.time() - stage:.2f} seconds"
    )

    del df
    gc.collect()

    # ==========================================
    # STAGE 4: Model training and evaluation
    # ==========================================

    print("\n[4/6] Training Random Forest model...")

    stage = time.time()

    model.fit(X[tr], y[tr])

    print("\nEvaluating model...")

    pred = model.predict(X[te])

    base = X.loc[te, 'avg10'].fillna(
        y[tr].mean()
    )

    metrics = {

        'mae': mean_absolute_error(
            y[te], pred
        ),

        'rmse': mean_squared_error(
            y[te], pred
        ) ** 0.5,

        'baseline_mae': mean_absolute_error(
            y[te], base
        ),

        'test_rows': int(te.sum()),

        'cutoff': cut
    }

    print("\nModel evaluation results:")

    for key, value in metrics.items():

        print(f"{key}: {value}")

    print(
        f"Completed in "
        f"{time.time() - stage:.2f} seconds"
    )

    # Save backup before final training

    print("\nSaving initial trained model checkpoint...")

    output_path = Path(args.out)

    checkpoint_path = output_path.with_name(
        output_path.stem + "_checkpoint.joblib"
    )

    safe_save(
        dict(
            model=model,
            history=h,
            columns=list(X),
            metrics=metrics,
            asof=asof
        ),
        checkpoint_path
    )

    print("Checkpoint saved successfully.")

    del pred
    del base

    gc.collect()

    # ==========================================
    # STAGE 5: Final training
    # ==========================================

    print(
        "\n[5/6] Training final model "
        "on complete dataset..."
    )

    stage = time.time()

    model.fit(X, y)

    print(
        f"Completed in "
        f"{time.time() - stage:.2f} seconds"
    )

    # ==========================================
    # STAGE 6: Save final model
    # ==========================================

    print("\n[6/6] Saving trained model...")

    stage = time.time()

    safe_save(
        dict(
            model=model,
            history=h,
            columns=list(X),
            metrics=metrics,
            asof=asof
        ),
        args.out
    )

    print(
        f"Saving completed in "
        f"{time.time() - stage:.2f} seconds"
    )

    # Release trained objects before verification

    del model
    del h
    del X
    del y

    gc.collect()

    # Verify saved model

    print("\nVerifying saved model...")

    saved_model = joblib.load(args.out)

    required_keys = {
        'model',
        'history',
        'columns',
        'metrics',
        'asof'
    }

    if not required_keys.issubset(saved_model):
        raise ValueError("Saved model is incomplete.")

    del saved_model
    gc.collect()

    print("Model verification PASSED.")

    file_size = Path(args.out).stat().st_size

    print("\n" + "=" * 60)

    print("TRAINING COMPLETED SUCCESSFULLY!")

    print(f"Model saved as: {args.out}")

    print(
        f"Model size: "
        f"{file_size / (1024 ** 2):.2f} MB"
    )

    print(
        f"Total time: "
        f"{(time.time() - start) / 60:.2f} minutes"
    )

    print(f"Checkpoint: {checkpoint_path}")

    print("=" * 60)

    print("\nLaunch your application using:")

    print("streamlit run app.py")


if __name__ == '__main__':
    main()
