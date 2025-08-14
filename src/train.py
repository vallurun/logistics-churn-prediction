import argparse, os, pandas as pd, numpy as np, pickle, yaml
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='CSV path with label as first column')
    ap.add_argument('--outdir', required=True, help='Artifacts output dir')
    args = ap.parse_args()

    with open('conf/config.yaml') as f:
        cfg = yaml.safe_load(f)

    df = pd.read_csv(args.data)
    y = df.iloc[:, 0]
    X = df.iloc[:, 1:]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=cfg['train']['test_size'],
                                                        random_state=cfg['train']['random_state'])

    if cfg['train']['model'] == 'log_reg':
        model = LogisticRegression(max_iter=1000)
    else:
        model = RandomForestClassifier(n_estimators=200, random_state=cfg['train']['random_state'])

    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print('Accuracy:', acc)
    print(classification_report(y_test, preds))

    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, 'model.pkl'), 'wb') as f:
        pickle.dump(model, f)

    # Write predictions for Power BI
    pred_df = pd.DataFrame({'y_true': y_test.values, 'y_pred': preds})
    pred_df.to_csv(os.path.join(args.outdir, 'predictions.csv'), index=False)

if __name__ == '__main__':
    main()
