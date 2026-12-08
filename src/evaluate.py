"""Evaluate binary predictions from a labelled CSV; no dataset bundled."""
import argparse
import csv
import json

def evaluate(rows):
    tp = fp = tn = fn = 0
    for row in rows:
        actual, predicted = row["actual"], row["predicted"]
        if actual not in ("0", "1") or predicted not in ("0", "1"):
            raise ValueError("Labels must be 0 or 1")
        if actual == "1":
            if predicted == "1": tp += 1
            else: fn += 1
        elif predicted == "1": fp += 1
        else: tn += 1
    def ratio(a, b):
        return a / b if b else None
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, precision=ratio(tp,tp+fp), recall=ratio(tp,tp+fn), f1=ratio(2*tp,2*tp+fp+fn), false_positive_rate=ratio(fp,fp+tn))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path")
    args = parser.parse_args()
    with open(args.csv_path, newline="", encoding="utf-8") as f:
        print(json.dumps(evaluate(csv.DictReader(f)), indent=2))
