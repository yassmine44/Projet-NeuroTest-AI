"""Educational experiment inspired by TAF; not an integration with TAF.
All input values and outcomes are synthetic and dimensionless.
"""
from itertools import product
from pathlib import Path
import argparse
import json
import operator
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
OPS = {'le': operator.le, 'ge': operator.ge, 'eq': operator.eq}


def load_model():
    root = ET.parse(BASE / 'scenarios.xml').getroot()
    domains = {p.attrib['name']: [int(v) for v in p.attrib['values'].split(';')]
               for p in root.findall('parameter')}
    rules = [c.attrib for c in root.findall('constraint')]
    return domains, rules


def valid(case, rules):
    return all(case[r['if_field']] != int(r['if_equals']) or
               OPS[r['op']](case[r['then_field']], int(r['value']))
               for r in rules)


def generate_cases(domains, rules, backend='enumerate'):
    names = list(domains)
    if backend == 'enumerate':
        cases = [dict(zip(names, values)) for values in product(*domains.values())]
        cases = [c for c in cases if valid(c, rules)]
    else:
        # Optional extension using the same constraint solver as TAF.
        # Requires z3-solver; this is a small independent implementation.
        from z3 import Int, Solver, Or, Implies, sat
        variables = {n: Int(n) for n in names}
        solver = Solver()
        for n, values in domains.items():
            solver.add(Or(*[variables[n] == v for v in values]))
        for r in rules:
            solver.add(Implies(variables[r['if_field']] == int(r['if_equals']),
                               OPS[r['op']](variables[r['then_field']], int(r['value']))))
        cases = []
        while solver.check() == sat:
            model = solver.model()
            c = {n: model.eval(variables[n]).as_long() for n in names}
            cases.append(c)
            solver.add(Or(*[variables[n] != c[n] for n in names]))
    assert all(valid(c, rules) for c in cases)
    df = pd.DataFrame(cases).sort_values(names).reset_index(drop=True)
    assert not df.duplicated().any()
    return df


def toy_oracle(row):
    """A synthetic system-under-test with a deliberately optimistic controller.
    Not a physical simulator or a safety-certified model. The output is hidden
    from the prioritizer until training labels or held-out evaluation are needed.
    """
    speed, gap, delay, wet, grip, load = (row[n] for n in
        ('speed', 'distance', 'latency', 'wet', 'grip', 'load'))
    predicted_stop = 0.35 * speed + speed**2 / 12
    actual_stop = 0.25 * speed * delay + speed**2 / (2 * grip) + 0.24 * load
    # The toy controller decides to continue when its optimistic prediction fits.
    # A failure is an unsafe continuation under the synthetic oracle.
    return int(predicted_stop < gap <= actual_stop)


def main(backend):
    domains, rules = load_model()
    data = generate_cases(domains, rules, backend)
    features = list(domains)
    data['failure'] = data.apply(toy_oracle, axis=1)
    train, test = train_test_split(data, test_size=.30, random_state=42,
                                   stratify=data['failure'])
    Xtr, ytr = train[features], train.failure
    Xte, yte = test[features], test.failure.to_numpy()
    models = {
        'Logistic regression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        'Random forest': RandomForestClassifier(n_estimators=120, min_samples_leaf=4,
                                               random_state=42, n_jobs=2),
    }
    total = int(yte.sum())
    n = len(test)
    rng = np.random.default_rng(42)
    random_orders = [rng.permutation(n) for _ in range(100)]
    # Budget curves measure detection of failing cases, not distinct defect types.
    curves = {'Random (100 runs)': np.mean([np.cumsum(yte[o])/total for o in random_orders], axis=0)}
    metrics = []
    for name, model in models.items():
        model.fit(Xtr, ytr)
        score = model.predict_proba(Xte)[:, 1]
        order = np.argsort(-score, kind='stable')
        curves[name] = np.cumsum(yte[order])/total
        metrics.append({'method': name, 'average_precision': float(average_precision_score(yte, score)),
                        'roc_auc': float(roc_auc_score(yte, score))})
    for m in metrics:
        for b in (.1, .2, .5):
            k = max(1, int(np.ceil(b*n)))
            m[f'recall_at_{int(b*100)}pct'] = float(curves[m['method']][k-1])
    baseline = {'method': 'Random (100 runs)'}
    for b in (.1, .2, .5):
        baseline[f'recall_at_{int(b*100)}pct'] = float(curves[baseline['method']][int(np.ceil(b*n))-1])
    summary = {'backend': backend, 'synthetic_cases': len(data), 'train_cases': len(train),
               'held_out_cases': n, 'held_out_failing_cases': total,
               'failure_rate': float(data.failure.mean()), 'metrics': [baseline] + metrics}
    out = BASE / 'results'
    out.mkdir(exist_ok=True)
    data.to_csv(out / 'synthetic_dataset.csv', index=False)
    (out / 'metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    plt.figure(figsize=(7.5,4.5))
    for name, curve in curves.items():
        plt.plot(np.arange(1,n+1)/n*100, curve*100, label=name)
    plt.xlabel('Test execution budget (%)')
    plt.ylabel('Failing test cases discovered (%)')
    plt.title('Synthetic held-out test prioritization')
    plt.xlim(0,100); plt.ylim(0,101); plt.grid(alpha=.25); plt.legend()
    plt.tight_layout(); plt.savefig(out/'budget_curve.png', dpi=160); plt.close()
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=['enumerate','z3'], default='enumerate')
    main(parser.parse_args().backend)
