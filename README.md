# Constraint-based test generation and ML prioritization

Independent educational proof of concept inspired by the LAAS-CNRS internship topic **Neurosymbolic Test Case Generation and Selection**. This is not an official TAF project or a contribution to LAAS-CNRS. The initial starter and experiment were generated with AI assistance; review, reproduce, understand, extend and acknowledge the assistance before publishing or presenting it as your work.

## Research question

Can a model trained on previously executed synthetic tests rank unseen valid scenarios so that failing cases are discovered sooner under a limited test budget?

## Quick start (Windows PowerShell)

Open this extracted directory in VS Code and run:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe experiment.py
```

The script produces `results/synthetic_dataset.csv`, `results/metrics.json`, and `results/budget_curve.png`. No external dataset, credentials or simulator is required. A Python 3.10+ environment is recommended. To use the optional Z3 generator:

```powershell
.\.venv\Scripts\python.exe -m pip install z3-solver
.\.venv\Scripts\python.exe experiment.py --backend z3
```

The enumeration backend has been executed successfully. The optional Z3 backend is provided for further experimentation; it has not been executed in the creation environment. Z3 enumeration may take longer. It should generate the same feasible scenario set as the default backend, which you should verify. The `scenarios.xml` file is a simple custom schema, not the official XML-TAF grammar.

## Method

1. Read finite parameter domains and explicit conditional constraints from XML. Generate valid unique cases. All quantities are arbitrary synthetic units.
2. Run a toy oracle of a robot controller with an intentionally optimistic stopping estimate. Record whether the controller continues despite the synthetic stopping requirement. This is not a physical or validated simulator.
3. Split unique scenarios into stratified training (70%) and held-out test (30%) sets, seed 42. Use only scenario inputs as features. Fit logistic regression and a random forest on training cases.
4. Rank held-out cases by estimated failure probability. Compare with the average of 100 seeded random orderings.
5. Compare the fraction of failing cases discovered at 10%, 20%, and 50% of the test execution budget, and plot the full budget curves. This counts failing cases, not distinct underlying defects. The held-out labels are used only for evaluation, not scoring.

## Initial execution (enumeration backend)

- 8,400 valid synthetic cases; 5,880 training cases; 2,520 held-out cases including 316 failures.
- At a 10% budget: random selection 10.0%, logistic regression 40.8%, random forest 79.4% of failing held-out cases discovered.
- At a 20% budget: random 19.7%, logistic regression 86.7%, random forest 99.7%.

These are results of a deliberately simplified synthetic task, NOT evidence of effectiveness on TAF, real autonomous systems, or industrial defects. The deterministic oracle is easy to learn and the random split contains similar scenarios. For a stronger experiment, use a disjoint scenario-family split, new oracle configurations, test runtime costs, and multiple seeds. Do not tune on the held-out set.

## Next steps toward a meaningful personal project

- Reproduce the baseline and explain the XML constraints, oracle, split and metrics without reading the code.
- Compare the optional Z3 generator against enumeration (same set of feasible cases); add your own constraints and tests.
- Download official TAF separately from its public repository. Study its manual and reproduce an official example. Record the TAF version or commit and commands you actually ran. TAF has its own XML syntax and output formats; this starter does not implement them.
- Implement a small adapter from actual TAF output into model features, evaluate on an independent test set, and document results/limitations. Do not claim TAF integration until it works.
- Add a grouped evaluation and a simple non-ML risk ranking baseline; report any changes in results honestly.
- Publish only code you understand and are entitled to share, with clear attribution and a reproducible README. The official TAF repository has its own license; do not copy its code without respecting the license.

## References

- Internship: https://www.laas.fr/fr/offres/master-2-internship-neurosymbolic-test-case-generation-and-selection/
- TAF official site: https://wp.laas.fr/taf/
- Source repository: https://redmine.laas.fr/laas/taf.git
- TAF v2.0 manual (2025): https://wp.laas.fr/taf/wp-content/uploads/sites/30/2025/01/TAF_User_Manual.pdf
