# splitaudit

[![tests](https://github.com/fahimjahingir-arch/splitaudit/actions/workflows/tests.yml/badge.svg)](https://github.com/fahimjahingir-arch/splitaudit/actions/workflows/tests.yml)

**Of the molecules you are calling held out, how many does your model effectively already have?**

A split can be scaffold-disjoint by construction and still hand the model its own test set, because
scaffold identity is not what a fingerprint sees. `splitaudit` measures that gap before you train
anything, and builds a split that does not have it.

No labels and no model are needed: leakage is a property of the split itself.

## Install

```bash
pip install git+https://github.com/fahimjahingir-arch/splitaudit
```

## Use it

```python
from splitaudit import audit_split, grouped_split

print(audit_split(train_smiles, test_smiles))     # how bad is the split I have?
split = grouped_split(smiles, test_size=0.2)      # give me one that is not
```

From the shell, where a non-zero exit lets a CI job fail on a leaking split:

```bash
splitaudit audit train.csv test.csv --smiles-col smiles
splitaudit split data.csv --test-size 0.2 --out split.csv
```

## What it found on a published dataset

TDC's `hERG_Karim`, 13,136 curated molecules, under three splits of the same data
(`examples/herg_example.py`):

| | random | scaffold split | scaffold + stereoisomer groups |
|---|---|---|---|
| fingerprint-identical to a training molecule | **23.7%** | **14.6%** | **0.2%** |
| of which share a training structure exactly | 23.3% | 14.4% | 0.0% |
| nearest-neighbour similarity, median | 0.811 | 0.733 | 0.699 |
| genuinely novel (max Tanimoto < 0.4) | 6.3% | 11.1% | 10.6% |

**The middle column is the point.** That split is scaffold-disjoint — 0% of its test scaffolds
appear in training — and it still gives the model 14.6% of its test set verbatim. Almost all of
those are stereoisomer pairs: different scaffold SMILES, identical ECFP4 fingerprints, so a
scaffold splitter is free to put one on each side.

In the benchmark this came from, closing that leak moved test AUROC from 0.872 to 0.847, on top of
the 0.076 the random split was already hiding.

The remaining 0.2% in the last column is not a split that was built wrong: those molecules share
no structure with anything in training and collide only because a hashed fingerprint has finite
resolution. The audit says so rather than calling it leakage.

## How it works

Three pieces, each small enough to read:

* **`merge_keys`** takes the transitive closure of several grouping keys. If A and B share a
  scaffold and B and C are stereoisomers, all three stay together. Grouping on each key
  separately is not enough, and that is the usual reason a scaffold split still leaks.
* **`audit_split`** compares every test molecule with the whole training set: exact fingerprint
  matches, near-duplicates, shared structures, shared scaffolds, how novel the rest actually is,
  and how crowded each test molecule's neighbourhood is.
* **`grouped_split`** assigns whole groups, never parts of one. A group cannot be half held out
  without reintroducing the leak, so the test fraction is approximate by design.

## Which model are you auditing?

Whether two enantiomers are "the same molecule" depends on the model, so it is an argument rather
than an assumption:

```bash
splitaudit audit train.csv test.csv                        # 2D fingerprint model (default)
splitaudit audit train.csv test.csv --stereo distinguish   # 3D-aware model
```

On TDC's hERG set under a random split, the choice is worth a factor of six:

| | identical to training | exact structure match |
|---|---|---|
| `--stereo group` (2D model) | 311 of 1314 (**23.7%**) | 306 |
| `--stereo distinguish` (3D model) | 51 of 1314 (**3.9%**) | **0** |

Most of what leaks into a 2D model's test set is stereoisomers of training compounds. For a model
that can read stereochemistry, those are different molecules and the leak largely disappears. The
grouped split this tool builds closes both: 3 of 1315 (0.2%) either way.

**Under `--stereo distinguish`, read the structure match as firm and the fingerprint count as an
upper bound.** Chirality-aware Morgan bits do not always separate enantiomers: when a
stereocentre's substituents are symmetric out to the fingerprint radius, both configurations hash
identically — verified unchanged at 16384 bits, so it is not a collision. That is what the 51
above are, against 0 genuine structural matches. A report records which mode produced it, because
the two numbers are not comparable.

## What it does not do

* **It says nothing about label noise**, time-based leakage, or an assay measuring two things.
* **It is not a verdict on your model**, only on your split.

## Origin

Extracted from the [hERG scaffold-split
benchmark](https://github.com/fahimjahingir-arch/herg-scaffold-split-benchmark), where the
measurements above were made. 40 tests, run on every push.

MIT licensed.
