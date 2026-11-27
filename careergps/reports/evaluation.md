# CareerGPS evaluation

Data hash `91bc089295c90081`, built 2026-11-24T19:46:21Z. Seed 42. Results describe model behaviour on O*NET benchmark data, not real-world career outcomes.

## Role search (title to occupation)

40155 unique titles, 910 occupations; 80/20 split (32124 train, 8031 test). Chosen config {'C': 1.0, 'min_df': 2} (tuned on a validation slice of train only).

| Model | Top-1 | Top-5 |
| --- | --- | --- |
| TF-IDF + LinearSVC | 55.4% | 78.4% |
| same, one typo per query | 41.8% | 66.4% |
| 1-nearest-neighbour, same features | 36.2% | 69.8% |
| random | 0.1% | 0.5% |

0.0% of test titles belong to an occupation with no training title, so they cannot be predicted; on the rest top-1 is 55.4% and top-5 78.4%. Training and evaluation took 290.0 s.

Tuning (validation slice):

| C | min_df | val top-1 | val top-5 |
| --- | --- | --- | --- |
| 0.5 | 1 | 54.4% | 79.2% |
| 1.0 | 1 | 54.0% | 78.4% |
| 1.0 | 2 | 54.5% | 77.4% |

Shipped model size: 32.9 MB.


## Gap engine invariants

- Perfect profile scores 1.0 on all jobs: **True**
- Empty profile scores 0.0: **True**
- Raising a skill never lowers the score: 0 violations in 2000 trials

## Effect of modelling uncertainty

On 200 random fully-assessed profile and job pairs: rank correlation between point gap and expected gap 0.996; 0.7% of the ten biggest point gaps are not labelled confirmed; 4.9% of gaps are labelled uncertain.

## Skill ROI vs largest-gap-first

100 random beginner-profile and job pairs, equal effort (up to 20.0 points), target only.

| Scored by | ROI wins | Mean gain | Worst case |
| --- | --- | --- | --- |
| Expected match (what ROI optimises) | 100.0% | +1.29 pp | +0.11 pp |
| Point-estimate match | 54.0% | +0.83 pp | -0.76 pp |

ROI deliberately prefers gaps that are likely to be real, so it is judged fairly by expected match. Judged by the point estimate the edge is small. Breadth ablation (12 steps, partially-prepared start profiles):

| Breadth | Jobs pushed to ready | Target gain | Nearby-job gain |
| --- | --- | --- | --- |
| 0.0 | 35.00 | 9.03 pp | 0.00 pp |
| 0.35 | 42.77 | 8.35 pp | 2.71 pp |

## Career GPS

200 random start (typical profile of a random job) and target pairs.

- Route never costlier than direct: **True**
- At least 10% cheaper than direct: 53.5%; mean saving 22.2%, median 15.9%
- Routes with at least one stepping stone: 64.0%; mean stops 1.02
- Latency: median 27 ms, p95 35 ms

Sensitivity to the effort constants:

| Change | Same route as baseline | Mean saving |
| --- | --- | --- |
| baseline | 100.0% | 21.6% |
| hop_overhead x0.5 | 61.7% | 29.9% |
| hop_overhead x1.5 | 70.0% | 17.0% |
| on_the_job_allowance x0.5 | 40.0% | 17.3% |
| on_the_job_allowance x1.5 | 48.3% | 18.6% |

## Resume to occupation family

20 author-written resumes. Top-1 family 90.0%, top-3 100.0% (chance by majority family 20.0%). resumes were written by the author in typical resume language; real resumes are noisier.

Top-1 misses:

- sales: expected family 41, got New Accounts Clerks
- electrician: expected family 47, got Electrical Engineers

## What this does not show

No data links a plan or route to a real job outcome. The effort constants are modelling assumptions (see the sensitivity table). Quiz coverage is 8 areas.
