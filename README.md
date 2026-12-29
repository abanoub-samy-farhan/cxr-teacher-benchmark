# CXR teacher benchmark

A benchmark for choosing teachers in **multi-teacher knowledge distillation** for chest X-ray image–report retrieval.

It works from saved embeddings.

**Contents:** [Why](#why-this-exists) · [Results](#results) · [How it works](#how-it-works) · [What is measured](#what-is-measured) · [Reading the verdict](#reading-the-verdict) · [Run it](#run-it) · [Add a teacher](#add-a-new-teacher) · [Files](#files) · [Limits](#limits) · [Data rules](#data-rules) · [References](#references)

## Why this exists

In Phase I of the project, a small student (MobileViT-S for images, DistilBioBERT for text) learned from one large teacher, BioViL-T. Phase II adds a second teacher.

There are many candidates, and a full training run for each one is expensive. A candidate's own accuracy is also not enough to choose by. A strong model may know the same things as BioViL-T, and a weaker one may know different things. So this benchmark scores the **pair**, and the best pairs are trained first.

## Results

Measured on the 1,716 studies of the official MIMIC-CXR validation split. All values are percentages. *Mean recall* is the average of R@1, R@5 and R@10 in both directions.

**Each model alone**

| Model | Image→text R@1 / R@5 / R@10 | Text→image R@1 / R@5 / R@10 | Mean recall |
|---|---|---|---|
| BioViL-T | 5.7 / 16.6 / 24.4 | 6.3 / 17.5 / 26.7 | 16.2 |
| ConVIRT | 15.8 / 41.4 / 53.3 | 16.1 / 41.8 / 53.0 | 36.9 |
| Our Phase I student (Exp2, Stage 1) | 16.4 / 41.8 / 53.1 | 16.9 / 41.1 / 53.1 | 37.1 |
| EmbeddingGemma for Biomedicine | 19.9 / 44.9 / 55.1 | 20.6 / 44.3 / 57.1 | 40.3 |
| CXR-CLIP | 20.5 / 48.4 / 59.4 | 21.7 / 49.5 / 60.3 | **43.3** |

**Pairs**

| Pair | Mean recall | Synergy (95% interval) | Plain average of raw scores |
|---|---|---|---|
| BioViL-T + CXR-CLIP | 44.0 | +0.75 (0.30 to 1.18) | 35.1 |
| BioViL-T + EmbeddingGemma | 42.0 | +1.66 (1.09 to 2.25) | 23.4 |
| BioViL-T + ConVIRT | 37.8 | +0.86 (0.25 to 1.50) | 34.4 |
| CXR-CLIP + EmbeddingGemma | **49.9** | +6.58 (5.58 to 7.62) | 47.4 |
| EmbeddingGemma + ConVIRT | 46.7 | +6.41 (5.56 to 7.28) | 40.5 |
| CXR-CLIP + ConVIRT | 46.2 | +2.94 (2.05 to 3.83) | 44.9 |

- **CXR-CLIP is the best partner for BioViL-T**, and the strongest single teacher tested. EmbeddingGemma is second, and both are above our student.
- **BioViL-T adds little.** The gain is reliable, but under 2 points with every partner.
- **CXR-CLIP + EmbeddingGemma is the strongest pair**, almost 6 points above the best pair with BioViL-T. Each one finds many of the matches the other misses. That makes it an important comparison run, not proof that BioViL-T should be dropped.
- **Plain averaging hurts.** With CXR-CLIP, it gives BioViL-T about 75% of the vote by accident, because BioViL-T's scores need a larger temperature. The best mix gives it 20–25%.

**Read the EmbeddingGemma results with care.** Its training data included MIMIC-CXR, and Google does not say which split was used, so it may have seen some of these validation studies. It was also tested with two report formats, and the better one is shown (the other scored 36.6 alone).

The full tables are in [`results/`](results). A complete discussion is in the [PDF documentation](docs/Teacher_Benchmark_Documentation.pdf).

## How it works

```mermaid
flowchart LR
    A[Images and reports] --> B[Teacher 1 embeddings]
    A --> C[Teacher 2 embeddings]
    B --> D[Similarity matrix 1]
    C --> E[Similarity matrix 2]
    D --> F[Same scale:<br/>one temperature each]
    E --> F
    F --> G[Weighted mix]
    G --> H[Pair recall, synergy,<br/>rescue rate, similarity]
```

**1. Export.** Each teacher reads the same images and reports once. It turns each one into a list of *embedding*. The scripts are in [`exporters/`](exporters).

**2. Build the similarity matrix.** For every image *i* and report *j*, the score is the cosine similarity of their embeddings:

```math
S_{ij} = z^{\text{image}}_i \cdot z^{\text{report}}_j
```

With 1,716 studies this is a 1,716 × 1,716 table, and the correct pairs are on the diagonal. Teachers with different embedding sizes (128, 512, 768) all give a table of the same size. That is what makes them possible to combine.

**3. Put both teachers on the same scale.** Teachers use different ranges of scores. Each row becomes probabilities, using a temperature τ chosen separately for each teacher:

```math
p(j \mid i) = \frac{\exp(S_{ij}/\tau)}{\sum_k \exp(S_{ik}/\tau)}
```

The benchmark tries 40 values of τ and keeps the one that gives the correct pairs the highest probability (the lowest InfoNCE loss).

**4. Mix.** The two are combined with a weight α, the candidate's share of the vote:

```math
\text{mixed} = (1-\alpha)\,\log p_{\text{anchor}} + \alpha\,\log p_{\text{candidate}}
```

It tries 21 values of α, from 0 to 1.

**5. Keep it honest.** τ and α are chosen on one random half of the studies and scored on the other half, then the halves are swapped. No study is scored with settings chosen from it. `--splits 10` repeats this with 10 more random splits.

In the code, BioViL-T is called the **anchor** (the fixed teacher), and the model being tested is the **candidate**. Any model can be the anchor.

## What is measured

### 1. Recall@K: can the model find the right match?

For each image, all reports are sorted by score. **R@K** is the share of images whose own report is among the first K.

- *Image→text (I2T):* start from an X-ray, find its report.
- *Text→image (T2I):* start from a report, find its X-ray.
- *Example:* an I2T R@10 of 24.4 means that for 24.4% of X-rays, the correct report is in the top 10 of 1,716.
- *Random guessing* would give 0.06 for R@1 and 0.58 for R@10.
- *Ties count as misses.* A few reports are word-for-word identical, so no model can separate them. Every model is treated the same way.

Columns: `I2T_R@1` … `T2I_R@10`

### 2. Mean recall: one number per model

The average of the six recall values above. It is used to compare models quickly.

Column: `mean_recall`

### 3. Pair recall: how strong are the two teachers together?

The same mean recall, computed from the mixed scores. **This is the main ranking**, because it estimates the quality of the combined guidance a student would receive.

Columns: `pair_recall`, and `pair_I2T_R@1` … `pair_T2I_R@10` for the details

### 4. Synergy: is the pair better than its best member?

```math
\text{synergy} = \text{pair recall} - \text{recall of the better teacher alone}
```

A strong candidate gives a high pair recall even if BioViL-T contributes nothing. Synergy exposes that case.

- *Example:* CXR-CLIP alone scores 43.3 and the pair 44.0, so synergy is about +0.75 points.
- *Near zero or negative:* the second teacher adds nothing that the mix can use.

Column: `synergy`

### 5. Confidence interval: could the gain be luck?

The studies are redrawn at random 2,000 times, with repeats allowed, and synergy is recomputed each time (the *bootstrap*). The middle 95% of the values is the interval. If all of it is above zero, the gain is unlikely to be chance.

Columns: `synergy_lo`, `synergy_hi`

### 6. Candidate weight: who gets more of the vote?

The best α, averaged over the two halves. A value of 0.78 means the best mix gives the candidate 78% of the vote and the anchor 22%. It is a sensible starting point for teacher weights in training.

Column: `candidate_weight`

### 7. Untuned mixes: what would simple averaging do?

- `raw_average` averages the two raw similarity matrices.
- `equal_mix` gives each teacher 50% after both are on the same scale.

If these fall below the better teacher alone, a training loss that averages the teachers equally is risky.

### 8. Rescue rate: does one teacher cover the other's mistakes?

A query is a *miss* when the correct match is not in the top 10. The rescue rate is the share of one model's misses that the other model gets right.

- `rescues_anchor`: of BioViL-T's misses, how many the candidate finds.
- `anchor_rescues_it`: of the candidate's misses, how many BioViL-T finds.
- *Example:* CXR-CLIP finds 52% of what BioViL-T misses. BioViL-T finds only 10% of what CXR-CLIP misses.

### 9. Similarity to the anchor: is the candidate just a copy?

The Spearman correlation between the two similarity matrices, on 500,000 random non-matching pairs. It checks whether both models put pairs in the same order. A value near 1 means a near-copy, and a value near 0 means unrelated opinions. Our pairs are between 0.53 and 0.69.

Column: `similarity_to_anchor`

### 10. Stability: does the result depend on one lucky split?

With `--splits 10`, the tuning is repeated on 10 more random halves. A small gap between the minimum and maximum means the result is stable.

Columns: `splits_synergy_mean`, `splits_synergy_min`, `splits_synergy_max`

### Optional measures (need extra files)

These are built in, but we have not measured them yet.

| Option | Column | Question |
|---|---|---|
| `--student exp2_student.npz` | `rescues_student`, `pair_rescues_student` | Do the teachers know something our current student does not? |
| `--labels official_val_pseudo_labels.npy` | `semantic_corr` | Does the teacher give similar scores to patients with similar findings, according to RadGraph? |

The second one matters for distillation. The true pairs are already known from the data. What a teacher adds is how close the *other* reports are.

## Reading the verdict

| Verdict | Rule | What to do |
|---|---|---|
| `PAIR` | The whole synergy interval is above zero | Train the pairs with the highest pair recall first |
| `STRONG ALONE` | No proven synergy, but the candidate is clearly better than the anchor | Try it, and include a run with the candidate alone |
| `LOW PRIORITY` | No proven synergy, and not clearly better | Leave it for later |
| `CHECK LOADING` | Less than 3 times random guessing | Suspect a loading or preprocessing mistake first |

The last case is real. CXR-CLIP first looked random (0.17% R@1) because its final projection layers were not applied. With them it reaches 20.5%, close to the 21.6% its authors report on the test split.

## Run it

```bash
pip install -r requirements.txt
```

**Step 1: export the embeddings.** The CSV needs the columns `image_path` and `processed_report_text`. For BioViL-T it also needs the saved `image_embedding` and `report_embedding`.

```bash
python exporters/export_biovilt.py --csv official_val_data.csv --out biovilt.npz

git clone https://github.com/Soombit-ai/cxr-clip.git     # its README links the SwinTiny MIMIC-CXR checkpoint
python exporters/export_cxrclip.py --repo cxr-clip --ckpt swint_m.tar \
    --csv official_val_data.csv --image-root images/ --out cxrclip.npz

python exporters/export_convirt.py --csv official_val_data.csv --image-root images/ \
    --transform crop --out convirt_crop.npz

# accept the terms on its model page first; about 13 seconds per image on a CPU, so use a GPU or --shard
python exporters/export_embeddinggemma.py --csv official_val_data.csv --image-root images/ \
    --out embeddinggemma.npz
```

**Step 2: score the pairs.**

```bash
python teacher_benchmark.py --anchor biovilt.npz \
    --candidates cxrclip.npz embeddinggemma.npz convirt_crop.npz --splits 10 --out pairs_with_biovilt.csv
```

It prints a ranked table and saves every column to the CSV.

| Option | Meaning |
|---|---|
| `--anchor` | The fixed teacher |
| `--candidates` | One or more teachers to test with it |
| `--student`, `--labels` | Optional measures, see above |
| `--splits N` | Repeat the tuning on N more random splits |
| `--seed` | Random seed (default 0) |
| `--out` | Where to save the full table |

**On Kaggle:** [`notebooks/run_benchmark.ipynb`](notebooks/run_benchmark.ipynb) does both steps for BioViL-T, CXR-CLIP and ConVIRT on a free CPU session. EmbeddingGemma was exported separately, in four parts.

**Tests:** `python -m pytest -q`. They use invented teachers whose behaviour is known. A complementary teacher must rank first, a near-copy must bring no real gain, and a random model must be flagged.

## Add a new teacher

Write a script that saves an `.npz` file with three arrays, then add the file to `--candidates`:

| Array | Shape | Content |
|---|---|---|
| `img` | N × d | Image embeddings |
| `txt` | N × d | Report embeddings; row *i* is the true match of image *i* |
| `ids` | N | The `image_path` column, in the same order as the other teachers |

Three things to get right:

1. Use the model's **own** image preprocessing, tokenizer and embedding size.
2. Take the embeddings **after** the projection into the shared image–text space.
3. Compare its recall with a published number before trusting the pair score.

## Files

| Path | Purpose |
|---|---|
| [`teacher_benchmark.py`](teacher_benchmark.py) | All the measurements above |
| [`exporters/export_biovilt.py`](exporters/export_biovilt.py) | Reads the BioViL-T embeddings saved in Phase I |
| [`exporters/export_cxrclip.py`](exporters/export_cxrclip.py) | CXR-CLIP, with the projection layers applied |
| [`exporters/export_convirt.py`](exporters/export_convirt.py) | ConVIRT (BenchX checkpoint) |
| [`exporters/export_embeddinggemma.py`](exporters/export_embeddinggemma.py) | EmbeddingGemma for Biomedicine; can be split over several machines |
| [`notebooks/run_benchmark.ipynb`](notebooks/run_benchmark.ipynb) | The whole process on Kaggle |
| [`tests/test_benchmark.py`](tests/test_benchmark.py) | Automatic checks |
| [`results/`](results) | The full result tables |
| [`docs/`](docs) | The PDF documentation, its source, and the script that builds it from `results/` |

## Limits

- **It predicts, it does not prove.** Mixing two teachers' scores is not the same as training a student from them. Short training runs of the best pairs are still needed.
- **The intervals are approximate.** The bootstrap does not repeat the tuning, so the real uncertainty is somewhat larger.
- **Possible overlap.** EmbeddingGemma may have been trained on some of our validation studies, which would make its scores too high.
- **Pairs only.** Three teachers together have not been scored.
- **One dataset.** The results may not hold for other hospitals.
- **Validation only.** Never choose a teacher on the test split, because that would bias the final result.

## Data rules

MIMIC-CXR may only be shared with people who have signed its data use agreement. **Never commit images, reports, embeddings or per-study files.** The `.gitignore` blocks the usual file types.

Model weights keep their own licences. CXR-CLIP is CC BY-NC 4.0, and EmbeddingGemma for Biomedicine follows Google's Health AI Developer Foundations terms.

## References

- BioViL-T: [Bannur et al., 2023](https://arxiv.org/abs/2301.04558)
- CXR-CLIP: [You et al., 2023](https://arxiv.org/abs/2310.13292)
- ConVIRT: [Zhang et al., 2020](https://arxiv.org/abs/2010.00747), checkpoint from [BenchX](https://arxiv.org/abs/2410.21969)
- EmbeddingGemma for Biomedicine: [model card](https://huggingface.co/google/embeddinggemma-biomed)
- Temperature scaling: [Guo et al., 2017](https://arxiv.org/abs/1706.04599)
- Weighted mixing of retrievers: [Bruch et al., 2022](https://arxiv.org/abs/2210.11934)
- Combining strong and weak teachers: [DiverseDistill, 2024](https://arxiv.org/abs/2402.14035)
- RadGraph: [Jain et al., 2021](https://arxiv.org/abs/2106.14463)

Combining these ideas into one test for choosing a distillation teacher is our own design, not a published method.
