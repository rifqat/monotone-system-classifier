# Monotone System Classifier

Paper-faithful implementation of the digit classification algorithm from:

> **Monotonic System Framework for Globally Optimal Structuring of Complex Data**
> Fatima T. Adilova, Rifqat R. Davronov

The classifier uses Monotonic Systems (MS) theory to partition feature columns of a data matrix, extract core subsets via weight functions, and build binary partition signatures for nearest-neighbor classification.

## Method

1. Split feature columns into *k* groups
2. Within each group, partition rows into two classes via MS core extraction using weight functions (1), (5), or (6)
3. Build *k*-bit binary signatures per sample
4. Classify by 1-nearest-neighbor in signature space

### Weight functions

| Formula | Description |
|---------|-------------|
| (6) | Second-type: `pi(r,H) = alpha * \|Y_H\| - (1 - alpha) * \|y_r\|` |
| (1) | First-type: `pi(i,H) = sum_k a_ik` (pairwise connections) |
| (5) | First-type with internal parametrization: `pi(i,H) = sum_k a_ik^delta` |

### Ensemble strategy

An ensemble of *N* = 30 random column permutations is used. Each produces a *k*-bit signature; concatenated signatures form a 180-bit descriptor classified by 1-NN.

## Results

Evaluated on the [scikit-learn digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) (1797 images, 8x8 pixels, 10 classes).

| Method | Weight function | Accuracy (1,3,5) | Accuracy (0–9) |
|--------|----------------|-------------------|-----------------|
| Single partition | (6), alpha=0.8 | 76.4% | — |
| Single partition | (5), delta=2 | 84.8% | 30.4% |
| Ensemble (N=30) | (5), delta=2 | **99.4%** | **97.4%** |

## Usage

```bash
pip install -r requirements.txt

# Fast run with known best params (~10 seconds)
python ms_digits_classifier.py --fast

# Improved grid search (~1-2 minutes)
python ms_digits_classifier.py

# Full baseline + improved experiments (~15 minutes)
python ms_digits_classifier.py --all --full-grid
```

### CLI options

| Flag | Description |
|------|-------------|
| `--fast` | Single run with known best params |
| `--all` | Run baseline + improved experiments |
| `--baseline` | Baseline experiments only |
| `--full-grid` | Use full hyperparameter grids |
| `--task {paper,full,both}` | Which digit task to run |
| `--n-ensembles N` | Override ensemble count (default: 30) |
| `--no-plots` | Skip plot generation |

## Output

Plots are saved to `results/`:
- `improved_full_confusion_matrix.png` — 10-class confusion matrix
- `improved_example_predictions.png` — example test predictions
- `paper_alpha_sweep.png` — accuracy vs alpha for formula (6)

## License

MIT
