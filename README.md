# Where Does Local Immunization Break?

**Vaccination strategies on networks of varying heterogeneity and clustering**

Prexa Patel, Parva Raval, Gautam Modi (Group 13)<br>
SC452: Processes on Networks, Dhirubhai Ambani University

📄 **[Read the full report (PDF)](pon_g13_report.pdf)**

When the full contact network is unknown, vaccinating the biggest hubs is not an option. Local strategies work around this by asking people about their contacts. This project asks **when that local information stops being useful**, compared with vaccinating people at random.

We compare four strategies in SIR epidemics, all at equal vaccine coverage:

| Strategy | Information used |
|---|---|
| Random | None (baseline) |
| Acquaintance | A random neighbour of a random person |
| Gallos EAI | A neighbour with a higher degree than the person asked |
| Targeted | The full network (benchmark, not a local strategy) |

A strategy has **broken down** when it reduces the final outbreak by less than 5% relative to random vaccination (`A_s < 0.05`).

## Key findings

- **Local targeting needs unequal degrees.** At 20% coverage and `T = 0.60`, the Gallos advantage falls from 0.318 at `γ = 2.1` to 0.040 at `γ = 3.5`, below the 5% breakdown line.
- **Faster spread breaks it sooner.** At 20% coverage, the first tested `γ` showing breakdown moves from 4.5 at `T = 0.50` to 2.6 at `T ≥ 0.85`.
- **Clustering changes the payoff.** With an identical degree sequence, 20% coverage and `T = 0.40`, the Gallos advantage is 0.911 with high clustering (`C ≈ 0.397`) and 0.557 after rewiring (`C ≈ 0.014`).
- **Real networks show the same contrast.** At 20% coverage and `T = 0.40`, the Gallos advantage is only 0.003 on the fairly homogeneous high school network, but 0.237 on the more heterogeneous Facebook network.

Critical vaccination coverage `f_c` at `T = 0.40` (lower is better):

| Network | Random | Acquaintance | Gallos EAI | Targeted |
|---|---|---|---|---|
| Synthetic, `γ = 2.3` | 0.75 | 0.45 | 0.30 | 0.20 |
| Synthetic, `γ = 4.0` | 0.70 | 0.60 | 0.45 | 0.40 |
| SocioPatterns High School | 0.90 | 0.88 | 0.80 | 0.85 |
| SNAP ego-Facebook | 0.83 | 0.70 | 0.62 | 0.55 |

## Visualizations

### 1. Network structure and epidemic thresholds

![Degree heterogeneity, baseline thresholds, giant component and residual threshold](figures/fig1_structure_thresholds.png)

As `γ` increases, degrees become more equal and the epidemic threshold rises. Targeted and Gallos vaccination break up the network with far fewer doses than random vaccination.

### 2. Effect of degree heterogeneity

![Outbreak size against coverage, critical coverage, and a heatmap of Gallos advantage](figures/fig2_heterogeneity_results.png)

Panel (d) is the central result. It maps the Gallos advantage over random vaccination across `γ` and `T`; dark regions are where local information adds little.

### 3. Effect of clustering

![Clustering levels, outbreak curves and Gallos advantage against clustering](figures/fig3_clustering_results.png)

Every node keeps the same degree, and only clustering changes. The medium and low levels both ended up near `C ≈ 0.014`, so this is a high versus low comparison.

### 4. Real networks

![Size, clustering and outbreak curves for the two real networks](figures/fig4_real_validation.png)

Both networks are highly clustered, but Gallos separates clearly from random only on ego-Facebook. Facebook is used as a large real-world topology, not as a disease-contact network.

## Run it yourself

### Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Run all commands from the project root.

### Redraw the figures

The summary results are included, so this needs no simulations or datasets:

```bash
python -m src.cli plot
```

### Repeat the experiments

The real-network experiment needs two datasets, which are not included. Save them under `data/` with exactly these names:

| File | Source |
|---|---|
| `data/sociopatterns_highschool.txt` | [SocioPatterns high school contacts](https://www.sociopatterns.org/datasets/high-school-dynamic-contact-networks/): rows starting `timestamp node_i node_j` |
| `data/facebook_combined.txt` | [SNAP ego-Facebook](https://snap.stanford.edu/data/ego-Facebook.html): decompress `facebook_combined.txt.gz` (4,039 nodes) |

```bash
python -m src.cli heterogeneity --n-jobs -1
python -m src.cli clustering --n-jobs -1
python -m src.cli real --n-jobs -1
python -m src.cli plot
```

`-1` uses all CPU cores; use a smaller number such as `4` if memory is tight. Seeds are deterministic. The complete study contains 801,600 SIR runs.

Add `--quick` to any command for a small smoke test. It **overwrites the files** in `results/`, `figures/` and `tables/`, so use a separate copy of the project and do not report its numbers.

## Method in brief

- **Synthetic networks:** `N = 5000`, mean degree about 8, three realizations. Configuration-model graphs use `γ` from 2.1 to 4.5. Clustering is varied with degree-preserving edge swaps on Holme-Kim graphs.
- **Epidemic:** each infected node infects each susceptible neighbour with probability `T = β / (β + μ)`, starting from 5 infected nodes, with 20 runs per condition.
- **Major outbreak:** at least 10% of the population is infected.
- **Critical coverage `f_c`:** the smallest tested coverage where at most 5% of runs become major outbreaks.
- **Relative advantage:** `A_s = (R_random - R_s) / R_random`, where `R` is the mean final outbreak size.
- **Residual threshold:** `T_c(f) = <k>_f / (<k²>_f - <k>_f)`, measured after vaccinated nodes are removed.

`T_c(f)` assumes a locally tree-like network. For clustered and real networks it is an approximation, and the simulations are the main evidence.

## Project layout

```text
pon_g13_report.pdf   final report
figures/             the four figures (PNG and PDF)
tables/              LaTeX tables
results/summary/     averaged results used for the figures
data/                place downloaded datasets here
src/
  config.py          experiment settings and paths
  networks.py        synthetic graphs and real-data loaders
  vaccination.py     the four vaccination strategies
  sir.py             SIR simulator
  metrics.py         thresholds, outbreak probability, advantage, f_c
  experiments.py     parallel experiment runner
  plotting.py        figures and tables
  cli.py             command-line entry point
  utils.py           seed and folder helpers
```

Raw per-run results go to `results/raw/`. They are not included because one file is larger than GitHub's 100 MB limit.

## Data sources

- R. Mastrandrea, J. Fournet and A. Barrat, "Contact patterns in a high school," *PLoS ONE* 10(9), e0136497, 2015.
- J. McAuley and J. Leskovec, "Learning to discover social circles in ego networks," *NeurIPS*, 2012.

The full reference list is in the [report](pon_g13_report.pdf).
