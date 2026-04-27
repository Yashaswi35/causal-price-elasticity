# Causal Price Elasticity with LLM Explanation Layer

**Stack:** Python · EconML · CausalForestDML · LangChain · Ollama · Pandas · Scikit-learn

---

## Problem

Standard regression tells you correlation — price goes up, sales go down. It cannot separate the true causal effect of price from confounders like seasonality, local promotions, or competitor behavior. This project applies doubly-robust causal ML to estimate the true price elasticity, then wraps an LLM layer that translates model output into plain-English pricing recommendations.

> **The business question:** Which stores and departments are genuinely price-sensitive, and by how much — after controlling for everything else?

---

## Dataset

Walmart Sales Forecasting dataset (Kaggle) — weekly sales data across 45 stores and 81 departments with holiday flags, temperature, fuel price, CPI, and unemployment indicators.

Source: [Kaggle — Walmart Store Sales Forecasting](https://www.kaggle.com/c/walmart-recruiting-store-sales-forecasting)

---

## Why Causal ML over Standard Regression

Standard regression estimates correlation. In a retail setting:

- A store discounts prices in December AND sales spike in December
- Regression attributes the sales spike to the price discount
- The real cause is the holiday season

CausalForestDML uses a doubly-robust estimator that controls for confounders using two nuisance models:

1. **Outcome model** — predicts sales from all confounders (seasonality, promotions, store size)
2. **Treatment propensity model** — predicts price changes from all confounders

The residual — sales variation unexplained by confounders, regressed on price variation unexplained by confounders — isolates the true causal price effect.

---

## Methodology

### Treatment, Outcome, and Confounders

- **Treatment:** price (weekly sales price index or markdown indicator)
- **Outcome:** weekly sales units
- **Confounders:** week of year, store size, IsHoliday flag, temperature, fuel price, CPI, unemployment, department

### CausalForestDML

EconML's `CausalForestDML` implements the Double ML framework:

```python
from econml.dml import CausalForestDML

est = CausalForestDML(
    model_y=GradientBoostingRegressor(),
    model_t=GradientBoostingRegressor(),
    n_estimators=200,
    random_state=42
)
est.fit(Y, T, X=X, W=W)
```

Where:
- `Y` = weekly sales (outcome)
- `T` = price treatment
- `X` = heterogeneity features (store, department, region)
- `W` = confounders (seasonality, promotions, holidays)

### Heterogeneous Treatment Effects

The model outputs a **separate elasticity estimate per store-department combination** — not a single average effect. This reveals which stores are price-sensitive and which are not, enabling targeted pricing decisions.

---

## Results

| Metric | Value |
|---|---|
| Effect variation across clusters | 3x |
| Stores analyzed | 45 |
| Departments analyzed | 81 |
| Time-to-insight (LLM memo) | < 9 seconds |

**Key finding:** Price elasticity varies 3x between store clusters — invisible to standard regression and directly actionable for pricing teams.

---

## LLM Explanation Layer

The top 5 most price-elastic store-department combinations are passed to a LangChain + Ollama pipeline that auto-generates a plain-English pricing memo:

```python
from langchain.chains import LLMChain
from langchain_community.llms import Ollama

llm = Ollama(model="llama3.2")
chain = LLMChain(llm=llm, prompt=pricing_prompt)
memo = chain.run(elasticity_results=top_5_elastic)
```

**Why this matters:** The output bridges statistical rigor with business-readable recommendations. A pricing analyst gets a structured memo in under 9 seconds instead of manually interpreting model coefficients.

---

## Pipeline Overview

```
Step 1  ── Load and explore Walmart sales dataset
Step 2  ── Feature engineering (seasonality encoding, promotion flags, store features)
Step 3  ── Confounder analysis — what drives price changes beyond actual elasticity?
Step 4  ── Fit CausalForestDML — estimate heterogeneous treatment effects
Step 5  ── Extract elasticity by store and department with uncertainty intervals
Step 6  ── Visualize elasticity variation across store clusters
Step 7  ── Identify top 5 most price-elastic store-department combinations
Step 8  ── LangChain + Ollama pipeline — generate plain-English pricing memos
Step 9  ── Validate results against naive regression baseline
```

---

## Key Design Decisions

**Why doubly-robust estimation?**
A doubly-robust estimator is consistent if either the outcome model OR the treatment propensity model is correctly specified. It provides a safety net — you don't need to perfectly model both sides of the causal relationship.

**Why CausalForestDML over standard Double ML?**
Standard DML estimates a single average treatment effect. CausalForestDML estimates heterogeneous effects — a different elasticity per subgroup. For pricing, knowing the average elasticity is far less useful than knowing which specific stores and departments are price-sensitive.

**Why Ollama over OpenAI API?**
Running Llama 3.2 locally via Ollama means no API costs, no data privacy concerns sending sales data to a third party, and no latency from external API calls. The entire pipeline runs locally.

**Why LangChain for the memo layer?**
LangChain's prompt template and chain abstraction makes it easy to structure the model output as a proper business memo with consistent formatting — action items, magnitude of effect, recommended price change — rather than raw model output.

---

## Pharma Background Connection

This project directly extends my causal inference work from pharma analytics:

- In pharma: isolating the effect of field force visits on biomarker testing uptake, controlling for SDoH confounders
- In retail: isolating the effect of price on sales, controlling for seasonality and promotional confounders

The methodology is identical — doubly-robust estimation to separate signal from noise in observational data. The domain changes, the statistical approach doesn't.

---

## Files

```
causal_price_elasticity.ipynb    main notebook
README.md                        this file
```

---

## How to Run

```bash
# Install dependencies
pip install econml langchain langchain-community pandas scikit-learn matplotlib seaborn

# Install and run Ollama
# Download from https://ollama.com
ollama pull llama3.2

# Download Walmart dataset from Kaggle
# Place train.csv in the working directory

# Run the notebook
jupyter notebook causal_price_elasticity.ipynb
```
