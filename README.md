# Mechanistic interpretability (GPT-2)

Minimal repo to run mechanistic interpretability experiments on GPT-2 Small using [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens). Laptop-friendly (~80M params).

## Setup

Use PyPI only (ignore corporate Artifactory):

```bash
cd mech_interp
python -m venv .venv
source .venv/bin/activate   # or: .venv\Scripts\activate on Windows
pip install --index-url https://pypi.org/simple/ -r requirements.txt
```

If pip still uses another index for build deps, run: `pip config set global.index-url https://pypi.org/simple/` (or set `PIP_INDEX_URL=https://pypi.org/simple/`). Python 3.9+ recommended.

## Scripts

- **`run_forward.py`** — Load GPT-2 Small, run a forward pass with cache, print top logits and cache keys.
- **`run_logit_attribution.py`** — Simple logit attribution: which layers/heads contribute most to the top predicted token.

## Run

```bash
python run_forward.py
python run_logit_attribution.py
```

## References

- TransformerLens: https://github.com/TransformerLensOrg/TransformerLens
- Golgoon et al., "Mechanistic interpretability of LLMs with applications to the financial services industry" (ICAIF 2024), arXiv:2407.11215
