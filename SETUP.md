# Pushing this to GitHub

## 1. Verify nothing private is staged

```bash
git init
git add -A
git status --short          # review EVERY file listed
git ls-files | grep -i env  # must show ONLY .env.example
```

If a `.env` ever appears, stop and run `git rm --cached .env`.

## 2. First commit

```bash
git commit -m "feat: PreFlight v1.0.0 - pre-modeling data audit for tabular ML"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/preflight.git
git push -u origin main
```

## 3. Replace placeholders

Search for `YOUR_USERNAME` in `README.md` and `pyproject.toml` and replace with
your GitHub handle.

## 4. Local development

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
ruff check src tests
```

## 5. Using the optional AI layer

```bash
cp .env.example .env               # .env is git-ignored
# edit .env and add your real key
pip install 'preflight-ml[ai]'
preflight examples/churn_demo.csv --target churned --ai
```

## If you ever leak a key

Revoke it at the provider console **immediately**. Rewriting git history does
not un-leak a key that has already been pushed.
