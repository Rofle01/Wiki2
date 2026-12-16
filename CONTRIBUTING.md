# Contributing to Wiki2

Thanks for considering a contribution to **Wiki2**!

## Local Setup

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0"
pip install -r requirements.txt
pip install ruff
```

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install ruff
```

> If you only want lightweight inference/benchmarking without PyTorch training dependencies, install via `pip install -e ".[eval]"`.

## Verification Checklist (Required Before PR)

1. **Static site & manifest integrity:**
   ```bash
   python scripts/validate_site.py
   ```
2. **Python unit tests & Node.js ↔ Python runtime parity tests:**
   ```bash
   pytest -q
   ```
3. **Linting:**
   ```bash
   ruff check engines scripts tests
   ```
4. **Local web preview smoke test:**
   ```bash
   python scripts/serve_local.py
   ```

## Adding a New Event Solver

Wiki2 uses a single-source-of-truth manifest (`web/shared/events.js`) and equal-depth event pages (`web/events/<slug>/index.html`). Existing event folders are strictly isolated—do not modify unrelated solvers when adding a new one.

See [AGENTS.md](AGENTS.md) for the complete Solver DOM Contract and 6-step new-event checklist.

## Asset & Licensing Policy

Only submit **original code, documentation, models, or cleanly licensed assets**. Do not add third-party copyrighted assets without explicit permission. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for current licensing scope.
