# Contributing to PostHub Services

1. **Branching:** Branch from `develop`. Never push directly to `main`.
2. **Conventional Commits:** Prefix commits with `feat(posts-services):`, `fix(posts-services):`, `chore(posts-services):`, etc.
3. **Security Gate:** Never commit `.env`, API tokens, Fernet keys, SQLite databases, or media fixtures. Run `gitleaks detect --redact` before pushing.
4. **Quality Gates:** Ensure `ruff check .`, `mypy app`, and `pytest -m "not gpu"` pass before opening a PR.
5. **License:** Contributions are licensed under the Apache License, Version 2.0.
