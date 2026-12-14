# Security Policy

## Reporting a Vulnerability

Please **do not** open public GitHub issues for security vulnerabilities. Report vulnerabilities privately via GitHub Security Advisories or email `support@aldeon.app`.

## Security Design Principles

- **Local-First Network Isolation:** Binds strictly to `127.0.0.1:8010` by default with `StrictOriginMiddleware` and `PrivateNetworkAccessMiddleware` validating allowed origins.
- **Credential & Token Protection:** Social API tokens, OAuth secrets, and Substack session cookies are encrypted at rest in SQLite WAL using OS Keyring or an owner-only `0600` Fernet key, and masked before reaching UI responses.
- **SSRF & ASCII Header Guards:** Outbound HTTP requests enforce SSRF protections, and header-bound credentials undergo strict printable ASCII validation and invisible-character stripping.
- **Secret Hygiene:** Enforced via `.gitignore` deny-lists and `gitleaks` in CI.
