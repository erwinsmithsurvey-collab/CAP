# Contributing to CAP (Clone Any Playstyle)

Thanks for your interest! Issues and pull requests are welcome, in **English or German**.

## Reporting bugs and ideas

- Use the issue templates (Bug report / Feature request).
- For bugs, include your OS, Python version, GPU (if any) and the full error output.
- Please **never upload copyrighted material or personal data** (videos, recordings, screenshots of other people, exported account data). Describe the input instead.

## Development setup

```powershell
git clone https://github.com/erwinsmithsurvey-collab/CAP
cd CAP
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Quick check that everything works:

```powershell
.venv\Scripts\python -m cap selbsttest
```

## Pull requests

1. Fork the repo and create a branch from `main`.
2. Keep changes focused: one topic per PR.
3. Make sure the CI checks pass.
4. Describe *what* changed and *how you tested it* in the PR description.

Code style: plain Python, short functions, comments where the idea is not obvious.
Identifiers and user-facing text are currently German; new code may follow that convention or use English.

## Code of Conduct

By participating you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
