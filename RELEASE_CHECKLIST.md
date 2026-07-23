# v0.1.0 release checklist

- [ ] `ruff check .` and `ruff format --check .`
- [ ] `mypy src/indicscribe`
- [ ] `pytest --cov=indicscribe` with core coverage at least 85%
- [ ] Synthetic demo and `scripts/validate_run.py`
- [ ] Inspect HTML, summary, provenance, ledger, coordinates, JSONL/XML, ZIP
- [ ] Verify synthetic warning in every demo-facing artifact
- [ ] Build sdist/wheel and install wheel in a clean environment
- [ ] Validate Colab notebook and `bash -n scripts/colab_bootstrap.sh`
- [ ] CI green on Python 3.10–3.12 and platform smoke jobs
- [ ] Dataset/checkpoint experiments labeled not run unless artifacts exist
- [ ] Legal files, font OFL, citations, changelog, security policy reviewed
- [ ] Replace repository/archive placeholders
- [ ] Tag `v0.1.0`, publish artifacts, archive DOI, then update citation metadata

