# Contributing

This repository supports a reproducible research benchmark for the TokenOps paper. Bug reports, reproduction issues, and documentation improvements are welcome through GitHub Issues.

To verify the artifact locally:

```bash
pip install -r requirements.txt
pytest -q
make reproduce
python scripts/verify_outputs.py
```

Please do not submit changes that alter published benchmark results without updating the corresponding configuration, tests, generated artifacts, and manuscript tables.
