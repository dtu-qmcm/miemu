Minimum Implementation of Elementary Metabolite Unit Algorithm
==============================
# How to run the analysis

To run the analysis, run the command `make analysis` from the project root. This
will install a fresh virtual environment if one doesn't exist already, activate
it and install python dependencies and cmdstan, then run the analysis with the
following commands:

- `python miemu/prepare_data.py`
- `python miemu/sample.py`
- `jupyter execute miemu/investigate.ipynb`

# How to run tests

Run this command from the project root:

```
python -m pytest
```
