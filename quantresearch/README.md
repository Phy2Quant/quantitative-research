# quantresearch

A reusable, installable Python library for the four independent quantitative
research projects.

## Current package contents

Implemented:
- `quantresearch.statistics.likelihood`: Gaussian PDF and Gaussian log-likelihood.
- `quantresearch.bayesian.posterior`: discrete posterior calculation from
  prior probabilities and log-likelihoods.

Package namespaces created for future shared components:
- `quantresearch.models`
- `quantresearch.data`
- `quantresearch.evaluation`
- `quantresearch.utils`

These namespaces are currently scaffolding; project-specific functionality
will be added only after its mathematical specification and tests are ready.

## Install for local development

From this repository root:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Run tests:

```bash
pytest
```

## Imports

```python
from quantresearch.statistics.likelihood import (
    gaussian_pdf,
    gaussian_log_likelihood,
)
from quantresearch.bayesian.posterior import (
    posterior_from_log_likelihoods,
)
```

## Use from another local project

If the shared library and a research project are sibling directories:

```bash
python -m pip install -e ../quantresearch
```

The project can then import `quantresearch` normally.

Once published to GitHub, a project can install a tagged version:

```bash
python -m pip install "quantresearch @ git+https://github.com/USERNAME/quantresearch.git@v0.1.0"
```

Replace `USERNAME` with the GitHub account or organisation. Use release tags
or commit hashes in research projects to keep environments reproducible.

## Architecture boundary

This repository contains only reusable library code. The four research
projects remain separate repositories and depend on this package. Generic
mathematics and infrastructure belong here; project-specific experiments,
market definitions, notebooks and conclusions belong in their respective
project repositories.
