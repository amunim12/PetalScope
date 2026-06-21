# Reproducible environment for PetalScope.
#
# Why Docker: the development host runs Windows Smart App Control in Enforce
# mode, which blocks freshly pip-installed compiled wheels (pandas, matplotlib)
# at import time. A Linux container sidesteps that and pins every version for
# byte-stable outputs.
#
# Build:
#   docker build -t petalscope .
#
# Run (regenerates figures + executed notebooks into your working copy):
#   # PowerShell
#   docker run --rm -v "${PWD}:/app" petalscope
#   # Git Bash (MSYS_NO_PATHCONV stops /app being mangled)
#   MSYS_NO_PATHCONV=1 docker run --rm -v "$(pwd -W):/app" petalscope

FROM python:3.12-slim

WORKDIR /app

# Install dependencies first (cached across code changes).
COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[notebooks]"

# Bring in notebooks and the rest of the project.
COPY . .

# Default: run both pipelines (saving the 8 figures to reports/figures/), then
# regenerate and execute both notebooks end-to-end so their outputs match.
CMD ["sh", "-c", "\
    python -m petalscope.eda && \
    python -m petalscope.classifier && \
    for n in 01_exploratory_data_analysis 02_classification; do \
      jupytext --to notebook --set-kernel python3 notebooks/$n.py && \
      jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=300 notebooks/$n.ipynb; \
    done"]
