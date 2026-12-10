#!/usr/bin/env bash
set -euo pipefail
./.venv/bin/python baseline.py
./.venv/bin/python optimized.py
./.venv/bin/python report.py
