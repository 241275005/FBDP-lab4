#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PROFILE="${1:-data/customer_profile.csv}"
FINANCE="${2:-data/customer_finance.csv}"
command -v spark-submit >/dev/null || { echo 'Please configure SPARK_HOME and PATH first' >&2; exit 1; }
mkdir -p output
spark-submit --master 'local[2]' --driver-memory "${SPARK_DRIVER_MEMORY:-1500m}" \
  src/lab4.py --profile "$PROFILE" --finance "$FINANCE" --output output "${@:3}"
