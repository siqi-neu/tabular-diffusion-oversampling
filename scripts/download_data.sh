#!/usr/bin/env bash
# Fetch the three public UCI datasets used in this project.
# Sources: UCI Machine Learning Repository (https://archive.ics.uci.edu/ml/index.php)
set -euo pipefail
cd "$(dirname "$0")/../data/raw"

echo "[1/3] Bank Marketing (45,211 x 16, 11.7% positive)"
curl -sSL -o bank.zip "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank.zip"
unzip -o -q bank.zip bank-full.csv && rm -f bank.zip

echo "[2/3] Adult (32,561 x 14, 24.1% positive)"
curl -sSL -o adult.data "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"

echo "[3/3] Default of Credit Card Clients (30,000 x 23, 22.1% positive)"
curl -sSL -o ccdefault.xls \
  "https://archive.ics.uci.edu/ml/machine-learning-databases/00350/default%20of%20credit%20card%20clients.xls"

echo "done:"; ls -lh
