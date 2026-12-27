#!/usr/bin/env bash
# Downloads the StatsBomb American Football open data needed by the project
# (event data and low-frequency tracking for the 2021 and 2022 seasons).
set -euo pipefail
BASE="https://raw.githubusercontent.com/statsbomb/amf-open-data/main/data"
mkdir -p data/raw
for season in 2021_2022 2022_2023; do
  curl -L --fail -o "data/raw/events_${season}.csv" "${BASE}/events/tb12_events_dataset_${season}.csv"
  curl -L --fail -o "data/raw/lft_${season}.parquet" "${BASE}/lft/tb12_lft_dataset_${season}.parquet"
done
echo "Data downloaded to data/raw"
