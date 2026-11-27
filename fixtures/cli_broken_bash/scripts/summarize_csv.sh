#!/usr/bin/env bash
# BUGGY script: breaks on spaces in filenames and miscounts files missing trailing newline.
set -e
mkdir -p output
: > output/csv_summary.txt

for f in $(ls inbox/*.csv); do
  lines=$(wc -l < $f)
  echo "$f: $lines" >> output/csv_summary.txt
done
