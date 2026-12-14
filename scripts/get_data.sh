#!/usr/bin/env bash
# Download the UCI HAR dataset (~60 MB) into data/.
set -euo pipefail
mkdir -p data && cd data
curl -L -o har.zip "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
unzip -o -q har.zip && unzip -o -q "UCI HAR Dataset.zip" && rm -f har.zip "UCI HAR Dataset.zip"
