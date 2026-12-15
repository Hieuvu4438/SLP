#!/usr/bin/env bash
# Compatibility forwarder; canonical launcher is ../v4_exhaustive_search/run_exhaustive.sh.
exec bash "$(cd "$(dirname "$0")/.." && pwd)/v4_exhaustive_search/run_exhaustive.sh" "$@"
