#!/usr/bin/env python3
"""
Compare real vs ideal simulation results from accel-sim CSV files.

Usage:
  python3 compare_results.py                          # compare all matched pairs
  python3 compare_results.py --suite ispass           # only ispass suite
  python3 compare_results.py --metric gpu_ipc         # only specific metric(s)
  python3 compare_results.py --metrics gpu_ipc l1_tlb_hit_rate
  python3 compare_results.py --output comparison.csv  # save to CSV
  python3 compare_results.py --list-metrics           # list available metrics
"""

import os
import re
import sys
import argparse
from collections import defaultdict


RESULTS_DIR = os.path.dirname(os.path.abspath(__file__))

# Clean metric name from regex pattern in CSV section header
def clean_metric_name(raw):
    # Extract the stat name before \s* or = patterns
    m = re.match(r'\\s\+(.+?)\\s', raw)
    if m:
        raw = m.group(1)
    raw = re.sub(r'\\s.*', '', raw)
    raw = re.sub(r'\s*=\s*.*', '', raw)
    raw = raw.strip().rstrip('\\').strip()
    return raw


def parse_csv(filepath):
    """
    Parse an accel-sim CSV file.
    Returns: dict[metric_name -> dict[app_name -> value]]
    """
    sections = defaultdict(dict)
    current_metric = None

    with open(filepath, 'r') as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].rstrip('\n').rstrip(',')

        # Section separator
        if line.startswith('---'):
            i += 1
            # Next line is the metric name/pattern
            if i < len(lines):
                raw_metric = lines[i].rstrip('\n').rstrip(',').strip()
                current_metric = clean_metric_name(raw_metric)
                i += 1
                # Skip "APPS,..." header line
                if i < len(lines) and lines[i].startswith('APPS'):
                    i += 1
            continue

        # Data row
        if current_metric and line and not line.startswith('APPS'):
            parts = line.split(',', 1)
            if len(parts) == 2:
                app, val = parts[0].strip(), parts[1].strip()
                if app and val:
                    try:
                        sections[current_metric][app] = float(val)
                    except ValueError:
                        sections[current_metric][app] = val
        i += 1

    return dict(sections)


def find_pairs():
    """Find matching real/ideal file pairs in RESULTS_DIR."""
    files = os.listdir(RESULTS_DIR)
    real_files = {}
    ideal_files = {}

    for f in files:
        if not f.endswith('.csv'):
            continue
        m = re.match(r'at_(real|ideal)_(.+)\.csv$', f)
        if m:
            kind, key = m.group(1), m.group(2)
            if kind == 'real':
                real_files[key] = f
            else:
                ideal_files[key] = f

    pairs = []
    for key in sorted(real_files):
        if key in ideal_files:
            pairs.append((key, real_files[key], ideal_files[key]))

    return pairs


def compare_pair(key, real_file, ideal_file, metrics_filter=None):
    """Compare a real/ideal pair and return comparison rows."""
    real_data = parse_csv(os.path.join(RESULTS_DIR, real_file))
    ideal_data = parse_csv(os.path.join(RESULTS_DIR, ideal_file))

    all_metrics = sorted(set(real_data.keys()) | set(ideal_data.keys()))
    if metrics_filter:
        all_metrics = [m for m in all_metrics if any(f.lower() in m.lower() for f in metrics_filter)]

    rows = []
    for metric in all_metrics:
        real_apps = real_data.get(metric, {})
        ideal_apps = ideal_data.get(metric, {})
        all_apps = sorted(set(real_apps.keys()) | set(ideal_apps.keys()))

        for app in all_apps:
            real_val = real_apps.get(app, None)
            ideal_val = ideal_apps.get(app, None)

            ratio = None
            if isinstance(real_val, float) and isinstance(ideal_val, float) and real_val != 0:
                ratio = ideal_val / real_val

            rows.append({
                'suite': key,
                'app': app,
                'metric': metric,
                'real': real_val,
                'ideal': ideal_val,
                'ideal/real': ratio,
            })

    return rows


def print_table(rows, metrics_filter=None):
    """Pretty-print comparison table grouped by metric."""
    # Group by metric
    by_metric = defaultdict(list)
    for row in rows:
        by_metric[row['metric']].append(row)

    for metric, mrows in sorted(by_metric.items()):
        print(f"\n{'='*80}")
        print(f"  METRIC: {metric}")
        print(f"{'='*80}")
        print(f"  {'Suite':<20} {'App':<55} {'Real':>14} {'Ideal':>14} {'Ideal/Real':>12}")
        print(f"  {'-'*20} {'-'*55} {'-'*14} {'-'*14} {'-'*12}")

        for row in mrows:
            app_short = row['app']
            # Shorten app name for display
            app_short = re.sub(r'--all_kernels$|--final_kernel$', '', app_short)
            if len(app_short) > 54:
                app_short = '...' + app_short[-51:]

            real_s  = f"{row['real']:.4g}"  if isinstance(row['real'],  float) else (row['real']  or 'N/A')
            ideal_s = f"{row['ideal']:.4g}" if isinstance(row['ideal'], float) else (row['ideal'] or 'N/A')
            ratio_s = f"{row['ideal/real']:.4f}" if row['ideal/real'] is not None else 'N/A'

            print(f"  {row['suite']:<20} {app_short:<55} {real_s:>14} {ideal_s:>14} {ratio_s:>12}")


def save_csv(rows, output_path):
    import csv
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['suite', 'metric', 'app', 'real', 'ideal', 'ideal/real'])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Compare real vs ideal accel-sim results')
    parser.add_argument('--suite', help='Filter by suite name (e.g. ispass, rodinia, 3_1)')
    parser.add_argument('--metric', help='Filter by single metric name (substring match)')
    parser.add_argument('--metrics', nargs='+', help='Filter by multiple metric names')
    parser.add_argument('--output', '-o', help='Save comparison to CSV file')
    parser.add_argument('--list-metrics', action='store_true', help='List all available metrics and exit')
    args = parser.parse_args()

    pairs = find_pairs()
    if not pairs:
        print("No matching real/ideal pairs found in:", RESULTS_DIR)
        sys.exit(1)

    # Filter by suite
    if args.suite:
        pairs = [(k, r, i) for k, r, i in pairs if args.suite.lower() in k.lower()]
        if not pairs:
            print(f"No pairs found for suite: {args.suite}")
            sys.exit(1)

    print(f"Found {len(pairs)} real/ideal pair(s):")
    for key, real_f, ideal_f in pairs:
        print(f"  [{key}]  {real_f}  vs  {ideal_f}")

    # List metrics mode
    if args.list_metrics:
        all_metrics = set()
        for key, real_f, _ in pairs:
            data = parse_csv(os.path.join(RESULTS_DIR, real_f))
            all_metrics.update(data.keys())
        print("\nAvailable metrics:")
        for m in sorted(all_metrics):
            print(f"  {m}")
        return

    # Build metrics filter
    metrics_filter = None
    if args.metric:
        metrics_filter = [args.metric]
    elif args.metrics:
        metrics_filter = args.metrics

    # Collect all rows
    all_rows = []
    for key, real_f, ideal_f in pairs:
        rows = compare_pair(key, real_f, ideal_f, metrics_filter)
        all_rows.extend(rows)

    if not all_rows:
        print("No data found for given filters.")
        sys.exit(1)

    if args.output:
        save_csv(all_rows, args.output)
    else:
        print_table(all_rows, metrics_filter)


if __name__ == '__main__':
    main()
