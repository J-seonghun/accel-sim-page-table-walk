import csv
import sys
from collections import defaultdict

def parse_csv(filepath):
    data = defaultdict(dict)
    with open(filepath, 'r') as f:
        lines = f.readlines()
        
    current_stat = None
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith('----'):
            if i + 1 < len(lines):
                current_stat = lines[i+1].strip()
                # Skip 'APPS,RTX3070-SASS' line
                i += 3
                continue
        
        if current_stat and line:
            parts = line.split(',')
            if len(parts) >= 2:
                app = parts[0]
                val = parts[1]
                # Filter out pure setup lines like "Accel-Sim-build"
                if "build" not in current_stat and "commit" not in val:
                    try:
                        data[current_stat][app] = float(val)
                    except ValueError:
                        data[current_stat][app] = val
        i += 1
    return data

ideal = parse_csv(sys.argv[1])
real = parse_csv(sys.argv[2])

stats = sorted(list(set(ideal.keys()) | set(real.keys())))
apps = set()
for s in stats:
    apps.update(ideal.get(s, {}).keys())
apps = sorted(list(apps))

print(f"{'Stat':<60} {'App':<30} {'Ideal':<15} {'Real':<15} {'Diff':<15} {'%Diff':<10}")
print("-" * 150)

for s in stats:
    if "commit" in s or "build" in s or "APPS" in s:
        continue
    for app in apps:
        val_i = ideal.get(s, {}).get(app, None)
        val_r = real.get(s, {}).get(app, None)
        
        if val_i is not None and val_r is not None and val_i != val_r:
            if isinstance(val_i, float) and isinstance(val_r, float):
                diff = val_r - val_i
                pct_diff = (diff / val_i * 100) if val_i != 0 else 0
                if diff != 0:
                    app_short = app.split('/')[0] if '/' in app else app
                    stat_short = s.replace('\\s*=\\s*(.*),', '').replace('\\s*=\\s*(.*)%,', '').strip()
                    if stat_short.endswith(','): stat_short = stat_short[:-1]
                    print(f"{stat_short:<60} {app_short:<30} {val_i:<15.2f} {val_r:<15.2f} {diff:<15.2f} {pct_diff:<10.2f}%")
