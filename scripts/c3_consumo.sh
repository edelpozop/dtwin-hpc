#!/usr/bin/env bash
# =============================================================================
# c3_consumo.sh – Ledger of compute hours and cost on the C3
# =============================================================================
# Reads every job of the user since the project started (sacct) and writes:
#   $C3_LEDGER_DIR/consumo.csv   one row per job (raw data; default logs/c3)
#   $C3_LEDGER_DIR/consumo.md    readable table + totals + official my_account output
# Cost = billing-hours x rate. On the C3, billing = allocated cores (with
# --exclusive, the 128 cores of the node), and the rate of the account type
# UC3M_A0 is 0.005 EUR per core-hour (https://www.c3.uc3m.es/cai/, 2026-11-30); set
# RATE for another centre. my_account is specific to this centre (ignored if missing).
# Running jobs are included with the time elapsed so far.
#   ./scripts/c3_consumo.sh
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .c3.env ] && . ./.c3.env
: "${C3_HOST:?set C3_HOST=user@login-node (or put it in .c3.env)}"
SINCE=${SINCE:-2026-11-30}
RATE=${RATE:-0.005}           # EUR per core-hour (UC3M_A0)
OUT=${C3_LEDGER_DIR:-logs/c3}; mkdir -p "$OUT"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
filter() { grep -v "post-quantum\|store now\|pq.html" || true; }

RAW=$($SSH "$C3_HOST" "sacct -u \$USER -S $SINCE -X -n -P \
    -o JobID,JobName,Partition,State,Start,End,ElapsedRaw,NNodes,AllocCPUS,AllocTRES,NodeList" 2>&1 | filter)
OFFICIAL=$($SSH "$C3_HOST" "my_account -u \$USER -s ${SINCE}T00:00:00 -e \$(date +%Y-%m-%dT%H:%M:%S)" 2>&1 | filter)

python3 - "$RATE" "$OUT" "$SINCE" <<'EOF' "$RAW" "$OFFICIAL"
import csv, datetime, re, sys
rate, out, since = float(sys.argv[1]), sys.argv[2], sys.argv[3]
raw, official = sys.argv[4], sys.argv[5]
rows = []
for ln in raw.strip().splitlines():
    f = ln.split("|")
    if len(f) < 11:
        continue
    jid, name, part, state, start, end, el, nn, cpus, tres, nodes = f[:11]
    el, nn, cpus = int(el or 0), int(nn or 0), int(cpus or 0)
    m = re.search(r"billing=(\d+)", tres)
    billing = int(m.group(1)) if m else cpus
    core_h = cpus * el / 3600
    bill_h = billing * el / 3600
    node_h = nn * el / 3600
    rows.append(dict(job=jid, name=name, partition=part, state=state.split()[0], start=start,
                     end=end, seconds=el, nodes=nn, cores=cpus, billing=billing,
                     core_hours=round(core_h, 4), node_hours=round(node_h, 4),
                     billed_hours=round(bill_h, 4), cost_eur=round(bill_h * rate, 4),
                     node_list=nodes))
with open(f"{out}/consumo.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["job"])
    w.writeheader()
    w.writerows(rows)
tot = {k: sum(r[k] for r in rows) for k in ("core_hours", "node_hours", "billed_hours", "cost_eur")}
now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
md = ["# Compute time used on the cluster", "",
      f"Updated: {now}. Jobs of the user since {since} (`sacct`).",
      f"Rate: **{rate} EUR per billed core-hour**. The billed unit (`billing`) is the number of",
      "allocated cores: with `--exclusive` all the cores of the node are billed.",
      "Running jobs count with the time elapsed so far.", "",
      "## Totals", "",
      "| Core-hours | Node-hours | Billed hours | Estimated cost |",
      "|---|---|---|---|",
      f"| {tot['core_hours']:.2f} | {tot['node_hours']:.3f} | {tot['billed_hours']:.2f} | "
      f"**{tot['cost_eur']:.2f} EUR** |", "",
      "## Per job", "",
      "| Job | Name | State | Start | Duration | Nodes | Cores | Billed h | Cost (EUR) |",
      "|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    d = str(datetime.timedelta(seconds=r["seconds"]))
    md.append(f"| {r['job']} | {r['name']} | {r['state']} | {r['start'].replace('T', ' ')} | {d} | "
              f"{r['nodes']} | {r['cores']} | {r['billed_hours']:.2f} | {r['cost_eur']:.3f} |")
md += ["", "## Official accounting (`my_account`)", "",
       "Slurm updates these reports every hour, so they may lag behind the table above.",
       "", "```", official.strip(), "```", ""]
open(f"{out}/consumo.md", "w").write("\n".join(md))
print(f"{len(rows)} jobs | {tot['core_hours']:.2f} core-h | {tot['node_hours']:.3f} node-h | "
      f"{tot['billed_hours']:.2f} billed h | {tot['cost_eur']:.2f} EUR")
EOF
