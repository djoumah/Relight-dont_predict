"""Print the LaTeX rows of Tables II to V of the article from the experiment outputs (energy at 0.7 W).
Usage: python3 -I make_tables.py <out dir with final.json, extra.json, demand.json, revision.json>"""
import sys, json
D = sys.argv[1]
fin = json.load(open(f"{D}/final.json")); ex = json.load(open(f"{D}/extra.json"))
dem = json.load(open(f"{D}/demand.json")); rev = json.load(open(f"{D}/revision.json"))
W = 0.7 / 5.0
NAMES = ["Grand Arcade", "Park Street", "Queen Anne's Terrace", "Grafton East"]
M = {m["carpark"]: m for m in fin["main"]}


def kwh(x):
    return f"{x * W:,.1f}"


def g(x):
    if x >= 0.999995:
        return "100\\%"
    if x <= 0.0:
        return "0\\%"
    return f"{100 * x:.2f}\\%"


print("% ---- Table II (main)")
rows = [("Traditional (all lit)", "TR"), ("Minimalist~\\cite{bounceur2025c}", "MN"),
        ("Fixed threshold 50\\%, balanced~\\cite{bounceur2025a}", "FT"),
        ("Fixed threshold 50\\%, level after level~\\cite{bounceur2025b}", "FTS"),
        ("Threshold 49\\%, level after level~\\cite{mahni2026}", "T49"), ("All off", "all_off"),
        ("Batched predictive threshold (PAT)", "PAT")]
for lab, key in rows:
    print(lab + " & " + " & ".join(f"{kwh(M[n][key]['kwh_year'])} & {g(M[n][key]['G'])}" for n in NAMES) + " \\\\")
print("\\midrule")
print("Constant reserve ($K$ spaces) & " + " & ".join(f"{kwh(M[n]['constant']['kwh_year'])} \\,($K$={M[n]['constant']['k']}) & {g(M[n]['constant']['G'])}" for n in NAMES) + " \\\\")
print("\\textbf{Reserve on the last three counts} & " + " & ".join(f"\\textbf{{{kwh(M[n]['last3']['kwh_year'])}}} & {g(M[n]['last3']['G'])}" for n in NAMES) + " \\\\")
print("Reserve on a ridge forecast & " + " & ".join(f"{kwh(M[n]['ridge']['kwh_year'])} & {g(M[n]['ridge']['G'])}" for n in NAMES) + " \\\\")
print("Reserve on an LSTM forecast & " + f"{kwh(M['Grand Arcade']['lstm']['kwh_year'])} & {g(M['Grand Arcade']['lstm']['G'])}" + " & & & & & & \\\\")
print("Event-driven, one indicator per trip & " + " & ".join(f"{kwh(M[n]['ED']['kwh_year'])} & {g(M[n]['ED']['G'])}" for n in NAMES) + " \\\\")

print("\n% ---- Table III (sign)")
sp = {n: ex[n]["spread_sign_constant"] for n in NAMES}
print("Lit spaces $K$ & " + " & ".join(str(sp[n]["k"]) for n in NAMES) + " \\\\")
print("kWh/year & " + " & ".join(kwh(sp[n]["kwh_year"]) for n in NAMES) + " \\\\")
print("$G$ & " + " & ".join(g(sp[n]["G"]) for n in NAMES) + " \\\\")
print("% one active level")
print("Lit spaces $K$ & " + " & ".join(str(M[n]["constant"]["k"]) for n in NAMES) + " \\\\")
print("kWh/year & " + " & ".join(kwh(M[n]["constant"]["kwh_year"]) for n in NAMES) + " \\\\")
print("$G$ & " + " & ".join(g(M[n]["constant"]["G"]) for n in NAMES) + " \\\\")

print("\n% ---- Table IV (demand): G constant / G last three counts; dagger = demand above capacity")
DM = {r["carpark"]: r for r in dem}
for i, f in enumerate([0.6, 0.8, 1.0, 1.2, 1.4]):
    cells = []
    for n in NAMES:
        r = DM[n]["rows"][i]; assert abs(r["factor"] - f) < 1e-9
        dag = "$^\\dagger$" if r["minutes_full"] > 0 else ""
        cells.append(f"{100 * r['constant']['G']:.2f} / {100 * r['last3']['G']:.2f}{dag}")
    print(f"Demand $\\times${f:.1f} & " + " & ".join(cells) + " \\\\")
print("% peaks: " + "; ".join(f"{n}: " + ", ".join(f"x{r['factor']} {r['peak']}/{DM[n]['capacity']} ({r['minutes_full']} min)" for r in DM[n]["rows"]) for n in NAMES))

print("\n% ---- Table V (sign constants at Grand Arcade)")
S = next(r for r in rev if r["task"] == "sens" and r["carpark"] == "Grand Arcade")
for row in S["rows"]:
    c, l = row["constant"], row["last3"]
    lab = f"{int(100 * row['frac'])}\\% & {row['hold'] / 60:g}~min"
    feas_c = c["k"] < 60
    cc = f"{c['k']} & {kwh(c['kwh_year'])} & {g(c['G'])}" if feas_c else "\\multicolumn{3}{c}{no $K \\leq 60$ reaches 99\\%}"
    ll = f"{kwh(l['kwh_year'])} & {g(l['G'])}" if l else "\\multicolumn{2}{c}{none reaches 99\\%}"
    print(f"{lab} & {cc} & {ll} \\\\")
