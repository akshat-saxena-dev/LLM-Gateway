import yaml

mine = {}
for line in open("my_labels.txt"):
    parts = line.split()
    if len(parts) >= 2:
        mine[parts[0]] = (parts[1].rstrip("?"), parts[1].endswith("?"))

data = yaml.safe_load(open("evals/datasets/routing_heldout.yaml"))
cases = data["cases"] if isinstance(data, dict) and "cases" in data else data

agree = 0
diffs = []
for c in cases:
    cid = c["id"]
    if cid not in mine:
        print("missing label for", cid)
        continue
    label, unsure = mine[cid]
    if label == c["expected_tier"]:
        agree += 1
    else:
        diffs.append((cid, label, unsure, c["expected_tier"], c["prompt"]))

print(f"agree {agree} / {len(cases)}")
for cid, label, unsure, agent, prompt in diffs:
    print(f"{cid}: mine={label}{'?' if unsure else ''} agent={agent}")
    print(f"    {prompt[:120]}")