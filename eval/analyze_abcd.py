"""What do customers contact support about? Request mix in ABCD
(Chen et al., 2021): 10,042 real human-to-human chats from an online clothing
store's support team, labelled with 55 request types (subflows).

We use it to size the problem Cora addresses: the share of conversations that
are about managing an existing order (status, cancel, change address/items/
payment, return, exchange, refund) - requests that need an action, not an FAQ answer.

    python eval/analyze_abcd.py --abcd path/to/abcd/data/abcd_v1.1.json.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
URL = "https://github.com/asappresearch/abcd/raw/master/data/abcd_v1.1.json.gz"



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--abcd", default=str(ROOT / "training/raw/abcd_v1.1.json.gz"))
    a = ap.parse_args()
    path = Path(a.abcd)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    data = json.load(gzip.open(path))
    convs = [c for split in data.values() for c in split]
    flows = Counter(c["scenario"]["flow"] for c in convs)
    subflows = Counter((c["scenario"]["flow"], c["scenario"]["subflow"]) for c in convs)
    turns = [len(c["original"]) for c in convs]
    order_flows = {"order_issue", "shipping_issue", "purchase_dispute", "product_defect", "manage_account",
                   "subscription_inquiry"}
    actionable = sum(v for (f, _), v in subflows.items() if f in order_flows)
    out = {
        "conversations": len(convs),
        "request_types": len(subflows),
        "avg_turns": round(sum(turns) / len(turns), 1),
        "by_flow": dict(flows.most_common()),
        "top_subflows": {f"{f}/{s}": v for (f, s), v in subflows.most_common(20)},
        "share_needing_account_or_order_action": round(actionable / len(convs), 4),
        "order_related_flows": sorted(order_flows),
    }
    res = ROOT / "eval/results"
    res.mkdir(parents=True, exist_ok=True)
    (res / "abcd_request_mix.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
