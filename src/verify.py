"""独立核对六个统计输出及测试集预测结果，不替代 Spark 实验实现。"""
import argparse
import csv
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
import json


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    result = {r["CUST_ID"]: r for r in rows}
    assert len(result) == len(rows), "duplicate customer id"
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--finance", required=True)
    ap.add_argument("--output", default="output")
    a = ap.parse_args()
    p, f = read_csv(a.profile), read_csv(a.finance)
    assert p.keys() == f.keys()
    out = Path(a.output)
    org = defaultdict(lambda: [0, Decimal(0), Decimal(0), 0, 0])
    ids = defaultdict(list)
    bands = defaultdict(lambda: [0, 0, Decimal(0), Decimal(0)])
    expected = {}
    for cid, profile in p.items():
        fin = f[cid]
        pr, fi = list(profile.values()), list(fin.values())
        expected[cid] = pr + fi[1:]
        o = org[profile["OPEN_ORG_NUM"]]
        aum, debt = Decimal(fin["CUST_AUM"]), Decimal(fin["CUST_DEBT_AMT"])
        bad, product = int(profile["bad_good"]), int(profile["CUST_PRODUCT_CNT"])
        o[0] += 1
        o[1] += aum
        o[2] += debt
        o[3] += bad
        o[4] += int(int(fin["DR_CNT"]) + int(fin["CR_CNT"]) >= 1 and product >= 2)
        ids[profile["IDF_TYP_CD"]].append((aum, cid))
        name = "0-1" if product <= 1 else "2-3" if product <= 3 else "4-5" if product <= 5 else "6-8" if product <= 8 else "9-16"
        b = bands[name]
        b[0] += 1
        b[1] += bad
        b[2] += aum
        opened = int(profile["CUST_ACCOUNT_OPEN_CNT"])
        b[3] += Decimal(profile["CUST_ACCOUNT_LOST_CNT"])/opened if opened else 0

    def lines(name):
        return (out/name).read_text(encoding="utf-8").splitlines()

    merged = {}
    for line in lines("result1_1"):
        row = line.split("\t")
        assert len(row) == 21 and row[0] not in merged
        merged[row[0]] = row
    assert merged == expected
    print("PASS result1_1", len(merged))
    del merged, expected
    rows = lines("result1_2")
    assert len(rows) == len(org)
    for line in rows:
        key, text = line.split("\t")
        n, aum, debt, bad = text.split(",")
        assert [int(n), Decimal(aum), Decimal(debt), int(bad)] == org[key][:4]
    assert len({r.split("\t")[0] for r in rows}) == len(org)
    print("PASS result1_2", len(rows))
    expected_keys = sorted(org, key=lambda k: (-org[k][4]/org[k][0], k))
    rows = [r.split("\t") for r in lines("result1_3")]
    assert [r[0] for r in rows] == expected_keys
    for key,n,total,rate in rows:
        o = org[key]
        assert (int(n), int(total)) == (o[4], o[0])
        assert abs(float(rate.rstrip("%")) - 100*o[4]/o[0]) <= 0.000051
    print("PASS result1_3",len(rows))
    keys = sorted((k for k in org if org[k][0]>=100), key=lambda k:(-org[k][1]/org[k][0],k))[:10]
    rows = [r.split("\t") for r in lines("result2_1")]
    assert [r[0] for r in rows] == keys
    for k,n,avg in rows:
        assert int(n)==org[k][0] and abs(Decimal(avg)-org[k][1]/org[k][0])<=Decimal("0.00501")
    print("PASS result2_1",len(rows))
    exp = [(kind,cid,aum) for kind,values in sorted(ids.items()) for aum,cid in sorted(values,key=lambda x:(-x[0],x[1]))[:3]]
    rows = [(t,c,Decimal(a)) for t,c,a in (r.split("\t") for r in lines("result2_2"))]
    assert rows==exp
    print("PASS result2_2",len(rows))
    rows = [r.split("\t") for r in lines("result2_3")]
    assert [r[0] for r in rows]==["0-1","2-3","4-5","6-8","9-16"]
    for k,n,bad,aum,loss in rows:
        b=bands[k]
        assert int(n)==b[0]
        assert abs(Decimal(bad.rstrip("%"))-100*Decimal(b[1])/b[0]) <= Decimal("0.000051")
        assert abs(Decimal(aum)-b[2]/b[0]) <= Decimal("0.00501")
        assert abs(Decimal(loss.rstrip("%"))-100*b[3]/b[0]) <= Decimal("0.000051")
    print("PASS result2_3",len(rows))

    if (out/"result3").exists():
        c=Counter()
        seen=set()
        for line in lines("result3"):
            cid,pred,label=line.split("\t")
            assert cid not in seen and cid in p and pred in ("0","1") and label==p[cid]["bad_good"]
            seen.add(cid)
            c[label,pred]+=1
        m=json.loads((out/"metrics.json").read_text())
        assert len(seen)==m["test_count"]
        assert sum(m["train_class_counts"].values())+len(seen)==len(p)
        for key,pair in {"TP":("1","1"),"TN":("0","0"),"FP":("0","1"),"FN":("1","0")}.items():
            assert m[key]==c[pair]
        assert abs(m["Precision"]-(m["TP"]/(m["TP"]+m["FP"]) if m["TP"]+m["FP"] else 0))<1e-12
        assert abs(m["Recall"]-(m["TP"]/(m["TP"]+m["FN"]) if m["TP"]+m["FN"] else 0))<1e-12
        assert 0<=m["ROC_AUC"]<=1 and 0<=m["PR_AUC"]<=1
        print("PASS result3",len(seen))


if __name__=="__main__":
    main()
