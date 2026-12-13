"""Split-slot submissions: first k slots = best train products (final scoring restricted to the 20k
train+val products), remaining 10-k slots = best non-train products (39_probe_no_train_products.csv).
Writes submissions/kaggle/4{k}_split_k{k}.csv for k in 3..6.  python make_split_slots.py <repo root>"""
import csv, os, sys

os.chdir(sys.argv[1])
read = lambda p: {r[0]: r[1:] for r in list(csv.reader(open(p, encoding="utf-8")))[1:]}
A = read("checkpoints/train_only_top10.csv")
B = read("submissions/kaggle/39_probe_no_train_products.csv")
assert A.keys() == B.keys()
for k in (3, 4, 5, 6):
    path = f"submissions/kaggle/4{k}_split_k{k}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
        for q in A:
            row = A[q][:k] + [x for x in B[q] if x not in A[q][:k]][: 10 - k]
            assert len(row) == 10 and len(set(row)) == 10
            w.writerow([q] + row)
    print("wrote", path)
