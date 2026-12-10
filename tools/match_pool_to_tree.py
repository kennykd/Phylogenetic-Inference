#!/usr/bin/env python3
"""Match a bulk GenBank FASTA pool to the tips of the reference tree (offline, no network).

Put this file in tools/. Needs dendropy (allowed in tools/ by the engine rule).

Usage:
  python tools/match_pool_to_tree.py --pool pool.fasta --tree ref.nwk --out data/real/pool_matches.tsv
  python tools/match_pool_to_tree.py --selftest

Rule: PASS if the reference pruned to the matched tips keeps >= --min-splits non-trivial splits
(default 100). Reason: the standard error of a recovery proportion over s splits is at most
0.5/sqrt(s), so s >= 100 keeps it at or below 0.05. This is a precision criterion, not a taxa count.
Same QC as the preprocessing notebook: no "partial" in the header, length 1650-1750, N fraction < 1%.
Several GenBank records for one strain: keep the lowest accession (deterministic).
"""
import argparse
import collections
import os
import re
import sys
import tempfile

YEAR_MIN, YEAR_MAX = 2014, 2025


def norm_strain(s):
    """lowercase, strip trailing (H3N2), strip trailing -egg, remove spaces/underscores/hyphens."""
    s = s.strip().lower()
    s = re.sub(r"\(h3n2\)$", "", s)
    s = re.sub(r"-egg$", "", s)
    return re.sub(r"[\s_\-]", "", s)


def strain_from_header(h):
    m = re.search(r"\((A/.+?)\(H3N2\)\)", h) or re.search(r"\((A/[^()]+)\)", h)
    return m.group(1) if m else None


def tip_year(x):
    m = re.search(r"/(\d{4})(?:-egg)?$", x)
    return int(m.group(1)) if m else None


def eligible_tip(x, ymin=YEAR_MIN, ymax=YEAR_MAX):
    y = tip_year(x)
    return x.startswith("A/") and not x.endswith("-egg") and y is not None and ymin <= y <= ymax


def passes_qc(header, seq):
    s = seq.upper()
    if "partial" in header.lower():
        return False
    if not (1650 <= len(s) <= 1750):
        return False
    return s.count("N") / len(s) < 0.01


def read_fasta(path):
    h, buf = None, []
    with open(path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith(">"):
                if h is not None:
                    yield h, "".join(buf)
                h, buf = line[1:], []
            elif h is not None:
                buf.append(line)
    if h is not None:
        yield h, "".join(buf)


def tree_tips(path):
    import dendropy
    t = dendropy.Tree.get(path=path, schema="newick", preserve_underscores=True)
    return [l.taxon.label for l in t.leaf_node_iter()]


def pruned_split_count(tree_path, keep):
    """Non-trivial unrooted splits left in the reference after pruning to `keep`."""
    import dendropy
    if len(keep) < 4:
        return 0
    t = dendropy.Tree.get(path=tree_path, schema="newick", preserve_underscores=True)
    t.retain_taxa_with_labels(keep)
    t.suppress_unifurcations()
    internal = [n for n in t.postorder_node_iter() if not n.is_leaf() and n is not t.seed_node]
    return len(internal) - (1 if len(t.seed_node.child_nodes()) == 2 else 0)


def run(pool, tree, out, min_splits=100, ymin=YEAR_MIN, ymax=YEAR_MAX):
    tips = tree_tips(tree)
    elig = [x for x in tips if eligible_tip(x, ymin, ymax)]
    tip_by_norm = collections.defaultdict(list)
    for x in elig:
        tip_by_norm[norm_strain(x)].append(x)
    collisions = sum(1 for v in tip_by_norm.values() if len(v) > 1)

    n_pool = n_parsed = n_qc = 0
    cand = collections.defaultdict(list)  # tip norm -> [(accession, header_strain, length)]
    for h, seq in read_fasta(pool):
        n_pool += 1
        st = strain_from_header(h)
        if not st:
            continue
        n_parsed += 1
        if not passes_qc(h, seq):
            continue
        n_qc += 1
        k = norm_strain(st)
        if k in tip_by_norm:
            cand[k].append((h.split()[0], st, len(seq)))

    rows, multi = [], 0
    for k, recs in sorted(cand.items()):
        recs.sort()
        if len(recs) > 1:
            multi += 1
        acc, st, ln = recs[0]
        for tip in tip_by_norm[k]:
            rows.append((tip, acc, st, ln, len(recs)))
    with open(out, "w") as f:
        f.write("tip\taccession\theader_strain\tlength\tn_records_for_strain\n")
        for r in rows:
            f.write("\t".join(map(str, r)) + "\n")

    matched = len(rows)
    splits = pruned_split_count(tree, [r[0] for r in rows])
    print(f"pool records:              {n_pool}")
    print(f"  with parseable strain:   {n_parsed}")
    print(f"  passing QC:              {n_qc}")
    print(f"reference tips total:      {len(tips)}")
    print(f"eligible tips ({ymin}-{ymax}, 'A/', not -egg): {len(elig)}")
    print(f"tip normalization collisions (eligible): {collisions}")
    print(f"MATCHED tips:              {matched}  ({100 * matched / max(len(elig), 1):.1f}% of eligible)")
    print(f"matched strains with >1 GenBank record: {multi}")
    print(f"non-trivial splits in reference pruned to matched tips: {splits}  (max possible {max(matched - 3, 0)})")
    print(f"min splits required:       {min_splits}")
    verdict = "PASS" if splits >= min_splits else "FAIL"
    print(f"POOL MATCH {verdict}")
    print(f"wrote {out}")
    return matched, verdict


def selftest():
    assert norm_strain("A/New Zealand/15HB1060/2015") == norm_strain("A/NewZealand/15HB1060/2015")
    assert norm_strain("A/Texas/50/2012-egg") == "a/texas/50/2012"
    assert norm_strain("A/Hong_Kong/1/2014(H3N2)") == "a/hongkong/1/2014"
    h = ">x |Influenza A virus (A/New York/5/2019(H3N2)) segment 4 hemagglutinin (HA) gene, complete cds"[1:]
    assert strain_from_header(h) == "A/New York/5/2019"
    h2 = "PV886211.1 |Influenza A virus (A/Human/New York City/PX18758/2025(H3N2)) segment 4"
    assert strain_from_header(h2) == "A/Human/New York City/PX18758/2025"
    assert tip_year("A/Canberra/7/2016") == 2016 and tip_year("A/X/1/2016-egg") == 2016
    assert not eligible_tip("A/X/1/2016-egg") and not eligible_tip("A.3") and not eligible_tip("A/X/1/2013")
    assert eligible_tip("A/X/1/2025") and not eligible_tip("A/X/1/2026")
    assert passes_qc("a complete cds", "A" * 1700)
    assert not passes_qc("a partial cds", "A" * 1700)
    assert not passes_qc("x", "A" * 1600)
    assert not passes_qc("x", "A" * 1690 + "N" * 20)
    d = tempfile.mkdtemp()
    tree = os.path.join(d, "t.nwk")
    open(tree, "w").write("((A/NewZealand/1/2015:1,A/Texas/2/2016:1):1,(A/Texas/2/2016-egg:1,A/X/3/2013:1):1);")
    pool = os.path.join(d, "p.fasta")
    with open(pool, "w") as f:
        f.write(">AB2.1 |Influenza A virus (A/New Zealand/1/2015(H3N2)) segment 4, complete cds\n" + "A" * 1700 + "\n")
        f.write(">AB1.1 |Influenza A virus (A/New Zealand/1/2015(H3N2)) segment 4, complete cds\n" + "A" * 1700 + "\n")
        f.write(">AB3.1 |Influenza A virus (A/Texas/2/2016(H3N2)) segment 4, partial cds\n" + "A" * 1700 + "\n")
        f.write(">AB4.1 |Influenza A virus (A/X/3/2013(H3N2)) segment 4, complete cds\n" + "A" * 1700 + "\n")
    out = os.path.join(d, "o.tsv")
    matched, verdict = run(pool, tree, out, min_splits=0)
    assert matched == 1 and verdict == "PASS"  # only NewZealand matches; Texas partial; 2013 and egg ineligible
    lines = open(out).read().strip().split("\n")
    assert lines[1].split("\t")[1] == "AB1.1"  # lowest accession kept
    print("SELFTEST OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool")
    ap.add_argument("--tree")
    ap.add_argument("--out", default="pool_matches.tsv")
    ap.add_argument("--min-splits", type=int, default=100)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        sys.exit(0)
    if not (a.pool and a.tree):
        ap.error("--pool and --tree are required")
    run(a.pool, a.tree, a.out, a.min_splits)
