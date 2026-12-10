#!/usr/bin/env python3
"""Build the combined real dataset (random GenBank sample + reference-matched sequences).

Put in tools/ next to match_pool_to_tree.py. No network.

STEP A (before alignment):
  python tools/build_real_dataset.py make-union \
      --raw sequences_raw_2000.fasta --pool data/real/pool/pool.fasta \
      --matches data/real/pool_matches.tsv --out union_raw.fasta
  Then run the notebook cells (QC, FAMSA, trimAl) with union_raw.fasta as the input.
  Matched records are written FIRST, so the notebook's "keep first occurrence" dedupe prefers them.

STEP B (after trimming):
  python tools/build_real_dataset.py dedupe \
      --aligned trimal_cleaned_output_union.fasta --matches data/real/pool_matches.tsv \
      --tree data/real/<nextclade tree>.nwk \
      --out-fasta data/real/h3n2_union_unique.fasta \
      --out-map data/real/accession_to_strain.tsv --out-removed data/real/removed_duplicates.tsv
  Identical aligned sequences are collapsed to one; a reference-matched record is kept in preference
  to an unmatched one, otherwise the lowest accession.

  python tools/build_real_dataset.py --selftest
"""
import argparse
import collections
import csv
import os
import sys
import tempfile


def read_fasta(path):
    h, buf = None, []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.startswith(">"):
                if h is not None:
                    yield h, "".join(buf)
                h, buf = line[1:], []
            elif h is not None:
                buf.append(line.strip())
    if h is not None:
        yield h, "".join(buf)


def acc(header):
    return header.split()[0]


def read_matches(path):
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[r["accession"].strip()] = r["tip"].strip()
    return out


def make_union(raw, pool, matches, out):
    m = read_matches(matches)
    found = {}
    for h, s in read_fasta(pool):
        a = acc(h)
        if a in m and a not in found:
            found[a] = (h, s)
    missing = [a for a in m if a not in found]
    if missing:
        sys.exit(f"ERROR: {len(missing)} matched accessions not found in the pool file, e.g. {missing[:3]}")
    written, added = set(), 0
    with open(out, "w") as f:
        for a in sorted(found):
            h, s = found[a]
            f.write(f">{h}\n{s}\n")
            written.add(a)
        for h, s in read_fasta(raw):
            if acc(h) not in written:
                f.write(f">{h}\n{s}\n")
                written.add(acc(h))
                added += 1
    print(f"matched records written first: {len(found)}")
    print(f"extra records from raw sample: {added}")
    print(f"total records in {out}: {len(written)}")


def dedupe(aligned, matches, out_fasta, out_map, out_removed, tree=None):
    m = read_matches(matches)
    recs = list(read_fasta(aligned))
    groups = collections.defaultdict(list)
    for h, s in recs:
        groups[s.upper()].append(acc(h))
    keep = {}
    for s, accs in groups.items():
        matched = sorted(a for a in accs if a in m)
        keep[s] = matched[0] if matched else sorted(accs)[0]
    kept_set = set(keep.values())
    with open(out_fasta, "w") as f:
        for h, s in recs:
            if acc(h) in kept_set:
                f.write(f">{acc(h)}\n{s}\n")
    kept_matched = sorted(a for a in kept_set if a in m)
    with open(out_map, "w") as f:
        f.write("accession\tstrain\n")
        for a in kept_matched:
            f.write(f"{a}\t{m[a]}\n")
    removed = 0
    lost_tips = []
    with open(out_removed, "w") as f:
        f.write("accession\tkept_accession\twas_matched\ttip\n")
        for s, accs in groups.items():
            for a in sorted(accs):
                if a != keep[s]:
                    removed += 1
                    f.write(f"{a}\t{keep[s]}\t{int(a in m)}\t{m.get(a, '')}\n")
                    if a in m:
                        lost_tips.append(m[a])
    in_matched = sum(1 for h, s in recs if acc(h) in m)
    print(f"sequences in aligned file: {len(recs)}")
    print(f"unique after dedupe:       {len(kept_set)}  (removed {removed})")
    print(f"reference-matched in aligned file: {in_matched}")
    print(f"reference-matched kept:            {len(kept_matched)}")
    print(f"matched tips lost to dedupe (identical sequence to a kept one): {len(lost_tips)}")
    if tree:
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from tools.match_pool_to_tree import pruned_split_count
            sp = pruned_split_count(tree, [m[a] for a in kept_matched])
            print(f"non-trivial splits in reference pruned to kept matched tips: {sp}")
            print("SPLITS OK (>=100)" if sp >= 100 else "SPLITS LOW (<100): tell Kenny/Claude before running anything")
        except ImportError:
            print("(match_pool_to_tree.py not found next to this file; split count skipped)")
    print(f"wrote {out_fasta}, {out_map}, {out_removed}")


def selftest():
    d = tempfile.mkdtemp()
    p = lambda n: os.path.join(d, n)
    open(p("raw.fa"), "w").write(">R1.1 x\nAAAA\n>R2.1 x\nCCCC\n>M1.1 x\nGGGG\n")
    open(p("pool.fa"), "w").write(">M1.1 y\nGGGG\n>M2.1 y\nTTTT\n>Z9.1 y\nAAAA\n")
    open(p("m.tsv"), "w", newline="").write("tip\taccession\theader_strain\tlength\tn_records_for_strain\r\n"
                                           "A/X/1/2015\tM1.1\tA/X/1/2015\t4\t1\r\nA/Y/2/2016\tM2.1\tA/Y/2/2016\t4\t1\r\n")
    make_union(p("raw.fa"), p("pool.fa"), p("m.tsv"), p("u.fa"))
    ids = [acc(h) for h, s in read_fasta(p("u.fa"))]
    assert ids == ["M1.1", "M2.1", "R1.1", "R2.1"], ids  # matched first, M1 not duplicated
    open(p("al.fa"), "w").write(">R1.1\nAAAA\n>R2.1\nGGGG\n>M1.1\nGGGG\n>M2.1\nTTTT\n")
    dedupe(p("al.fa"), p("m.tsv"), p("o.fa"), p("map.tsv"), p("rm.tsv"))
    kept = [acc(h) for h, s in read_fasta(p("o.fa"))]
    assert kept == ["R1.1", "M1.1", "M2.1"], kept  # M1 preferred over R2 (identical to it)
    rm = open(p("rm.tsv")).read()
    assert "R2.1\tM1.1\t0" in rm, rm
    assert open(p("map.tsv")).read().strip().split("\n")[1:] == ["M1.1\tA/X/1/2015", "M2.1\tA/Y/2/2016"]
    print("SELFTEST OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", choices=["make-union", "dedupe"])
    ap.add_argument("--raw"); ap.add_argument("--pool"); ap.add_argument("--matches")
    ap.add_argument("--out"); ap.add_argument("--aligned"); ap.add_argument("--tree")
    ap.add_argument("--out-fasta"); ap.add_argument("--out-map"); ap.add_argument("--out-removed")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest(); sys.exit(0)
    if a.cmd == "make-union":
        make_union(a.raw, a.pool, a.matches, a.out)
    elif a.cmd == "dedupe":
        dedupe(a.aligned, a.matches, a.out_fasta, a.out_map, a.out_removed, a.tree)
    else:
        ap.error("choose make-union or dedupe, or --selftest")
