#!/usr/bin/env python3
"""
Standalone Phase 0b utility (never imported by the experiment runner):
Checks tip overlap between the original H3N2 FASTA (with full GenBank headers)
and a local Nextstrain H3N2 HA (12y build) reference tree (Newick or Auspice JSON).

Usage:
    python tools/check_reference_overlap.py \
        --fasta h3n2_qc.fasta \
        --tree data/real/nextstrain_h3n2_ha_12y.nwk \
        --out-tsv data/real/accession_to_strain.tsv \
        --out-newick data/real/nextstrain_h3n2_ha_12y.nwk
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure repo root is importable for nj_core Newick parsing (pure Python, no skbio/dendropy)
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.nj_core import from_newick


# Matches Influenza A strain names inside GenBank titles, e.g.:
#   A/Minnesota/24/2024
#   A/New York/01/2023
#   A/Wisconsin/67/2005
STRAIN_REGEX = re.compile(r"(A/[^/()|;]+/[^/()|;]+/\d{2,4})")


def normalize_strain(name: str) -> str:
    """
    Normalizes an Influenza strain name for matching across GenBank and Nextstrain:
      - strips whitespace and surrounding quotes
      - strips trailing subtype suffix like '(H3N2)' if present
      - lowercases
      - converts spaces, hyphens, and underscores to underscores, collapsing runs
      - normalizes slashes
    """
    s = name.strip().strip("'\"")
    s = re.sub(r"\(H\d+N\d+\)$", "", s, flags=re.IGNORECASE).strip()
    s = s.lower()
    s = re.sub(r"[\s_]+", "_", s)
    s = re.sub(r"\s*/\s*", "/", s)
    return s


def parse_fasta_headers(fasta_path: str) -> List[Tuple[str, str]]:
    """Returns list of (accession_id, full_header_line) from a FASTA file."""
    records: List[Tuple[str, str]] = []
    with open(fasta_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith(">"):
                header = line[1:].strip()
                acc = header.split()[0]
                records.append((acc, header))
    return records


def extract_strain_from_header(header: str) -> Optional[str]:
    """Extracts A/place/number/year strain name from a GenBank FASTA header."""
    m = STRAIN_REGEX.search(header)
    if m:
        return m.group(1).strip()
    return None


def _auspice_node_to_newick(node: Dict[str, Any], parent_div: Optional[float] = None) -> str:
    """Converts an Auspice JSON v2 tree node dict recursively into a Newick string."""
    div: Optional[float] = None
    node_attrs = node.get("node_attrs") or {}
    if isinstance(node_attrs.get("div"), dict):
        div = node_attrs["div"].get("value")
    elif isinstance(node_attrs.get("div"), (int, float)):
        div = float(node_attrs["div"])

    branch_len: Optional[float] = None
    branch_attrs = node.get("branch_attrs") or {}
    if isinstance(branch_attrs.get("length"), (int, float)):
        branch_len = float(branch_attrs["length"])
    elif div is not None and parent_div is not None:
        branch_len = max(0.0, float(div) - float(parent_div))

    children = node.get("children") or []
    if children:
        inner = ",".join(_auspice_node_to_newick(ch, parent_div=div) for ch in children)
        label = ""
        res = f"({inner}){label}"
    else:
        raw_name = str(node.get("name", "")).strip()
        # Escape characters that would break Newick tokenization
        if any(c in raw_name for c in "(),:;[] \t"):
            safe_name = "'" + raw_name.replace("'", "''") + "'"
        else:
            safe_name = raw_name
        res = safe_name

    if parent_div is not None and branch_len is not None:
        return f"{res}:{branch_len:.8f}"
    return res


def _collect_auspice_tips(node: Dict[str, Any], out: List[str]) -> None:
    children = node.get("children") or []
    if not children:
        name = str(node.get("name", "")).strip()
        if name:
            out.append(name)
        return
    for ch in children:
        _collect_auspice_tips(ch, out)


def load_nextstrain_tree_tips(
    tree_path: str, out_newick: Optional[str] = None
) -> Tuple[List[str], bool]:
    """
    Loads tip names from either a Nextstrain Newick file or an Auspice JSON file.
    If the input is JSON and `out_newick` is provided, writes the converted Newick file.
    Returns (tip_names, converted_from_json).
    """
    text = Path(tree_path).read_text(encoding="utf-8").strip()
    if text.startswith("{"):
        payload = json.loads(text)
        root_node = payload["tree"] if "tree" in payload else payload
        tips: List[str] = []
        _collect_auspice_tips(root_node, tips)
        if out_newick:
            nwk = _auspice_node_to_newick(root_node, parent_div=None) + ";"
            out_p = Path(out_newick)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(nwk + "\n", encoding="utf-8")
            print(f"[CONVERT] Wrote Auspice JSON -> Newick: {out_newick} ({len(tips)} tips)")
        return tips, True

    tree = from_newick(text)
    return list(tree.tip_names), False


def check_overlap(
    fasta_path: str,
    tree_path: str,
    out_tsv: str = "data/real/accession_to_strain.tsv",
    out_newick: Optional[str] = None,
    min_overlap: int = 100,
) -> int:
    records = parse_fasta_headers(fasta_path)
    n_fasta = len(records)

    extracted: List[Tuple[str, Optional[str]]] = []
    n_regex_matched = 0
    for acc, hdr in records:
        strain = extract_strain_from_header(hdr)
        if strain is not None:
            n_regex_matched += 1
        extracted.append((acc, strain))

    tree_tips, converted = load_nextstrain_tree_tips(tree_path, out_newick=out_newick)
    n_tree_tips = len(tree_tips)

    # Index Nextstrain tips by normalized strain name (preserve exact tree tip string)
    norm_to_tree_tip: Dict[str, str] = {}
    for tip in tree_tips:
        key = normalize_strain(tip)
        if key not in norm_to_tree_tip:
            norm_to_tree_tip[key] = tip

    matched_rows: List[Tuple[str, str]] = []
    unmatched_fasta: List[str] = []
    matched_tree_keys = set()

    for acc, strain in extracted:
        if strain is None:
            unmatched_fasta.append(f"{acc} (no strain regex match)")
            continue
        key = normalize_strain(strain)
        if key in norm_to_tree_tip:
            matched_rows.append((acc, norm_to_tree_tip[key]))
            matched_tree_keys.add(key)
        else:
            unmatched_fasta.append(f"{acc} -> {strain}")

    unmatched_tree = [tip for tip in tree_tips if normalize_strain(tip) not in matched_tree_keys]

    n_matched = len(matched_rows)
    frac = (n_matched / n_fasta) if n_fasta > 0 else 0.0

    print("=" * 72)
    print("PHASE 0b: NEXTSTRAIN REFERENCE OVERLAP CHECK")
    print("=" * 72)
    print(f"FASTA input          : {fasta_path}")
    print(f"Nextstrain tree input: {tree_path}" + (" (Auspice JSON)" if converted else " (Newick)"))
    print(f"Headers matching A/place/number/year regex: {n_regex_matched}/{n_fasta}")
    print(f"n_fasta_taxa         : {n_fasta}")
    print(f"n_tree_tips          : {n_tree_tips}")
    print(f"n_matched            : {n_matched}")
    print(f"matched_fraction     : {frac:.4f} ({100.0 * frac:.2f}%)")
    print("\n10 unmatched FASTA examples:")
    for ex in unmatched_fasta[:10]:
        print(f"  - {ex}")
    if not unmatched_fasta:
        print("  (none)")
    print("\n10 unmatched Nextstrain tree tip examples:")
    for ex in unmatched_tree[:10]:
        print(f"  - {ex}")
    if not unmatched_tree:
        print("  (none)")

    out_p = Path(out_tsv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as fh:
        fh.write("accession\tstrain\n")
        for acc, tip_name in matched_rows:
            fh.write(f"{acc}\t{tip_name}\n")
    print(f"\nWrote {n_matched} matched mapping row(s) -> {out_tsv}")

    if n_matched >= min_overlap:
        print(f"\nOVERLAP OK (n_matched={n_matched} >= {min_overlap})")
        return 0
    else:
        print(f"\nOVERLAP LOW (n_matched={n_matched} < {min_overlap})")
        return 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 0b: Check overlap between original H3N2 FASTA and Nextstrain tree."
    )
    parser.add_argument(
        "--fasta",
        default="data/real/h3n2_qc.fasta",
        help="Original FASTA file with full GenBank headers (default: data/real/h3n2_qc.fasta).",
    )
    parser.add_argument(
        "--tree",
        required=True,
        help="Local Nextstrain H3N2 HA tree file (Newick or Auspice JSON).",
    )
    parser.add_argument(
        "--out-tsv",
        default="data/real/accession_to_strain.tsv",
        help="Output TSV path (default: data/real/accession_to_strain.tsv).",
    )
    parser.add_argument(
        "--out-newick",
        default="data/real/nextstrain_h3n2_ha_12y.nwk",
        help="If --tree is Auspice JSON, write converted Newick here.",
    )
    parser.add_argument("--min-overlap", type=int, default=100)
    args = parser.parse_args()

    rc = check_overlap(
        fasta_path=args.fasta,
        tree_path=args.tree,
        out_tsv=args.out_tsv,
        out_newick=args.out_newick,
        min_overlap=args.min_overlap,
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()
