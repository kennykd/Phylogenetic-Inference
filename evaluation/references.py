"""
Local reference tree and accession-to-strain map loaders (Phase 4 & patched D2/Phase 5).

Per patched D2 & Phase 5:
  - Reference trees are ONLY ever loaded from local files.
  - NO IQ-TREE, NO FastTree, NO ML builder, NO synthetic/fabricated real reference.
  - Supports local Newick files and local Auspice JSON files (converted in-memory).
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from evaluation.trees import parse_newick_unrooted


def load_accession_to_strain_map(tsv_path: str) -> Dict[str, str]:
    """Loads a two-column TSV (`accession`, `strain`) into a dict."""
    p = Path(tsv_path)
    if not p.exists():
        raise FileNotFoundError(f"Accession-to-strain TSV not found: {tsv_path}")
    mapping: Dict[str, str] = {}
    with open(p, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if not reader.fieldnames or "accession" not in reader.fieldnames or "strain" not in reader.fieldnames:
            raise ValueError(f"Expected TSV columns 'accession' and 'strain' in {tsv_path}")
        for row in reader:
            acc = (row["accession"] or "").strip()
            strain = (row["strain"] or "").strip()
            if acc and strain:
                mapping[acc] = strain
    return mapping


def _auspice_node_to_newick(node: Dict[str, Any], parent_div: Optional[float] = None) -> str:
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
        res = f"({inner})"
    else:
        raw_name = str(node.get("name", "")).strip()
        if any(c in raw_name for c in "(),:;[] \t"):
            res = "'" + raw_name.replace("'", "''") + "'"
        else:
            res = raw_name

    if parent_div is not None and branch_len is not None:
        return f"{res}:{branch_len:.8f}"
    return res


def load_reference_newick(tree_path: str) -> str:
    """Loads a local reference tree from Newick (or Auspice JSON, converted in-memory)."""
    p = Path(tree_path)
    if not p.exists():
        raise FileNotFoundError(f"Reference tree file not found: {tree_path}")
    text = p.read_text(encoding="utf-8").strip()
    if text.startswith("{"):
        payload = json.loads(text)
        root_node = payload["tree"] if "tree" in payload else payload
        return _auspice_node_to_newick(root_node, parent_div=None) + ";"
    return text


def count_shared_tips(
    alignment_taxa: List[str],
    ref_newick: str,
    tip_map: Optional[Dict[str, str]] = None,
) -> int:
    """Counts exact tip overlap between alignment taxa (optionally mapped) and reference tree."""
    ref_tree = parse_newick_unrooted(ref_newick)
    mapped_align = {
        (tip_map.get(t, t) if tip_map is not None else t)
        for t in alignment_taxa
    }
    return len(mapped_align & ref_tree.tip_names)
