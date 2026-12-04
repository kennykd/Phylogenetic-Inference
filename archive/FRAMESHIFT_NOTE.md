# Frameshift Diagnostic Note (`trimal_cleaned_output.fasta` & `aligned_sequences_famsa.fasta`)

Archived on 2026-12-02 via `git mv` from `data/real/` (not deleted).

## Summary

Both `aligned_sequences_famsa.fasta` (431 taxa, 1968 bp) and its trimAl output `trimal_cleaned_output.fasta` (431 taxa, 1947 bp) contain a **1-bp frameshift** splitting the 431 H3N2 HA sequences into two misaligned groups: **232 sequences** in Frame 0 (`p < 0.15` to `PQ264702.1`) and **199 sequences** shifted left by 1 nucleotide (`p >= 0.50` to `PQ264702.1`).

By contrast, `data/real/h3n2_qc_aligned.fasta` (MAFFT alignment of the exact same 431 taxa, 1750 bp) is cleanly in-frame across all 431 sequences (`max p-dist = 0.0805`, `mean JC69 = 0.0301`, 0 pairs above `0.3`).

## Raw Diagnostic Output

```text
=== data/real/trimal_cleaned_output.fasta ===
n=431, L=1947
p-dist: mean=0.3794, median=0.6798, q25=0.0294, q75=0.6852, max=0.7061
JC69:   mean=1.0007, median=1.7769, q25=0.0300, q75=1.8368, max=2.1289
vs PQ264702.1: close(p<0.15)=232, far(p>=0.50)=199
=== data/real/aligned_sequences_famsa.fasta ===
n=431, L=1968
p-dist: mean=0.3794, median=0.6798, q25=0.0294, q75=0.6852, max=0.7061
JC69:   mean=1.0007, median=1.7769, q25=0.0300, q75=1.8368, max=2.1289
vs PQ264702.1: close(p<0.15)=232, far(p>=0.50)=199
=== data/real/h3n2_qc_aligned.fasta ===
n=431, L=1750
p-dist: mean=0.0293, median=0.0282, q25=0.0165, q75=0.0400, max=0.0805
JC69:   mean=0.0301, median=0.0288, q25=0.0166, q75=0.0411, max=0.0852
vs PQ264702.1: close(p<0.15)=431, far(p>=0.50)=0
=== data/real/h3n2_raw_aligned.fasta ===
n=500, L=1762
p-dist: mean=0.0290, median=0.0276, q25=0.0165, q75=0.0397, max=0.0805
JC69:   mean=0.0298, median=0.0282, q25=0.0166, q75=0.0408, max=0.0852
vs PQ264702.1: close(p<0.15)=500, far(p>=0.50)=0
--- 1-bp shift example (trimal_cleaned_output.fasta, cols 100..160) ---
PQ264702.1       : AATTCTATTAACCATGAAGGCTATCATTGCTTTGAGCAACATTCTATGTCTTGTTTTCGC
MK869627.1       : -----------------AAGACTATCATTGCTTTGAGCTGCATTCTATGTCTGGTTTTCG
MK869627.1 (+1bp): ------------------AAGACTATCATTGCTTTGAGCTGCATTCTATGTCTGGTTTTC
```

## Decision

Provisional D1: `data/real/h3n2_qc_aligned.fasta` (431 taxa, `L=1750`) promoted as primary real dataset. `archive/trimal_cleaned_output.fasta` is retained as a negative fixture for the preflight alignment sanity guard (`max_p > 0.2` or `frac_p_gt_0.3 > 0.02`).
