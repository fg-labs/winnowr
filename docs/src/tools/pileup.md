# pileup

Counts the reads supporting each SNP and indel call's alleles in three MAPQ bins, for models with
pileup features. See [Pileup features](../user-guide/pileup.md).

The table records how the reads were aligned, read from the header of `--alignments` (with
`--alignment-tags` over it), in an `##alignment=` line. See
[Alignment provenance](../user-guide/alignment-provenance.md).

When `--output` is a regular file (or does not exist yet), the table is written beside it and
renamed to it once complete, so a run that fails leaves `--output` as it was, and a symbolic link at
`--output` is replaced, not written through. The directory must then be writable and searchable. Standard output or
error (`/dev/stdout`, `/dev/stderr`), a pipe or a device is instead written in place, uncompressed
only, so a write that fails partway may already have delivered part of the table. Another
descriptor of a regular file (e.g. `/dev/fd/3`) is refused: give the file's path instead. Both
that and a BGZF path to a pipe or device fail before any reads are read.

`score --alignments` measures the same allele read counts itself and, with `--pileup-out`, writes
the table this command would write over the models' contigs (see
[Scoring](../user-guide/scoring.md#keeping-the-evidence-measured-from-the-reads)).

## Usage

```console
winnowr pileup --vcf sample.vcf.gz --alignments sample.cram --reference ref.fa -o sample.pileup.tsv.gz
```

## Options

```text
{{#include ../../_generated/cli/pileup.txt}}
```
