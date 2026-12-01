# strlen

Measures the lengths of the repeat tract around each indel call in the reads, for models with
repeat-length features. It writes one row per indel record with a pure insertion or deletion allele;
other records are skipped, and counted in the log. See [Repeat-length
features](../user-guide/repeat-length.md).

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

`score --alignments` measures the same repeat-length evidence itself and, with `--strlen-out`, writes
the table this command would write over the models' contigs (see
[Scoring](../user-guide/scoring.md#keeping-the-evidence-measured-from-the-reads)).

## Usage

```console
# Measure the autosomes with the default read settings
winnowr strlen --vcf sample.vcf.gz --alignments sample.cram --reference ref.fa -o sample.strlen.tsv.gz
# One shard of a larger run
winnowr strlen --vcf sample.vcf.gz --alignments sample.cram --reference ref.fa \
  --regions chr22:20000000-30000000 -o sample.chr22-20M.strlen.tsv.gz
```

## Options

```text
{{#include ../../_generated/cli/strlen.txt}}
```
