# Scoring

`winnowr score` applies models to a sample's VCF and writes it back with the models' decisions.

```console
winnowr score --vcf sample.vcf.gz --gvcf sample.g.vcf.gz --models snp.winnowr.json indel.winnowr.json \
  --regions segdups=segdups.bed.gz notinalldifficultregions=GRCh38_notinalldifficultregions.bed.gz \
  -o sample.winnowr.vcf.gz
```

`--models` takes at most one genotype and one promote model per variant type, all trained on the
same contigs. `score` scores the calls on those contigs, and writes the calls on other contigs
unchanged, with a warning naming them and the number of calls on each (see
[Model files](model-files.md#contigs)). When the models record their reference's
contigs (models trained from tables that record them do), `score` stops with an error if one is
missing from the VCF's header or has another length there.

To check a set of models before a run (that they can be scored together, against the region
BEDs and the reference, and what evidence they need), without scoring, use
[`winnowr check-models`](../tools/check-models.md). `score` runs its model-set checks at startup,
before it reads any calls, and reports their problems together (one problem alone keeps its
message), before it loads the models' boosters; but it stops alone at the first model whose
information it cannot read, at a VCF it cannot read, at the first booster that does not load, and
at the first region BED it cannot read (see [check-models](../tools/check-models.md) for what
differs). It rejects a `--regions` name given twice even if no model uses it, and models that
record different lengths of a contig even when the VCF's header gives that contig no length.

When the models record how their training reads were aligned, `score` compares it with how the
reads it scores were aligned (from the header of `--alignments` and the `--strlen` and `--pileup`
tables, with `--alignment-tags` applied over each, which must then agree, or `--alignment-tags`
alone) and warns where they differ; `--strict-provenance` makes that an error. See [Alignment provenance](alignment-provenance.md).

`score` needs a BED for every region the models use as a feature, under the same names. It also
reads the not-difficult regions (`notinalldifficultregions`, described below) when the decision
policy uses them: for an indel genotype model's outside-indel drop threshold, or to withhold actions
(`--abstain-actions` other than `none`). For each, it uses the BED `--regions NAME=PATH` gives, else
the one beside the models: `regions/NAME.bed.gz`, `regions/NAME.bed.bgz` or `regions/NAME.bed` in
the directory of a model file, as given or with its symlinks followed. So a directory of models and
their region BEDs scores with no `--regions`:

```text
models/
  snp.winnowr.json
  indel.winnowr.json
  regions/
    segdups.bed.gz
    notinalldifficultregions.bed.gz
```

Models record a digest of each region BED they were trained with (see [Model
files](model-files.md)), and `score` checks the BED it uses, given or found, against it: a different
BED is an error naming it (`--allow-region-mismatch` makes it a warning). Feature-region BEDs with no
applicable recorded digest are used unchecked with a warning. Models that record different digests of
one region are an error even with `--allow-region-mismatch`: no BED is the one all of them were trained with. A model's
region name that is not a file name (e.g. holds a `/`) is not looked for beside the models. The
not-difficult regions used for the policy are checked against the policy digest recorded by
`train --policy-regions`; without it, their policy use is unchecked and policy-only use does not emit
the feature-region warning. If a model also uses them as a feature, their feature use is checked
against its recorded feature digest independently of the
policy record. A region a model uses as a feature that is neither given nor found is an
error naming the directories looked in. The not-difficult regions are optional unless a model uses
them as a feature: without them, withholding actions is an error, found before any reads are
measured, and otherwise `score` warns and drops indel calls at the model's threshold everywhere (see
below). A run of SNP models alone that withholds no actions reads no not-difficult regions unless a
model uses them as a feature. Models with repeat-length or pileup features need `--strlen` or
`--pileup` tables, or `--alignments` and `--reference` to measure the reads while scoring (see
[Repeat-length features](repeat-length.md) and [Pileup features](pileup.md)), and can keep what it
measured as tables (see [below](#keeping-the-evidence-measured-from-the-reads)).

The models given to one run must share a feature source, which decides where the features of
gVCF-mode annotations come from: models trained on `extract --feature-source vcf` or
`extract --alignments` tables need no `--gvcf`, and the latter need `--alignments` and
`--reference`, which `score` measures the reads from before any model scores. See
[Feature sources](feature-sources.md).

The depth feature (`dp_norm`) is each call's RAW_MQandDP depth (for models of the `vcf` and
`alignments` feature sources, see [Feature sources](feature-sources.md)) over the median of that
depth across the calls on the models' contigs, which `score` logs. For a VCF of only part of the genome, e.g. a target
footprint, that median is skewed; `--dp-median` gives the depth to divide by instead (at least 1):
the median depth of the sample's whole-genome calls, as `extract` or `score` logs it, not coverage
from another tool. Normalize as the models' training tables were: nothing records or checks the
depth used, so a footprint VCF scored without `--dp-median` with models trained on whole-genome
tables (or the reverse) is silently on a different depth scale.

## Keeping the evidence measured from the reads

With `--alignments`, `score` can also write what it measures as tables: `--strlen-out` writes the
repeat-length evidence as a strlen table and `--pileup-out` the allele read counts as a pileup table
(`.gz` or `.bgz` is BGZF-compressed). Each is the table `winnowr strlen` or `winnowr pileup` would
write for the same VCF, reads and reference, over the models' contigs (in the first model's order),
with the models' settings and the same `--alignment-tags`, including the `##alignment=` line they
write (none with `--alignment-tags none`, or when the reads' alignment provenance is unknown):

```console
winnowr strlen --vcf sample.vcf.gz --alignments sample.cram --reference ref.fa \
  --regions <the models' contigs> --reads <the models' read settings> -o sample.strlen.tsv.gz
winnowr pileup --vcf sample.vcf.gz --alignments sample.cram --reference ref.fa \
  --regions <the models' contigs> --settings <the models' pileup settings> -o sample.pileup.tsv.gz
```

So `extract --strlen` and `--pileup` read them unchanged, and so does `score --strlen` and
`--pileup`, which then gives the VCF the streaming run gave, for models that do not need
`--alignments` (of the `gvcf` and `vcf` feature sources: models of the `alignments` source always
read the reads, which `--strlen` and `--pileup` cannot be given with). A pipeline thus keeps the
tables without running `strlen` and `pileup` as commands of their own, though with models that use
both repeat-length and pileup evidence, `score` reads the reads once for each, as those commands
would. The options are independent. Each is an error unless a model uses its evidence, as only
evidence a model uses is measured (with that model's settings): pass `--strlen-out` only with models
with repeat-length features, and `--pileup-out` only with models with pileup features, and measure
other evidence with `winnowr strlen` or `winnowr pileup`. Without either option, `score` writes no
table and does no extra work.

Each table is written as soon as its evidence is measured, within `-t` threads, before the models
that need it score. Like the tables of `strlen` and `pileup`, a table to a regular file (or a path
that does not exist yet) is written beside its path and renamed into place once complete, so a
write that fails leaves the path as it was, and a symbolic link at the path is replaced, not written
through; a table to standard output or error (`/dev/stdout`, `/dev/stderr`), a pipe or a device is
written in place, uncompressed only, so a write that fails partway may already have delivered part
of it. If `score` fails after a table is written, the
table is complete but the run failed. Like `--output`, a table must not be one of `score`'s inputs or another of its outputs,
and must be writable (with its directory, which must also be searchable, for a regular file or a
path that does not exist yet) and be a destination `strlen` and `pileup` accept (not a BGZF path
to a pipe or device, nor a descriptor of a regular file but standard output or error), all checked
before the reads are measured. As `strlen` and `pileup` do, a
run that writes a table fails if the reads' alignment provenance or their raw `@PG`/`@SQ` header
records changed between when `score` read their header and when it reads the reads (without the
options, that is a warning unless `--strict-provenance`; other header records are not compared, and
with `--alignment-tags none` nothing is checked); the other provenance checks are unchanged.

## Modes

`--mode` sets which actions genotype models take:

- `genotyper` (the default): drop calls with P(drop) at or above `t_drop`, flip the remaining calls
  with P(flip) at or above `t_flip`, and, for re-genotype models, re-genotype the calls still
  remaining that the repeat-length caller disagrees with when P(re-genotype) is at or above
  `t_regenotype`. Only a `0/1` or `1/1` call can be flipped, and only a call with a diploid genotype
  (not `./.` or haploid) whose length-caller genotype differs from its own, and can be written, can
  be re-genotyped. A call that cannot take an action goes on to the next: e.g. a `1/2` call with
  P(flip) at or above `t_flip` is not flipped, but may be re-genotyped, else is left alone or, for
  an indel, dropped by the keep fallback when P(keep) is below 0.5. That order is the threshold
  rule; the experimental `--expected-f1` (below) acts on probabilities above 0.5 instead.
- `veto`: drop calls whose P(drop) + P(flip) (+ P(re-genotype)) is at or above `t_drop`: the call
  as made is wrong. Never flip or re-genotype.

Each mode uses the thresholds cross-validation chose for it. Promote models act the same way in
both modes.

## How `score` acts on indel calls

`score` takes the action each model's thresholds choose, with two more rules for indel calls:

- **Keep fallback.** An indel call that the thresholds leave alone is dropped when the model's
  P(keep) is below 0.5. `--keep-fallback` lists the variant types this applies to (default
  `indel`); `--keep-fallback none` turns it off.
- **Outside the not-difficult regions.** An indel call whose REF span is not inside GIAB's GRCh38
  `notinalldifficultregions` is dropped when P(drop) is at least 0.6 (in veto mode, P(drop) +
  P(flip) (+ P(re-genotype)), the quantity the veto threshold is compared with), in place of the
  model's drop threshold, whether that is lower or higher (so a model that would never drop does
  drop such calls). The keep fallback still applies there. In either mode, reaching 0.6 means
  P(keep) is at most 0.4, so with both defaults an outside indel call that is neither flipped nor
  re-genotyped is dropped exactly when P(keep) is below 0.5. A call re-genotyped to `0/0` is dropped
  too, whatever its P(keep): re-genotyping to `0/0` is a drop. Give the BED as
  `--regions notinalldifficultregions=GRCh38_notinalldifficultregions.bed.gz`. It comes from the
  [GIAB genome stratifications](https://github.com/usnistgov/giab-stratifications) and is the same
  for every sample. Without it, indels are dropped at the model's threshold everywhere, and `score`
  warns. `--outside-indel-t-drop` changes the threshold; `--outside-indel-t-drop none` turns the
  rule off.

Two more options are experimental:

- `--expected-f1 <snp|indel>`: the genotype models of these variant types take the action of
  greatest expected F1 gain in place of the keep fallback. In genotyper mode this replaces their
  thresholds: drop an indel call outside the not-difficult regions when P(drop) reaches
  `--outside-indel-t-drop`, else flip when P(flip) is above 0.5, else re-genotype when
  P(re-genotype) is above 0.5, else drop when P(keep) is below 0.5. In veto mode `t_drop` still
  applies: a call is dropped when P(drop) + P(flip) (+ P(re-genotype)) reaches `t_drop`, or when
  P(keep) is below 0.5.
- `--abstain-actions <flip|regenotype|promote>`: withhold these actions from calls outside the
  not-difficult regions.

`evaluate` and `stratify` take the same options, and the not-difficult regions as
`--regions notinalldifficultregions=PATH`, so their metrics are those of the calls `score` writes.
They read only that BED from `--regions` (the models' region features come from the feature
table), and warn that other names are ignored.

## The output VCF

`score` writes every record of the input VCF, including any at POS 0, which are not read or scored
(`extract` and `score` warn about them). The output format follows the `-o` suffix, in any case:
`.vcf.gz` (or `.vcf.bgz`) is bgzipped and tabix-indexed, `.bcf` is CSI-indexed BCF, and anything
else is plain-text VCF.

The index is built beside the output and renamed into place, replacing any index already there
and keeping its group and mode. `score` checks first, as far as it can, that it can do so: if the
index path is a directory or a mount point, the output's directory is not writable, or is sticky
(e.g. `/tmp`) and neither the existing index nor the directory is yours, or the existing index
belongs to a group you are not in, it fails before writing anything, leaving an existing output and
its index as they were. If the index still cannot be replaced once the output is written (e.g. its
permissions changed in between), `score` fails naming the index, which is then stale: do not use
it, and remove it before indexing the output again or rerunning to a destination that can be
replaced.

Genotype models score PASS calls of their variant type; promote models score the non-PASS calls of
their variant type that do not overlap a PASS call. Other records are written unchanged. A scored
record gets:

| field                       | written to                       | holds                                    |
|-----------------------------|----------------------------------|------------------------------------------|
| INFO `WINNOWR_P`            | calls a genotype model scored    | P(drop), P(keep), P(flip)                |
| INFO `WINNOWR_REGENOTYPE_P` | calls a re-genotype model scored | P(re-genotype)                           |
| INFO `WINNOWR_PROMOTE_P`    | calls a promote model scored     | P(stay), P(promote), P(promote and flip) |
| FILTER `WinnowrDrop`        | dropped calls                    | replaces PASS                            |
| FILTER `PASS`               | promoted calls                   | replaces the FILTER                      |
| INFO `WINNOWR_OFILTER`      | promoted calls                   | the FILTER before promotion              |
| INFO `WINNOWR_FLIP`         | flipped calls                    | a flag                                   |
| INFO `WINNOWR_REGENOTYPE`   | re-genotyped calls               | a flag                                   |
| FORMAT `WINNOWR_OGT`        | flipped or re-genotyped calls    | the genotype before the change           |

A flipped call has its GT switched between `0/1` and `1/1` (unphased), and its GQ set to the
model's confidence in the new genotype, phred-scaled (`-10 log10(1 - p)`) and capped at 99. INFO
AC/AF and MLEAC/MLEAF, when present, are recomputed from the new genotype, and the
physical-phasing FORMAT fields PGT, PID and PS, when present, are set to missing. PL is left as the
caller wrote it.

A re-genotyped call gets the repeat-length caller's genotype the same way, adding an ALT allele
when needed; fields with one value per allele or genotype (Number=A, R or G) get missing values for
the new allele.

## Threads

`score` runs within `-t` threads in all, `--alignments` included (apart from htslib's I/O thread
per file, which mostly waits on the disk), so set `-t` to the number of cores it may use (e.g. the
CPU count on a machine of its own). With `--alignments`, the reads are measured
while the models that do not need them score, the threads shared between the two, and the models
that need them score once they have been measured; with `-t 1`, or when every model needs the reads,
the reads are measured first, then the models score. A model that cannot score the calls (e.g. one
of a feature the table lacks) fails while the reads are measured, stopping the measurement, only if
it scores while they are measured: a model that does not need the reads, with more than one thread.
Any other model fails only once the reads have been measured, including a model that needs them,
whether alone or among models that do not.

winnowr 0.1.2 and earlier ran `score --alignments` on up to twice `-t` threads: if you gave it
`-t N/2` to stay within N cores, pass `-t N` now. See [Performance tuning](performance.md#threads).
