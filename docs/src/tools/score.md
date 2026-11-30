# score

Applies models to a sample's calls and writes the VCF with drops, promotions, flips and
re-genotypes. See [Scoring](../user-guide/scoring.md). The models' feature source decides
whether `--gvcf` is read, and whether `--alignments` is needed (see
[Feature sources](../user-guide/feature-sources.md)). `--gvcf` may be HaplotypeCaller's own gVCF,
not reblocked: see [HaplotypeCaller's un-reblocked gVCF](../user-guide/feature-sources.md#haplotypecallers-un-reblocked-gvcf).

Without `--regions`, the region BEDs are found beside the models (`regions/NAME.bed.gz`,
`.bed.bgz` or `.bed`), and each BED used is checked against its recorded digest when available.
Feature-region BEDs without an applicable recorded digest are used unchecked with a warning.
Policy-only BEDs without a policy digest remain unchecked without that warning: see
[Scoring](../user-guide/scoring.md).

```console
winnowr score --vcf sample.vcf.gz --gvcf sample.g.vcf.gz \
  --models models/snp.winnowr.json models/indel.winnowr.json -o sample.winnowr.vcf.gz
```

`score` scores only the calls on the models' contigs: the contigs of their training tables (the
`contigs` of each model file; see [Model files](../user-guide/model-files.md)). It writes the
calls on other contigs unchanged, with their FILTER and no new `WINNOWR_*` annotations. It then
warns, naming those contigs and the number of calls of the models' variant types on each (the ten
with the most calls, then how many more), and its closing summary line gives their total. Models
trained on tables extracted with `extract --contigs` (by default the autosomes `chr1` to
`chr22`) score only those contigs. To score other contigs, train on tables extracted from them;
for a train/test split by chromosome, extract every contig and restrict the training tables with
[`winnowr subset`](subset.md). `winnowr check-models --vcf` reports, before a run, the contigs an
indexed VCF has records on that the models were not trained on.

Models that record how their training reads were aligned are compared with how the reads were
aligned (the header of `--alignments` and the `--strlen` and `--pileup` tables, with
`--alignment-tags` applied over each, which must then agree): a difference is a warning, and with
`--strict-provenance` an error.
See [Alignment provenance](../user-guide/alignment-provenance.md).

Each evidence file a model reads rows from is opened once. A regular file's provenance is inspected before its rows are loaded, and its rows are then read from its start through the same handle, so replacing its path in between has no effect. Required FIFO or process-substitution inputs are opened only for their row read; their declarations contribute to the final model check before any calls are scored. The one exception is a path that is a regular file when `score` checks it but has been replaced by a pipe by the time it is opened: that pipe is opened (without waiting, which releases a producer waiting to write to it) and kept, unread, for its row read. An unknown-provenance error waits for a required stream that can supply it, but unrelated model checks still run early. Explicitly supplied regular sources can supply provenance even when no model needs their rows. If every model is legacy and records no provenance, otherwise unused sources are not inspected and required evidence skips provenance parsing and agreement while still validating its settings, column headers and rows.

Incomplete alignment-option inference produces a warning, or an error with `--strict-provenance`, on either the models or the scoring reads, even when both record the same incomplete marker. Supply the intended read settings with `--alignment-tags` and `options-inference=explicit` to assert them; this is a user declaration, not recovery of the original arguments. Models carrying incomplete provenance must be regenerated from explicitly declared training provenance. Unrelated tag overrides do not resolve uncertainty. A comparison with no comparable tags is reported as such, not as agreement, and does not itself introduce a strict-mode error.

`-t` is the total thread count, `--alignments` included: set it to the number of cores `score` may
use (e.g. the CPU count). With `--alignments`, the reads are measured while the models that do not
need them score, within `-t` threads; `-t 1` measures the reads, then scores. winnowr 0.1.2 and
earlier ran `score --alignments` on up to twice `-t` threads: if you passed `-t N/2` to stay
within N cores, pass `-t N` now. See [Performance tuning](../user-guide/performance.md#threads).

With `--alignments`, `--strlen-out` and `--pileup-out` also write the evidence measured as the
tables `winnowr strlen` and `winnowr pileup` write over the models' contigs with the models'
settings, for `extract`, or `score --strlen`/`--pileup` of models that do not need `--alignments`,
later. Each is an error unless a model uses that evidence. See [Keeping the evidence measured from the
reads](../user-guide/scoring.md#keeping-the-evidence-measured-from-the-reads).

## Usage

```console
# With strlen and pileup tables
winnowr score --vcf sample.vcf.gz --gvcf sample.g.vcf.gz --models snp.winnowr.json indel.winnowr.json \
  --regions segdups=segdups.bed.gz notinalldifficultregions=GRCh38_notinalldifficultregions.bed.gz \
  --strlen sample.strlen.tsv.gz --pileup sample.pileup.tsv.gz -o sample.winnowr.vcf.gz
# Measuring the reads while scoring, dropping only
winnowr score --vcf sample.vcf.gz --gvcf sample.g.vcf.gz --models snp.winnowr.json indel.winnowr.json \
  --regions segdups=segdups.bed.gz notinalldifficultregions=GRCh38_notinalldifficultregions.bed.gz \
  --alignments sample.cram --reference ref.fa --mode veto -o sample.winnowr.vcf.gz
# Measuring the reads while scoring, keeping the strlen and pileup tables
winnowr score --vcf sample.vcf.gz --gvcf sample.g.vcf.gz --models snp.winnowr.json indel.winnowr.json \
  --regions segdups=segdups.bed.gz notinalldifficultregions=GRCh38_notinalldifficultregions.bed.gz \
  --alignments sample.cram --reference ref.fa \
  --strlen-out sample.strlen.tsv.gz --pileup-out sample.pileup.tsv.gz -o sample.winnowr.vcf.gz
# Models trained with extract --feature-source vcf: no gVCF
winnowr score --vcf sample.vcf.gz --models snp.winnowr.json indel.winnowr.json \
  --regions segdups=segdups.bed.gz notinalldifficultregions=GRCh38_notinalldifficultregions.bed.gz \
  -o sample.winnowr.vcf.gz
```

## Options

```text
{{#include ../../_generated/cli/score.txt}}
```
