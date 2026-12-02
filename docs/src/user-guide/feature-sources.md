# Feature sources

Six features come from annotations that only HaplotypeCaller's gVCF mode writes: `mq`, `dp_norm`,
`qd`, `as_alt_frac`, `sor` and `n_alt`. Where a feature table takes them from is its *feature
source*. `extract --feature-source` (or `extract --alignments`) chooses it, the feature table and
the models trained on it record it, and `score` takes it from the models.

| source | the VCF needs | notes |
|--------|---------------|-------|
| `gvcf` (default) | FORMAT/GT; INFO/RAW_MQandDP, QUALapprox, VarDP and AS_RAW_MQ (e.g. kept from a reblocked `--dragen-mode` gVCF), or else the gVCF it was genotyped from (`--gvcf`: reblocked, or [HaplotypeCaller's own](#haplotypecallers-un-reblocked-gvcf)) | `sor` from FORMAT/SB |
| `alignments` (the default with `--alignments`) | FORMAT/GT, FORMAT/AD, FORMAT/PL, and FORMAT/SB or INFO/SOR | no gVCF; needs the reads (`--alignments`) and `--reference`, from which `mq`, `dp_norm` and `as_alt_frac` are measured; INFO/MQ is not read, and INFO/DP feeds only the `dp` feature |
| `vcf` | FORMAT/GT, FORMAT/AD, FORMAT/PL, INFO/MQ, INFO/DP, and FORMAT/SB or INFO/SOR | no gVCF or reads; `as_alt_frac` is missing |

The `alignments` and `vcf` sources are for a VCF without its gVCF, e.g. from GenotypeGVCFs or from
HaplotypeCaller run without `-ERC`. Neither is chosen in place of a missing gVCF: `alignments`
only with `--alignments`, and `vcf` only by `--feature-source vcf`. `extract` stops with an error
naming the fields the VCF header does not declare, and neither source takes `--gvcf`. Their
features are:

| feature | `gvcf` source | `alignments` source | `vcf` source |
|---------|---------------|---------------------|--------------|
| `mq` | √(RAW_MQandDP\[0\] / RAW_MQandDP\[1\]) | the root mean square MAPQ of the reads counted at the call | INFO/MQ |
| `dp_norm` | RAW_MQandDP\[1\] over the calls' median | the reads counted at the call, over the calls' median | INFO/DP over the calls' median |
| `qd` | QUALapprox / VarDP | FORMAT/PL\[0\] / VarDP as the `vcf` source computes it, but a zero VarDP is replaced with the reads counted at the call (below) | FORMAT/PL\[0\] / VarDP as ReblockGVCF computes it (below) |
| `as_alt_frac` | the ALT alleles' share of AS_RAW_MQ | the share of the summed squared MAPQs of the reads with a called ALT allele, among those with REF or a called ALT | missing |
| `sor` | StrandOddsRatio of FORMAT/SB | as the `vcf` source | of FORMAT/SB, or INFO/SOR where SB is missing |
| `n_alt` | the alleles of AS_RAW_MQ, less REF and `<NON_REF>` | as the `vcf` source | the ALT alleles a variant genotype calls (every ALT allele for other genotypes), less `<NON_REF>` |

For the `vcf` source, `dp_norm` divides INFO/DP by the calls' median INFO/DP, so a `--dp-median`
for models of the `vcf` source is the median INFO/DP that `extract` or `score` logs for the
sample's whole-genome calls (for the `alignments` source, the median number of reads counted,
logged the same way). `mq` is INFO/MQ where INFO/DP is positive, and missing where INFO/DP is zero
or missing, as the `gvcf` source's is where the RAW_MQandDP depth is zero; `extract` and `score`
count such calls in a warning.

VarDP is the depth ReblockGVCF divides by. ReblockGVCF first drops the ALT alleles the genotype does
not call, with their FORMAT/AD, so for a het or hom-alt genotype VarDP is the FORMAT/AD of the
reference and the called ALT alleles, summed, or FORMAT/DP when that sum is zero; for any other
genotype it is zero. A zero depth is replaced with INFO/DP, or 1 without it (for the `alignments`
source, with the number of reads counted at the call, or 1 without any, so `qd` does not depend on
INFO/DP). winnowr reads a
haploid genotype (e.g. `1` on chrX) as missing, so a haploid call takes INFO/DP, where GATK would
take the AD sum. INFO/QD is not read: GATK divides QUAL rather than PL\[0\], and replaces values of
35 or more with a random draw.

Records that lack a field the header declares lose only the features read from it: without
FORMAT/PL `qd` is missing, and without both FORMAT/SB and INFO/SOR `sor` is; `extract` and `score`
count them in warnings.

## HaplotypeCaller's un-reblocked gVCF

The `--gvcf` of the `gvcf` source may be HaplotypeCaller's own gVCF, as it wrote it: a pipeline can
give `extract` and `score` the VCF and that gVCF, with no ReblockGVCF run and no rewriting of the
annotations. That gVCF has RAW_MQandDP and AS_RAW_MQ, but not QUALapprox or VarDP (which
`ReblockGVCF -do-qual-approx` adds), and its AS_RAW_MQ has a value for every allele of the site,
including those the genotype does not call. winnowr tells the two apart by the gVCF's header: one
that declares neither QUALapprox nor VarDP is HaplotypeCaller's (ReblockGVCF always declares both),
and has them computed for every site; one that declares both has them read. One that declares only
one of them is an error, so a gVCF is never read at some sites and computed at others. Computing
them needs FORMAT/GT, FORMAT/PL and FORMAT/AD, and one sample.

At each variant site, winnowr computes what GATK 4.6's ReblockGVCF (`-do-qual-approx`, which reads
FORMAT/PL rather than posteriors unless given `--posteriors-key`) writes, of any ploidy:

- The site is a reference block, with no annotations, when the best genotype by FORMAT/PL (the
  smallest PL; of tied genotypes, the first in the VCF order) calls no ALT allele other than `*`
  (e.g. `0/0`), or calls `<NON_REF>`. So is a site without FORMAT/PL, with a missing value in it,
  or with one of the wrong length, and a site without FORMAT/GT.
- The call is HaplotypeCaller's genotype (FORMAT/GT); a genotype with a missing allele (e.g. `./1`
  or `./.`) is re-genotyped as the best genotype by FORMAT/PL, as ReblockGVCF does. A call of no
  ALT allele other than `*`, or of `<NON_REF>`, or of an allele the site does not have, is a
  reference block.
- ReblockGVCF keeps REF, the called alleles and `<NON_REF>`, and drops the other ALT alleles. When
  it drops any, it re-genotypes the call from the FORMAT/PL of the kept alleles, and the site is a
  reference block if that genotype is `0/0` or calls `<NON_REF>`.
- QUALapprox is FORMAT/PL\[0\] when no allele is dropped, and otherwise FORMAT/PL\[0\] less the
  smallest FORMAT/PL of the genotypes of the kept alleles.
- VarDP is the FORMAT/AD of REF and the called alleles, summed; where that is zero (or the site has
  no FORMAT/AD, or one with a missing value or of the wrong length), FORMAT/DP; where that is zero
  or missing, INFO/DP, or 1 without it.
- AS_RAW_MQ is cut to REF and the called alleles, so `as_alt_frac` and `n_alt` are of the called
  alleles only (a called `*` included, as for a reblocked gVCF). Without one AS_RAW_MQ value per
  allele of the site, `as_alt_frac` and `n_alt` are missing.
- RAW_MQandDP is as HaplotypeCaller wrote it.

`extract` and `score` count, in a warning, the calls at sites that are reference blocks (their
annotations are missing, as they would be with the reblocked gVCF). The values are ReblockGVCF's
everywhere but at:

1. Calls ReblockGVCF re-genotypes: those whose alleles are not all in the best genotype by
   FORMAT/PL (as `--dragen-mode` calls genotyped from their posteriors can be), which it calls as
   that genotype. winnowr keeps HaplotypeCaller's genotype, the one a VCF made of the gVCF's
   records carries. (GenotypeGVCFs re-genotypes from FORMAT/PL too, so a call of its VCF can have
   other alleles than the gVCF site's genotype; it then takes the site's annotations, and is
   counted in the warning about calls that took a site with other alleles.)
2. Spanning deletions: ReblockGVCF drops a called `*` whose spanning deletion it did not output
   (re-genotyping the call); winnowr keeps it, so QUALapprox, VarDP and `n_alt` count it.
3. Sites without RAW_MQandDP: ReblockGVCF fills it in from INFO/MQ and INFO/DP; HaplotypeCaller
   writes it at every variant site, and winnowr gives a site without it no annotations.

A call matches a site in HaplotypeCaller's representation of its alleles, or in the trimmed one
ReblockGVCF and GenotypeGVCFs write once they drop the uncalled alleles (e.g. `AT>A` of the site
`ATT>A,AT` called `0/2`).

The feature table records `gvcf_annotations: computed` (nothing when they were read), and a model
records its training tables' (`mixed` when they differ, which `train` warns about). The feature
source is `gvcf` either way, so a model trained on reblocked gVCFs scores calls with an
un-reblocked gVCF, and the other way around. `score`, `evaluate` and `stratify` then warn once per
run, naming the models trained on annotations obtained the other way, e.g.:

```text
models snp.winnowr.json, indel.winnowr.json were trained on gVCF annotations read from a reblocked
gVCF, but those of this run's calls (sample.vcf.gz) are computed from HaplotypeCaller's raw gVCF;
the values match except at calls ReblockGVCF re-genotypes, spanning deletions (`*`) it drops, and
sites without RAW_MQandDP; retrain the models on tables whose annotations were obtained the same way
to clear this warning
```

Models trained on tables extracted with HaplotypeCaller's gVCF record `computed`, so scoring with
them and that gVCF does not warn. A model trained on both (`mixed`) is never warned about.
`check-models` warns about a set of models some of which were trained on read annotations and some
on computed ones. Expect the warning for models trained on tables whose annotations were rewritten
from HaplotypeCaller's gVCF before winnowr read them (which record them as read). winnowr versions
before this one refuse a model that records `gvcf_annotations`, and read such a table as one whose
annotations were read.

```console
winnowr score --vcf sample.vcf.gz --gvcf sample.haplotypecaller.g.vcf.gz \
  --models snp.winnowr.json indel.winnowr.json -o sample.winnowr.vcf.gz
```

## Features measured from the reads

With `--alignments`, `extract` reads the sample's BAM or CRAM once, on `--contigs`, and counts at
each SNP and indel call (a record whose ALTs are all as long as REF, one of them substituting more
than one base, is not a call) the reads that:

- are mapped, primary, not duplicates, not supplementary and pass QC;
- have a MAPQ of at least 20 (and not 255, which means it is not available);
- overlap the call's REF bases, or the 5 bases on either side.

Their number is the call's depth, and `dp_norm` is that depth over the calls' median depth (or
`--dp-median`); `mq` is the root mean square of their MAPQs. By default at most 600 reads are
counted at a call: `extract` and `score` warn with the number of calls on each contig that reach
that cap, whose depth saturates at it, and so their `dp_norm` at the cap over the median (for
deeper data, `--alignment-settings maxreadsN` sets another cap: see below). For `as_alt_frac`, each read's allele is found by matching
it against every allele's haplotype, as GATK's `AS_RAW_MQ` compares reads with haplotypes:

- **The window.** Each ALT, trimmed of the bases it shares with REF, is an event that can often be
  placed elsewhere without changing the haplotype (an indel in a repeat, or the length change of a
  complex allele, which can be written at either edge of its substitutions, and whose inserted and
  deleted bases can be written as separate gaps, all of them or the first or last few; an MNP
  allele is read as a complex one). The span of those
  placements is the ALT's roll interval, and the record's window is the union of its ALTs' roll
  intervals and its REF. A record whose window is longer than 300 bases (a long repeat or REF) has no
  `as_alt_frac`.
- **The haplotypes.** REF and every ALT, called or not, are candidates, each with its bases over
  the window and the 4 bases between the window and each anchor (below). `*` and symbolic alleles
  such as `<NON_REF>` are not candidates.
- **The read.** The anchors are the 5th base before the window and the 5th after it. A read's
  bases between them are compared, wherever its aligner placed an indel among them. A read
  aligned at both anchors is compared with each candidate's whole haplotype. A read that is not
  aligned at one of them (it ends, is soft-clipped, or has a deletion there) is compared from the
  other anchor over the bases it has, its soft-clipped bases included, with as much of each
  haplotype: a read ending two bases past a SNP is read, as HaplotypeCaller reads it, and a read
  ending inside a repeat is uninformative if its bases match more than one candidate's (with more
  of the repeat than a shorter allele has, it matches a longer one alone). A read that does not
  reach the window from its anchor has no allele. A read aligned at
  neither anchor, or with a reference skip (`N`) at or between them, has no allele: if it is
  counted at the call (a read that skips the whole of its overlap with the call's REF and the 5
  bases on either side is not), it counts towards `mq` and `dp_norm` only.
- **The allele.** A read matching exactly one candidate has that allele (a base below base quality
  10, or `N`, matches any base); a read matching more than one is uninformative. A read matching
  none has the allele at the strictly smallest edit distance, if it is at most 2 (e.g. a read with
  a sequencing error, or a stutter read one repeat unit of one or two bases from the called
  allele; a unit of three or more bases is more than two edits); otherwise it has none.

Unit edit costs can tie where HaplotypeCaller's likelihoods would not: in `A>T,AT`, a read
inserting `A` is one edit from both REF and `AT`, and counts for neither (GATK would credit `AT`).
As ReblockGVCF keeps `AS_RAW_MQ` only for the ALT alleles the genotype calls (every ALT allele for a
hom-ref or missing genotype), `as_alt_frac` is of the reads with the reference or a called ALT
allele: reads with an uncalled ALT allele or no allele count towards `mq` and `dp_norm` only. For
example, in `CAAAAGT>CAAAGT,CAAAA` called `1/2`, a read deleting a GT from the GT run is `CAAAA`
however its CIGAR places the deletion in the run, and called `0/1` it is in neither sum. `*` is not a
candidate, so a read of it (a deletion from upstream) follows the same rule against the other
alleles: it counts for one only if it is uniquely nearest, within two edits. The soft-clipped bases
of a read whose alignment ends between the anchors are compared as any bases are, as far as the
other anchor, so a read whose clipped bases there are not the allele's (an adapter, or a chimeric
read) has an allele only if it is within two edits of one. Clipped bases past that anchor are not
compared. Indel records without a pure insertion or deletion allele (e.g. `CA>GTT,GA`) are read
too, though [`winnowr pileup`](../tools/pileup.md) gives them no row with its default allele
reader (`alleles=length`), and counts them only when its indel alleles are read the same way
(`alleles=haplotype`, for a record whose window is at most 300 bases; see [Pileup
features](pileup.md)).

A call at which no read is counted has no `mq` or `as_alt_frac`, and a `dp_norm` of 0. When more
than half of the calls have no read counted, their median depth is 0, and `dp_norm` is missing for
every call, those with reads too (models read it as missing); `extract` and `score` go on, and
`--dp-median` gives a depth to divide by instead. `extract` and `score` warn with the number of
calls without a read on each contig that the reads' header lists (so that, e.g., a CRAM with no
reads on one of the contigs shows). They stop with an error when a call's contig is not in the
reads' header, and when no read is counted at any call: the reads are of another sample, reference
or contigs, or none passes the settings.

`--alignment-settings` changes which reads are counted, as comma-separated settings over the
defaults (`mapq20,bq10,flank5,maxreads600`), each given at most once: `mapqN`, the lowest MAPQ a
read is counted at; `bqN`, the base quality below which a read base matches any allele's; `flankN`,
the flank (see below); and `maxreadsN`, the most reads counted at a call (from 1 to
285,925,104,992,708, so that the sums of squared MAPQs cannot overflow). For a VCF called in
DRAGEN mode, whose HaplotypeCaller counts reads from MAPQ 1, use `--alignment-settings mapq1`; for
deep data, e.g. `--alignment-settings mapq1,maxreads2000`. `mapqN`, `bqN` and `flankN` are written
as in `pileup --settings`, but `mapqN` means another thing there (the lowest MAPQ of the pileup's
high bin, where reads of every MAPQ are counted), and `pileup --settings` has no `maxreadsN`.

The settings are part of the feature source, which is recorded as e.g.
`alignments:mapq20,bq10,flank5`: tables measured with different settings are of different
sources. The cap is recorded only when it is not 600 (e.g.
`alignments:mapq1,bq10,flank5,maxreads2000`), and a source without one, including those of tables
and models from earlier versions, always means 600: `maxreads600` is the same source as none.
Extract the training and evaluation tables with the same cap; `score` measures the reads with the
cap the models record, and has no option to change it (`check-models` reports it in the models'
alignment settings). Earlier builds that read alignment sources reject a table or model that
records a cap: `maxreadsN` is an unknown alignment setting there.

The cap applies only to the read-measured annotations (`mq`, `dp_norm` and `as_alt_frac`, and `qd`
where it takes the reads counted). Pileup evidence still counts at most 600 reads at a site's
alleles (and records a 601st read as overflow), and repeat-length evidence still measures at most
600 reads, whatever the cap. When `score` measures the annotations and the pileup evidence in one
pass, the annotations go on counting reads after the pileup evidence is full, or stop before it,
without changing the pileup counts. A cap below 600 changes the features. When no pileup evidence
is measured, the pass counts no pileup evidence and has no pileup cap: it closes a call once its
annotation sums are full, so a cap below 600 reads fewer reads. When the pileup evidence is measured
in the same pass (its `bqN` and `flankN` are the alignment settings'), a call is read until both its
pileup counts and its annotation sums are full; otherwise the annotations' pass stops at its cap,
and the pileup evidence is read in a pass of its own.

The flank sets both the bases beside a call within which a read counts, and how far beyond each
end of the allele window the anchors are, between which a read is compared with each allele.
HaplotypeCaller takes the reads within 2 bases of a variant; the default flank is 5, the pileup's,
so that one pass over the reads measures both (see below). In the comparison below, `flank2` gave
slightly closer `mq` (71.6% of calls equal, against 66.4% with `flank5`, at `mapq1`).

These are the reads as they are aligned, so the values approximate HaplotypeCaller's, which
reassembles and downsamples the reads and assigns reads to alleles by likelihood; both count the
two reads of an overlapping mate pair. See [How close the sources are](#how-close-the-sources-are).

`extract --alignments` measures only the six features above. Repeat-length and pileup features
still come from `winnowr strlen` and `winnowr pileup` tables (`extract --strlen`, `--pileup`).
With `--alignments`, `--reference` is the reads' reference; it is also used to left-align indels
when promote labels are extracted (`--truth-vcf`).

## One source per model

The values of the sources differ, so a model scores only calls whose features come from its own
source:

- `train` stops with an error when its tables are of different sources, and the model records
  theirs (`feature_source` in the model file, not written for `gvcf`).
- `score` derives the calls' features from the models' source, and stops with an error when the
  models' sources differ. For `vcf` and `alignments` models it needs no gVCF, and ignores `--gvcf`
  with a warning. For `alignments` models it needs `--alignments` and `--reference`, and measures
  the reads with the models' settings before any model scores. Models with pileup features get
  their allele read counts from the same pass over the reads, unless the pileup's base quality or
  flank is not the alignment settings' (the reads are then read once for each). `--strlen` and
  `--pileup` tables cannot be given with `--alignments`, so such models' repeat-length and pileup
  evidence is measured from the reads too.
- `evaluate` and `stratify` stop with an error when the table is of another source than a model.

Feature tables have no format version, and winnowr versions before feature sources ignore the
`feature_source` a table records: they read a `vcf` table as a `gvcf` one, without an error, and a
model they train on it records no source, so it would score calls with `gvcf` features. Extract,
train and score a model's tables with one winnowr version that has feature sources. (Those versions
refuse a `vcf` model, whose `feature_source` key they do not know.) The same holds for the
`alignments` source.

Extract every training and evaluation table the same way:

```console
# From the VCF and the reads
winnowr extract --vcf HG001.vcf.gz --alignments HG001.cram --reference GRCh38.fa \
  --happy HG001.happy.vcf.gz -o HG001.parquet
winnowr score --vcf sample.vcf.gz --alignments sample.cram --reference GRCh38.fa \
  --models snp.winnowr.json indel.winnowr.json -o sample.winnowr.vcf.gz

# From the VCF alone
winnowr extract --vcf HG001.vcf.gz --feature-source vcf --happy HG001.happy.vcf.gz -o HG001.parquet
winnowr score --vcf sample.vcf.gz --models snp.winnowr.json indel.winnowr.json -o sample.winnowr.vcf.gz
```

## How close the sources are

### The `vcf` source

#### Native INFO/MQ and INFO/SOR

A separate comparison genotyped a real 30x HG002 reblocked gVCF on chr20 with GenotypeGVCFs.
The default output contained native INFO/MQ and INFO/SOR, with no FORMAT/SB values. A second
GenotypeGVCFs run with `-A StrandBiasBySample` retained four numeric SB counts at every call, so
every baseline `sor` came from FORMAT/SB rather than INFO/SOR. The two
outputs had identical CHROM, POS, REF, ALT and GT at all 122,440 calls. No MQ or SOR values
were synthesized. The baseline joined the original gVCF for its raw annotations; 18 calls used
the documented fallback to the first gVCF site at their position with other alleles.

Extracted with winnowr `40ac9b3` (whose extraction code is unchanged at `f73d4c7`), the tables
had no missing values for these five features:

| feature | equal | median absolute difference | 99th percentile | maximum |
|---------|-------|----------------------------|-----------------|---------|
| `mq` | 69.8% | 0 | 0.0048201 | 0.0050004 |
| `dp_norm` | 100% | 0 | 0 | 0 |
| `qd` | 99.87% | 0 | 0 | 65.8333 |
| `sor` | 0% | 0.00024185 | 0.00049378 | 0.00049994 |
| `n_alt` | 99.87% | 0 | 0 | 1 |

Every MQ difference fits GenotypeGVCFs' two-decimal rounding plus VCF Float32 decoding;
every SOR difference fits its three-decimal rounding. This includes 554 calls with an SB total
of at most two, 550 of them nonzero: `StrandOddsRatio` uses a minimum count of zero, unlike
`FisherStrand`'s two. QD and n_alt each differ at 163 calls; these features remain approximations,
not interchangeable training inputs across sources.

The genotyper was a local GATK 4.7.0.0 development build from a clean source checkout, with
HTSJDK 5.0.2 and Java 17.0.18. It was not an official GATK release. RMSMappingQuality, StrandOddsRatio and
StrandBiasTest were unchanged from GATK 4.6.2.0; GenotypeGVCFs' relevant source differences
concerned somatic calling and GenomicsDB setup, neither used here. The decoder dependency does
differ from that release's HTSJDK 4.2.0, so this validates this build and dataset, not every
upstream release or caller.

To reproduce, install `bcftools` and a Java runtime compatible with your GATK JAR on `PATH`.
Use a real indexed gVCF and the matching reference FASTA, with its `.fai` index and GATK sequence
dictionary (`.dict`). Build the opt-in library tests and pass the test executable printed by
Cargo to the script:

```console
cargo test --release --lib --locked --no-run
bash scripts/validate-native-info.sh /path/to/gatk.jar GRCh38.fa sample.g.vcf.gz \
  /path/to/winnowr /path/to/winnowr-libtest /scratch/new-native-comparison chr20
```

The script preserves both generated VCFs, checks call keys and absence of SB in the default
output, extracts both feature tables, and reports finite-pair counts and missingness before
summarizing differences. Empty comparisons or no finite paired MQ/SOR observations fail.
Generated data and logs belong outside the repository.

#### Historical synthesized-MQ control

The historical chr20 comparison of a 30x whole-genome HG002 sample (123,031 calls) used a VCF
retaining FORMAT/SB and the paired reblocked gVCF. Its INFO/MQ was synthesized from that gVCF's
RAW_MQandDP and rounded to two decimals. The results below are a control for shared SB handling
and MQ rounding, **not independent validation of native INFO/MQ or the INFO/SOR fallback**:
`sor` is read from FORMAT/SB on both sides, and `mq` is derived from the same gVCF on both sides.

| feature | equal | median | 99th percentile | maximum |
|---------|-------|--------|-----------------|---------|
| `mq` | 69.7% | 0 | 0.0048 | 0.005 |
| `dp_norm` | 100% | 0 | 0 | 0 |
| `qd` | 99.93% | 0 | 0 | 18.5 |
| `sor` | 100% | 0 | 0 | 0 |
| `n_alt` | 99.96% | 0 | 0 | 1 |
| `as_alt_frac` | missing for the `vcf` source | | | |

INFO/DP equalled the gVCF's RAW_MQandDP depth at every call. The 91 calls (0.07%) whose `qd` or
`n_alt` differ are hom-alt calls whose PL\[0\] GenotypeGVCFs recomputed, calls with a `*` allele,
which their gVCF site lacks, and calls that took a gVCF site with other alleles.

To repeat the comparison on other data, extract the same calls with each source and compare the
two tables' feature columns call by call (the tables have the same rows, in the same order):

```console
# A copy of the VCF without raw annotations, so that both sources' tables take them from the gVCF
# (extract reads a VCF's own raw annotations in place of --gvcf when it has them)
bcftools annotate -x INFO/RAW_MQandDP,INFO/QUALapprox,INFO/VarDP,INFO/AS_RAW_MQ \
  -Oz -o sample.noraw.vcf.gz sample.vcf.gz
tabix sample.noraw.vcf.gz
# Only if the VCF has no INFO/MQ: add it from the gVCF's RAW_MQandDP, as GenotypeGVCFs computes it.
# The gVCF site is chosen as extract chooses it (the first site at the call's position with the
# call's REF and every ALT but `*`, or else the first site there), and MQ is left missing where
# that site's depth is 0.
bcftools query -r chr20 -e 'INFO/RAW_MQandDP="."' \
  -f 'G\t%CHROM\t%POS\t%REF\t%ALT\t%INFO/RAW_MQandDP\n' sample.g.vcf.gz > sites.tsv
bcftools query -r chr20 -f 'V\t%CHROM\t%POS\t%REF\t%ALT\n' sample.noraw.vcf.gz \
  | cat sites.tsv - \
  | mawk -F'\t' '
      $1 == "G" { k = $2 FS $3; i = ++n[k]; ref[k, i] = toupper($4); alt[k, i] = "," toupper($5) ","
                  raw[k, i] = $6; next }
      { k = $2 FS $3; pick = n[k] ? 1 : 0; m = split(toupper($5), a, ",")
        for (i = 1; i <= n[k]; i++) {
          if (ref[k, i] != toupper($4)) continue
          ok = 1; for (j = 1; j <= m; j++) if (a[j] != "*" && !index(alt[k, i], "," a[j] ",")) ok = 0
          if (ok) { pick = i; break } }
        if (!pick) next
        split(raw[k, pick], d, ",")
        if (d[2] > 0) printf "%s\t%s\t%s\t%s\t%.2f\n", $2, $3, $4, $5, sqrt(d[1] / d[2]) }' \
  | bgzip > mq.tab.gz
tabix -s1 -b2 -e2 mq.tab.gz
echo '##INFO=<ID=MQ,Number=1,Type=Float,Description="RMS Mapping Quality">' > mq.hdr
bcftools annotate -a mq.tab.gz -c CHROM,POS,REF,ALT,INFO/MQ --pair-logic exact -h mq.hdr \
  -Oz -o sample.mq.vcf.gz sample.noraw.vcf.gz
tabix sample.mq.vcf.gz
# The two feature tables (use sample.noraw.vcf.gz for the vcf source if the VCF already has INFO/MQ)
winnowr extract --vcf sample.noraw.vcf.gz --gvcf sample.g.vcf.gz --contigs chr20 -o gvcf.parquet
winnowr extract --vcf sample.mq.vcf.gz --feature-source vcf --contigs chr20 -o vcf.parquet
```

The numbers above are, for each feature, the share of calls whose values are equal and the median,
99th percentile and maximum of the absolute differences over the calls where both are finite.

### The `alignments` source

On the 123,031 calls of the historical control above (its VCF retained FORMAT/SB), with the
sample's CRAM, the `gvcf` and `alignments` sources agree as follows.
The VCF was called in DRAGEN mode, so the reads were measured with
`--alignment-settings mapq1`; the second table is of the default settings (`mapq20`), which do
not match this VCF's caller. The "missing" column counts calls with a `gvcf` value and no
`alignments` one.

| feature (`mapq1`) | equal | median | 90th percentile | 99th percentile | maximum | missing |
|-------------------|-------|--------|-----------------|-----------------|---------|---------|
| `mq` | 66.4% | 0 | 0.79 | 3.7 | 48.4 | 23 |
| `dp_norm` | 1.4% | 0.045 | 0.12 | 2.1 | 15.8 | 0 |
| `as_alt_frac` | 56.9% | 0 | 0.048 | 0.52 | 1 | 359 |
| `qd` | 99.93% | 0 | 0 | 0 | 18.5 | 0 |
| `sor` | 100% | 0 | 0 | 0 | 0 | 0 |
| `n_alt` | 99.96% | 0 | 0 | 0 | 1 | 0 |

| feature (`mapq20`) | equal | median | 90th percentile | 99th percentile | maximum | missing |
|--------------------|-------|--------|-----------------|-----------------|---------|---------|
| `mq` | 65.5% | 0 | 3.0 | 10.7 | 46.4 | 1,174 |
| `dp_norm` | 1.1% | 0.040 | 0.22 | 1.6 | 16.1 | 0 |
| `as_alt_frac` | 54.3% | 0 | 0.051 | 0.53 | 1 | 1,620 |

`sor` and `n_alt` are derived as the `vcf` source derives them, and so is `qd` but for its
zero-VarDP fallback; they differ from the `gvcf` source as the `vcf` source's do in that control
(above). For the read-measured features, with `mapq1`:

- `mq` is within 1 of the gVCF's at 92.4% of calls, and within 5 at 99.4%.
- `dp_norm` is within 0.1 at 86.5% of calls, and within 0.25 at 95.6%. It is rarely equal because
  the two depths have different medians (33 reads in the gVCF, 36 counted from the reads: a read is
  counted when it overlaps the 5 bases beside a call, where HaplotypeCaller takes 2, and
  HaplotypeCaller drops reads that winnowr counts, e.g. in reassembly). The large differences are
  where HaplotypeCaller downsamples: in the satellite repeats beside the chr20 centromere the gVCF
  records 30 to 50 reads at calls where 600 (the most counted by default) overlap; 353 calls reach
  that cap.
- `as_alt_frac` is within 0.05 at 90.3% of calls, and within 0.1 at 94.4%, with the length-based
  reader that the haplotype reader replaced (see below for the current reader).
- With `mapq20` on this DRAGEN-mode VCF, the 1,174 calls without `mq` are those where every read
  has a MAPQ below 20; their `dp_norm` is 0.

Both measurements logged version `0.1.2-9f83008f6215-dirty`: revision `9f83008f6215`
with uncommitted changes. That version does not identify an exact reproducible source snapshot;
the tables describe that development build, not the current allele matching.

#### `as_alt_frac` with the haplotype reader

The allele sums were remeasured when the haplotype reader (above) replaced the length-based one,
on the same sample's chr20 calls (123,031) and on its calls on chr1 to chr22 and chrX (4,955,428),
with `--alignment-settings mapq1`. Agreement with the `gvcf` source's `as_alt_frac` is over the
calls where both have a value: the Pearson correlation, the mean absolute difference and the share
within 0.05. "Nearest off" is the haplotype reader without its nearest-allele step (exact matches
only), measured to decide whether to keep that step.

| reader (chr1-22, X) | calls | with a value | correlation | mean difference | within 0.05 |
|---------------------|-------|--------------|-------------|-----------------|-------------|
| length-based, SNPs | 4,002,393 | 4,000,842 | 0.987 | 0.0090 | 96.9% |
| haplotype, SNPs | | 4,000,402 | 0.986 | 0.0088 | 97.2% |
| nearest off, SNPs | | 3,948,991 | 0.935 | 0.0261 | 93.7% |
| length-based, indels | 953,035 | 892,872 | 0.825 | 0.0792 | 71.4% |
| haplotype, indels | | 950,423 | 0.852 | 0.0610 | 77.1% |
| nearest off, indels | | 922,488 | 0.827 | 0.0761 | 75.0% |

On the 878,074 indel calls where all three have a value, the haplotype reader agrees best
(correlation 0.887, mean difference 0.052, 78.7% within 0.05, against 0.836, 0.076 and 71.8% for
the length-based reader and 0.838, 0.073 and 75.5% without the nearest-allele step), and it gives
a value at 57,551 more indel calls (records without a pure insertion or deletion allele, and reads
the old windows did not anchor). chr20 alone gives the same ordering. The `pileup` rows on chr20
(read with the default `alleles=length`) were identical before and after.

Reads whose alignment ends between the anchors, and their soft-clipped bases, account for much of
that agreement. Reading only the reads aligned at both anchors, the haplotype reader agreed less
closely on SNPs (93.2% within 0.05, correlation 0.977) than the length-based one, which took every
read with the SNP's base: about 5% of the reads HaplotypeCaller counts at a SNP end within 5 bases
of it, and even at SNPs with no other call within 50 bases, 95.3% were within 0.05 on chr20,
against 99.0% with the length-based reader. Indels gained
from the soft-clipped bases, which HaplotypeCaller also reads: a read ending a few bases past an
indel is often aligned without a gap and clipped there. On chr20, 68.1% of indels were within 0.05
with only the reads aligned at both anchors, 67.7% with the reads ending between the anchors but
not their soft-clipped bases, and 74.9% with those bases. Where calls are within a few bases of each other, HaplotypeCaller's
haplotype is several records and a read's aligner may write it otherwise (e.g. as one insertion),
so a read can be more than two edits from every allele of one record: SNPs with another call
within 5 bases agree least (83.8% within 0.05 on chr20, 81.5% with the length-based reader).

To compare the current implementation with the `gvcf` table, extract a separate table for each
MAPQ threshold and compare them as above:

```console
winnowr extract --vcf sample.vcf.gz --alignments sample.cram --reference GRCh38.fa \
  --alignment-settings mapq1 --contigs chr20 -o alignments-mapq1.parquet
winnowr extract --vcf sample.vcf.gz --alignments sample.cram --reference GRCh38.fa \
  --alignment-settings mapq20 --contigs chr20 -o alignments-mapq20.parquet
```

Train and score with the same source and settings, as `train` and `score` require: the
differences above are between sources, not between runs of one.
