# Pileup features

HaplotypeCaller ignores reads below its minimum MAPQ (1 in DRAGEN mode). When an aligner places one
allele's reads at a site with MAPQ 0 (e.g. reads ALT-projected onto the primary assembly, or from a
paralogous copy), a call made from the other reads can have the wrong zygosity, and nothing in the
VCF shows it. *Pileup* features count each allele's reads at every MAPQ, so a model can see them.

## Counting the reads: `winnowr pileup`

```console
winnowr pileup --vcf sample.vcf.gz --alignments sample.cram --reference ref.fa -o sample.pileup.tsv.gz
```

For every SNP and indel record (of any FILTER) whose POS is in `--regions` (by default the
autosomes `chr1` to `chr22`), `pileup` counts the reads supporting its reference allele, an
alternate allele, or neither, in three MAPQ bins: 0, 1-19 and 20 or more. Reads of every MAPQ are
counted; unmapped, secondary, supplementary, duplicate and QC-failed reads are not. At most 600
reads are counted per site: the cap takes the first 600 such reads overlapping the site, before
their allele and base quality are checked, so at a very deep site the reads that support no allele
use up some of it, and the counts can be lower than the depth.

- A SNP's allele is the read's base at it, counted at base quality 10 or more, or when the read
  has no base qualities (`*` in QUAL).
- An indel's allele is the read's length change across the indel's repeat tract (as `strlen`
  measures it, from reads aligned on five flank bases outside it), so an indel placed anywhere in
  the tract counts. When an indel record also has an alternate allele as long as the reference
  (e.g. `A>T,AT`), a read with no length change is told apart by its bases where that allele
  differs.
- Both reads of a fragment whose mates overlap the call are counted.
- Records of other types (e.g. MNPs), and indels without a pure insertion or deletion allele, get
  no counts (but see `alleles=haplotype` below).

`--settings` changes the counting, as comma-separated settings over the defaults
`mapq20,bq10,flank5`: `mapqN` (the lowest MAPQ of the high bin), `bqN` (the minimum base quality of
a SNP base; with `alleles=haplotype`, an indel read's base below it matches any base) and `flankN`
(the aligned flank bases an indel read needs on each side of the repeat tract, at most 10000; with
`alleles=haplotype`, how far outside the indel's window the anchors are). A fourth setting,
`alleles=length|haplotype` (default `length`, which is not written), chooses how an indel record's
alleles are read: `length` as above, `haplotype` by matching each read against every allele's
haplotype (see below). The settings are written at the top of the table and kept in the feature
table; a build from before `alleles` rejects a table or model that records it.

### Reading indels by their haplotypes: `alleles=haplotype`

With `alleles=haplotype`, an indel record's alleles are read as the read-measured annotations read
them (see [Feature sources](feature-sources.md)): each read is compared with every allele's
haplotype between two anchors, `flankN` bases outside the window over which the indel can be
placed. SNP records are counted as before.

- A read that matches REF alone is a reference read, and one that matches only ALT alleles (one,
  or several) is an alternate read. A read that matches no allele exactly is the allele nearest to
  it, if that is within two edits: one nearest to REF alone is a reference read, and one nearest
  to ALT alleles alone (one, or several equally) an alternate read (e.g. a read inserting `TG` at
  `A>AT,AG`, one edit from each ALT and two from REF). This follows GATK's `AD` rule (a read
  counts only for the one allele it favours) over the pileup's alleles: the ALTs share one count,
  so a read tied between ALTs favours it over REF. The read-measured annotations, which are kept
  per ALT, leave such a read out, as `AD` does.
- A read that is as near to REF as to an ALT (matching both exactly, or at the same distance
  within two edits) is not counted (as GATK's `AD` leaves out reads informative of no single
  allele). So a read of the ALT's length but another base, within two edits of REF and the ALT
  alike (e.g. a read inserting `G` at `C>CT`, one edit from each), is not counted, where the
  length reading counts it as the ALT; nor is a read ending inside the repeat whose bases both
  alleles have.
- A read aligned at both anchors that is more than two edits from every allele is "other". An
  indel read of the ALT's length but other bases is "other" only when it is more than two edits
  from every allele (e.g. a read inserting `AAA` at `C>CTTT`); the length reading counts it as the
  ALT either way.
- A stutter read follows the same rules. One that matches an allele exactly is that allele, even
  when it is one repeat unit off another (e.g. a read without the inserted A at `C>CA` matches REF
  exactly, and is a reference read). One that matches no allele exactly is the allele nearest to
  it within two edits. For repeat units of one or two bases, a read one unit off an allele is
  within two edits of it, and so is that allele when no other allele is as near (e.g. a read
  inserting two As at `C>CA` in an A run is one edit from the ALT and two from REF, so an
  alternate read, where the length reading counts it as "other"). For longer units it is three or
  more edits from that allele, so it is "other" (if aligned at both anchors) unless it is within
  two edits of another allele.
- A read that is not aligned at an anchor (its alignment ends, is soft-clipped, or has a deletion
  there) is compared from its other anchor on, and is counted only if it is an allele by the rules
  above (matching it, or nearest to it within two edits): never as "other".
- A base below `bqN`, or an `N`, matches any base, rather than leaving the read uncounted. An
  aligned `=` in SEQ is the reference base; an inserted or soft-clipped `=` is compared as written,
  so it is a mismatch unless its quality is below `bqN`. A read without bases (`*` in SEQ) is not
  counted.
- An indel record without a pure insertion or deletion allele (e.g. `CA>GTT`) is counted, unless
  its window is too long (see below), when it gets no counts as with `alleles=length`.
- A record whose alleles can be placed over more than 300 bases (a long repeat) is read as with
  `alleles=length`: by its length change if it has a pure insertion or deletion allele, and
  otherwise not counted. This is the only case read by length: `pileup` stops with an error at a
  record whose REF runs past the end of its contig, and `flankN` is at least 1.
- The reads counted towards the 600 cap are those overlapping the anchors.

## Training and scoring

Give each sample's pileup table to `extract --pileup`, then train with `--pileup-features`:

```console
winnowr extract --vcf HG001.vcf.gz --gvcf HG001.g.vcf.gz --happy HG001.happy.vcf.gz \
  --pileup HG001.pileup.tsv.gz --regions segdups=segdups.bed.gz -o HG001.parquet
winnowr train --tables HG001.parquet HG005.parquet HG006.parquet HG007.parquet \
  --sample-groups HG005,HG006,HG007 --variant-type snp --pileup-features -o snp
```

The model gets the counts and fractions of them (`pu_*`, e.g. `pu_ref_frac`, the reference reads'
share of the reference and alternate reads at any MAPQ), and records the settings. Such a model
needs pileup evidence measured with those settings: `score` stops with an error without `--pileup`
tables or `--alignments`, and `score`, `evaluate` and `stratify` stop with an error when the
settings differ. Models trained without `--pileup-features` neither need nor read it. With
`--alignments`, `score --pileup-out` keeps the counts it measured as the table `winnowr pileup` would
write (see [Scoring](scoring.md#keeping-the-evidence-measured-from-the-reads)).
