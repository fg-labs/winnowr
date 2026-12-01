# stratify

Reports models' decisions, outcomes, F1 and P(keep) calibration by benchmark stratum for a sample
with two truth sets, and optionally within named regions such as the GIAB stratifications. See
[Evaluating and stratifying](../user-guide/evaluating.md).

Its policy reads the not-difficult regions as `score`'s does: the `--regions
notinalldifficultregions=PATH` BED, else `regions/notinalldifficultregions.bed.gz` (`.bed.bgz`,
`.bed`) beside the models, checked against the digest the models record (`train
--policy-regions`). The models' region features come from the table, whose region BED digests are
compared with the models': a difference is an error, and a table that records none is not
checked (a warning). `--allow-region-mismatch` makes a different BED a warning; models that
record different digests of one region are still an error.

A table whose gVCF annotations were obtained otherwise than some models' training tables' (read
from a reblocked gVCF for one, computed from HaplotypeCaller's un-reblocked gVCF for the other) is
scored with one warning naming those models (not models trained on both); see
[HaplotypeCaller's un-reblocked gVCF](../user-guide/feature-sources.md#haplotypecallers-un-reblocked-gvcf).

## Usage

```console
winnowr stratify --models snp.winnowr.json snp-promote.winnowr.json \
  --truth-names v421 v5q --tables HG002.v421.parquet HG002.v5q.parquet \
  --truth-beds HG002.v421.bed HG002.v5q.bed --happy HG002.v421.happy.vcf.gz HG002.v5q.happy.vcf.gz \
  --regions notinalldifficultregions=GRCh38_notinalldifficultregions.bed.gz \
  --stratification stratifications.tsv -o HG002.snp
```

## Options

```text
{{#include ../../_generated/cli/stratify.txt}}
```
