# Model files

`winnowr train` writes one model per file, named `<name>.winnowr.json` (`train` appends
`.winnowr.json` to `-o` when it is missing). The file is a JSON object holding winnowr's model
information and, under `booster`, the XGBoost booster in XGBoost's JSON format. `score`,
`evaluate` and `stratify` refuse a model file whose name does not end in `.winnowr.json`.

## What a model records

| key                  | what it holds                                                                  |
|----------------------|--------------------------------------------------------------------------------|
| `format_version`     | the model format version, 3                                                    |
| `variant_type`       | `snp` or `indel`                                                               |
| `task`               | `genotype` (scores PASS calls) or `promote` (scores non-PASS calls)            |
| `features`           | the ordered feature names                                                      |
| `region_names`       | the region BEDs the features use, which `score` must get under the same names  |
| `thresholds`         | a genotype model's cross-validated thresholds per mode (`genotyper`, `veto`)   |
| `promote_thresholds` | a promote model's cross-validated thresholds                                   |
| `training_samples`   | the training sample names                                                      |
| `contigs`            | the contigs the training calls came from (of every training table)             |
| `reference_contigs`  | the lengths of those contigs in the reference the calls were made on           |
| `params`             | the training parameters, including the thread count                            |
| `stutter`            | the stutter model of a model with repeat-length features                       |
| `regenotype`         | whether the model has the re-genotype class                                    |
| `strlen_settings`    | the read settings of the repeat-length evidence it was trained on              |
| `pileup_settings`    | the settings of the pileup evidence it was trained on                          |
| `feature_source`     | `vcf` for a model trained on features derived from the VCF, `alignments:` and the read settings for one trained on features measured from the reads too (see [Feature sources](feature-sources.md)); absent for `gvcf` |
| `gvcf_annotations`   | `computed` for a `gvcf`-source model whose training tables' QUALapprox, VarDP and AS_RAW_MQ were computed from HaplotypeCaller's un-reblocked gVCF, `mixed` when some were and some were read (see [HaplotypeCaller's un-reblocked gVCF](feature-sources.md#haplotypecallers-un-reblocked-gvcf)); absent when read |
| `region_digests`     | the digest of each region BED the features use, by name, as the training tables record it: an object of `sha256` (of the merged intervals as text), `intervals` and `bases`; absent when unknown |
| `policy_region_digests` | the digest of each region BED of the decision policy (`train --policy-regions`, today only `notinalldifficultregions`); absent when none was given |
| `alignment`          | how the training reads were aligned: an object of tags (e.g. `{"aligner": "bwa-mem3", "alt-project": "primary", ...}`, see [Alignment provenance](alignment-provenance.md)); absent when unknown |
| `winnowr_version`    | the winnowr version that trained it                                            |
| `xgboost_version`    | the XGBoost version that trained it                                            |

A threshold of 1.01 means the model never takes that action. `params` records `unfixable_flips`
and `cv_folds` only when they are not the defaults, and `refit_final` only when the model was
refitted.

## Compatibility

[`winnowr check-models`](../tools/check-models.md) runs these checks (all but the booster's) on a
set of models, without scoring, and reports every problem. When it loads a model, winnowr checks:

- **Format version.** This winnowr reads format version 3 only, and refuses other versions:
  train new models with `winnowr train`.
- **winnowr version.** A model trained by another winnowr version (comparing package versions,
  not git commits) loads with a warning.
- **Reference.** `score` stops with an error when a contig the model was trained on is missing from
  the VCF's header or has another length there; `evaluate` and `stratify` stop with an error when a
  contig the feature table records has another length than in the model. A model that records no
  reference contigs is not checked, with a warning.
- **Region names.** `score` stops with an error when a region name the model uses is neither
  given to `--regions` nor found beside the models as `regions/NAME.bed.gz`, `.bed.bgz` or `.bed`.
- **Region BEDs.** `score` checks each region BED it uses (given or found) against the model's
  `region_digests` and `policy_region_digests`: a different BED is an error, unless
  `--allow-region-mismatch` (which does not cover models recording different digests of one
  region: an error). The digest is of the merged intervals, so a BED compressed, sorted or
  split otherwise is the same BED. A model that records none (as models of older winnowr versions)
  is not checked; older winnowr versions refuse a model that records digests. `evaluate` and
  `stratify` compare the feature table's digests with the model's.
- **Evidence settings.** A model with repeat-length features scores only strlen evidence measured
  with its `strlen_settings`, and a model with pileup features only pileup evidence measured with
  its `pileup_settings`. Models that record no strlen settings are read as measured with
  any MAPQ and two flank bases (`strlen --reads legacy`).
- **Feature source.** A model scores only features of its `feature_source` (absent for the
  default, `gvcf`), read settings included for a `alignments` source; older winnowr versions
  refuse a model of another source, but read its feature tables as `gvcf`. See
  [Feature sources](feature-sources.md).
- **gVCF annotations.** `score`, `evaluate` and `stratify` warn, once per run, when the calls' or
  table's `gvcf_annotations` differ from some models' (not for a `mixed` model); retraining on
  tables whose annotations were obtained the same way clears it. Older winnowr versions refuse a
  model that records `computed` or `mixed`. See
  [HaplotypeCaller's un-reblocked gVCF](feature-sources.md#haplotypecallers-un-reblocked-gvcf).
- **Alignment provenance.** `score` compares the model's `alignment` with how the reads were
  aligned, and warns where they differ (an error with `--strict-provenance`). A model that records
  none (as models of older winnowr versions) is not checked; older winnowr versions refuse a model
  that records one. See [Alignment provenance](alignment-provenance.md).
- **Consistency.** The booster must have the model's features, in order, and its number of classes.

The models given to one `score` run must be trained on the same contigs, with at most one genotype
and one promote model per variant type.

## Contigs

A model scores only calls on its `contigs`, the contigs of its training tables: `score` writes the
calls on other contigs unchanged and warns naming them and the number of calls on each (of the
models' variant types; see
[score](../tools/score.md)). `reference_contigs` records the lengths of those same contigs only,
not of every contig in the reference, so a model cannot say which other contigs its reference has.
A table extracted with `extract --contigs` (by default `chr1` to `chr22`) records only those
contigs, and so does a model trained on such tables. For a train/test split by chromosome, extract
every contig and restrict the training tables with [`winnowr subset`](../tools/subset.md), which
keeps the table's contigs (a model trained on it scores all of them), rather than extracting the
training chromosomes alone. [`winnowr check-models --vcf`](../tools/check-models.md) warns
(`contigs_unscored`) when an indexed VCF has records on contigs the models were not trained on.
