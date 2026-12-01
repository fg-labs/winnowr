//! Builds a sample's feature table from its VCF, gVCF and region BEDs.

use std::path::Path;

use anyhow::{Result, bail};

use crate::alignment_provenance::AlignmentProvenance;
use crate::common::PhaseTimer;
use crate::features::derive_features;
use crate::labels::{HappyPassOnly, attach_labels, check_label_join, read_happy_labels};
use crate::pileup::PileupTables;
use crate::pileup_features::add_pileup_features;
use crate::promote_labels::{attach_promote_labels, read_truth_variants};
use crate::raw_records::{AnnotationInputs, RawRecords, extract_raw_records};
use crate::regions::RegionSet;
use crate::repeat_features::add_strlen_features;
use crate::strlen::StrlenTables;
use crate::table::{FeatureTable, FeatureTableInfo};
use crate::vcf::VcfSummary;

/// The truth inputs that label a feature table.
#[derive(Debug, Clone, Copy, Default)]
pub struct TruthInputs<'a> {
    /// The hap.py output VCF (vcfeval engine, preferably `--pass-only`; see `happy_pass_only`),
    /// which labels PASS calls.
    pub happy: Option<&'a Path>,
    /// Whether hap.py was run with `--pass-only` (see [`attach_labels`]).
    pub happy_pass_only: HappyPassOnly,
    /// The truth VCF; with `truth_bed` and `happy`, labels non-PASS calls for promote models.
    pub truth_vcf: Option<&'a Path>,
    /// The truth confident regions.
    pub truth_bed: Option<&'a Path>,
    /// The reference FASTA used to left-align indels when matching non-PASS calls to the truth.
    pub reference: Option<&'a Path>,
}

impl TruthInputs<'_> {
    /// Checks that the promote-label inputs are given together.
    ///
    /// # Errors
    ///
    /// Returns an error if the truth VCF, BED or reference is given without all of the truth
    /// VCF, the truth BED and the hap.py VCF.
    pub fn check(&self) -> Result<()> {
        let any = self.truth_vcf.is_some() || self.truth_bed.is_some() || self.reference.is_some();
        let all = self.truth_vcf.is_some() && self.truth_bed.is_some() && self.happy.is_some();
        if any && !all {
            bail!(
                "promote labels need --truth-vcf, --truth-bed and --happy together (--reference \
                 is optional and only used with them)"
            );
        }
        Ok(())
    }
}

/// The inputs of a feature table besides the calls.
#[derive(Debug, Clone, Copy, Default)]
pub struct TableInputs<'a> {
    /// Where the raw annotations come from (the feature source the table records): by default
    /// the VCF's own, with no gVCF.
    pub annotations: AnnotationInputs<'a>,
    /// Outputs to protect against a gVCF and its indexes only when that gVCF is opened.
    pub outputs: &'a [std::path::PathBuf],
    /// The region sets to flag.
    pub regions: &'a [RegionSet],
    /// Repeat-tract evidence (see [`crate::strlen`]) to join as repeat-length features.
    pub strlen: Option<&'a StrlenTables>,
    /// Allele read counts by MAPQ (see [`crate::pileup`]) to join as pileup features.
    pub pileup: Option<&'a PileupTables>,
    /// The truth inputs that label the table.
    pub truth: TruthInputs<'a>,
    /// The depth `dp_norm` divides by, in place of the calls' median depth (see
    /// [`derive_features`]); checked with [`crate::features::check_dp_median`].
    pub dp_median: Option<f64>,
    /// How the reads were aligned, recorded in the table, when known.
    pub alignment: Option<&'a AlignmentProvenance>,
}

/// Checks the inputs of a feature table that can be checked before any is read:
/// [`build_feature_table`] runs it first, and a command runs it before a pass over the reads
/// that the table needs, so that a mistake fails before the pass rather than after it.
///
/// # Errors
///
/// Returns an error if the promote-label inputs are incomplete, the given depth median is not a
/// depth (see [`crate::features::check_dp_median`]), a contig is repeated, or a region set has no
/// intervals on `contigs`.
pub fn check_table_inputs<S: AsRef<str>>(
    contigs: &[S],
    regions: &[RegionSet],
    truth: &TruthInputs<'_>,
    dp_median: Option<f64>,
) -> Result<()> {
    truth.check()?;
    if let Some(dp_median) = dp_median {
        crate::features::check_dp_median(dp_median)?;
    }
    crate::raw_records::check_unique_contigs(contigs)?;
    for region_set in regions {
        region_set.check_contigs(contigs)?;
    }
    Ok(())
}

/// Extracts the features of every SNP and indel call of a sample and, given a hap.py VCF,
/// attaches labels.
///
/// # Arguments
///
/// * `sample` - the sample name to record.
/// * `vcf` - the indexed single-sample VCF.
/// * `contigs` - the contigs to extract, in order.
/// * `summary` - the VCF's header summary, for the contig lengths recorded in the metadata.
/// * `inputs` - the raw annotations' inputs, region sets, strlen and pileup evidence, and truth
///   inputs.
///
/// # Errors
///
/// Returns an error if the promote-label inputs are incomplete, the given depth median is not a
/// depth (see [`crate::features::check_dp_median`]) or a contig is repeated (checked before any
/// input is read), a region set has no intervals on `contigs` or its covered-base total cannot fit
/// in `u64`, the calls cannot be read (see [`extract_raw_records`]), or most hap.py labels match no
/// call.
pub fn build_feature_table<S: AsRef<str> + Sync>(
    sample: &str,
    vcf: &Path,
    contigs: &[S],
    summary: &VcfSummary,
    inputs: &TableInputs<'_>,
) -> Result<FeatureTable> {
    check_table_inputs(contigs, inputs.regions, &inputs.truth, inputs.dp_median)?;
    let mut timer = PhaseTimer::start();
    let before_gvcf = |gvcf: &Path| {
        let indexes = crate::vcf::index_candidates(gvcf);
        for output in inputs.outputs {
            crate::scoring::check_output_not_input(output, [("gVCF", gvcf)])?;
            crate::scoring::check_output_not_indexes(output, "gVCF index", &indexes)?;
        }
        Ok(())
    };
    let RawRecords { records, gvcf_annotations } =
        extract_raw_records(vcf, inputs.annotations, contigs, &before_gvcf)?;
    timer.lap("reading the calls");
    let labels = inputs.truth.happy.map(|happy| read_happy_labels(happy, contigs)).transpose()?;
    if labels.is_some() {
        timer.lap("reading the hap.py labels");
    }
    let derived = derive_features(&records, inputs.regions, inputs.dp_median);
    timer.lap_total("deriving features");
    let info = FeatureTableInfo {
        sample: sample.to_string(),
        contigs: contigs.iter().map(|contig| contig.as_ref().to_string()).collect(),
        region_names: inputs.regions.iter().map(|r| r.name().to_string()).collect(),
        fn_counts: None,
        promote_labelled: inputs.truth.truth_vcf.is_some(),
        strlen: false,
        strlen_settings: None,
        pileup_settings: None,
        reference_contigs: Some(summary.lengths_of(contigs)),
        dp_norm_divisor: Some(derived.dp_norm_divisor),
        restricted_to: None,
        feature_source: inputs.annotations.feature_source(),
        gvcf_annotations,
        alignment: inputs.alignment.cloned(),
        region_digests: inputs
            .regions
            .iter()
            .map(|r| Ok((r.name().to_string(), r.digest()?)))
            .collect::<Result<_>>()?,
    };
    let mut table = FeatureTable::from_records(&records, derived, info)?;
    timer.lap_total("building the table");
    drop(records);
    timer.lap("dropping the records");
    if let Some(strlen) = inputs.strlen {
        table = add_strlen_features(table, strlen)?;
        timer.lap_total("joining the repeat-length features");
    }
    if let Some(pileup) = inputs.pileup {
        table = add_pileup_features(table, pileup)?;
        timer.lap("joining the pileup features");
    }
    if let (Some(labels), Some(happy)) = (labels, inputs.truth.happy) {
        let (labelled, join) = attach_labels(table, &labels, inputs.truth.happy_pass_only)?;
        check_label_join(&join, &happy.display().to_string())?;
        table = labelled;
        timer.lap("attaching the hap.py labels");
        table.info_mut().fn_counts = Some(
            labels
                .fn_counts
                .iter()
                .map(|(variant_type, &n)| (variant_type.to_string(), n))
                .collect(),
        );
        if let (Some(truth_vcf), Some(truth_bed)) = (inputs.truth.truth_vcf, inputs.truth.truth_bed)
        {
            let truth =
                read_truth_variants(truth_vcf, &labels.fn_positions, inputs.truth.reference)?;
            timer.lap("reading the truth variants at FNs");
            let confident = RegionSet::from_bed("confident", truth_bed)?;
            confident.check_contigs(contigs)?;
            timer.lap("reading the confident regions");
            table = attach_promote_labels(
                table,
                &truth,
                &labels.fn_positions,
                &confident,
                inputs.truth.reference,
            )?;
            timer.lap("attaching the promote labels");
        }
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use tempfile::TempDir;

    use super::*;
    use crate::features::DpNormDivisor;
    use crate::regions::{NamedBed, read_region_sets};
    use crate::testing::{
        CALL_FIELDS, GVCF_FIELDS, RAW_FIELDS, UNREBLOCKED_FIELDS, vcf_header, write_indexed_vcf,
    };

    fn write_vcf(dir: &TempDir, samples: &[&str], records: &[&str]) -> PathBuf {
        let lines: Vec<String> = records.iter().map(|r| r.replace(' ', "\t")).collect();
        let lines: Vec<&str> = lines.iter().map(String::as_str).collect();
        let header = vcf_header(&[CALL_FIELDS, RAW_FIELDS], samples);
        write_indexed_vcf(dir.path(), "in.vcf.gz", &header, &lines)
    }

    fn bed(dir: &TempDir, name: &str, text: &str) -> NamedBed {
        let path = dir.path().join(format!("{name}.bed"));
        std::fs::write(&path, text).unwrap();
        NamedBed { name: name.to_string(), path }
    }

    const RECORDS: [&str; 3] = [
        "chr1 100 . A C 50 PASS RAW_MQandDP=3600,4;QUALapprox=30;VarDP=2;AS_RAW_MQ=30|10 GT:AD 0/1:6,2",
        "chr1 120 . AT A 20 LowQual RAW_MQandDP=100,2 GT:AD 1/1:0,3",
        "chr2 50 . G T 40 PASS RAW_MQandDP=400,1 GT 0/1",
    ];

    #[test]
    fn builds_a_feature_table_and_round_trips_it_through_parquet() {
        let dir = TempDir::new().unwrap();
        let vcf = write_vcf(&dir, &["NA12878"], &RECORDS);
        let regions = read_region_sets(&[bed(&dir, "segdups", "chr1\t110\t130\n")]).unwrap();
        let summary = VcfSummary::read(&vcf).unwrap();
        let sample = summary.sample_name(&vcf);
        let table = build_feature_table(
            &sample,
            &vcf,
            &["chr1", "chr2"],
            &summary,
            &TableInputs { regions: &regions, ..TableInputs::default() },
        )
        .unwrap();
        assert_eq!(table.num_rows(), 3);
        assert_eq!(table.str_column("chrom").unwrap(), ["chr1", "chr1", "chr2"]);
        assert_eq!(table.i64_column("pos").unwrap(), [100, 120, 50]);
        assert_eq!(table.str_column("alt").unwrap(), ["C", "A", "T"]);
        assert_eq!(table.str_column("gt").unwrap(), ["0/1", "1/1", "0/1"]);
        assert_eq!(*table.f64_column("region_segdups").unwrap(), [0.0, 1.0, 0.0]);
        assert_eq!(table.f64_column("ab").unwrap()[0], 0.25);
        assert_eq!(table.f64_column("mq").unwrap()[0], 30.0);
        assert_eq!(*table.f64_column("dp_norm").unwrap(), [2.0, 1.0, 0.5]);
        assert_eq!(table.bool_column("overlaps_pass").unwrap(), [true, false, true]);
        assert_eq!(table.f64_column("nb_dist").unwrap()[0], 20.0);

        let info = table.info();
        assert_eq!(info.sample, "NA12878");
        assert_eq!(info.region_names, ["segdups"]);
        assert!(!info.is_labelled());
        let lengths = info.reference_contigs.as_ref().unwrap();
        // In the given order, not sorted.
        assert_eq!(lengths.keys().collect::<Vec<_>>(), ["chr1", "chr2"]);
        assert_eq!(lengths.get("chr1"), Some(&Some(100_000)));
        // The calls' median depth (of 4, 2 and 1), not given.
        assert_eq!(info.dp_norm_divisor, Some(DpNormDivisor { depth: Some(2.0), given: false }));

        let path = dir.path().join("table.parquet");
        table.write_parquet(&path).unwrap();
        let read = FeatureTable::read_parquet(&path).unwrap();
        assert_eq!(read.info(), table.info());
        assert_eq!(read.column_names(), table.column_names());
        assert_eq!(read.batch().num_rows(), 3);
        for name in table.column_names() {
            let (a, b) = (read.batch().column_by_name(name), table.batch().column_by_name(name));
            assert_eq!(a.map(|c| c.to_data()), b.map(|c| c.to_data()), "{name}");
        }
    }

    #[test]
    fn a_given_depth_median_normalizes_the_depth() {
        let dir = TempDir::new().unwrap();
        let vcf = write_vcf(&dir, &["S1"], &RECORDS);
        let summary = VcfSummary::read(&vcf).unwrap();
        let inputs = TableInputs { dp_median: Some(8.0), ..TableInputs::default() };
        let table = build_feature_table("S1", &vcf, &["chr1", "chr2"], &summary, &inputs).unwrap();
        // Depths 4, 2 and 1 over 8, not over their median of 2.
        assert_eq!(*table.f64_column("dp_norm").unwrap(), [0.5, 0.25, 0.125]);
        let recorded = Some(DpNormDivisor { depth: Some(8.0), given: true });
        assert_eq!(table.info().dp_norm_divisor, recorded);
        let path = dir.path().join("table.parquet");
        table.write_parquet(&path).unwrap();
        assert_eq!(FeatureTable::read_info(&path).unwrap().dp_norm_divisor, recorded);
    }

    #[test]
    fn table_columns_have_the_expected_names_and_order() {
        let dir = TempDir::new().unwrap();
        let vcf = write_vcf(&dir, &["S1"], &RECORDS);
        let regions = read_region_sets(&[bed(&dir, "segdups", "chr1\t110\t130\n")]).unwrap();
        let table = build_feature_table(
            "S1",
            &vcf,
            &["chr1"],
            &VcfSummary::read(&vcf).unwrap(),
            &TableInputs { regions: &regions, ..TableInputs::default() },
        )
        .unwrap();
        let mut expected = vec![
            "chrom",
            "pos",
            "ref",
            "alt",
            "filter",
            "variant_type",
            "gt",
            "qual",
            "dp",
            "mq_rank_sum",
            "read_pos_rank_sum",
            "base_q_rank_sum",
            "str_period",
            "str_repeats",
            "gq",
            "ad_ref",
            "ad_alt",
            "sb_ref_fwd",
            "sb_ref_rev",
            "sb_alt_fwd",
            "sb_alt_rev",
            "excess_het",
            "pl_ref",
            "pl_het",
            "pl_hom",
            "ad_alt_total",
            "raw_mq",
            "raw_dp",
            "qual_approx",
            "var_dp",
            "as_mq_ref",
            "as_mq_alt",
            "n_alt",
            "ab",
            "sor",
            "het",
            "flippable",
            "mq",
            "qd",
            "as_alt_frac",
            "dp_norm",
            "indel_len",
            "indel_abs_len",
            "region_segdups",
            "n_alt_rec",
            "overlaps_pass",
        ];
        expected.extend(crate::neighbourhood::NEIGHBOURHOOD_FEATURES);
        assert_eq!(table.column_names(), expected);
    }

    #[test]
    fn reads_selected_columns_and_rows() {
        let dir = TempDir::new().unwrap();
        let vcf = write_vcf(&dir, &["S1"], &RECORDS);
        let summary = VcfSummary::read(&vcf).unwrap();
        let table =
            build_feature_table("S1", &vcf, &["chr1", "chr2"], &summary, &TableInputs::default())
                .unwrap();
        let path = dir.path().join("t.parquet");
        table.write_parquet(&path).unwrap();
        assert_eq!(FeatureTable::read_info(&path).unwrap(), *table.info());

        let selection = crate::table::TableSelection {
            columns: Some(vec!["qual".into(), "pos".into(), "no_such_column".into()]),
            variant_type: Some(crate::common::VariantType::Snp),
        };
        let selected = FeatureTable::read_parquet_selected(&path, &selection).unwrap();
        // File order; variant_type is read to select the rows.
        assert_eq!(selected.column_names(), ["pos", "variant_type", "qual"]);
        assert_eq!(selected.i64_column("pos").unwrap(), [100, 50]);
        assert_eq!(selected.info(), table.info());
        let indels = FeatureTable::read_parquet_selected(
            &path,
            &crate::table::TableSelection {
                columns: None,
                variant_type: Some(crate::common::VariantType::Indel),
            },
        )
        .unwrap();
        assert_eq!(indels.column_names(), table.column_names());
        assert_eq!(indels.i64_column("pos").unwrap(), [120]);
    }

    #[test]
    fn an_empty_table_is_written_and_read() {
        let dir = TempDir::new().unwrap();
        let vcf = write_vcf(&dir, &["S1"], &RECORDS[..1]);
        let table = build_feature_table(
            "S1",
            &vcf,
            &["chr2"],
            &VcfSummary::read(&vcf).unwrap(),
            &TableInputs::default(),
        )
        .unwrap();
        assert_eq!(table.num_rows(), 0);
        let path = dir.path().join("empty.parquet");
        table.write_parquet(&path).unwrap();
        assert_eq!(FeatureTable::read_parquet(&path).unwrap().num_rows(), 0);
    }

    #[test]
    fn rejects_repeated_region_names_and_beds_without_the_contigs() {
        let dir = TempDir::new().unwrap();
        let specs = [
            bed(&dir, "a", "chr1\t0\t5\n"),
            bed(&dir, "b", "chr1\t0\t5\n"),
            bed(&dir, "a", "chr1\t0\t5\n"),
        ];
        let message = read_region_sets(&specs).unwrap_err().to_string();
        assert_eq!(message, "region names must be unique; repeated: a");

        let vcf = write_vcf(&dir, &["S1"], &RECORDS);
        let regions = read_region_sets(&[bed(&dir, "numbered", "1\t0\t5\n")]).unwrap();
        let message = build_feature_table(
            "S1",
            &vcf,
            &["chr1"],
            &VcfSummary::read(&vcf).unwrap(),
            &TableInputs { regions: &regions, ..TableInputs::default() },
        )
        .unwrap_err()
        .to_string();
        assert!(message.contains("numbered.bed has no intervals"), "{message}");
    }

    #[test]
    fn labels_calls_with_happy_and_the_truth() {
        let dir = TempDir::new().unwrap();
        let vcf = write_vcf(&dir, &["S1"], &RECORDS);
        let happy = dir.path().join("happy.vcf");
        let happy_text = [
            "##fileformat=VCFv4.2",
            "##contig=<ID=chr1,length=100000>",
            "##contig=<ID=chr2,length=100000>",
            "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">",
            "##FORMAT=<ID=BD,Number=1,Type=String,Description=\"Decision\">",
            "##FORMAT=<ID=BK,Number=1,Type=String,Description=\"Match kind\">",
            "##FORMAT=<ID=BVT,Number=1,Type=String,Description=\"Variant type\">",
            "#CHROM POS ID REF ALT QUAL FILTER INFO FORMAT TRUTH QUERY",
            "chr1 100 . A C . . . GT:BD:BK:BVT 0/1:TP:gm:SNP 0/1:TP:gm:SNP",
            "chr1 120 . AT A . . . GT:BD:BK:BVT 0/1:FN:.:INDEL .:.:.:NOCALL",
            "chr2 50 . G T . . . GT:BD:BK:BVT .:.:.:NOCALL 0/1:FP:.:SNP",
        ]
        .map(|line| line.replace(' ', "\t") + "\n")
        .concat();
        std::fs::write(&happy, happy_text).unwrap();
        let truth_header = vcf_header(&[CALL_FIELDS], &["TRUTH"]);
        let truth_vcf = write_indexed_vcf(
            dir.path(),
            "truth.vcf.gz",
            &truth_header,
            &["chr1\t120\t.\tAT\tA\t.\tPASS\t.\tGT\t0/1"],
        );
        let truth_bed = dir.path().join("confident.bed");
        std::fs::write(&truth_bed, "chr1\t0\t1000\nchr2\t0\t1000\n").unwrap();

        let summary = VcfSummary::read(&vcf).unwrap();
        let truth = TruthInputs {
            happy: Some(&happy),
            truth_vcf: Some(&truth_vcf),
            truth_bed: Some(&truth_bed),
            reference: None,
            ..TruthInputs::default()
        };
        let inputs = TableInputs { truth, ..TableInputs::default() };
        let table = build_feature_table("S1", &vcf, &["chr1", "chr2"], &summary, &inputs).unwrap();
        let names = table.column_names();
        let tail = &names[names.len() - 5..];
        assert_eq!(tail, ["label", "flip_ok", "truth_delta_lo", "truth_delta_hi", "promote_label"]);
        let shown = |name: &str| -> Vec<String> {
            table.f64_column(name).unwrap().iter().map(|v| format!("{v}")).collect()
        };
        assert_eq!(shown("label"), ["1", "NaN", "0"]);
        assert_eq!(shown("truth_delta_lo"), ["0", "-1", "NaN"]);
        // The 1/1 deletion is the 0/1 truth FN: promote and flip.
        assert_eq!(shown("promote_label"), ["NaN", "2", "NaN"]);
        let info = table.info();
        assert!(info.promote_labelled);
        let fn_counts: Vec<(&str, u64)> =
            info.fn_counts.as_ref().unwrap().iter().map(|(k, &v)| (k.as_str(), v)).collect();
        assert_eq!(fn_counts, [("snp", 0), ("indel", 1)]);

        let incomplete = TableInputs {
            truth: TruthInputs { truth_vcf: Some(&truth_vcf), ..TruthInputs::default() },
            ..TableInputs::default()
        };
        let message = build_feature_table("S1", &vcf, &["chr1"], &summary, &incomplete)
            .unwrap_err()
            .to_string();
        assert!(message.starts_with("promote labels need --truth-vcf, --truth-bed and --happy"));
    }

    /// `happy_pass_only` reaches the labels: a label at a LowQual SNP call's position that a
    /// padded PASS SNP was trimmed to is the PASS call's with `--pass-only`, and the LowQual
    /// call's without.
    #[rstest::rstest]
    #[case::yes(HappyPassOnly::Yes, ["1", "NaN"])]
    #[case::no(HappyPassOnly::No, ["NaN", "NaN"])]
    fn happy_pass_only_decides_whose_label_it_is(
        #[case] happy_pass_only: HappyPassOnly,
        #[case] expected: [&str; 2],
    ) {
        let dir = TempDir::new().unwrap();
        let records = [
            "chr1 300 . TTAGA TTCGA 50 PASS RAW_MQandDP=400,1 GT 0/1",
            "chr1 302 . A C 20 LowQual RAW_MQandDP=400,1 GT 0/1",
        ];
        let vcf = write_vcf(&dir, &["S1"], &records);
        let happy = dir.path().join("happy.vcf");
        let happy_text = [
            "##fileformat=VCFv4.2",
            "##contig=<ID=chr1,length=100000>",
            "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">",
            "##FORMAT=<ID=BD,Number=1,Type=String,Description=\"Decision\">",
            "##FORMAT=<ID=BK,Number=1,Type=String,Description=\"Match kind\">",
            "##FORMAT=<ID=BVT,Number=1,Type=String,Description=\"Variant type\">",
            "#CHROM POS ID REF ALT QUAL FILTER INFO FORMAT TRUTH QUERY",
            "chr1 302 . A C . . . GT:BD:BK:BVT 0/1:TP:gm:SNP 0/1:TP:gm:SNP",
        ]
        .map(|line| line.replace(' ', "\t") + "\n")
        .concat();
        std::fs::write(&happy, happy_text).unwrap();
        let summary = VcfSummary::read(&vcf).unwrap();
        let truth = TruthInputs { happy: Some(&happy), happy_pass_only, ..TruthInputs::default() };
        let inputs = TableInputs { truth, ..TableInputs::default() };
        let table = build_feature_table("S1", &vcf, &["chr1"], &summary, &inputs).unwrap();
        let shown: Vec<String> =
            table.f64_column("label").unwrap().iter().map(|v| format!("{v}")).collect();
        assert_eq!(shown, expected);
    }

    #[test]
    fn reading_a_foreign_parquet_is_an_error() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("foreign.parquet");
        let schema =
            std::sync::Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
                "x",
                arrow_schema::DataType::Int64,
                false,
            )]));
        let batch = arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![std::sync::Arc::new(arrow_array::Int64Array::from(vec![1]))],
        )
        .unwrap();
        let mut writer = parquet::arrow::ArrowWriter::try_new(
            std::fs::File::create(&path).unwrap(),
            schema,
            None,
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let message = FeatureTable::read_parquet(&path).unwrap_err().to_string();
        assert!(
            message.ends_with("is not a winnowr feature table (no winnowr metadata)"),
            "{message}"
        );
        let not_parquet = dir.path().join("table.txt");
        std::fs::write(&not_parquet, "not parquet").unwrap();
        let message = FeatureTable::read_parquet(&not_parquet).unwrap_err().to_string();
        assert!(message.ends_with("table.txt is not a Parquet file"), "{message}");
    }

    /// Tables from other Parquet writers may be Snappy-compressed (a common default), with `string`
    /// or `large_string` text columns.
    #[test]
    fn snappy_tables_with_large_strings_are_read() {
        use std::sync::Arc;

        use arrow_array::{ArrayRef, Float64Array, Int64Array, LargeStringArray, StringArray};
        use arrow_schema::{DataType, Field, Schema};
        use parquet::basic::Compression;
        use parquet::file::properties::WriterProperties;

        let dir = TempDir::new().unwrap();
        let path = dir.path().join("other-writer.parquet");
        let fields = vec![
            Field::new("chrom", DataType::Utf8, true),
            Field::new("pos", DataType::Int64, true),
            Field::new("variant_type", DataType::LargeUtf8, true),
            Field::new("sl_unit", DataType::LargeUtf8, true),
            Field::new("qual", DataType::Float64, true),
        ];
        let metadata = std::collections::HashMap::from([(
            "winnowr".to_string(),
            r#"{"sample": "S", "contigs": ["chr1"], "region_names": [], "fn_counts": null, "promote_labelled": false}"#
                .to_string(),
        )]);
        let schema = Arc::new(Schema::new(fields).with_metadata(metadata));
        let columns: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from(vec!["chr1", "chr1", "chr1"])),
            Arc::new(Int64Array::from(vec![10, 20, 30])),
            Arc::new(LargeStringArray::from(vec!["snp", "indel", "snp"])),
            Arc::new(LargeStringArray::from(vec![None, Some("CA"), None])),
            Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0])),
        ];
        let batch = arrow_array::RecordBatch::try_new(schema.clone(), columns).unwrap();
        let properties = WriterProperties::builder().set_compression(Compression::SNAPPY).build();
        let file = std::fs::File::create(&path).unwrap();
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(file, schema, Some(properties)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        // The file really is Snappy-compressed.
        let reader =
            parquet::file::reader::SerializedFileReader::new(std::fs::File::open(&path).unwrap())
                .unwrap();
        let codec = parquet::file::reader::FileReader::metadata(&reader)
            .row_group(0)
            .column(0)
            .compression();
        assert_eq!(codec, Compression::SNAPPY);

        let table = FeatureTable::read_parquet(&path).unwrap();
        assert_eq!(table.str_column("variant_type").unwrap(), ["snp", "indel", "snp"]);
        assert_eq!(table.str_column("sl_unit").unwrap(), ["", "CA", ""]);
        let snps = FeatureTable::read_parquet_selected(
            &path,
            &crate::table::TableSelection {
                columns: Some(vec!["pos".into(), "qual".into()]),
                variant_type: Some(crate::common::VariantType::Snp),
            },
        )
        .unwrap();
        assert_eq!(snps.i64_column("pos").unwrap(), [10, 30]);
        assert_eq!(*snps.f64_column("qual").unwrap(), [1.0, 3.0]);
    }

    #[test]
    fn nulls_in_other_writers_tables_read_as_nan() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("other-writer.parquet");
        let schema = arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("mq", arrow_schema::DataType::Float64, true),
            arrow_schema::Field::new("pos", arrow_schema::DataType::Int64, true),
        ])
        .with_metadata(std::collections::HashMap::from([(
            "winnowr".to_string(),
            r#"{"sample": "S", "contigs": ["chr1"], "region_names": [], "fn_counts": {"snp": 1}, "promote_labelled": false}"#.to_string(),
        )]));
        let schema = std::sync::Arc::new(schema);
        let batch = arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![
                std::sync::Arc::new(arrow_array::Float64Array::from(vec![Some(1.5), None])),
                std::sync::Arc::new(arrow_array::Int64Array::from(vec![Some(1), None])),
            ],
        )
        .unwrap();
        let mut writer = parquet::arrow::ArrowWriter::try_new(
            std::fs::File::create(&path).unwrap(),
            schema,
            None,
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let table = FeatureTable::read_parquet(&path).unwrap();
        let mq = table.f64_column("mq").unwrap();
        assert_eq!(mq[0], 1.5);
        assert!(mq[1].is_nan());
        let message = table.i64_column("pos").unwrap_err().to_string();
        assert_eq!(message, "column pos has 1 missing values");
        // Metadata without strlen or reference contigs reads with defaults.
        assert!(!table.info().strlen && table.info().reference_contigs.is_none());
        assert_eq!(table.info().strlen_options(), None);
        // Strlen evidence without recorded settings is read as measured with the legacy settings.
        let mut info = table.info().clone();
        info.strlen = true;
        assert_eq!(info.strlen_options(), Some(crate::strlen::StrlenOptions::LEGACY));
        info.strlen_settings = Some(crate::strlen::StrlenOptions::default());
        assert_eq!(info.strlen_options(), Some(crate::strlen::StrlenOptions::default()));
        assert_eq!(table.info().fn_count(crate::common::VariantType::Snp).unwrap(), 1);
        let message =
            table.info().fn_count(crate::common::VariantType::Indel).unwrap_err().to_string();
        assert_eq!(message, "the feature table for S has no indel FN count");
    }

    /// The FORMAT fields of a reblocked gVCF's records besides [`CALL_FIELDS`].
    const GVCF_DEPTHS: &str = "\
##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Read depth\">
##FORMAT=<ID=MIN_DP,Number=1,Type=Integer,Description=\"Minimum depth of the block\">
";

    /// The other annotations ReblockGVCF -do-qual-approx adds.
    const REBLOCKED_FIELDS: &str = "\
##INFO=<ID=AS_QUALapprox,Number=1,Type=String,Description=\"Allele-specific QUALapprox\">
##INFO=<ID=AS_VarDP,Number=1,Type=String,Description=\"Allele-specific VarDP\">
##INFO=<ID=RAW_GT_COUNT,Number=3,Type=Integer,Description=\"Genotype counts\">
";

    /// Sites of a HaplotypeCaller gVCF, one per case of the ReblockGVCF computation (see
    /// [`crate::gvcf::reblocked_annotation`]).
    const UNREBLOCKED: [&str; 27] = [
        "chr1 100 . A C,<NON_REF> 50 . AS_RAW_MQ=36000.00|32400.00|0.00;DP=19;RAW_MQandDP=68400,19 GT:AD:DP:GQ:PL:SB 0/1:10,9,0:19:99:250,0,300,280,327,607:5,5,4,5",
        "chr1 200 . G T,C,<NON_REF> 60 . AS_RAW_MQ=28800.00|3600.00|25200.00|0.00;DP=16;RAW_MQandDP=57600,16 GT:AD:DP:GQ:PL:SB 0/2:8,1,7,0:16:90:220,90,400,0,150,230,300,420,260,700:4,4,4,4",
        "chr1 300 . C A,T,<NON_REF> 70 . AS_RAW_MQ=3600.00|21600.00|25200.00|0.00;DP=14;RAW_MQandDP=50400,14 GT:AD:DP:GQ:PL:SB 1/2:1,6,7,0:14:80:500,200,300,210,0,350,600,320,400,800:1,0,6,7",
        "chr1 400 . ATT A,AT,<NON_REF> 80 . AS_RAW_MQ=36000.00|7200.00|21600.00|0.00;DP=18;RAW_MQandDP=64800,18 GT:AD:DP:GQ:PL:SB 0/2:10,2,6,0:18:70:180,60,300,0,120,250,330,400,380,690:5,5,3,5",
        "chr1 500 . T G,C,<NON_REF> 90 . AS_RAW_MQ=0.00|7200.00|39600.00|0.00;DP=13;RAW_MQandDP=46800,13 GT:AD:DP:GQ:PL:SB 2/2:0,2,11,0:13:30:400,300,350,410,320,0,500,450,480,600:0,0,6,7",
        "chr1 600 . G A,<NON_REF> 0 . AS_RAW_MQ=32400.00|3600.00|0.00;DP=10;RAW_MQandDP=36000,10 GT:AD:DP:GQ:PL:SB 0/0:9,1,0:10:20:0,20,300,27,310,330:5,4,1,0",
        "chr1 700 . A G,<NON_REF> 3 . AS_RAW_MQ=25200.00|10800.00|0.00;DP=10;RAW_MQandDP=36000,10 GT:AD:DP:GQ:PL:SB 0/1:7,3,0:10:3:0,3,200,21,210,231:4,3,2,1",
        "chr1 800 . C T,<NON_REF> 40 . AS_RAW_MQ=0.00|0.00|0.00;DP=12;RAW_MQandDP=43200,12 GT:AD:DP:GQ:PL:SB 0/1:0,0,3:12:40:40,0,90,50,95,140:0,0,0,0",
        "chr1 900 . G A,C,<NON_REF> 45 . AS_RAW_MQ=21600.00|18000.00|3600.00|0.00;DP=11;RAW_MQandDP=39600,11 GT:AD:DP:GQ:PL:SB 0/1:6,5,0,0:11:50:140,0,170,155,180,330,170,190,335,350:3,3,2,3",
        "chr1 1000 . CA C,<NON_REF> 55 . AS_RAW_MQ=25200.00|18000.00|0.00;DP=12;RAW_MQandDP=43200,12 GT:AD:DP:GQ:PL:SB 0/1:7,5,0:12:99:200,0,260,221,275,496:4,3,2,3",
        "chr1 1100 . T TA,<NON_REF> 65 . AS_RAW_MQ=7200.00|36000.00|0.00 GT:AD:DP:GQ:PL:SB 1/1:2,10,0:12:30:300,30,0,306,36,342:1,1,5,5",
        "chr1 1200 . T A,G,<NON_REF> 60 . AS_RAW_MQ=3600.00|10800.00|28800.00|0.00;DP=12;RAW_MQandDP=43200,12 GT:AD:DP:GQ:PL:SB 2/2:1,3,8,0:12:10:300,200,250,60,0,10,310,260,70,400:1,0,5,6",
        "chr1 1300 . C T,<NON_REF> 40 . AS_RAW_MQ=0.00|0.00|0.00;DP=15;RAW_MQandDP=54000,15 GT:AD:DP:GQ:PL:SB 0/1:0,0,0:7:40:40,0,90,50,95,140:0,0,0,0",
        "chr1 1310 . A G,<NON_REF> 40 . AS_RAW_MQ=0.00|0.00|0.00;DP=15;RAW_MQandDP=54000,15 GT:AD:DP:GQ:PL:SB 0/1:0,0,0:.:40:40,0,90,50,95,140:0,0,0,0",
        "chr1 1398 . GTT G,<NON_REF> 50 . AS_RAW_MQ=21600.00|21600.00|0.00;DP=12;RAW_MQandDP=43200,12 GT:AD:DP:GQ:PL:SB 0/1:6,6,0:12:99:200,0,210,218,228,446:3,3,3,3",
        "chr1 1400 . T *,C,<NON_REF> 50 . AS_RAW_MQ=3600.00|18000.00|18000.00|0.00;DP=11;RAW_MQandDP=39600,11 GT:AD:DP:GQ:PL:SB 1/2:1,5,5,0:11:60:300,150,160,140,0,170,320,180,190,400:1,0,5,5",
        "chr1 1500 . C T,G,<NON_REF> 60 . AS_RAW_MQ=7200.00|32400.00|3600.00|0.00;DP=12;RAW_MQandDP=43200,12 GT:AD:DP:GQ:PL:SB 1:2,9,1,0:12:99:200,0,150,220:1,1,4,5",
        "chr1 1600 . T G,A,<NON_REF> 60 . AS_RAW_MQ=3600.00|28800.00|7200.00|0.00;DP=12;RAW_MQandDP=43200,12 GT:AD:DP:GQ:PL:SB 1/1/1:1,8,2,0:11:39:225,137,262,30,44,57,0,68,207,318,100,319,169,40,64,242,274,100,143,106:0,1,4,6",
        "chr1 1700 . T *,A,<NON_REF> 50 . AS_RAW_MQ=3600.00|18000.00|18000.00|0.00;DP=11;RAW_MQandDP=39600,11 GT:AD:DP:GQ:PL:SB 1/2:1,5,5,0:11:60:300,150,160,140,0,170,320,180,190,400:1,0,5,5",
        "chr1 1800 . C T,<NON_REF> 30 . AS_RAW_MQ=7200.00|25200.00|0.00;DP=9;RAW_MQandDP=32400,9 GT:AD:DP:GQ:PL:SB 1/1:2,7,0:9:5:90,5,0,96,10,100:1,1,3,4",
        "chr1 1900 . C A,<NON_REF> 50 . AS_RAW_MQ=18000.00|18000.00|0.00;DP=10;RAW_MQandDP=36000,10 GT:AD:DP:GQ:PL:SB 0/1:5,5,0:10:10:50,10,200,0,60,300:2,3,2,3",
        "chr1 1910 . G T,C,<NON_REF> 60 . AS_RAW_MQ=7200.00|7200.00|21600.00|0.00;DP=10;RAW_MQandDP=36000,10 GT:AD:DP:GQ:PL:SB 2/2:2,2,6,0:10:5:5,50,60,30,0,10,200,210,220,400:1,1,3,3",
        "chr1 1920 . C A,T,<NON_REF> 60 . AS_RAW_MQ=3600.00|10800.00|21600.00|0.00;DP=10;RAW_MQandDP=36000,10 GT:AD:DP:GQ:PL:SB 2/2:1,3,6,0:10:5:300,200,250,60,0,10,310,260,5,400:1,0,3,3",
        "chr1 1930 . C A,<NON_REF> 50 . AS_RAW_MQ=18000.00|18000.00|0.00;DP=10;RAW_MQandDP=36000,10 GT:AD:DP:GQ:PL:SB ./.:5,5,0:10:99:200,0,250,220,260,480:2,3,2,3",
        "chr1 1940 . G A,<NON_REF> 50 . AS_RAW_MQ=18000.00|18000.00|0.00;DP=10;RAW_MQandDP=36000,10 GT:AD:DP:GQ:PL:SB ./1:5,5,0:10:99:200,0,250,220,260,480:2,3,2,3",
        "chr1 1950 . T G,C,<NON_REF> 60 . AS_RAW_MQ=7200.00|14400.00|14400.00|0.00;DP=10;RAW_MQandDP=36000,10 GT:AD:DP:GQ:PL:SB 0/2:2,4,4,0:10:10:200,0,250,10,150,300,220,260,320,500:1,1,4,4",
        "chr1 1960 . T A,G,<NON_REF> 60 . AS_RAW_MQ=3600.00|10800.00|28800.00|0.00;DP=12;RAW_MQandDP=43200,12 GT:AD:DP:GQ:PL:SB 2/2:1,3,8,0:12:10:300,200,250,60,0,10,10,260,70,400:1,0,5,6",
    ];

    /// The gVCF that GATK 4.6.2's `ReblockGVCF -do-qual-approx` wrote of [`UNREBLOCKED`] (with a
    /// reference made for it).
    const REBLOCKED: [&str; 28] = [
        "chr1 100 . A C,<NON_REF> 50 . AS_QUALapprox=|250|0;AS_RAW_MQ=36000.00|32400.00|0.00;AS_VarDP=10|9|0;DP=19;QUALapprox=250;RAW_GT_COUNT=0,1,0;RAW_MQandDP=68400,19;VarDP=19 GT:AD:DP:GQ:PL:SB 0/1:10,9,0:19:99:250,0,300,280,327,607:5,5,4,5",
        "chr1 200 . G C,<NON_REF> 60 . AS_QUALapprox=|220|0;AS_RAW_MQ=28800.00|25200.00|0.00;AS_VarDP=8|7|0;DP=16;QUALapprox=220;RAW_GT_COUNT=0,1,0;RAW_MQandDP=57600,16;VarDP=15 GT:AD:DP:GQ:PL:SB 0/1:8,7,0:16:99:220,0,230,300,260,700:4,4,4,4",
        "chr1 300 . C A,T,<NON_REF> 70 . AS_QUALapprox=|300|290|0;AS_RAW_MQ=3600.00|21600.00|25200.00|0.00;AS_VarDP=1|6|7|0;DP=14;QUALapprox=500;RAW_GT_COUNT=0,0,1;RAW_MQandDP=50400,14;VarDP=14 GT:AD:DP:GQ:PL:SB 1/2:1,6,7,0:14:80:500,200,300,210,0,350,600,320,400,800:1,0,6,7",
        "chr1 400 . AT A,<NON_REF> 80 . AS_QUALapprox=|180|0;AS_RAW_MQ=36000.00|21600.00|0.00;AS_VarDP=10|6|0;DP=18;QUALapprox=180;RAW_GT_COUNT=0,1,0;RAW_MQandDP=64800,18;VarDP=16 GT:AD:DP:GQ:PL:SB 0/1:10,6,0:18:99:180,0,250,330,380,690:5,5,3,5",
        "chr1 402 . T <NON_REF> . . END=402 GT:DP:GQ:MIN_DP:PL 0/0:18:0:18:0,0,240",
        "chr1 500 . T C,<NON_REF> 90 . AS_QUALapprox=|400|0;AS_RAW_MQ=0.00|39600.00|0.00;AS_VarDP=0|11|0;DP=13;QUALapprox=400;RAW_GT_COUNT=0,0,1;RAW_MQandDP=46800,13;VarDP=11 GT:AD:DP:GQ:PL:SB 1/1:0,11,0:13:99:400,410,0,500,480,600:0,0,6,7",
        "chr1 600 . G <NON_REF> . . END=600 GT:DP:GQ:MIN_DP:PL 0/0:10:20:10:0,20,300",
        "chr1 700 . A <NON_REF> . . END=700 GT:DP:GQ:MIN_DP:PL 0/0:10:3:10:0,3,200",
        "chr1 800 . C T,<NON_REF> 40 . AS_QUALapprox=|40|0;AS_RAW_MQ=0.00|0.00|0.00;AS_VarDP=0|0|0;DP=12;QUALapprox=40;RAW_GT_COUNT=0,1,0;RAW_MQandDP=43200,12;VarDP=12 GT:AD:DP:GQ:PL:SB 0/1:0,0,0:9:40:40,0,90,50,95,140:0,0,0,0",
        "chr1 900 . G A,<NON_REF> 45 . AS_QUALapprox=|140|0;AS_RAW_MQ=21600.00|18000.00|0.00;AS_VarDP=6|5|0;DP=11;QUALapprox=140;RAW_GT_COUNT=0,1,0;RAW_MQandDP=39600,11;VarDP=11 GT:AD:DP:GQ:PL:SB 0/1:6,5,0:11:99:140,0,170,170,190,350:3,3,2,3",
        "chr1 1000 . CA C,<NON_REF> 55 . AS_QUALapprox=|200|0;AS_RAW_MQ=25200.00|18000.00|0.00;AS_VarDP=7|5|0;DP=12;QUALapprox=200;RAW_GT_COUNT=0,1,0;RAW_MQandDP=43200,12;VarDP=12 GT:AD:DP:GQ:PL:SB 0/1:7,5,0:12:99:200,0,260,221,275,496:4,3,2,3",
        "chr1 1100 . T TA,<NON_REF> 65 . AS_QUALapprox=|300|0;AS_RAW_MQ=7200.00|36000.00|0.00;AS_VarDP=2|10|0;QUALapprox=300;RAW_GT_COUNT=0,0,1;RAW_MQandDP=0,0;VarDP=12 GT:AD:DP:GQ:PL:SB 1/1:2,10,0:12:30:300,30,0,306,36,342:1,1,5,5",
        "chr1 1200 . T G,<NON_REF> 60 . AS_QUALapprox=|290|0;AS_RAW_MQ=3600.00|28800.00|0.00;AS_VarDP=1|8|0;DP=12;QUALapprox=290;RAW_GT_COUNT=0,0,1;RAW_MQandDP=43200,12;VarDP=9 GT:AD:DP:GQ:PL:SB 1/1:1,8,0:12:50:290,50,0,300,60,390:1,0,5,6",
        "chr1 1300 . C T,<NON_REF> 40 . AS_QUALapprox=|40|0;AS_RAW_MQ=0.00|0.00|0.00;AS_VarDP=0|0|0;DP=15;QUALapprox=40;RAW_GT_COUNT=0,1,0;RAW_MQandDP=54000,15;VarDP=7 GT:AD:DP:GQ:PL:SB 0/1:0,0,0:7:40:40,0,90,50,95,140:0,0,0,0",
        "chr1 1310 . A G,<NON_REF> 40 . AS_QUALapprox=|40|0;AS_RAW_MQ=0.00|0.00|0.00;AS_VarDP=0|0|0;DP=15;QUALapprox=40;RAW_GT_COUNT=0,1,0;RAW_MQandDP=54000,15;VarDP=15 GT:AD:GQ:PL:SB 0/1:0,0,0:40:40,0,90,50,95,140:0,0,0,0",
        "chr1 1398 . GTT G,<NON_REF> 50 . AS_QUALapprox=|200|0;AS_RAW_MQ=21600.00|21600.00|0.00;AS_VarDP=6|6|0;DP=12;QUALapprox=200;RAW_GT_COUNT=0,1,0;RAW_MQandDP=43200,12;VarDP=12 GT:AD:DP:GQ:PL:SB 0/1:6,6,0:12:99:200,0,210,218,228,446:3,3,3,3",
        "chr1 1400 . T *,C,<NON_REF> 50 . AS_QUALapprox=|0|160|0;AS_RAW_MQ=3600.00|18000.00|18000.00|0.00;AS_VarDP=1|5|5|0;DP=11;QUALapprox=300;RAW_GT_COUNT=0,0,1;RAW_MQandDP=39600,11;VarDP=11 GT:AD:DP:GQ:PL:SB 1/2:1,5,5,0:11:60:300,150,160,140,0,170,320,180,190,400:1,0,5,5",
        "chr1 1500 . C T,<NON_REF> 60 . AS_QUALapprox=|200|0;AS_RAW_MQ=7200.00|32400.00|0.00;AS_VarDP=2|9|0;DP=12;QUALapprox=200;RAW_GT_COUNT=0,0,1;RAW_MQandDP=43200,12;VarDP=11 GT:AD:DP:GQ:PL:SB 1:2,9,0:12:99:200,0,220:1,1,4,5",
        "chr1 1600 . T G,<NON_REF> 60 . AS_QUALapprox=|195|0;AS_RAW_MQ=3600.00|28800.00|0.00;AS_VarDP=1|8|0;DP=12;QUALapprox=195;RAW_GT_COUNT=0,0,1;RAW_MQandDP=43200,12;VarDP=9 GT:AD:DP:GQ:PL:SB 1/1/1:1,8,0:11:70:195,107,232,0,70,289,139,244,70,76:0,1,4,6",
        "chr1 1700 . T A,<NON_REF> 50 . AS_QUALapprox=|160|0;AS_RAW_MQ=3600.00|18000.00|0.00;AS_VarDP=1|5|0;DP=11;QUALapprox=160;RAW_GT_COUNT=0,1,0;RAW_MQandDP=39600,11;VarDP=6 GT:AD:DP:GQ:PL:SB 0/1:1,5,0:11:30:160,0,30,180,50,260:1,0,5,5",
        "chr1 1800 . C T,<NON_REF> 30 . AS_QUALapprox=|90|0;AS_RAW_MQ=7200.00|25200.00|0.00;AS_VarDP=2|7|0;DP=9;QUALapprox=90;RAW_GT_COUNT=0,0,1;RAW_MQandDP=32400,9;VarDP=9 GT:AD:DP:GQ:PL:SB 1/1:2,7,0:9:5:90,5,0,96,10,100:1,1,3,4",
        "chr1 1900 . C <NON_REF> . . END=1900 GT:DP:GQ:MIN_DP:PL 0/0:10:0:10:0,0,0",
        "chr1 1910 . G <NON_REF> . . END=1910 GT:DP:GQ:MIN_DP:PL 0/0:10:0:10:0,0,0",
        "chr1 1920 . C <NON_REF> . . END=1920 GT:DP:GQ:MIN_DP:PL 0/0:10:0:10:0,0,0",
        "chr1 1930 . C A,<NON_REF> 50 . AS_QUALapprox=|200|0;AS_RAW_MQ=18000.00|18000.00|0.00;AS_VarDP=5|5|0;DP=10;QUALapprox=200;RAW_GT_COUNT=0,1,0;RAW_MQandDP=36000,10;VarDP=10 GT:AD:DP:GQ:PL:SB 0/1:5,5,0:10:99:200,0,250,220,260,480:2,3,2,3",
        "chr1 1940 . G A,<NON_REF> 50 . AS_QUALapprox=|200|0;AS_RAW_MQ=18000.00|18000.00|0.00;AS_VarDP=5|5|0;DP=10;QUALapprox=200;RAW_GT_COUNT=0,1,0;RAW_MQandDP=36000,10;VarDP=10 GT:AD:DP:GQ:PL:SB 0/1:5,5,0:10:99:200,0,250,220,260,480:2,3,2,3",
        "chr1 1950 . T G,<NON_REF> 60 . AS_QUALapprox=|200|0;AS_RAW_MQ=7200.00|14400.00|0.00;AS_VarDP=2|4|0;DP=10;QUALapprox=200;RAW_GT_COUNT=0,1,0;RAW_MQandDP=36000,10;VarDP=6 GT:AD:DP:GQ:PL:SB 0/1:2,4,0:10:99:200,0,250,220,260,500:1,1,4,4",
        "chr1 1960 . T G,<NON_REF> 60 . AS_QUALapprox=|290|0;AS_RAW_MQ=3600.00|28800.00|0.00;AS_VarDP=1|8|0;DP=12;QUALapprox=290;RAW_GT_COUNT=0,0,1;RAW_MQandDP=43200,12;VarDP=9 GT:AD:DP:GQ:PL:SB 1/1:1,8,0:12:0:290,50,0,0,60,390:1,0,5,6",
    ];

    /// The calls of the gVCF sites, as a VCF made of the gVCF's records keeps them (e.g. with
    /// `bcftools view --trim-alt-alleles`: the called alleles, untrimmed).
    const CALLS: [&str; 26] = [
        "chr1 100 . A C 50 PASS . GT 0/1",
        "chr1 200 . G C 60 PASS . GT 0/1",
        "chr1 300 . C A,T 70 PASS . GT 1/2",
        "chr1 400 . ATT AT 80 PASS . GT 0/1",
        "chr1 500 . T C 90 PASS . GT 1/1",
        "chr1 700 . A G 3 PASS . GT 0/1",
        "chr1 800 . C T 40 PASS . GT 0/1",
        "chr1 900 . G A 45 PASS . GT 0/1",
        "chr1 1000 . CA C 55 PASS . GT 0/1",
        "chr1 1100 . T TA 65 PASS . GT 1/1",
        "chr1 1200 . T G 60 PASS . GT 1/1",
        "chr1 1300 . C T 40 PASS . GT 0/1",
        "chr1 1310 . A G 40 PASS . GT 0/1",
        "chr1 1398 . GTT G 50 PASS . GT 0/1",
        "chr1 1400 . T *,C 50 PASS . GT 1/2",
        "chr1 1500 . C T 60 PASS . GT 1",
        "chr1 1600 . T G 60 PASS . GT 1/1/1",
        "chr1 1700 . T *,A 50 PASS . GT 1/2",
        "chr1 1800 . C T 30 PASS . GT 1/1",
        "chr1 1900 . C A 50 PASS . GT 0/1",
        "chr1 1910 . G C 60 PASS . GT 1/1",
        "chr1 1920 . C T 60 PASS . GT 1/1",
        "chr1 1930 . C A 50 PASS . GT ./.",
        "chr1 1940 . G A 50 PASS . GT ./1",
        "chr1 1950 . T C 60 PASS . GT 0/1",
        "chr1 1960 . T G 60 PASS . GT 1/1",
    ];

    /// The columns of the gVCF source's annotations: the raw annotations, and the features of
    /// them.
    const GVCF_FEATURES: [&str; 11] = [
        "raw_mq",
        "raw_dp",
        "qual_approx",
        "var_dp",
        "as_mq_ref",
        "as_mq_alt",
        "mq",
        "dp_norm",
        "qd",
        "as_alt_frac",
        "n_alt",
    ];

    /// The acceptance test of #65: the features winnowr builds from HaplotypeCaller's own gVCF are
    /// those it builds from the gVCF ReblockGVCF made of it, but at the calls whose genotype or
    /// alleles ReblockGVCF changes or whose missing RAW_MQandDP it fills in, and the table records
    /// that they were computed.
    #[test]
    fn features_from_an_unreblocked_gvcf_are_those_of_the_reblocked_gvcf() {
        let dir = TempDir::new().unwrap();
        let tabs = |records: &[&str]| -> Vec<String> {
            records.iter().map(|record| record.replace(' ', "\t")).collect()
        };
        let write = |name: &str, fields: &[&str], records: &[&str]| {
            let lines = tabs(records);
            let lines: Vec<&str> = lines.iter().map(String::as_str).collect();
            write_indexed_vcf(dir.path(), name, &vcf_header(fields, &["S1"]), &lines)
        };
        let vcf = write("calls.vcf.gz", &[CALL_FIELDS], &CALLS);
        let unreblocked =
            write("raw.g.vcf.gz", &[CALL_FIELDS, GVCF_FIELDS, UNREBLOCKED_FIELDS], &UNREBLOCKED);
        let reblocked = write(
            "reblocked.g.vcf.gz",
            &[CALL_FIELDS, GVCF_FIELDS, RAW_FIELDS, REBLOCKED_FIELDS, GVCF_DEPTHS],
            &REBLOCKED,
        );
        let summary = VcfSummary::read(&vcf).unwrap();
        // A given depth median, so that dp_norm does not depend on the calls that differ.
        let table = |gvcf: &Path| {
            let inputs = TableInputs {
                annotations: AnnotationInputs::Gvcf(Some(gvcf)),
                dp_median: Some(10.0),
                ..TableInputs::default()
            };
            build_feature_table("S1", &vcf, &["chr1"], &summary, &inputs).unwrap()
        };
        let (computed, read) = (table(&unreblocked), table(&reblocked));
        assert_eq!(
            computed.info().gvcf_annotations,
            crate::feature_source::GvcfAnnotations::Computed
        );
        assert_eq!(read.info().gvcf_annotations, crate::feature_source::GvcfAnnotations::Read);
        assert_eq!(computed.num_rows(), CALLS.len());

        // Every other column is the VCF's, so the same.
        for name in read.column_names() {
            if !GVCF_FEATURES.contains(&name) {
                let (a, b) =
                    (computed.batch().column_by_name(name), read.batch().column_by_name(name));
                assert_eq!(a.map(|c| c.to_data()), b.map(|c| c.to_data()), "{name}");
            }
        }
        let positions = read.i64_column("pos").unwrap();
        let same = |a: f64, b: f64| (a.is_nan() && b.is_nan()) || (a - b).abs() < 1e-12;
        for feature in GVCF_FEATURES {
            let (a, b) = (computed.f64_column(feature).unwrap(), read.f64_column(feature).unwrap());
            for ((&pos, &a), &b) in positions.iter().zip(a.iter()).zip(b.iter()) {
                // The documented differences: at 1100 ReblockGVCF filled in the RAW_MQandDP
                // HaplotypeCaller did not write, at 1700 it dropped the `*` whose spanning
                // deletion it did not output, and at 1950 it re-genotyped 0/2 as 0/1, as the
                // alleles of 0/2 are not all in the best genotype by FORMAT/PL.
                if ![1100, 1700, 1950].contains(&pos) {
                    assert!(same(a, b), "{feature} at {pos}: computed {a}, reblocked {b}");
                }
            }
        }
        let row = |pos: i64| positions.iter().position(|&p| p == pos).unwrap();
        let qd = |table: &FeatureTable, pos: i64| table.f64_column("qd").unwrap()[row(pos)];
        let n_alt = |table: &FeatureTable, pos: i64| table.f64_column("n_alt").unwrap()[row(pos)];
        // Sites ReblockGVCF writes as reference blocks have no annotations either way: 600 (0/0),
        // 700 (best genotype 0/0), 1900 (best genotype calls <NON_REF>), 1910 and 1920 (with
        // ALT 1 dropped, the best genotype is 0/0, or calls <NON_REF>).
        for pos in [600, 700, 1900, 1910, 1920] {
            if positions.contains(&pos) {
                assert!(qd(&computed, pos).is_nan() && qd(&read, pos).is_nan(), "{pos}");
            }
        }
        // No-calls ReblockGVCF re-genotypes as 0/1: QUALapprox 200 over VarDP 10.
        assert_eq!((qd(&computed, 1930), qd(&computed, 1940)), (20.0, 20.0));
        // No RAW_MQandDP, so no annotations.
        assert!(qd(&computed, 1100).is_nan());
        assert_eq!(qd(&read, 1100), 25.0);
        // The `*` is kept: QUALapprox PL[0] 300 over VarDP 11, with two ALTs.
        assert_eq!((qd(&computed, 1700), n_alt(&computed, 1700)), (300.0 / 11.0, 2.0));
        assert_eq!((qd(&read, 1700), n_alt(&read, 1700)), (160.0 / 6.0, 1.0));
        // HaplotypeCaller's 0/2 is kept: QUALapprox 200 less 10 (0/2's PL) over VarDP 6.
        assert_eq!((qd(&computed, 1950), qd(&read, 1950)), (190.0 / 6.0, 200.0 / 6.0));
    }
}
