//! The raw HaplotypeCaller annotations that gVCF-mode calling produces.
//!
//! In reblocked `--dragen-mode` gVCFs, variant sites carry `RAW_MQandDP` (sum of squared mapping
//! qualities and the read depth), `QUALapprox`, `VarDP` and `AS_RAW_MQ` (per-allele sum of squared
//! mapping qualities, `|`-separated, with the `<NON_REF>` allele last). Reference blocks do not,
//! and are skipped. A VCF extracted from the gVCF may keep the same annotations, set for its own
//! alleles (with `AS_RAW_MQ` one value per allele and no `<NON_REF>`), in which case they are read
//! from the VCF itself.
//!
//! HaplotypeCaller's own (un-reblocked) gVCF has `RAW_MQandDP` and `AS_RAW_MQ`, but not
//! `QUALapprox` or `VarDP`, which `ReblockGVCF -do-qual-approx` adds, and its `AS_RAW_MQ` has a
//! value for every allele of the record, including those the genotype does not call. Such a gVCF
//! (one whose header declares neither `QUALapprox` nor `VarDP`) has the annotations computed as
//! ReblockGVCF computes them (see [`reblocked_annotation`]), for all of its sites: the header, not
//! each record, decides, so that the two ways are never mixed within a gVCF (see
//! [`GvcfAnnotations`]).

use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result, bail};
use rust_htslib::bcf::header::HeaderView;
use rust_htslib::bcf::{IndexedReader, Read};

use crate::alleles::{
    SPANNING_DELETION, genotype_count, genotype_index, is_gatk_concrete_alt, is_symbolic,
    trimmed_pair,
};
use crate::feature_source::GvcfAnnotations;
use crate::vcf::{FieldReader, check_contigs, fetch_span, has_format, has_info};

/// The raw INFO annotations read. A VCF that supplies them, and a reblocked gVCF, declares all of
/// them; HaplotypeCaller's own gVCF declares only `RAW_MQandDP` and `AS_RAW_MQ`, and has the
/// others computed (see [`check_gvcf_header`]).
pub const RAW_ANNOTATION_INFO: [&str; 4] = ["RAW_MQandDP", "QUALapprox", "VarDP", "AS_RAW_MQ"];

/// The gVCF allele standing for any unobserved alternate allele.
pub const NON_REF: &[u8] = b"<NON_REF>";

/// True for an alternate allele other than [`NON_REF`]: one that is counted and annotated.
#[must_use]
pub fn is_concrete_alt<A: AsRef<[u8]>>(allele: A) -> bool {
    allele.as_ref() != NON_REF
}

/// The raw annotations at one variant site, from the gVCF or the VCF. Missing values are NaN.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RawAnnotation {
    /// The sum of squared mapping qualities (`RAW_MQandDP[0]`).
    pub raw_mq: f64,
    /// The read depth used for `RAW_MQandDP` (`RAW_MQandDP[1]`).
    pub raw_dp: f64,
    /// `QUALapprox`.
    pub qual_approx: f64,
    /// `VarDP`.
    pub var_dp: f64,
    /// The reference allele's `AS_RAW_MQ`.
    pub as_mq_ref: f64,
    /// `AS_RAW_MQ` summed over the alternate alleles (excluding `<NON_REF>`).
    pub as_mq_alt: f64,
    /// The number of alternate alleles (excluding `<NON_REF>`).
    pub n_alt: f64,
    /// Not a gVCF annotation: the VCF feature source's INFO/SOR fallback, which the `sor` feature
    /// takes when FORMAT/SB is missing (see [`crate::vcf_source::derive_annotation`]). Always NaN
    /// for the gVCF source, whose `sor` comes from FORMAT/SB only, as its models were trained.
    pub sor: f64,
}

impl RawAnnotation {
    /// The annotations of a record that has none.
    pub const MISSING: RawAnnotation = RawAnnotation {
        raw_mq: f64::NAN,
        raw_dp: f64::NAN,
        qual_approx: f64::NAN,
        var_dp: f64::NAN,
        as_mq_ref: f64::NAN,
        as_mq_alt: f64::NAN,
        n_alt: f64::NAN,
        sor: f64::NAN,
    };
}

/// The raw annotations a VCF or gVCF header does not declare, in [`RAW_ANNOTATION_INFO`] order.
#[must_use]
pub fn missing_raw_annotations(header: &HeaderView) -> Vec<&'static str> {
    RAW_ANNOTATION_INFO.into_iter().filter(|key| !has_info(header, key.as_bytes())).collect()
}

/// True if a VCF header declares every raw annotation, so its records can supply them.
#[must_use]
pub fn has_raw_annotations(header: &HeaderView) -> bool {
    missing_raw_annotations(header).is_empty()
}

/// The FORMAT fields that [`reblocked_annotation`] computes from.
const REBLOCKING_FORMAT: [&str; 3] = ["GT", "PL", "AD"];

/// Checks that a gVCF header declares the raw annotations and `contigs`, and says how its
/// annotations are obtained: read, when it declares all of [`RAW_ANNOTATION_INFO`] (e.g. a
/// reblocked gVCF), or computed, when it declares `RAW_MQandDP` and `AS_RAW_MQ` but neither
/// `QUALapprox` nor `VarDP` (HaplotypeCaller's own gVCF: ReblockGVCF always declares both).
///
/// # Errors
///
/// Returns an error if a contig is not in the header (e.g. `1` vs `chr1` naming), the header does
/// not declare `RAW_MQandDP` or `AS_RAW_MQ`, declares only one of `QUALapprox` and `VarDP`, or, to
/// compute the annotations, does not have exactly one sample or declare FORMAT/GT, FORMAT/PL and
/// FORMAT/AD.
pub fn check_gvcf_header<S: AsRef<str>>(
    header: &HeaderView,
    path: &Path,
    contigs: &[S],
) -> Result<GvcfAnnotations> {
    check_contigs(header, contigs, path)?;
    let undeclared: Vec<&str> = ["RAW_MQandDP", "AS_RAW_MQ"]
        .into_iter()
        .filter(|key| !has_info(header, key.as_bytes()))
        .collect();
    if !undeclared.is_empty() {
        bail!(
            "--gvcf {} lacks the INFO annotations {}, which HaplotypeCaller writes in gVCF mode \
             (e.g. with --dragen-mode): give the gVCF HaplotypeCaller wrote, or the one \
             ReblockGVCF made of it",
            path.display(),
            undeclared.join(", ")
        );
    }
    match (has_info(header, b"QUALapprox"), has_info(header, b"VarDP")) {
        (true, true) => Ok(GvcfAnnotations::Read),
        (false, false) => {
            let samples = header.sample_count();
            if samples != 1 {
                bail!(
                    "gVCF {} lacks QUALapprox and VarDP, which winnowr computes from its sample's \
                     genotype, but it has {samples} samples: it must have exactly one",
                    path.display()
                );
            }
            let undeclared: Vec<String> = REBLOCKING_FORMAT
                .iter()
                .filter(|field| !has_format(header, field.as_bytes()))
                .map(|field| format!("FORMAT/{field}"))
                .collect();
            if !undeclared.is_empty() {
                bail!(
                    "gVCF {} lacks QUALapprox and VarDP, which winnowr computes from FORMAT/GT, \
                     FORMAT/PL and FORMAT/AD, but it does not declare {}",
                    path.display(),
                    undeclared.join(", ")
                );
            }
            Ok(GvcfAnnotations::Computed)
        }
        (qual_approx, _) => {
            let (declared, missing) =
                if qual_approx { ("QUALapprox", "VarDP") } else { ("VarDP", "QUALapprox") };
            bail!(
                "gVCF {} declares {declared} but not {missing}: it is neither HaplotypeCaller's \
                 gVCF (which has neither) nor one from ReblockGVCF -do-qual-approx (which has \
                 both)",
                path.display()
            )
        }
    }
}

/// A record's `RAW_MQandDP` (its sum of squared mapping qualities and its depth, NaN where
/// missing), or `None` if it has none (e.g. a reference block).
///
/// # Errors
///
/// Returns an error if htslib cannot decode it.
fn raw_mq_and_dp(
    fields: &mut FieldReader,
    record: &rust_htslib::bcf::Record,
) -> Result<Option<(f64, f64)>> {
    let element = |values: &[f64], index: usize| values.get(index).copied().unwrap_or(f64::NAN);
    Ok(fields.info(record, b"RAW_MQandDP")?.map(|values| (element(values, 0), element(values, 1))))
}

/// Reads the raw annotations of one record (a gVCF variant site or a VCF call), or `None` if it
/// has no `RAW_MQandDP` (e.g. a reference block).
///
/// # Errors
///
/// Returns an error if htslib cannot decode an annotation.
pub fn raw_annotation(
    fields: &mut FieldReader,
    record: &rust_htslib::bcf::Record,
    alleles: &[&[u8]],
) -> Result<Option<RawAnnotation>> {
    let Some((raw_mq, raw_dp)) = raw_mq_and_dp(fields, record)? else {
        return Ok(None);
    };
    let qual_approx = fields.info_value(record, b"QUALapprox", 0)?;
    let var_dp = fields.info_value(record, b"VarDP", 0)?;
    let (as_mq_ref, as_mq_alt, n_alt) = match fields.info(record, b"AS_RAW_MQ")? {
        Some(values) => split_as_raw_mq(values, alleles),
        None => (f64::NAN, f64::NAN, f64::NAN),
    };
    Ok(Some(RawAnnotation {
        raw_mq,
        raw_dp,
        qual_approx,
        var_dp,
        as_mq_ref,
        as_mq_alt,
        n_alt,
        sor: f64::NAN,
    }))
}

/// Splits per-allele `AS_RAW_MQ` values into the reference share, the summed alternate share
/// (excluding `<NON_REF>`) and the number of alternate alleles (excluding `<NON_REF>`).
///
/// Missing (NaN) values count as zero. All three are NaN when there is not one value per allele.
#[must_use]
pub fn split_as_raw_mq<S: AsRef<[u8]>>(values: &[f64], alleles: &[S]) -> (f64, f64, f64) {
    if values.len() != alleles.len() || values.is_empty() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let or_zero = |value: f64| if value.is_nan() { 0.0 } else { value };
    let alt_values: Vec<f64> = values[1..]
        .iter()
        .zip(&alleles[1..])
        .filter(|(_, allele)| is_concrete_alt(allele))
        .map(|(&value, _)| value)
        .collect();
    let as_mq_alt = alt_values.iter().copied().map(or_zero).sum();
    (or_zero(values[0]), as_mq_alt, alt_values.len() as f64)
}

/// The values of one variant site of HaplotypeCaller's un-reblocked gVCF that
/// [`reblocked_annotation`] computes ReblockGVCF's annotations from. Missing numbers are NaN.
#[derive(Debug, Clone, Copy)]
struct UnreblockedSite<'a> {
    /// REF, then the ALT alleles (`<NON_REF>` included).
    alleles: &'a [&'a [u8]],
    /// FORMAT/GT's allele indices, in any order (`None` for a missing allele).
    genotype: &'a [Option<u32>],
    /// FORMAT/PL, if the site has it.
    pl: Option<&'a [f64]>,
    /// FORMAT/AD, if the site has it.
    ad: Option<&'a [f64]>,
    /// FORMAT/DP.
    format_dp: f64,
    /// INFO/DP.
    info_dp: f64,
    /// INFO/AS_RAW_MQ's values, if the site has it.
    as_raw_mq: Option<&'a [f64]>,
    /// INFO/RAW_MQandDP's sum of squared mapping qualities and depth.
    raw_mq_and_dp: (f64, f64),
}

/// ReblockGVCF's annotations of an un-reblocked gVCF site (see [`reblocked_annotation`]).
#[derive(Debug, Clone, PartialEq)]
struct ReblockedSite {
    /// The raw annotations.
    annotation: RawAnnotation,
    /// The alleles ReblockGVCF keeps, as indices into the site's alleles: REF, the called alleles
    /// and the symbolic ALTs (`<NON_REF>`), ascending.
    kept: Vec<usize>,
}

/// True if a genotype (allele indices into `alleles`) is one ReblockGVCF writes as a call: it
/// calls a concrete ALT (not `*`) and no symbolic one (`<NON_REF>`). ReblockGVCF writes any other
/// as a reference block (`shouldBeReblocked`, and `makeGenotypeCall`'s hom-ref for a genotype
/// with `<NON_REF>`).
fn is_call(alleles: &[&[u8]], genotype: &[u32]) -> bool {
    let calls = |test: fn(&[u8]) -> bool| {
        genotype.iter().any(|&index| index > 0 && test(alleles[index as usize]))
    };
    calls(is_gatk_concrete_alt) && !calls(is_symbolic)
}

/// The best genotype by FORMAT/PL among those of `ploidy` alleles drawn from `alleles` (ascending
/// allele indices), and its PL: the smallest PL, and of genotypes with the smallest, the first in
/// the VCF order (as GATK's `minElementIndex`, and `maxElementIndex` over the likelihoods of the
/// subset alleles, which keep their order, take it). `pl` has a value for every genotype of every
/// allele of the site.
fn best_genotype(pl: &[f64], alleles: &[u32], ploidy: usize) -> (Vec<u32>, f64) {
    // Each genotype is a non-decreasing sequence of positions in `alleles`.
    let mut positions = vec![0usize; ploidy];
    let mut genotype = Vec::with_capacity(ploidy);
    let mut best: Option<(f64, usize, Vec<u32>)> = None;
    loop {
        genotype.clear();
        genotype.extend(positions.iter().map(|&i| alleles[i]));
        let index = genotype_index(&genotype).expect("the genotype count fits, so its indices do");
        let candidate = (pl[index], index);
        if best.as_ref().is_none_or(|(value, at, _)| candidate < (*value, *at)) {
            best = Some((candidate.0, candidate.1, genotype.clone()));
        }
        let Some(last) = positions.iter().rposition(|&i| i + 1 < alleles.len()) else {
            let (value, _, genotype) = best.expect("there is at least one genotype");
            return (genotype, value);
        };
        let next = positions[last] + 1;
        positions[last..].fill(next);
    }
}

/// ReblockGVCF's (`-do-qual-approx`) raw annotations of a variant site of HaplotypeCaller's
/// un-reblocked gVCF, with HaplotypeCaller's genotype (FORMAT/GT) as the call, or `None` where
/// ReblockGVCF writes a reference block (or cannot compute them).
///
/// As GATK 4.6's `ReblockGVCF` (`regenotypeVC`, `cleanUpHighQualityVariant`,
/// `addQualAnnotations`), from FORMAT/PL (as ReblockGVCF without `--posteriors-key` does):
///
/// * the site is a reference block (`None`) when the best genotype by FORMAT/PL (see
///   [`best_genotype`]) does not call a concrete ALT (not `*`), or calls a symbolic one
///   (`<NON_REF>`); and so is a site without FORMAT/PL, with a missing value in it, or with one
///   of the wrong length (no genotype can be read from it);
/// * a genotype with a missing allele (e.g. `./1`) is re-genotyped as that best genotype, as
///   ReblockGVCF does; otherwise HaplotypeCaller's genotype is the call (below), and the site is
///   a reference block unless it calls a concrete ALT and no symbolic one (e.g. `0/0`);
/// * ReblockGVCF keeps REF, the called alleles and the symbolic ALTs, and drops the other ALTs.
///   When it drops any, it re-genotypes the call from the FORMAT/PL of the kept alleles, and
///   writes a reference block when their best genotype is hom-ref or calls `<NON_REF>`;
/// * `QUALapprox` is FORMAT/PL\[0\] when no ALT is dropped, and otherwise FORMAT/PL\[0\] less the
///   smallest FORMAT/PL among the genotypes of the kept alleles, as subsetting renormalizes the
///   PLs (any ploidy; see [`genotype_index`]);
/// * `VarDP` is the FORMAT/AD of the kept alleles but `<NON_REF>` (whose depth ReblockGVCF zeroes)
///   summed, else (a zero sum, or no FORMAT/AD) FORMAT/DP as written, and a zero (or missing)
///   depth is replaced with INFO/DP, or 1 without it (`QualByDepth.getDepth`; see
///   [`crate::vcf_source::replace_zero_var_dp`]). A FORMAT/AD with a missing value counts as
///   none, as htsjdk then drops it, and so does one of the wrong length (which GATK would sum as
///   written when no ALT is dropped, and cannot subset otherwise);
/// * `AS_RAW_MQ` is cut to the kept alleles (see [`split_as_raw_mq`]): `n_alt` counts the called
///   ALTs, `*` included; missing (NaN) unless it has one value per allele;
/// * `RAW_MQandDP` is as written.
///
/// The values differ from ReblockGVCF's only at the calls of [`GvcfAnnotations::DIFFERENCES`]:
/// where ReblockGVCF re-genotypes a call whose alleles are not all in its best genotype by
/// FORMAT/PL (as `--dragen-mode` calls genotyped from posteriors can be) and keeps a call,
/// winnowr keeps HaplotypeCaller's genotype, the one a VCF made of the gVCF's records carries;
/// ReblockGVCF drops a called `*` whose spanning deletion it did not output, which winnowr cannot
/// see; and it fills in a missing `RAW_MQandDP` (see [`computed_site`]).
fn reblocked_annotation(site: &UnreblockedSite<'_>) -> Option<ReblockedSite> {
    let (alleles, n_alleles, ploidy) = (site.alleles, site.alleles.len(), site.genotype.len());
    if ploidy == 0 {
        return None;
    }
    // htsjdk drops a FORMAT/PL with a missing value, and ReblockGVCF makes a site without one a
    // reference block; a FORMAT/PL of the wrong length has no genotypes to read.
    let pl = site.pl.filter(|pl| {
        !pl.iter().any(|value| value.is_nan())
            && genotype_count(n_alleles, ploidy) == Some(pl.len())
    })?;
    let every_allele: Vec<u32> = (0..n_alleles as u32).collect();
    let (best, _) = best_genotype(pl, &every_allele, ploidy);
    if !is_call(alleles, &best) {
        return None;
    }
    let called: Vec<u32> = if site.genotype.contains(&None) {
        best
    } else {
        site.genotype
            .iter()
            .map(|allele| allele.filter(|&index| (index as usize) < n_alleles))
            .collect::<Option<_>>()?
    };
    if !is_call(alleles, &called) {
        return None;
    }
    let kept: Vec<u32> = (0..n_alleles as u32)
        .filter(|&index| {
            index == 0 || called.contains(&index) || is_symbolic(alleles[index as usize])
        })
        .collect();
    let qual_approx = if kept.len() == n_alleles {
        pl[0]
    } else {
        let (subset_best, min) = best_genotype(pl, &kept, ploidy);
        if subset_best.iter().all(|&index| index == 0)
            || subset_best.iter().any(|&index| is_symbolic(alleles[index as usize]))
        {
            return None;
        }
        pl[0] - min
    };
    let ad = site.ad.filter(|ad| ad.len() == n_alleles && !ad.iter().any(|d| d.is_nan()));
    let ad_total: f64 = ad.map_or(0.0, |ad| {
        kept.iter()
            .filter(|&&index| !is_symbolic(alleles[index as usize]))
            .map(|&index| ad[index as usize])
            .sum()
    });
    let depth = if ad_total != 0.0 || site.format_dp.is_nan() { ad_total } else { site.format_dp };
    let var_dp = crate::vcf_source::replace_zero_var_dp(depth, site.info_dp);
    let (as_mq_ref, as_mq_alt, n_alt) = match site.as_raw_mq {
        Some(values) if values.len() == n_alleles => {
            let values: Vec<f64> = kept.iter().map(|&index| values[index as usize]).collect();
            let alleles: Vec<&[u8]> = kept.iter().map(|&index| alleles[index as usize]).collect();
            split_as_raw_mq(&values, &alleles)
        }
        _ => (f64::NAN, f64::NAN, f64::NAN),
    };
    let (raw_mq, raw_dp) = site.raw_mq_and_dp;
    Some(ReblockedSite {
        annotation: RawAnnotation {
            raw_mq,
            raw_dp,
            qual_approx,
            var_dp,
            as_mq_ref,
            as_mq_alt,
            n_alt,
            sor: f64::NAN,
        },
        kept: kept.into_iter().map(|index| index as usize).collect(),
    })
}

/// The alleles of a gVCF variant site that calls are matched to (see [`GvcfSite::has_alleles`]).
#[derive(Debug, Clone, PartialEq)]
pub enum SiteAlleles {
    /// The alleles of a site whose annotations were read, as written.
    Written {
        /// The reference allele.
        reference: Vec<u8>,
        /// The alternate alleles, excluding `<NON_REF>`.
        alts: Vec<Vec<u8>>,
    },
    /// The alleles of a site whose annotations were computed (see [`reblocked_annotation`]).
    Trimmed {
        /// The reference allele, as written.
        reference: Vec<u8>,
        /// Each kept ALT allele but `<NON_REF>` and `*` (which calls are not matched by), with
        /// REF, as a [`trimmed_pair`].
        pairs: Vec<(Vec<u8>, Vec<u8>)>,
    },
}

/// A gVCF variant site with raw annotations.
#[derive(Debug, Clone, PartialEq)]
pub struct GvcfSite {
    /// The alleles calls are matched to.
    pub alleles: SiteAlleles,
    /// The raw annotations.
    pub annotation: RawAnnotation,
}

impl GvcfSite {
    /// True if the site has the call's reference allele and every one of its alternate alleles
    /// other than `*` (ignoring case).
    ///
    /// A site whose annotations were computed holds HaplotypeCaller's alleles, which ReblockGVCF
    /// (and GenotypeGVCFs) trim once they drop the ALTs the genotype does not call, while a VCF
    /// made from the gVCF's records by e.g. `bcftools view --trim-alt-alleles` keeps them as they
    /// are: each of the call's ALTs is compared with REF as a [`trimmed_pair`], so that either form
    /// matches. A call of only `*` needs the site's REF.
    pub fn has_alleles<S: AsRef<[u8]>>(&self, reference: &[u8], alts: &[S]) -> bool {
        let mut alts = alts.iter().map(AsRef::as_ref).filter(|&alt| alt != SPANNING_DELETION);
        match &self.alleles {
            SiteAlleles::Trimmed { reference: site_reference, pairs } => {
                let mut any = false;
                let all = alts.all(|alt| {
                    any = true;
                    pairs.contains(&trimmed_pair(reference, alt))
                });
                all && (any || site_reference.eq_ignore_ascii_case(reference))
            }
            SiteAlleles::Written { reference: site_reference, alts: site_alts } => {
                site_reference.eq_ignore_ascii_case(reference)
                    && alts.all(|alt| {
                        site_alts.iter().any(|site_alt| site_alt.eq_ignore_ascii_case(alt))
                    })
            }
        }
    }
}

/// The gVCF site whose annotations a call takes: the first site at the call's position with the
/// call's alleles (see [`GvcfSite::has_alleles`]), or else the first site at the position.
///
/// Matching alleles keeps a call from taking the annotations of a different variant that the
/// gVCF reports at the same position. The fallback to the first site keeps calls whose alleles
/// the gVCF represents differently; callers count and report it.
pub fn matching_site<'a, S: AsRef<[u8]>>(
    sites: &'a [GvcfSite],
    reference: &[u8],
    alts: &[S],
) -> Option<&'a GvcfSite> {
    sites.iter().find(|site| site.has_alleles(reference, alts)).or_else(|| sites.first())
}

/// The gVCF variant sites at a contig's calls (see [`read_gvcf_sites`]).
#[derive(Debug, Default)]
pub struct GvcfSites {
    /// The sites with raw annotations, by 1-based position, in gVCF order at each position.
    pub sites: HashMap<u64, Vec<GvcfSite>>,
    /// The positions of the variant sites of HaplotypeCaller's un-reblocked gVCF whose
    /// annotations were not computed, as ReblockGVCF would write them as reference blocks (see
    /// [`reblocked_annotation`]).
    pub reference_blocks: HashSet<u64>,
}

/// Reads the gVCF variant sites that have raw annotations at `positions` (1-based) on one
/// contig. Reading stops after the last of `positions`.
///
/// With [`GvcfAnnotations::Computed`] (see [`check_gvcf_header`]) each site's annotations are
/// computed as ReblockGVCF would (see [`reblocked_annotation`]), and a site ReblockGVCF would
/// write as a reference block is skipped, as reference blocks are; with
/// [`GvcfAnnotations::Read`] they are read.
///
/// # Errors
///
/// Returns an error if `annotations` is [`GvcfAnnotations::Mixed`] (which no gVCF is), the gVCF
/// header does not declare the contig, or the gVCF cannot be read.
pub fn read_gvcf_sites(
    gvcf: &mut IndexedReader,
    path: &Path,
    contig: &str,
    positions: &HashSet<u64>,
    annotations: GvcfAnnotations,
) -> Result<GvcfSites> {
    let compute = match annotations {
        GvcfAnnotations::Read => false,
        GvcfAnnotations::Computed => true,
        GvcfAnnotations::Mixed => {
            bail!("gVCF {}: a gVCF's annotations cannot be mixed", path.display())
        }
    };
    let mut read =
        GvcfSites { sites: HashMap::with_capacity(positions.len()), ..GvcfSites::default() };
    let (Some(&first), Some(&last)) = (positions.iter().min(), positions.iter().max()) else {
        return Ok(read);
    };
    // From the first position: the records before it are not needed.
    if !fetch_span(gvcf, contig, first.saturating_sub(1), Some(last), path)? {
        return Ok(read);
    }
    let mut record = gvcf.empty_record();
    let mut fields = FieldReader::new();
    while let Some(result) = gvcf.read(&mut record) {
        result.with_context(|| {
            format!("failed to read a record on {contig} from {}", path.display())
        })?;
        // Check the position first: most gVCF records are reference blocks at no call.
        let pos = u64::try_from(record.pos() + 1).unwrap_or(0);
        if pos > last {
            break;
        }
        if !positions.contains(&pos) {
            continue;
        }
        let alleles = record.alleles();
        let site = if compute {
            match computed_site(&mut fields, &record, &alleles)? {
                ComputedSite::Call(site) => Some(site),
                ComputedSite::ReferenceBlock => {
                    read.reference_blocks.insert(pos);
                    None
                }
                ComputedSite::NotAVariantSite => None,
            }
        } else {
            raw_annotation(&mut fields, &record, &alleles)?.map(|annotation| {
                let (reference, alts) =
                    alleles.split_first().map_or((&b""[..], &[][..]), |(r, a)| (*r, a));
                GvcfSite {
                    alleles: SiteAlleles::Written {
                        reference: reference.to_vec(),
                        alts: alts
                            .iter()
                            .filter(|&&alt| is_concrete_alt(alt))
                            .map(|alt| alt.to_vec())
                            .collect(),
                    },
                    annotation,
                }
            })
        };
        if let Some(site) = site {
            read.sites.entry(pos).or_default().push(site);
        }
    }
    Ok(read)
}

/// What a record of HaplotypeCaller's un-reblocked gVCF is, for [`computed_site`].
enum ComputedSite {
    /// A call, with ReblockGVCF's annotations.
    Call(GvcfSite),
    /// A variant site ReblockGVCF writes as a reference block (see [`reblocked_annotation`]).
    ReferenceBlock,
    /// A reference block, or a record without `RAW_MQandDP`.
    NotAVariantSite,
}

/// The site of a record of HaplotypeCaller's un-reblocked gVCF, with ReblockGVCF's annotations
/// (see [`reblocked_annotation`]) and the ALTs it keeps (without `<NON_REF>` and `*`).
///
/// # Errors
///
/// Returns an error if htslib cannot decode a field.
fn computed_site(
    fields: &mut FieldReader,
    record: &rust_htslib::bcf::Record,
    alleles: &[&[u8]],
) -> Result<ComputedSite> {
    // ReblockGVCF fills in a missing RAW_MQandDP from INFO/MQ; HaplotypeCaller writes it at every
    // variant site, so a record without it is taken for a reference block, as for a read gVCF.
    let Some(raw_mq_and_dp) = raw_mq_and_dp(fields, record)? else {
        return Ok(ComputedSite::NotAVariantSite);
    };
    let Some(genotype) = fields.genotype_alleles(record)? else {
        return Ok(ComputedSite::ReferenceBlock);
    };
    // The reader shares one buffer between fields, so each is copied out before the next is read.
    let pl = fields.format(record, b"PL")?.map(<[f64]>::to_vec);
    let ad = fields.format(record, b"AD")?.map(<[f64]>::to_vec);
    let format_dp =
        fields.format(record, b"DP")?.and_then(|dp| dp.first().copied()).unwrap_or(f64::NAN);
    let info_dp = fields.info_value(record, b"DP", 0)?;
    let as_raw_mq = fields.info(record, b"AS_RAW_MQ")?.map(<[f64]>::to_vec);
    let site = UnreblockedSite {
        alleles,
        genotype: &genotype,
        pl: pl.as_deref(),
        ad: ad.as_deref(),
        format_dp,
        info_dp,
        as_raw_mq: as_raw_mq.as_deref(),
        raw_mq_and_dp,
    };
    let Some(ReblockedSite { annotation, kept }) = reblocked_annotation(&site) else {
        return Ok(ComputedSite::ReferenceBlock);
    };
    let reference = alleles[0];
    let pairs = kept[1..]
        .iter()
        .map(|&index| alleles[index])
        .filter(|&alt| is_gatk_concrete_alt(alt))
        .map(|alt| trimmed_pair(reference, alt))
        .collect();
    Ok(ComputedSite::Call(GvcfSite {
        alleles: SiteAlleles::Trimmed { reference: reference.to_vec(), pairs },
        annotation,
    }))
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    const NAN3: (f64, f64, f64) = (f64::NAN, f64::NAN, f64::NAN);

    fn same(got: (f64, f64, f64), expected: (f64, f64, f64)) -> bool {
        let eq = |a: f64, b: f64| (a.is_nan() && b.is_nan()) || a == b;
        eq(got.0, expected.0) && eq(got.1, expected.1) && eq(got.2, expected.2)
    }

    fn site(reference: &str, alts: &[&str], raw_mq: f64) -> GvcfSite {
        GvcfSite {
            alleles: SiteAlleles::Written {
                reference: reference.as_bytes().to_vec(),
                alts: alts.iter().map(|alt| alt.as_bytes().to_vec()).collect(),
            },
            annotation: RawAnnotation { raw_mq, ..RawAnnotation::MISSING },
        }
    }

    #[rstest]
    #[case::exact(&["AT"], Some(2.0))]
    #[case::subset_of_site_alts(&["C"], Some(1.0))]
    #[case::ignores_spanning_deletion(&["*", "AT"], Some(2.0))]
    #[case::case_insensitive(&["at"], Some(2.0))]
    #[case::no_match_takes_the_first(&["G"], Some(1.0))]
    fn matches_sites_by_alleles(#[case] alts: &[&str], #[case] expected: Option<f64>) {
        let sites = [site("A", &["C", "T"], 1.0), site("A", &["AT"], 2.0)];
        let got = matching_site(&sites, b"A", alts).map(|s| s.annotation.raw_mq);
        assert_eq!(got, expected);
    }

    #[test]
    fn matching_requires_the_reference_allele() {
        let sites = [site("A", &["C"], 1.0), site("AT", &["A"], 2.0)];
        assert_eq!(matching_site(&sites, b"AT", &["A"]).map(|s| s.annotation.raw_mq), Some(2.0));
        assert!(matching_site(&[], b"A", &["C"]).is_none());
    }

    #[rstest]
    #[case::gvcf_with_non_ref(&[10.0, 20.0, 0.0], &["A", "C", "<NON_REF>"], (10.0, 20.0, 1.0))]
    #[case::vcf_multi_allelic(&[10.0, 20.0, 5.0], &["A", "C", "G"], (10.0, 25.0, 2.0))]
    #[case::missing_values_count_as_zero(&[f64::NAN, 20.0, f64::NAN], &["A", "C", "G"], (0.0, 20.0, 2.0))]
    #[case::wrong_count(&[10.0, 20.0], &["A", "C", "<NON_REF>"], NAN3)]
    #[case::empty(&[], &[] as &[&str], NAN3)]
    fn splits_as_raw_mq(
        #[case] values: &[f64],
        #[case] alleles: &[&str],
        #[case] expected: (f64, f64, f64),
    ) {
        let got = split_as_raw_mq(values, alleles);
        assert!(same(got, expected), "{got:?} != {expected:?}");
    }

    const NAN: f64 = f64::NAN;

    /// Parses a genotype such as `0/1`, `1|2`, `./.` or `1`, and `""` as no genotype.
    fn genotype(text: &str) -> Vec<Option<u32>> {
        if text.is_empty() {
            return Vec::new();
        }
        text.split(['/', '|']).map(|allele| allele.parse().ok()).collect()
    }

    /// The values of a site: its alleles (REF first), FORMAT/GT, FORMAT/PL, FORMAT/AD and
    /// FORMAT/DP, INFO/DP and AS_RAW_MQ (empty slices for absent fields).
    struct Site<'a> {
        alleles: &'a [&'a str],
        gt: &'a str,
        pl: &'a [f64],
        ad: &'a [f64],
        format_dp: f64,
        info_dp: f64,
        as_raw_mq: &'a [f64],
    }

    /// [`reblocked_annotation`] of a site: (QUALapprox, VarDP, AS_RAW_MQ's REF share, its ALT share,
    /// n_alt), or `None`.
    fn reblock(site: &Site<'_>) -> Option<[f64; 5]> {
        fn some(values: &[f64]) -> Option<&[f64]> {
            Some(values).filter(|values| !values.is_empty())
        }
        let alleles: Vec<&[u8]> = site.alleles.iter().map(|allele| allele.as_bytes()).collect();
        let gt = genotype(site.gt);
        let site = UnreblockedSite {
            alleles: &alleles,
            genotype: &gt,
            pl: some(site.pl),
            ad: some(site.ad),
            format_dp: site.format_dp,
            info_dp: site.info_dp,
            as_raw_mq: some(site.as_raw_mq),
            raw_mq_and_dp: (3600.0, 1.0),
        };
        reblocked_annotation(&site).map(|reblocked| {
            let a = reblocked.annotation;
            assert_eq!((a.raw_mq, a.raw_dp), (3600.0, 1.0), "RAW_MQandDP is as written");
            assert!(a.sor.is_nan());
            [a.qual_approx, a.var_dp, a.as_mq_ref, a.as_mq_alt, a.n_alt]
        })
    }

    fn same_values(got: Option<[f64; 5]>, expected: Option<[f64; 5]>) -> bool {
        match (got, expected) {
            (Some(got), Some(expected)) => {
                got.iter().zip(expected).all(|(&a, b)| (a.is_nan() && b.is_nan()) || a == b)
            }
            (got, expected) => got.is_none() && expected.is_none(),
        }
    }

    const BIALLELIC_PL: [f64; 6] = [250.0, 0.0, 300.0, 280.0, 327.0, 607.0];
    const TRIALLELIC_PL: [f64; 10] =
        [220.0, 90.0, 400.0, 0.0, 150.0, 230.0, 300.0, 420.0, 260.0, 700.0];
    /// A triploid `1/1/1` of four alleles whose PL-best genotype is `1/1/2`.
    const TRIPLOID_PL: [f64; 20] = [
        225.0, 137.0, 262.0, 30.0, 44.0, 57.0, 0.0, 68.0, 207.0, 318.0, 100.0, 319.0, 169.0, 40.0,
        64.0, 242.0, 274.0, 100.0, 143.0, 106.0,
    ];

    /// Every expected value was checked against GATK 4.6.2's `ReblockGVCF -do-qual-approx` on the
    /// same site.
    #[rstest]
    #[case::biallelic_het(
        Site { alleles: &["A", "C", "<NON_REF>"], gt: "0/1", pl: &BIALLELIC_PL, ad: &[10.0, 9.0, 0.0], format_dp: 19.0, info_dp: 19.0, as_raw_mq: &[36000.0, 32400.0, 0.0] },
        Some([250.0, 19.0, 36000.0, 32400.0, 1.0])
    )]
    #[case::uncalled_alt_dropped(
        Site { alleles: &["G", "T", "C", "<NON_REF>"], gt: "0/2", pl: &TRIALLELIC_PL, ad: &[8.0, 1.0, 7.0, 0.0], format_dp: 16.0, info_dp: 16.0, as_raw_mq: &[28800.0, 3600.0, 25200.0, 0.0] },
        Some([220.0, 15.0, 28800.0, 25200.0, 1.0])
    )]
    #[case::two_alts_called(
        Site { alleles: &["C", "A", "T", "<NON_REF>"], gt: "1/2", pl: &[500.0, 200.0, 300.0, 210.0, 0.0, 350.0, 600.0, 320.0, 400.0, 800.0], ad: &[1.0, 6.0, 7.0, 0.0], format_dp: 14.0, info_dp: 14.0, as_raw_mq: &[3600.0, 21600.0, 25200.0, 0.0] },
        Some([500.0, 14.0, 3600.0, 46800.0, 2.0])
    )]
    #[case::hom_alt_second_alt(
        Site { alleles: &["T", "G", "C", "<NON_REF>"], gt: "2/2", pl: &[400.0, 300.0, 350.0, 410.0, 320.0, 0.0, 500.0, 450.0, 480.0, 600.0], ad: &[0.0, 2.0, 11.0, 0.0], format_dp: 13.0, info_dp: 13.0, as_raw_mq: &[0.0, 7200.0, 39600.0, 0.0] },
        Some([400.0, 11.0, 0.0, 39600.0, 1.0])
    )]
    #[case::pl_best_genotype_dropped(
        Site { alleles: &["T", "A", "G", "<NON_REF>"], gt: "2/2", pl: &[300.0, 200.0, 250.0, 60.0, 0.0, 10.0, 310.0, 260.0, 70.0, 400.0], ad: &[1.0, 3.0, 8.0, 0.0], format_dp: 12.0, info_dp: 12.0, as_raw_mq: &[3600.0, 10800.0, 28800.0, 0.0] },
        Some([290.0, 9.0, 3600.0, 28800.0, 1.0])
    )]
    #[case::called_spanning_deletion_kept(
        Site { alleles: &["T", "*", "C", "<NON_REF>"], gt: "1/2", pl: &[300.0, 150.0, 160.0, 140.0, 0.0, 170.0, 320.0, 180.0, 190.0, 400.0], ad: &[1.0, 5.0, 5.0, 0.0], format_dp: 11.0, info_dp: 11.0, as_raw_mq: &[3600.0, 18000.0, 18000.0, 0.0] },
        Some([300.0, 11.0, 3600.0, 36000.0, 2.0])
    )]
    #[case::haploid(
        Site { alleles: &["C", "T", "G", "<NON_REF>"], gt: "1", pl: &[200.0, 0.0, 150.0, 220.0], ad: &[2.0, 9.0, 1.0, 0.0], format_dp: 12.0, info_dp: 12.0, as_raw_mq: &[7200.0, 32400.0, 3600.0, 0.0] },
        Some([200.0, 11.0, 7200.0, 32400.0, 1.0])
    )]
    #[case::triploid(
        Site { alleles: &["T", "G", "A", "<NON_REF>"], gt: "1/1/1", pl: &TRIPLOID_PL, ad: &[1.0, 8.0, 2.0, 0.0], format_dp: 11.0, info_dp: 12.0, as_raw_mq: &[3600.0, 28800.0, 7200.0, 0.0] },
        Some([195.0, 9.0, 3600.0, 28800.0, 1.0])
    )]
    #[case::non_ref_depth_left_out_and_format_dp_as_written(
        Site { alleles: &["C", "T", "<NON_REF>"], gt: "0/1", pl: &BIALLELIC_PL, ad: &[0.0, 0.0, 3.0], format_dp: 12.0, info_dp: 20.0, as_raw_mq: &[0.0, 0.0, 0.0] },
        Some([250.0, 12.0, 0.0, 0.0, 1.0])
    )]
    #[case::zero_ad_takes_format_dp(
        Site { alleles: &["C", "T", "<NON_REF>"], gt: "0/1", pl: &BIALLELIC_PL, ad: &[0.0, 0.0, 0.0], format_dp: 7.0, info_dp: 15.0, as_raw_mq: &[] },
        Some([250.0, 7.0, NAN, NAN, NAN])
    )]
    #[case::no_format_dp_takes_info_dp(
        Site { alleles: &["A", "G", "<NON_REF>"], gt: "0/1", pl: &BIALLELIC_PL, ad: &[0.0, 0.0, 0.0], format_dp: NAN, info_dp: 15.0, as_raw_mq: &[] },
        Some([250.0, 15.0, NAN, NAN, NAN])
    )]
    #[case::ad_with_a_missing_value_is_dropped(
        Site { alleles: &["A", "C", "<NON_REF>"], gt: "0/1", pl: &BIALLELIC_PL, ad: &[10.0, NAN, 0.0], format_dp: 15.0, info_dp: 19.0, as_raw_mq: &[] },
        Some([250.0, 15.0, NAN, NAN, NAN])
    )]
    #[case::nothing_is_one(
        Site { alleles: &["A", "C", "<NON_REF>"], gt: "0/1", pl: &BIALLELIC_PL, ad: &[], format_dp: NAN, info_dp: NAN, as_raw_mq: &[] },
        Some([250.0, 1.0, NAN, NAN, NAN])
    )]
    #[case::zero_info_dp_is_kept(
        Site { alleles: &["A", "C", "<NON_REF>"], gt: "0/1", pl: &BIALLELIC_PL, ad: &[], format_dp: 0.0, info_dp: 0.0, as_raw_mq: &[] },
        Some([250.0, 0.0, NAN, NAN, NAN])
    )]
    #[case::miscounted_as_raw_mq(
        Site { alleles: &["A", "C", "<NON_REF>"], gt: "0/1", pl: &BIALLELIC_PL, ad: &[10.0, 9.0, 0.0], format_dp: 19.0, info_dp: 19.0, as_raw_mq: &[36000.0, 32400.0] },
        Some([250.0, 19.0, NAN, NAN, NAN])
    )]
    #[case::zero_format_dp_takes_info_dp(
        Site { alleles: &["A", "G", "<NON_REF>"], gt: "0/1", pl: &BIALLELIC_PL, ad: &[0.0, 0.0, 0.0], format_dp: 0.0, info_dp: 15.0, as_raw_mq: &[] },
        Some([250.0, 15.0, NAN, NAN, NAN])
    )]
    #[case::short_ad_takes_format_dp(
        Site { alleles: &["A", "C", "<NON_REF>"], gt: "0/1", pl: &BIALLELIC_PL, ad: &[10.0, 9.0], format_dp: 17.0, info_dp: 19.0, as_raw_mq: &[] },
        Some([250.0, 17.0, NAN, NAN, NAN])
    )]
    #[case::long_ad_takes_format_dp(
        Site { alleles: &["A", "C", "<NON_REF>"], gt: "0/1", pl: &BIALLELIC_PL, ad: &[10.0, 9.0, 0.0, 4.0], format_dp: 17.0, info_dp: 19.0, as_raw_mq: &[] },
        Some([250.0, 17.0, NAN, NAN, NAN])
    )]
    // A genotype with a missing allele is re-genotyped as the best by FORMAT/PL, 0/1 here.
    #[case::no_call_is_re_genotyped(
        Site { alleles: &["C", "A", "<NON_REF>"], gt: "./.", pl: &[200.0, 0.0, 250.0, 220.0, 260.0, 480.0], ad: &[5.0, 5.0, 0.0], format_dp: 10.0, info_dp: 10.0, as_raw_mq: &[18000.0, 18000.0, 0.0] },
        Some([200.0, 10.0, 18000.0, 18000.0, 1.0])
    )]
    #[case::half_call_is_re_genotyped(
        Site { alleles: &["G", "A", "<NON_REF>"], gt: "./1", pl: &[200.0, 0.0, 250.0, 220.0, 260.0, 480.0], ad: &[5.0, 5.0, 0.0], format_dp: 10.0, info_dp: 10.0, as_raw_mq: &[18000.0, 18000.0, 0.0] },
        Some([200.0, 10.0, 18000.0, 18000.0, 1.0])
    )]
    // Of the kept alleles' genotypes tied for the smallest PL (2/2 and 0/<NON_REF>), the first in
    // the VCF order is the call, so the site is not a reference block.
    #[case::tie_among_the_kept_genotypes_in_vcf_order(
        Site { alleles: &["T", "A", "G", "<NON_REF>"], gt: "2/2", pl: &[300.0, 200.0, 250.0, 60.0, 0.0, 10.0, 10.0, 260.0, 70.0, 400.0], ad: &[1.0, 3.0, 8.0, 0.0], format_dp: 12.0, info_dp: 12.0, as_raw_mq: &[3600.0, 10800.0, 28800.0, 0.0] },
        Some([290.0, 9.0, 3600.0, 28800.0, 1.0])
    )]
    // Where ReblockGVCF re-genotypes a call from FORMAT/PL (its alleles are not all in the best
    // genotype, 0/1) and keeps a call (T>G, QUALapprox 200, VarDP 6), winnowr keeps
    // HaplotypeCaller's genotype: one of the documented differences.
    #[case::re_genotyped_call_keeps_the_genotype(
        Site { alleles: &["T", "G", "C", "<NON_REF>"], gt: "0/2", pl: &[200.0, 0.0, 250.0, 10.0, 150.0, 300.0, 220.0, 260.0, 320.0, 500.0], ad: &[2.0, 4.0, 4.0, 0.0], format_dp: 10.0, info_dp: 10.0, as_raw_mq: &[7200.0, 14400.0, 14400.0, 0.0] },
        Some([190.0, 6.0, 7200.0, 14400.0, 1.0])
    )]
    // As above, but the best of the kept alleles' genotypes (0/1) calls only `*`: ReblockGVCF
    // re-genotypes the call as the best genotype (0/3) and keeps a call (T>G, QUALapprox 100), so
    // winnowr keeps HaplotypeCaller's genotype as a call too rather than a reference block.
    #[case::re_genotyped_call_whose_best_kept_genotype_calls_only_a_spanning_deletion(
        Site { alleles: &["T", "*", "C", "G", "<NON_REF>"], gt: "1/2", pl: &[100.0, 5.0, 50.0, 20.0, 10.0, 30.0, 0.0, 60.0, 60.0, 60.0, 100.0, 100.0, 100.0, 100.0, 100.0], ad: &[1.0, 5.0, 5.0, 0.0, 0.0], format_dp: 11.0, info_dp: 11.0, as_raw_mq: &[3600.0, 18000.0, 18000.0, 3600.0, 0.0] },
        Some([95.0, 11.0, 3600.0, 36000.0, 2.0])
    )]
    // ReblockGVCF makes these reference blocks: the best genotype by FORMAT/PL is 0/0 (a tie, of
    // which the first is taken), or calls <NON_REF>; or, with an ALT dropped, the best of the
    // kept alleles' genotypes is 0/0 or calls <NON_REF>.
    #[case::pl_tie_with_hom_ref(Site { alleles: &["C", "A", "<NON_REF>"], gt: "0/1", pl: &[0.0, 0.0, 300.0, 20.0, 320.0, 340.0], ad: &[7.0, 7.0, 0.0], format_dp: 14.0, info_dp: 14.0, as_raw_mq: &[] }, None)]
    #[case::best_genotype_calls_non_ref(Site { alleles: &["C", "A", "<NON_REF>"], gt: "0/1", pl: &[50.0, 10.0, 200.0, 0.0, 60.0, 300.0], ad: &[5.0, 5.0, 0.0], format_dp: 10.0, info_dp: 10.0, as_raw_mq: &[] }, None)]
    #[case::best_kept_genotype_is_hom_ref(Site { alleles: &["G", "T", "C", "<NON_REF>"], gt: "2/2", pl: &[5.0, 50.0, 60.0, 30.0, 0.0, 10.0, 200.0, 210.0, 220.0, 400.0], ad: &[2.0, 2.0, 6.0, 0.0], format_dp: 10.0, info_dp: 10.0, as_raw_mq: &[] }, None)]
    #[case::best_kept_genotype_calls_non_ref(Site { alleles: &["C", "A", "T", "<NON_REF>"], gt: "2/2", pl: &[300.0, 200.0, 250.0, 60.0, 0.0, 10.0, 310.0, 260.0, 5.0, 400.0], ad: &[1.0, 3.0, 6.0, 0.0], format_dp: 10.0, info_dp: 10.0, as_raw_mq: &[] }, None)]
    #[case::wrong_pl_length_with_nothing_dropped(Site { alleles: &["A", "C", "<NON_REF>"], gt: "0/1", pl: &[250.0, 0.0, 300.0], ad: &[10.0, 9.0, 0.0], format_dp: 19.0, info_dp: 19.0, as_raw_mq: &[] }, None)]
    #[case::hom_ref(Site { alleles: &["G", "A", "<NON_REF>"], gt: "0/0", pl: &BIALLELIC_PL, ad: &[], format_dp: 10.0, info_dp: 10.0, as_raw_mq: &[] }, None)]
    #[case::calls_non_ref(Site { alleles: &["G", "A", "<NON_REF>"], gt: "1/2", pl: &BIALLELIC_PL, ad: &[], format_dp: 10.0, info_dp: 10.0, as_raw_mq: &[] }, None)]
    #[case::only_spanning_deletion(Site { alleles: &["G", "*", "<NON_REF>"], gt: "0/1", pl: &BIALLELIC_PL, ad: &[], format_dp: 10.0, info_dp: 10.0, as_raw_mq: &[] }, None)]
    #[case::allele_out_of_range(Site { alleles: &["G", "A", "<NON_REF>"], gt: "0/3", pl: &BIALLELIC_PL, ad: &[], format_dp: 10.0, info_dp: 10.0, as_raw_mq: &[] }, None)]
    #[case::empty_genotype(Site { alleles: &["G", "A", "<NON_REF>"], gt: "", pl: &BIALLELIC_PL, ad: &[], format_dp: 10.0, info_dp: 10.0, as_raw_mq: &[] }, None)]
    #[case::pl_with_a_missing_value(Site { alleles: &["G", "A", "<NON_REF>"], gt: "0/1", pl: &[NAN], ad: &[], format_dp: 10.0, info_dp: 10.0, as_raw_mq: &[] }, None)]
    #[case::no_pl(Site { alleles: &["G", "A", "<NON_REF>"], gt: "0/1", pl: &[], ad: &[], format_dp: 10.0, info_dp: 10.0, as_raw_mq: &[] }, None)]
    #[case::wrong_pl_length_with_an_allele_to_drop(
        Site { alleles: &["G", "T", "C", "<NON_REF>"], gt: "0/2", pl: &BIALLELIC_PL, ad: &[], format_dp: 10.0, info_dp: 10.0, as_raw_mq: &[] },
        None
    )]
    fn computes_reblock_gvcf_annotations(
        #[case] site: Site<'_>,
        #[case] expected: Option<[f64; 5]>,
    ) {
        let got = reblock(&site);
        assert!(same_values(got, expected), "{got:?} != {expected:?}");
    }

    /// ReblockGVCF keeps REF, the called alleles and the symbolic ALTs.
    #[rstest]
    #[case::nothing_dropped(&["A", "C", "<NON_REF>"], "0/1", &BIALLELIC_PL, &[0, 1, 2])]
    #[case::uncalled_alt_dropped(&["G", "T", "C", "<NON_REF>"], "0/2", &TRIALLELIC_PL, &[0, 2, 3])]
    #[case::haploid(&["C", "T", "G", "<NON_REF>"], "1", &[200.0, 0.0, 150.0, 220.0], &[0, 1, 3])]
    fn keeps_ref_the_called_alleles_and_non_ref(
        #[case] alleles: &[&str],
        #[case] gt: &str,
        #[case] pl: &[f64],
        #[case] expected: &[usize],
    ) {
        let alleles: Vec<&[u8]> = alleles.iter().map(|allele| allele.as_bytes()).collect();
        let gt = genotype(gt);
        let site = UnreblockedSite {
            alleles: &alleles,
            genotype: &gt,
            pl: Some(pl),
            ad: None,
            format_dp: NAN,
            info_dp: NAN,
            as_raw_mq: None,
            raw_mq_and_dp: (NAN, NAN),
        };
        assert_eq!(reblocked_annotation(&site).unwrap().kept, expected);
    }

    fn computed(reference: &str, alts: &[&str]) -> GvcfSite {
        GvcfSite {
            alleles: SiteAlleles::Trimmed {
                reference: reference.as_bytes().to_vec(),
                pairs: alts
                    .iter()
                    .map(|alt| trimmed_pair(reference.as_bytes(), alt.as_bytes()))
                    .collect(),
            },
            annotation: RawAnnotation::MISSING,
        }
    }

    /// A computed site holds HaplotypeCaller's alleles: a call matches it in their form, in the
    /// trimmed form ReblockGVCF and GenotypeGVCFs write once the uncalled ALTs are dropped, and
    /// with only some of its ALTs.
    #[rstest]
    #[case::untrimmed("ATT", &["AT"], true)]
    #[case::trimmed("AT", &["A"], true)]
    #[case::lower_case("at", &["a"], true)]
    #[case::untrimmed_subset("ATT", &["A"], true)]
    #[case::both_alts("ATT", &["A", "AT"], true)]
    #[case::with_spanning_deletion("ATT", &["*", "AT"], true)]
    #[case::only_spanning_deletion_needs_the_reference("ATT", &["*"], true)]
    #[case::other_reference_only_spanning_deletion("A", &["*"], false)]
    #[case::other_alt("ATT", &["ATTT"], false)]
    #[case::other_reference("AT", &["AT"], false)]
    fn computed_sites_match_calls_in_either_form(
        #[case] reference: &str,
        #[case] alts: &[&str],
        #[case] expected: bool,
    ) {
        let site = computed("ATT", &["A", "AT"]);
        assert_eq!(site.has_alleles(reference.as_bytes(), alts), expected);
    }
}
