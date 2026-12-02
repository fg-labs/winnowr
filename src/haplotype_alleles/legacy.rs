//! The reader before the genotype was taken out of it: it read a read's allele with the
//! genotype, straight to the read annotations' sum. Kept, for the tests only, to check
//! [`super::HaplotypeAlleles::classify`] mapped by [`crate::read_annotations::annotation_sum`]
//! against, bit for bit (ties between two ALTs included, which it dropped). It is copied
//! verbatim but for its name, its fields being visible to the tests, and `sum_of` taking
//! `nearest` in place of [`super::NEAREST_ALLELE`].

use smallvec::SmallVec;

use super::{MAX_WINDOW, Segment, edit_distance_within, roll_interval};
use crate::alleles::is_sequence_allele;
use crate::read_annotations::Sum;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LegacyHaplotypeAlleles {
    pub first: i64,
    pub last: i64,
    pub window: (i64, i64),
    pub haplotypes: Vec<(Vec<u8>, Sum)>,
}

impl LegacyHaplotypeAlleles {
    pub fn of_record<S: AsRef<[u8]>>(
        contig: &[u8],
        pos: u64,
        reference: &[u8],
        alts: &[S],
        called: impl Fn(u32) -> bool,
        flank: u64,
    ) -> Option<LegacyHaplotypeAlleles> {
        let start = i64::try_from(pos.checked_sub(1)?).ok()?;
        let ref_end = start + reference.len() as i64;
        if ref_end > contig.len() as i64 {
            return None;
        }
        let sequence_alts = || {
            (1u32..)
                .zip(alts)
                .map(|(index, alt)| (index, alt.as_ref()))
                .filter(|(_, alt)| is_sequence_allele(alt) && !alt.eq_ignore_ascii_case(reference))
        };
        let (mut beg, mut end) = (start, ref_end);
        for (_, alt) in sequence_alts() {
            if end - beg > MAX_WINDOW {
                return None;
            }
            let (roll_beg, roll_end) = roll_interval(contig, start, reference, alt);
            (beg, end) = (beg.min(roll_beg), end.max(roll_end));
        }
        if end - beg > MAX_WINDOW {
            return None;
        }
        let flank = i64::try_from(flank).ok().filter(|&flank| flank >= 1)?;
        let (first, last) = (beg - flank, end - 1 + flank);
        let (before, after) =
            (&contig[beg as usize..start as usize], &contig[ref_end as usize..end as usize]);
        let haplotype = |allele: &[u8]| -> Vec<u8> {
            before.iter().chain(allele).chain(after).map(u8::to_ascii_uppercase).collect()
        };
        let mut haplotypes = vec![(haplotype(&contig[start as usize..ref_end as usize]), Sum::Ref)];
        haplotypes.extend(sequence_alts().map(|(index, alt)| {
            (haplotype(alt), if called(index) { Sum::Alt } else { Sum::Neither })
        }));
        Some(LegacyHaplotypeAlleles { first, last, window: (beg, end), haplotypes })
    }

    fn flanks<'a>(&self, contig: &'a [u8]) -> (&'a [u8], &'a [u8]) {
        let (beg, end) = self.window;
        let (lo, hi) = ((self.first + 1).max(0), self.last.min(contig.len() as i64));
        (&contig[lo as usize..beg as usize], &contig[end as usize..hi.max(end) as usize])
    }

    pub fn sum_of(
        &self,
        record: &rust_htslib::bam::Record,
        bases: &[u8],
        cigar: &[rust_htslib::bam::record::Cigar],
        contig: &[u8],
        min_base_quality: u8,
        nearest: bool,
    ) -> Option<Sum> {
        if bases.is_empty() {
            return None;
        }
        let Segment { query: segment, span, free_left, free_right } =
            Segment::between(cigar, record.pos(), self.first, self.last)?;
        if free_left && free_right {
            return None;
        }
        let (window_beg, window_end) = self.window;
        if (free_left && span.0 >= window_end) || (free_right && span.1 <= window_beg) {
            return None;
        }
        let qualities = record.qual();
        let read = bases.get(segment.clone())?;
        let wild: SmallVec<[bool; 128]> = segment
            .zip(read)
            .map(|(query, &base)| {
                let quality = qualities.get(query).copied().unwrap_or(0xff);
                base.eq_ignore_ascii_case(&b'N') || (quality < min_base_quality && quality != 0xff)
            })
            .collect();
        let flanks = self.flanks(contig);
        self.assign(read, &wild, flanks, nearest, (free_left, free_right))
            .map(|candidate| self.haplotypes[candidate].1)
    }

    fn assign(
        &self,
        read: &[u8],
        wild: &[bool],
        (left, right): (&[u8], &[u8]),
        nearest: bool,
        (free_left, free_right): (bool, bool),
    ) -> Option<usize> {
        let same =
            |(base, wild): (&u8, &bool), other: &u8| *wild || base.eq_ignore_ascii_case(other);
        let from = |at: usize, bases: &[u8]| {
            let at = at.min(read.len());
            read[at..].iter().zip(&wild[at..]).zip(bases).all(|(read, base)| same(read, base))
        };
        let back_from = |end: usize, bases: &[u8]| {
            let read = read[..end].iter().zip(&wild[..end]).rev();
            read.zip(bases.iter().rev()).all(|(read, base)| same(read, base))
        };
        let matches = |haplotype: &[u8]| {
            let (window, length) = (left.len() + haplotype.len(), read.len());
            if free_left {
                back_from(length, right)
                    && back_from(length.saturating_sub(right.len()), haplotype)
                    && back_from(length.saturating_sub(right.len() + haplotype.len()), left)
            } else {
                (free_right || length == window + right.len())
                    && from(0, left)
                    && from(left.len(), haplotype)
                    && from(window, right)
            }
        };
        let mut exact =
            self.haplotypes.iter().enumerate().filter(|(_, (haplotype, _))| matches(haplotype));
        match (exact.next(), exact.next()) {
            (Some((candidate, _)), None) => return Some(candidate),
            (Some(_), Some(_)) => return None,
            (None, _) if !nearest => return None,
            (None, _) => {}
        }
        let reversed: Option<(Vec<u8>, Vec<bool>)> = free_left
            .then(|| (read.iter().rev().copied().collect(), wild.iter().rev().copied().collect()));
        let (read, wild) = reversed
            .as_ref()
            .map_or((read, wild), |(read, wild)| (read.as_slice(), wild.as_slice()));
        let mut best: Option<(usize, usize)> = None;
        let mut tied = false;
        let mut whole = Vec::new();
        for (candidate, (haplotype, _)) in self.haplotypes.iter().enumerate() {
            whole.clear();
            whole.extend(left.iter().chain(haplotype).chain(right).map(u8::to_ascii_uppercase));
            if free_left {
                whole.reverse();
            }
            let Some(distance) = edit_distance_within(read, wild, &whole, free_left || free_right)
            else {
                continue;
            };
            match best {
                Some((_, nearest)) if distance > nearest => {}
                Some((_, nearest)) if distance == nearest => tied = true,
                _ => (best, tied) = (Some((candidate, distance)), false),
            }
        }
        best.filter(|_| !tied).map(|(candidate, _)| candidate)
    }
}
