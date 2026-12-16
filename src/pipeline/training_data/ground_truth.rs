//! Ground-truth labeling for training data.
//!
//! Determines the correct branch at a junction by searching for the
//! junction context sequence in the reference genome.
//!
//! Strategy:
//!   1. Find all occurrences of `context_seq` in the reference, forward
//!      strand only: the simulated reads come from the forward strand
//!      (REQ023), so the graph has no reverse-complement paths.
//!   2. For each occurrence, read the nucleotide immediately following it.
//!   3. Skip occurrences followed by a base that is not one of the available
//!      branches (or by the end of the reference) (REQ003).
//!   4. If every remaining occurrence leads to the same branch -> `Known`.
//!   5. If they lead to different branches -> `Ambiguous`
//!      (context too short or a repeat region).
//!   6. If the context is not found, or no occurrence remains -> `NotFound`.

/// The ground-truth label for one junction.
#[derive(Debug, Clone, PartialEq)]
pub enum GroundTruth {
    /// A unique correct branch was identified.
    Known {
        /// ASCII byte of the branch base (`b'A'`, `b'C'`, `b'G'` or `b'T'`).
        base: u8,
        /// The same base as a `char`.
        base_char: char,
    },
    /// The context appears in multiple places with different continuations.
    Ambiguous,
    /// The context was not found in the reference genome.
    NotFound,
}

impl GroundTruth {
    /// Serialize to a pair of CSV column values `(ground_truth, gt_ambiguous)`.
    pub fn to_csv_value(&self) -> (&str, &str) {
        match self {
            Self::Known { base_char, .. } => {
                let s = match base_char {
                    'A' => "A",
                    'C' => "C",
                    'G' => "G",
                    'T' => "T",
                    _ => "NA",
                };
                (s, "false")
            }
            Self::Ambiguous => ("ambiguous", "true"),
            Self::NotFound => ("NA", "false"),
        }
    }

    /// Returns `true` only for unambiguous `Known` labels.
    pub fn is_usable(&self) -> bool {
        matches!(self, Self::Known { .. })
    }
}

/// Search `context_seq` in `reference` (forward strand) and identify the
/// correct outgoing branch.
///
/// `available_branches` - ASCII bytes (A/C/G/T) of the outgoing branches that
/// passed the coverage filter at the junction.
pub fn find_ground_truth(
    context_seq: &str,
    reference: &str,
    available_branches: &[u8],
) -> GroundTruth {
    if context_seq.is_empty() || reference.is_empty() {
        return GroundTruth::NotFound;
    }

    let ref_bytes = reference.as_bytes();
    let mut found_base: Option<u8> = None;
    for pos in find_all_occurrences(context_seq, reference) {
        let Some(&next) = ref_bytes.get(pos + context_seq.len()) else {
            continue;
        };
        let next_byte = next.to_ascii_uppercase();
        if !available_branches.contains(&next_byte) {
            continue;
        }
        match found_base {
            None => found_base = Some(next_byte),
            Some(fb) if fb == next_byte => {}
            Some(_) => return GroundTruth::Ambiguous,
        }
    }

    match found_base {
        Some(base) => GroundTruth::Known {
            base,
            base_char: base as char,
        },
        None => GroundTruth::NotFound,
    }
}

/// Return all start positions of `pattern` within `text`, overlapping
/// occurrences included; none for an empty pattern.
fn find_all_occurrences(pattern: &str, text: &str) -> Vec<usize> {
    let mut positions = Vec::new();
    let Some(first) = pattern.chars().next() else {
        return positions;
    };
    // Resume one character after each match so overlapping occurrences are found.
    let step = first.len_utf8();
    let mut start = 0;
    while let Some(i) = text[start..].find(pattern) {
        positions.push(start + i);
        start += i + step;
    }
    positions
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unique_continuation() {
        let reference = "AAAACGTTTTT";
        let context = "AAAACG";
        let branches = b"TA";
        let gt = find_ground_truth(context, reference, branches);
        assert!(matches!(gt, GroundTruth::Known { base_char: 'T', .. }));
    }

    #[test]
    fn ambiguous_when_repeat() {
        let reference = "AAAACGTTTAAAACGAAA";
        let context = "AAAACG";
        let branches = b"TA";
        let gt = find_ground_truth(context, reference, branches);
        assert_eq!(gt, GroundTruth::Ambiguous);
    }

    #[test]
    fn not_found_when_missing() {
        let reference = "TTTTTTTTTT";
        let context = "AAAACG";
        let branches = b"TA";
        let gt = find_ground_truth(context, reference, branches);
        assert_eq!(gt, GroundTruth::NotFound);
    }

    #[test]
    fn reverse_complement_strand_is_not_searched() {
        // Forward ATCG, reverse complement CGAT: "GA" occurs only on the reverse strand.
        assert_eq!(
            find_ground_truth("GA", "ATCG", b"TC"),
            GroundTruth::NotFound
        );
        // GTT (reverse complement of AAC) preceded by A would point to T; it is not counted.
        let gt = find_ground_truth("AAC", "AACGAGTTT", b"GT");
        assert!(
            matches!(gt, GroundTruth::Known { base_char: 'G', .. }),
            "{gt:?}"
        );
    }

    /// Every start of `pattern` in `text` by comparing all windows.
    fn naive_occurrences(pattern: &str, text: &str) -> Vec<usize> {
        let (p, t) = (pattern.as_bytes(), text.as_bytes());
        if p.is_empty() || p.len() > t.len() {
            return Vec::new();
        }
        (0..=t.len() - p.len())
            .filter(|&i| &t[i..i + p.len()] == p)
            .collect()
    }

    #[test]
    fn occurrences_match_the_naive_search() {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let cases = [
            ("AA", "AAAAA"),
            ("ABA", "ABABABA"),
            ("", "ACGT"),
            ("ACGTA", "ACGT"),
            ("ACGT", "ACGT"),
            ("T", ""),
            ("GG", "ACGT"),
        ];
        for (p, t) in cases {
            assert_eq!(
                find_all_occurrences(p, t),
                naive_occurrences(p, t),
                "{p:?} in {t:?}"
            );
        }
        assert_eq!(find_all_occurrences("AA", "AAAAA"), [0, 1, 2, 3]);
        // Two-letter alphabet: many overlapping matches.
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..500 {
            let gen = |rng: &mut StdRng, n: usize| -> String {
                (0..n)
                    .map(|_| if rng.gen_bool(0.5) { 'A' } else { 'C' })
                    .collect()
            };
            let (pl, tl) = (rng.gen_range(1..6), rng.gen_range(0..60));
            let (p, t) = (gen(&mut rng, pl), gen(&mut rng, tl));
            assert_eq!(
                find_all_occurrences(&p, &t),
                naive_occurrences(&p, &t),
                "{p:?} in {t:?}"
            );
        }
    }
}
