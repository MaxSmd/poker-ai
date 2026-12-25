//! Structure-of-Arrays regret storage for the blueprint solver.
//!
//! When the info-set space is known up front (an
//! [`IndexedGame`](crate::games::IndexedGame)), regrets live in **flat `f32`
//! arrays** addressed by a dense index: no hashing, no per-node allocation, and
//! ~10× less memory than the `HashMap<u64, Node>` store.
//!
//! Arithmetic is `f64`, storage `f32`: regret and strategy sum always (8 bytes
//! per (info set, action)), plus the VR-MCCFR baseline when enabled (12).
//! Nothing is stored per info set: a run-length [`Layout`] says where each
//! one's slots are.
//!
//! ## Why the strategy sum needs stochastic rounding
//!
//! After `n` visits an increment is about `1/n` of the running sum.  Once
//! `n > 2^24 ≈ 1.7e7` it is below half an ulp of an `f32`, round-to-nearest drops
//! it, and the deployed average **silently freezes** — first at the preflop info
//! sets, which are visited every iteration.
//!
//! **Stochastic rounding** carries a sub-ulp increment up with probability equal
//! to its share of the gap, so it accumulates in expectation.  The noise this
//! adds is harmless because the sum is **write-only**: it never feeds back into
//! the update.  Gated by
//! `strategy_sum_does_not_freeze_past_the_f32_integer_limit` and
//! `late_strategy_shift_still_moves_the_average`.
//!
//! *Regret* does feed back, which is why a `bf16` table failed: the rounding
//! noise random-walks and swamps DCFR's bounded regrets (push/fold converged
//! ~4× worse).

use std::io;

use serde::{Deserialize, Serialize};

use super::dcfr::Averaging;
use super::variant::Variant;
use super::MAX_ACTIONS;
use crate::games::{Layout, Span};
use crate::util::huge_pages::advise_huge_pages;
use crate::util::rng::xorshift_next_unit;

/// EMA learning rate for the VR-MCCFR baseline (mirrors `mccfr::BASELINE_RATE`).
const BASELINE_RATE: f64 = 0.1;

/// `sum + inc`, rounded to `f32` **stochastically**: the exact result is carried
/// to whichever of its two neighbouring `f32` values with probability equal to
/// its share of the gap, using the uniform draw `u ∈ [0, 1)`.
///
/// Unbiased by construction — `E[result] = sum + inc` — which is what lets a
/// sub-ulp increment accumulate instead of rounding to nothing forever (see the
/// module header).  Split from [`sr_add`] so the atomic trainer can draw its
/// random number *outside* the compare-and-swap retry loop.
#[inline]
pub(crate) fn sr_add_with(sum: f32, inc: f64, u: f64) -> f32 {
    let exact = sum as f64 + inc;
    let near = exact as f32;
    let err = exact - near as f64;
    if err == 0.0 || !near.is_finite() {
        return near;
    }
    let other = if err > 0.0 { near.next_up() } else { near.next_down() };
    let step = other as f64 - near as f64;
    if !step.is_finite() || step == 0.0 {
        return near;
    }
    // `step` carries the sign of `err`, so this share is in (0, 1].
    if u < err / step {
        other
    } else {
        near
    }
}

/// [`sr_add_with`] drawing its own random number — the serial form.
#[inline]
pub(crate) fn sr_add(sum: &mut f32, inc: f64, rng: &mut u64) {
    *sum = sr_add_with(*sum, inc, xorshift_next_unit(rng));
}

/// The running-discount factor for iteration `t`'s strategy-sum update:
/// `(t/(t+1))^γ` (1 for vanilla).  Used by the quantized store, whose 16-bit
/// sums cannot hold absolute `t^γ` weights at all; the f32 store keeps the
/// absolute weights and relies on stochastic rounding for the dynamic range
/// (see the module header).
pub(crate) fn strategy_discount(t: u64, variant: Variant) -> f64 {
    match variant {
        Variant::Vanilla => 1.0,
        Variant::Dcfr(d) => (t as f64 / (t as f64 + 1.0)).powf(d.gamma),
    }
}

/// Storage backend for the serial SoA blueprint solver
/// ([`SoaMccfr`](crate::solver::mccfr::SoaMccfr)): the flat accumulators *plus
/// the update arithmetic*, which depends on the precision (compare
/// [`LeanTable`](crate::solver::lean_table::LeanTable)).  The parallel and atomic
/// paths are f32-only and use [`RegretTable`]'s concrete accessors.
///
/// Methods take the info set's [`Span`] rather than its index, so the traversal
/// looks it up once per node: from the game where it can say
/// ([`IndexedGame::slot_span`](crate::games::IndexedGame::slot_span)), else from
/// [`span`](RegretStore::span).
pub trait RegretStore: Serialize + Sized {
    /// Allocate zeroed accumulators for `layout`.
    fn build(layout: Layout) -> Self;
    /// Where each info set's slots are.
    fn layout(&self) -> &Layout;
    fn capacity(&self) -> usize {
        self.layout().capacity()
    }
    /// The slots of info set `info_set`, looked up in the layout.
    fn span(&self, info_set: usize) -> Span {
        self.layout().span(info_set)
    }
    /// Ever updated (any strategy mass) — gates export of unreached slots.
    fn is_visited(&self, at: Span) -> bool;
    /// Allocate the VR-MCCFR baseline accumulator.  Called by
    /// [`SoaMccfr::with_baseline`](crate::solver::mccfr::SoaMccfr::with_baseline)
    /// — the flag is a builder step, so the table cannot know at `build` time
    /// whether control variates will be used, and a run without them should
    /// not carry the array.
    fn enable_baseline(&mut self);
    fn bytes_per_info_set(&self) -> usize;
    /// Regret-matching current strategy, written into the first `n` slots of
    /// `out` and `n` returned.  The buffer is a fixed
    /// `[f64; MAX_ACTIONS]` rather than a `Vec` so the traversals can keep it on
    /// the stack: this is the per-decision-node call, and a `Vec` here is one
    /// heap allocation per visited node (~10¹² of them over a blueprint run).
    fn strategy_into(&self, at: Span, out: &mut [f64; MAX_ACTIONS]) -> usize;
    /// Average (deployable) strategy, written into `out`.
    fn average_into(&self, at: Span, out: &mut Vec<f64>);
    /// The traverser's regret update at iteration `t`: per-action lazy discount
    /// (per `variant`) then add of the instantaneous regret `util[a] − node_value`.
    fn add_regret(&mut self, at: Span, util: &[f64], node_value: f64, t: u64, variant: Variant);
    /// The opponent's average-strategy accumulation at iteration `t`.  `rng`
    /// drives the stochastic rounding both stores use for this array — draw it
    /// from a stream separate from action sampling, so changing the storage
    /// precision cannot perturb which trajectories a seed explores.
    fn add_strategy(&mut self, at: Span, strategy: &[f64], t: u64, variant: Variant, rng: &mut u64);
    /// `(Σ_a σ(a)·b(a), b(chosen))` — the opponent-node control-variate reads.
    fn baseline_pair(&self, at: Span, strategy: &[f64], chosen: usize) -> (f64, f64);
    /// One EMA step of baseline slot `a` toward `target` (player-0 perspective).
    fn baseline_ema(&mut self, at: Span, a: usize, target: f64);
}

/// Flat `f32` regret / strategy-sum / baseline arrays, one slot per
/// (info set, action), placed by a [`Layout`].
#[derive(Serialize, Deserialize)]
pub struct RegretTable {
    /// Cumulative counterfactual regret per (info set, action).
    regret: Vec<f32>,
    /// Average-strategy numerator per (info set, action).  Accumulated with
    /// **stochastic rounding** ([`sr_add`]) — round-to-nearest freezes this
    /// array after ~1.7e7 visits.  See the module header for the full argument.
    strategy_sum: Vec<f32>,
    /// VR-MCCFR baseline value per (info set, action), player-0 perspective —
    /// **empty unless [`enable_baseline`](RegretStore::enable_baseline) was
    /// called**, so a run without control variates does not carry a third
    /// array the size of the regrets.
    baseline: Vec<f32>,
    /// Where each info set's slots are, run-length encoded: a few megabytes
    /// (see [`Layout`]).
    layout: Layout,
    /// Averages accumulated beside `strategy_sum`, each as large as it.  Not
    /// part of the table's own serialization: a checkpoint appends them, so a
    /// run without any writes the format it always did.
    #[serde(skip)]
    pub(crate) extra: Vec<ExtraSum>,
}

/// One extra average: its weights and its strategy sum.
#[derive(Serialize, Deserialize)]
pub(crate) struct ExtraSum {
    pub(crate) averaging: Averaging,
    pub(crate) sum: Vec<f32>,
}

/// The distribution a row of strategy sums stands for (uniform if empty).
fn normalized_into(sums: &[f32], out: &mut Vec<f64>) {
    let n = sums.len();
    out.clear();
    let total: f64 = sums.iter().map(|&x| x as f64).sum();
    if total > 0.0 {
        out.extend(sums.iter().map(|&x| x as f64 / total));
    } else {
        out.extend(std::iter::repeat_n(1.0 / n as f64, n));
    }
}

impl RegretTable {
    /// A zeroed table for `layout`, without the baseline array (see
    /// [`enable_baseline`](RegretStore::enable_baseline)).
    pub fn new(layout: Layout) -> Self {
        let total = layout.total_slots();
        let mut table = Self { regret: vec![0.0; total], strategy_sum: vec![0.0; total], baseline: Vec::new(), layout, extra: Vec::new() };
        table.advise_huge_pages();
        table
    }

    /// Ask for huge pages under the arrays (see [`crate::util::huge_pages`]).
    /// Called where they are allocated and where a checkpoint is loaded.
    pub(crate) fn advise_huge_pages(&mut self) {
        advise_huge_pages(&mut self.regret);
        advise_huge_pages(&mut self.strategy_sum);
        advise_huge_pages(&mut self.baseline);
        for e in &mut self.extra {
            advise_huge_pages(&mut e.sum);
        }
    }

    /// Accumulate `averaging` too, from here on.
    pub(crate) fn add_average(&mut self, averaging: Averaging) {
        self.extra.push(ExtraSum { averaging, sum: vec![0.0; self.regret.len()] });
        self.advise_huge_pages();
    }

    /// Extra average number `which` at `at`, or the main one where it has no
    /// mass: a delayed average knows nothing of an info set last reached
    /// before it started.
    pub(crate) fn extra_average_into(&self, which: usize, at: Span, out: &mut Vec<f64>) {
        let row = &self.extra[which].sum[at.range()];
        if row.iter().any(|&x| x != 0.0) {
            normalized_into(row, out);
        } else {
            self.average_into(at, out);
        }
    }

    /// A zeroed table for `capacity` info sets, `actions(i)` actions each.
    pub fn with_layout(capacity: usize, actions: impl Fn(usize) -> usize) -> Self {
        Self::new(Layout::build(capacity, actions))
    }

    /// Reassemble a table from arrays read from a file — the checkpoint
    /// loaders, current and legacy.  Rejects arrays that do not fit the
    /// layout: every later access trusts the layout for its bounds.
    pub(crate) fn from_parts(
        regret: Vec<f32>,
        strategy_sum: Vec<f32>,
        baseline: Vec<f32>,
        layout: Layout,
    ) -> io::Result<Self> {
        let table = Self { regret, strategy_sum, baseline, layout, extra: Vec::new() };
        table.validate().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Ok(table)
    }

    /// The layout is sound and every array is exactly as long as it says.
    pub(crate) fn validate(&self) -> Result<(), String> {
        self.layout.validate()?;
        let total = self.layout.total_slots();
        if self.regret.len() != total || self.strategy_sum.len() != total {
            return Err(format!(
                "table arrays hold {} / {} slots but the layout has {total}",
                self.regret.len(),
                self.strategy_sum.len()
            ));
        }
        if !self.baseline.is_empty() && self.baseline.len() != total {
            return Err(format!("baseline holds {} slots but the layout has {total}", self.baseline.len()));
        }
        if let Some(e) = self.extra.iter().find(|e| e.sum.len() != total) {
            return Err(format!("average {} holds {} slots but the layout has {total}", e.averaging, e.sum.len()));
        }
        if self.layout.max_width() > MAX_ACTIONS {
            return Err(format!("an info set is wider than {MAX_ACTIONS} actions"));
        }
        Ok(())
    }

    /// The raw arrays, for the checkpoint-migration tests that have to write
    /// files in the older layouts.
    #[cfg(test)]
    pub(crate) fn parts_for_test(&self) -> (&[f32], &[f32], &[f32], &Layout) {
        (&self.regret, &self.strategy_sum, &self.baseline, &self.layout)
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Number of info sets.
    pub fn capacity(&self) -> usize {
        self.layout.capacity()
    }

    /// Total (info set × action) slots — the flat array length.
    pub fn total_slots(&self) -> usize {
        self.regret.len()
    }

    /// Per-info-set memory footprint in bytes (the accumulators actually held).
    pub fn bytes_per_info_set(&self) -> usize {
        // regret + strategy-sum, both f32, plus the baseline when resident and
        // one more sum per extra average.
        let per_slot = 4 + 4 + if self.baseline.is_empty() { 0 } else { 4 } + 4 * self.extra.len();
        let avg_actions = if self.capacity() == 0 { 0 } else { self.total_slots() / self.capacity() };
        per_slot * avg_actions
    }

    /// The slots of info set `info_set`, looked up in the layout.
    pub fn span(&self, info_set: usize) -> Span {
        self.layout.span(info_set)
    }

    /// Whether the info set at `at` was ever updated (any non-zero
    /// strategy-sum mass) — used to skip never-reached slots when exporting a
    /// deployable strategy.
    pub fn is_visited(&self, at: Span) -> bool {
        self.strategy_sum[at.range()].iter().any(|&x| x != 0.0)
    }

    pub fn regret_mut(&mut self, at: Span) -> &mut [f32] {
        &mut self.regret[at.range()]
    }

    pub fn strategy_sum_mut(&mut self, at: Span) -> &mut [f32] {
        &mut self.strategy_sum[at.range()]
    }

    /// Whether the baseline array is resident (control variates enabled).
    pub fn has_baseline(&self) -> bool {
        !self.baseline.is_empty()
    }

    pub fn baseline(&self, at: Span) -> &[f32] {
        debug_assert!(self.has_baseline(), "baseline read before `enable_baseline`");
        &self.baseline[at.range()]
    }

    pub fn baseline_mut(&mut self, at: Span) -> &mut [f32] {
        &mut self.baseline[at.range()]
    }

    /// Raw pointers to the three accumulator arrays plus their length, for the
    /// lock-free atomic trainer (`SoaMccfr::train_atomic`), which must update
    /// the table concurrently through shared references.  The baseline
    /// pointer is dangling when [`has_baseline`](Self::has_baseline) is false
    /// and must not be dereferenced then.  Soundness
    /// contract: the caller keeps the exclusive borrow of `self` alive for the
    /// whole training run, performs **every** access to these arrays through
    /// atomics, so no non-atomic aliases exist while threads race, and stays
    /// below the returned slot count.
    ///
    /// [`extra_parts`](Self::extra_parts) hands out the extra averages under
    /// the same contract.
    pub(crate) fn atomic_parts(&mut self) -> (*mut f32, *mut f32, *mut f32, usize) {
        (self.regret.as_mut_ptr(), self.strategy_sum.as_mut_ptr(), self.baseline.as_mut_ptr(), self.regret.len())
    }

    /// The extra averages' weights and raw arrays, each as long as
    /// [`atomic_parts`](Self::atomic_parts) says.
    pub(crate) fn extra_parts(&mut self) -> Vec<(Averaging, *mut f32)> {
        self.extra.iter_mut().map(|e| (e.averaging, e.sum.as_mut_ptr())).collect()
    }

    /// Regret-matched current strategy for the info set at `at`, written into
    /// `out[..n]` and `n` returned (`f64` arithmetic over the `f32` regrets).
    pub fn strategy_into(&self, at: Span, out: &mut [f64; MAX_ACTIONS]) -> usize {
        let regret = &self.regret[at.range()];
        let n = regret.len();
        assert!(n <= MAX_ACTIONS, "info set wider than the stack buffer");
        let total: f64 = regret.iter().map(|&r| (r as f64).max(0.0)).sum();
        if total > 0.0 {
            for (o, &r) in out.iter_mut().zip(regret) {
                *o = (r as f64).max(0.0) / total;
            }
        } else {
            out[..n].fill(1.0 / n as f64);
        }
        n
    }

    /// Average (deployable) strategy for the info set at `at`, written into `out`.
    pub fn average_into(&self, at: Span, out: &mut Vec<f64>) {
        normalized_into(&self.strategy_sum[at.range()], out);
    }
}

// The f32 store's update arithmetic: f64 math, f32 store.
impl RegretStore for RegretTable {
    fn build(layout: Layout) -> Self {
        Self::new(layout)
    }

    fn layout(&self) -> &Layout {
        &self.layout
    }

    fn is_visited(&self, at: Span) -> bool {
        RegretTable::is_visited(self, at)
    }

    fn enable_baseline(&mut self) {
        if self.baseline.is_empty() {
            self.baseline = vec![0.0; self.regret.len()];
        }
    }

    fn bytes_per_info_set(&self) -> usize {
        RegretTable::bytes_per_info_set(self)
    }

    fn strategy_into(&self, at: Span, out: &mut [f64; MAX_ACTIONS]) -> usize {
        RegretTable::strategy_into(self, at, out)
    }

    fn average_into(&self, at: Span, out: &mut Vec<f64>) {
        RegretTable::average_into(self, at, out)
    }

    fn add_regret(&mut self, at: Span, util: &[f64], node_value: f64, t: u64, variant: Variant) {
        let (pos, neg) = match variant {
            Variant::Vanilla => (1.0, 1.0),
            Variant::Dcfr(d) => (d.positive_factor(t), d.negative_factor(t)),
        };
        let discount = matches!(variant, Variant::Dcfr(_));
        let regret = self.regret_mut(at);
        for (r32, &u) in regret.iter_mut().zip(util) {
            let mut r = *r32 as f64;
            if discount {
                r *= if r > 0.0 { pos } else { neg };
            }
            r += u - node_value;
            *r32 = r as f32;
        }
    }

    fn add_strategy(&mut self, at: Span, strategy: &[f64], t: u64, variant: Variant, rng: &mut u64) {
        let weight = match variant {
            Variant::Vanilla => 1.0,
            Variant::Dcfr(d) => d.strategy_weight(t),
        };
        for (a, &p) in strategy.iter().enumerate().take(at.n) {
            // One draw rounds every sum: each stays unbiased, and the main one
            // comes out the same with or without extras.
            let u = xorshift_next_unit(rng);
            let slot = at.base + a;
            self.strategy_sum[slot] = sr_add_with(self.strategy_sum[slot], weight * p, u);
            for e in &mut self.extra {
                e.sum[slot] = sr_add_with(e.sum[slot], e.averaging.weight(t) * p, u);
            }
        }
    }

    fn baseline_pair(&self, at: Span, strategy: &[f64], chosen: usize) -> (f64, f64) {
        let b = self.baseline(at);
        let exp = strategy.iter().zip(b).map(|(&p, &v)| p * v as f64).sum();
        (exp, b[chosen] as f64)
    }

    fn baseline_ema(&mut self, at: Span, a: usize, target: f64) {
        let b = self.baseline_mut(at);
        b[a] = (b[a] as f64 + BASELINE_RATE * (target - b[a] as f64)) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Round-to-nearest into the same array, for the tests that have to show
    /// what stochastic rounding is buying.
    fn rtn_add(sum: &mut f32, inc: f64) {
        *sum = (*sum as f64 + inc) as f32;
    }

    #[test]
    fn stochastic_rounding_is_unbiased() {
        // The property everything else rests on: repeatedly adding an increment
        // far below one ulp must track the exact sum, not drift from it.
        let mut rng = 12_345u64;
        let base = 1.0e7f32; // ulp here is 1.0, so +0.1 is a pure sub-ulp add.
        let mut sr = base;
        let mut rtn = base;
        const N: usize = 200_000;
        for _ in 0..N {
            sr_add(&mut sr, 0.1, &mut rng);
            rtn_add(&mut rtn, 0.1);
        }
        let exact = base as f64 + 0.1 * N as f64;
        let err = (sr as f64 - exact).abs() / exact;
        assert!(err < 1e-4, "SR tracked the exact sum to {err:.2e} (sr={sr}, exact={exact})");
        // …and RTN does not: every single add rounds back to where it started.
        assert_eq!(rtn, base, "RTN discards sub-ulp increments entirely");
    }

    #[test]
    fn strategy_sum_does_not_freeze_past_the_f32_integer_limit() {
        // The failure stochastic rounding prevents.  Past 2^24 an f32 cannot
        // represent consecutive integers, so accumulating +1 per visit under
        // round-to-nearest stops dead — the deployed average freezes while
        // still looking like a converged artifact.
        const N: u64 = 30_000_000; // ~1.8× the 2^24 wall
        let mut t = RegretTable::with_layout(1, |_| 1);
        let mut rng = 99u64;
        for step in 1..=N {
            t.add_strategy(t.span(0), &[1.0], step, Variant::Vanilla, &mut rng);
        }
        let got = t.strategy_sum_mut(t.span(0))[0] as f64;
        let err = (got - N as f64).abs() / N as f64;
        assert!(err < 0.01, "SR sum {got} should track {N} (off by {:.2}%)", err * 100.0);

        let mut rtn = 0.0f32;
        for _ in 0..N {
            rtn_add(&mut rtn, 1.0);
        }
        assert_eq!(rtn, 16_777_216.0, "RTN pins at 2^24 — this is the freeze");
    }

    #[test]
    fn late_strategy_shift_still_moves_the_average() {
        // Freezing matters because it makes the average stop *tracking*.  Play
        // action 0 for the first half and action 1 for the second, well past
        // the 2^24 wall: the average must end up near 50/50.  Under RTN both
        // slots pin and the answer is whatever it was at 2^24.
        const HALF: u64 = 20_000_000;
        let mut t = RegretTable::with_layout(1, |_| 2);
        let mut rng = 7u64;
        for step in 1..=HALF {
            t.add_strategy(t.span(0), &[1.0, 0.0], step, Variant::Vanilla, &mut rng);
        }
        for step in HALF + 1..=2 * HALF {
            t.add_strategy(t.span(0), &[0.0, 1.0], step, Variant::Vanilla, &mut rng);
        }
        let mut avg = Vec::new();
        t.average_into(t.span(0), &mut avg);
        assert!(
            (avg[1] - 0.5).abs() < 0.02,
            "the second half must register: got {avg:?}, RTN would give ~{:.2}",
            // RTN: slot 0 pins at 2^24, slot 1 never gets past it either.
            16_777_216.0 / (16_777_216.0 + 16_777_216.0f64)
        );
    }

    #[test]
    fn layout_places_each_info_set() {
        let t = RegretTable::with_layout(4, |i| 2 + i % 2);
        assert_eq!(t.capacity(), 4);
        assert_eq!(t.total_slots(), 10);
        assert_eq!(t.span(2), Span { base: 5, n: 2 });
        assert_eq!(t.span(3), Span { base: 7, n: 3 });
        t.validate().unwrap();
    }

    #[test]
    fn arrays_that_do_not_fit_the_layout_are_rejected() {
        // A table read from a file is trusted for its bounds afterwards, so a
        // truncated array or a foreign layout has to fail at the door.
        let layout = Layout::build(3, |_| 2);
        assert!(RegretTable::from_parts(vec![0.0; 6], vec![0.0; 6], Vec::new(), layout.clone()).is_ok());
        assert!(RegretTable::from_parts(vec![0.0; 6], vec![0.0; 6], vec![0.0; 6], layout.clone()).is_ok());
        assert!(RegretTable::from_parts(vec![0.0; 5], vec![0.0; 6], Vec::new(), layout.clone()).is_err());
        assert!(RegretTable::from_parts(vec![0.0; 6], vec![0.0; 6], vec![0.0; 4], layout).is_err());
    }

    #[test]
    fn uniform_strategy_when_no_regret() {
        let t = RegretTable::with_layout(1, |_| 4);
        let mut s = [0.0; MAX_ACTIONS];
        let n = t.strategy_into(t.span(0), &mut s);
        assert_eq!(&s[..n], &[0.25; 4]);
    }

    #[test]
    fn regret_matching_normalizes_positive_regret() {
        let mut t = RegretTable::with_layout(1, |_| 3);
        t.regret_mut(t.span(0)).copy_from_slice(&[3.0, 0.0, -2.0]);
        let mut s = [0.0; MAX_ACTIONS];
        assert_eq!(t.strategy_into(t.span(0), &mut s), 3);
        assert!((s[0] - 1.0).abs() < 1e-9 && s[1] == 0.0 && s[2] == 0.0);
    }

    #[test]
    fn the_baseline_allocates_only_when_enabled() {
        let plain = RegretTable::with_layout(10, |_| 2);
        assert!(!plain.has_baseline());
        // (f32 regret + f32 strategy-sum) × 2 actions = 16 bytes/info set, vs
        // the HashMap Node's five heap vecs (~350 B)…
        assert_eq!(plain.bytes_per_info_set(), 16);
        // …and 24 once control variates add the baseline: a third of the table.
        let mut with_baseline = RegretTable::with_layout(10, |_| 2);
        with_baseline.enable_baseline();
        assert!(with_baseline.has_baseline());
        assert_eq!(with_baseline.bytes_per_info_set(), 24);
        let at = with_baseline.span(3);
        with_baseline.baseline_ema(at, 1, 10.0);
        assert_eq!(with_baseline.baseline(at), &[0.0, 1.0], "one EMA step of 0.1 toward 10");
    }

    #[test]
    fn nothing_is_stored_per_info_set() {
        // The point of the run-length layout: a table's index costs the same
        // whether a block holds ten info sets or ten million.
        let small = RegretTable::with_layout(10, |_| 2);
        let large = RegretTable::with_layout(100_000, |_| 2);
        assert_eq!(small.layout().runs(), 1);
        assert_eq!(large.layout().runs(), 1);
    }
}
