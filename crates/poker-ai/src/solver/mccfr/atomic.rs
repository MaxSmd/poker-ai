//! Lock-free atomic training for the SoA blueprint solver — the many-core path.
//!
//! The deterministic mini-batch scheme (`SoaMccfr::train_parallel`) tops out at
//! ~7 effective cores on a 64-core server: iterations take microseconds, so
//! batch dispatch and the serial delta merge dominate.  Here worker threads
//! claim iteration numbers from a shared counter and update the regret table
//! **in place** with per-slot compare-and-swap — no deltas, merge or barriers.
//! CFR tolerates the slightly stale values racing threads read (Pluribus trains
//! the same way).
//!
//! The price is **bit-determinism**: runs with the same seed differ in the last
//! bits unless single-threaded.  So this path is validated by converging to the
//! same solution within tolerance (`atomic_converges_like_the_serial_soa`).
//!
//! All atomics are `Relaxed`: every slot is an independent accumulator.
//! `&mut RegretTable` is held for the whole run (see
//! [`RegretTable::atomic_parts`]), so no non-atomic access can race.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::util::rng::splitmix_stream;
use crate::games::{CursorGame, IndexedGame, Layout, Span};
use crate::solver::dcfr::Averaging;
use crate::solver::variant::Variant;
use crate::solver::pruning::SampledPruning;
use crate::solver::regret_table::{sr_add_with, RegretTable};
use crate::solver::MAX_ACTIONS;
use crate::util::rng::{sample_index, xorshift_next_unit};

use super::BASELINE_RATE;

/// Salt separating the stochastic-rounding stream from the sampling stream, so
/// that changing the strategy-sum precision cannot perturb which trajectories a
/// seed explores (see [`RegretStore::add_strategy`](crate::solver::regret_table::RegretStore::add_strategy)).
pub(super) const SR_STREAM: u64 = 0x5352_524E_4447_3031;

/// Salt for the draw that decides whether an iteration prunes, separate from
/// the sampling stream for the same reason.
const PRUNE_STREAM: u64 = 0x5052_554E_4530_3031;

/// Shared atomic view over the three flat accumulator arrays.  Constructed
/// from an exclusive borrow of the table; all access goes through per-slot
/// `AtomicU32` (f32 bit-cast) operations.
struct AtomicTable<'a> {
    regret: *mut f32,
    strategy_sum: *mut f32,
    baseline: *mut f32,
    /// The averages kept beside `strategy_sum` (usually none).
    extra: Vec<(Averaging, *mut f32)>,
    /// Length of each array — the bound every span is checked against.
    slots: usize,
    layout: &'a Layout,
}

// Soundness: the raw pointers target arrays borrowed exclusively for the whole
// run, and every access goes through atomics — concurrent use is data-race-free.
unsafe impl Send for AtomicTable<'_> {}
unsafe impl Sync for AtomicTable<'_> {}

#[inline]
fn atomic_at(ptr: *mut f32, slot: usize) -> &'static AtomicU32 {
    // Safety: `slot` is within the array (it comes from a span that
    // `AtomicTable::checked` admitted), f32 is 4-aligned, and the exclusive
    // table borrow outlives every thread in the scope.
    unsafe { AtomicU32::from_ptr(ptr.add(slot).cast()) }
}

#[inline]
fn load(ptr: *mut f32, slot: usize) -> f32 {
    f32::from_bits(atomic_at(ptr, slot).load(Ordering::Relaxed))
}

/// Per-slot read-modify-write via a compare-and-swap loop.
#[inline]
fn rmw(ptr: *mut f32, slot: usize, f: impl Fn(f32) -> f32) {
    let a = atomic_at(ptr, slot);
    let mut cur = a.load(Ordering::Relaxed);
    loop {
        let new = f(f32::from_bits(cur)).to_bits();
        match a.compare_exchange_weak(cur, new, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return,
            Err(seen) => cur = seen,
        }
    }
}

impl AtomicTable<'_> {
    /// Admit a span to the pointer-based accessors below.  The traversal takes
    /// spans from the game ([`slot_span`](IndexedGame::slot_span)), which is
    /// ordinary safe code that could be wrong; one comparison per node keeps a
    /// wrong answer a panic instead of a write outside the table.
    #[inline]
    fn checked(&self, at: Span) -> Span {
        assert!(
            at.base.checked_add(at.n).is_some_and(|end| end <= self.slots),
            "span {at:?} lies outside the table's {} slots",
            self.slots
        );
        at
    }

    /// Regret-matching current strategy from atomic regret reads, written into
    /// a stack buffer.
    #[inline]
    fn strategy(&self, at: Span, out: &mut [f64; MAX_ACTIONS]) {
        let Span { base, n } = at;
        let mut total = 0.0;
        for (a, o) in out.iter_mut().enumerate().take(n) {
            let p = (load(self.regret, base + a) as f64).max(0.0);
            *o = p;
            total += p;
        }
        if total > 0.0 {
            for o in out.iter_mut().take(n) {
                *o /= total;
            }
        } else {
            out[..n].fill(1.0 / n as f64);
        }
    }

    /// The traverser's regret update: per-action lazy DCFR discount + add of
    /// the instantaneous regret, each slot one CAS (mirrors the serial
    /// `SoaMccfr::update_regret` arithmetic: f64 math, f32 store).  Actions
    /// set in the `pruned` bitmask were not valued and keep their regret.
    #[inline]
    fn add_regret<G: IndexedGame>(&self, at: Span, util: &[f64], node_value: f64, ctx: &Ctx<'_, G>, pruned: u8) {
        for (a, &u) in util.iter().enumerate().take(at.n) {
            if pruned & (1 << a) != 0 {
                continue;
            }
            let inst = u - node_value;
            rmw(self.regret, at.base + a, |r32| {
                let mut r = r32 as f64;
                if ctx.discount {
                    r *= if r > 0.0 { ctx.pos } else { ctx.neg };
                }
                (r + inst) as f32
            });
        }
    }

    /// The opponent's average-strategy accumulation (`weight · σ(a)` per slot,
    /// stochastically rounded into the `f32` sum — see
    /// [`sr_add_with`]).
    ///
    /// The uniform draw is taken **outside** the compare-and-swap, so a
    /// contended retry re-rounds against the value it actually lost to rather
    /// than burning a fresh draw; reusing one draw across retries is still
    /// unbiased, because each attempt rounds its own exact sum.  The same draw
    /// rounds the extra averages, so keeping them leaves the main one as it was.
    #[inline]
    fn add_strategy(&self, at: Span, weight: f64, extra_weights: &[f64], strategy: &[f64], sr: &mut u64) {
        for (a, &p) in strategy.iter().enumerate().take(at.n) {
            let inc = weight * p;
            let u = xorshift_next_unit(sr);
            rmw(self.strategy_sum, at.base + a, |s| sr_add_with(s, inc, u));
            for (&(_, sums), &w) in self.extra.iter().zip(extra_weights) {
                if w > 0.0 {
                    rmw(sums, at.base + a, |s| sr_add_with(s, w * p, u));
                }
            }
        }
    }

    /// One EMA step of a baseline slot toward `target` (player-0 perspective).
    #[inline]
    fn baseline_ema(&self, at: Span, a: usize, target: f64) {
        rmw(self.baseline, at.base + a, |b| (b as f64 + BASELINE_RATE * (target - b as f64)) as f32);
    }
}

/// Per-iteration constants: the game, the shared view, and iteration `t`'s
/// discount/averaging factors (fixed for the whole traversal).
struct Ctx<'a, G: IndexedGame> {
    game: &'a G,
    table: &'a AtomicTable<'a>,
    use_baseline: bool,
    pos: f64,
    neg: f64,
    discount: bool,
    strategy_weight: f64,
    /// The same for each extra average, in the table's order.
    extra_weights: &'a [f64],
    /// Actions with regret below this are skipped this iteration; `-∞` on a
    /// full traversal.
    prune_below: f32,
}

fn sign(traverser: usize) -> f64 {
    if traverser == 0 {
        1.0
    } else {
        -1.0
    }
}

/// External-sampling traversal updating the shared table atomically — the
/// lock-free counterpart of the serial `SoaMccfr::traverse`, with stack
/// buffers instead of per-node `Vec`s.
fn traverse<G: IndexedGame>(
    ctx: &Ctx<'_, G>,
    cursor: &mut G::Cursor,
    traverser: usize,
    rng: &mut u64,
    sr: &mut u64,
    visited: &mut u64,
) -> f64 {
    *visited += 1;
    let game = ctx.game;
    if CursorGame::is_terminal(game, cursor) {
        return CursorGame::utility(game, cursor, traverser);
    }
    if CursorGame::is_chance(game, cursor) {
        CursorGame::sample_chance(game, cursor, || xorshift_next_unit(rng));
        let v = traverse(ctx, cursor, traverser, rng, sr, visited);
        CursorGame::undo_chance(game, cursor);
        return v;
    }

    let player = CursorGame::current_player(game, cursor);
    let index = game.info_set_index(cursor);
    let at = ctx.table.checked(game.slot_span(cursor, index).unwrap_or_else(|| ctx.table.layout.span(index)));
    debug_assert_eq!(at, ctx.table.layout.span(index), "the game's slot span disagrees with the table layout");
    let actions = CursorGame::legal(game, cursor);
    let acts = actions.as_ref();
    let num_actions = acts.len();
    debug_assert_eq!(at.n, num_actions, "table layout disagrees with legal actions");
    let mut strategy = [0.0f64; MAX_ACTIONS];
    ctx.table.strategy(at, &mut strategy);

    if player == traverser {
        let mut util = [0.0f64; MAX_ACTIONS];
        let mut node_value = 0.0;
        let mut pruned = 0u8;
        for a in 0..num_actions {
            CursorGame::apply(game, cursor, a, acts[a]);
            if strategy[a] == 0.0
                && load(ctx.table.regret, at.base + a) < ctx.prune_below
                && !CursorGame::is_terminal(game, cursor)
            {
                CursorGame::undo(game, cursor);
                pruned |= 1 << a;
                continue;
            }
            util[a] = traverse(ctx, cursor, traverser, rng, sr, visited);
            CursorGame::undo(game, cursor);
            node_value += strategy[a] * util[a];
        }
        ctx.table.add_regret(at, &util[..num_actions], node_value, ctx, pruned);
        if ctx.use_baseline {
            let sgn = sign(traverser);
            for (a, &u) in util.iter().enumerate().take(num_actions) {
                if pruned & (1 << a) == 0 {
                    ctx.table.baseline_ema(at, a, sgn * u);
                }
            }
        }
        node_value
    } else {
        ctx.table.add_strategy(at, ctx.strategy_weight, ctx.extra_weights, &strategy, sr);
        let a = sample_index(strategy[..num_actions].iter().copied(), xorshift_next_unit(rng));
        CursorGame::apply(game, cursor, a, acts[a]);
        let v_child = traverse(ctx, cursor, traverser, rng, sr, visited);
        CursorGame::undo(game, cursor);
        if !ctx.use_baseline {
            return v_child;
        }
        // VR-MCCFR control variate against the (racy but current) baseline,
        // then one EMA step toward the realized value — same arithmetic as the
        // serial path, per-slot atomic.
        let sgn = sign(traverser);
        let v0 = sgn * v_child;
        let mut baseline_exp = 0.0;
        for (i, &p) in strategy.iter().enumerate().take(num_actions) {
            baseline_exp += p * load(ctx.table.baseline, at.base + i) as f64;
        }
        let corrected0 = baseline_exp + (v0 - load(ctx.table.baseline, at.base + a) as f64);
        ctx.table.baseline_ema(at, a, v0);
        sgn * corrected0
    }
}

/// Scalar parameters of one atomic training run (bundled so the entry point
/// stays readable).
pub(super) struct AtomicRun {
    pub variant: Variant,
    pub use_baseline: bool,
    pub seed: u64,
    /// Iterations already completed; numbering continues at `base_iter + 1` so
    /// discounting/averaging weights resume correctly.
    pub base_iter: u64,
    pub iters: u64,
    pub threads: usize,
    pub pruning: Option<SampledPruning>,
}

/// Run `run.iters` lock-free iterations over `run.threads` OS threads,
/// mutating `table` in place.  Returns the total node visits.  Each
/// iteration's RNG stream is `splitmix_stream(seed, t)` — the same scheme as the
/// deterministic parallel path.
pub(super) fn run_atomic<G: IndexedGame + Sync>(
    game: &G,
    table: &mut RegretTable,
    run: AtomicRun,
) -> u64 {
    let AtomicRun { variant, use_baseline, seed, base_iter, iters, threads, pruning } = run;
    let threads = threads.max(1);
    assert!(
        !use_baseline || table.has_baseline(),
        "control variates are on but the table has no baseline array"
    );
    let layout = table.layout().clone();
    assert!(layout.max_width() <= MAX_ACTIONS, "table has an info set wider than {MAX_ACTIONS} actions");
    let extra = table.extra_parts();
    let (regret, strategy_sum, baseline, slots) = table.atomic_parts();
    let table = AtomicTable { regret, strategy_sum, baseline, extra, slots, layout: &layout };
    let counter = AtomicU64::new(0);
    let visited_total = AtomicU64::new(0);
    let players = CursorGame::num_players(game);

    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut cursor = CursorGame::root(game);
                let mut visited = 0u64;
                let mut extra_weights = vec![0.0; table.extra.len()];
                loop {
                    let i = counter.fetch_add(1, Ordering::Relaxed);
                    if i >= iters {
                        break;
                    }
                    let t = base_iter + i + 1;
                    let (pos, neg, strategy_weight) = match variant {
                        Variant::Vanilla => (1.0, 1.0, 1.0),
                        Variant::Dcfr(d) => {
                            (d.positive_factor(t), d.negative_factor(t), d.strategy_weight(t))
                        }
                    };
                    let prune_below = match pruning {
                        Some(p)
                            if t >= p.start
                                && xorshift_next_unit(&mut splitmix_stream(seed ^ PRUNE_STREAM, t))
                                    < SampledPruning::SKIP_SHARE =>
                        {
                            -p.threshold as f32
                        }
                        _ => f32::NEG_INFINITY,
                    };
                    for (w, (averaging, _)) in extra_weights.iter_mut().zip(&table.extra) {
                        *w = averaging.weight(t);
                    }
                    let ctx = Ctx {
                        game,
                        table: &table,
                        use_baseline,
                        pos,
                        neg,
                        discount: matches!(variant, Variant::Dcfr(_)),
                        strategy_weight,
                        extra_weights: &extra_weights,
                        prune_below,
                    };
                    let mut rng = splitmix_stream(seed, t);
                    // Rounding draws come from a stream of their own, so the
                    // trajectories a seed explores do not depend on how the
                    // strategy sum is stored.
                    let mut sr = splitmix_stream(seed ^ SR_STREAM, t);
                    for traverser in 0..players {
                        traverse(&ctx, &mut cursor, traverser, &mut rng, &mut sr, &mut visited);
                    }
                }
                visited_total.fetch_add(visited, Ordering::Relaxed);
            });
        }
    });

    visited_total.into_inner()
}
