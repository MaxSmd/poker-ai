//! Which discount schedule should *sampled* training use — and does the
//! VR-MCCFR baseline earn its memory?
//!
//! The blueprint trainer's default is DCFR `(1.5, 0, 2)` with the baseline.  The
//! DCFR paper recommends that schedule for **full-traversal** CFR, and this
//! solver applies the discount *lazily* (when an info set is visited), which the
//! paper does not cover.
//!
//! Measured: exact exploitability of the *average* strategy at equal iterations,
//! several seeds, on Leduc and on real hold'em betting over nine curated deals.
//!
//! ## What it found (2026-11, means over seeds, bb or chips)
//!
//! **Schedules** — 6 seeds, iterations 25k / 100k / 400k:
//!
//! ```text
//!                      Leduc                  NLHE 4 bb              NLHE 12 bb
//!   vanilla          .091  .047  .022       .073  .032  .015       .212  .063  .0127
//!   DCFR 1.5/0/2     .101  .056  .030       .122  .062  .029       .248  .066  .0093
//!   DCFR 1.5/0.5/2   .092  .047  .023       .084  .039  .019       .419  .109  .0025
//!   DCFR 1.5/1/2     .294  .208  .140       .167  .133  .089       .632  .429  .223
//!   linear 1/1/1     .179  .140  .072       .119  .063  .070       .425  .217  .107
//! ```
//!
//! and the `deep` mode — 3 seeds, 400k / 1.6M:
//!
//! ```text
//!                      NLHE 12 bb           NLHE 20 bb
//!   vanilla          .0106  .0043         .0301  .0051
//!   DCFR 1.5/0/2     .0091  .0037         .0112  .0045
//!   DCFR 1.5/0.5/2   .0025  .0014         .0129  .00034
//! ```
//!
//! * No schedule wins everywhere.  `1.5/0/2` is never the best and never far off
//!   it at small budgets; vanilla is at least as good until the budget is large.
//! * `β = 0.5` starts slower and then overtakes hard: by 1.6M iterations 2.6×
//!   lower exploitability at 12 bb and 13× at 20 bb.  The crossover sits around
//!   ten iterations per info set, about where a 200 bb run ends.
//! * `(1.5, 1, 2)` and Linear are 3–25× worse with the lazy discount: at `β = 1`
//!   the lazy factor is ~1 per visit, so regrets are effectively undiscounted
//!   while the average still leans on late iterates.
//!
//! **Baseline** (`baseline` vs `baseline no-baseline`, production schedule,
//! 6 seeds, 25k / 100k / 400k):
//!
//! ```text
//!                      Leduc                  NLHE 4 bb              NLHE 12 bb
//!   with             .101  .056  .030       .122  .062  .029       .248  .066  .0093
//!   without          .099  .053  .032       .116  .060  .030       .249  .075  .0096
//! ```
//!
//! Between 6% worse and 11% better, for a third of the table and ~20% of the
//! atomic trainer's speed (`bench_train_paths big` vs `big no-baseline`), so it
//! does not pay on these games.  They are ≤ 20 bb, and payoff variance grows with
//! depth.
//!
//! The full modes take tens of minutes each (exact best responses over the
//! deeper trees dominate); `quick` is a smoke run.
//!
//!   cargo run --release --example bench_discount                        # schedules
//!   cargo run --release --example bench_discount -- quick
//!   cargo run --release --example bench_discount -- deep                # larger budgets, 12 and 20 bb
//!   cargo run --release --example bench_discount -- baseline            # production schedule, with
//!   cargo run --release --example bench_discount -- baseline no-baseline
//!   cargo run --release --example bench_discount -- averages [leduc|12bb|20bb]  # one run, four averages
//!   cargo run --release --example bench_discount -- prune [leduc|4bb|12bb]   # atomic pruning thresholds

use std::collections::HashMap;

use poker_ai::games::{CursorGame, Game, IndexedGame};
use poker_ai::solver::dcfr::{Averaging, Discount};
use poker_ai::solver::mccfr::{Mccfr, SoaMccfr};
use poker_ai::solver::pruning::SampledPruning;
use poker_ai::solver::variant::Variant;
use poker_ai::validation::games::leduc::Leduc;
use poker_ai::validation::games::nlhe::{Deal, HeadsUpHoldem};
use poker_ai::validation::solver::best_response::exploitability;
use poker_core::make_card;

/// Real hold'em betting over nine equally likely deals: each player holds one
/// of three hands (strong / medium / weak on this board), so both face a
/// genuine range.  `stack_bb` sets the depth — and with it how large a single
/// sampled payoff is next to the margins the equilibrium is decided by.
fn curated(stack_bb: u32) -> HeadsUpHoldem {
    // Board: A♣ K♦ 7♥ 2♠ 9♣.
    let board = [make_card(12, 0), make_card(11, 1), make_card(5, 2), make_card(0, 3), make_card(7, 0)];
    let pair = |rank, s0, s1| [make_card(rank, s0), make_card(rank, s1)];
    // Seat 0: QQ, 88, or A♦K♣ (top two pair).  Seat 1: JJ, 33, or 77 (a set).
    let p0 = [pair(10, 0, 1), pair(6, 2, 3), [make_card(12, 1), make_card(11, 0)]];
    let p1 = [pair(9, 0, 1), pair(1, 2, 3), pair(5, 0, 1)];
    let mut deals = Vec::new();
    for &h0 in &p0 {
        for &h1 in &p1 {
            deals.push(Deal { holes: [h0, h1], board });
        }
    }
    HeadsUpHoldem::new(deals, stack_bb * 2, 2, 1, 0)
}

/// The schedules compared.  `(1.5, 0.5, 2)` is the paper's own alternative to
/// the recommended one; the last row keeps DCFR's positive-regret and averaging
/// weights and changes only how negative regret is treated.
fn schedules() -> Vec<(&'static str, Variant)> {
    vec![
        ("vanilla", Variant::Vanilla),
        ("DCFR 1.5/0/2", Variant::Dcfr(Discount::RECOMMENDED)),
        ("DCFR 1.5/0.5/2", Variant::Dcfr(Discount { alpha: 1.5, beta: 0.5, gamma: 2.0 })),
        ("DCFR 1.5/1/2", Variant::Dcfr(Discount { alpha: 1.5, beta: 1.0, gamma: 2.0 })),
        ("linear 1/1/1", Variant::Dcfr(Discount::LINEAR)),
    ]
}

/// Train one schedule from each seed, reading exploitability at every budget.
/// Returns `[budget][seed]`.
fn run<G: Game>(mk: &dyn Fn() -> G, variant: Variant, budgets: &[u64], seeds: u64) -> Vec<Vec<f64>> {
    let baseline = !std::env::args().any(|a| a == "no-baseline");
    let mut out = vec![Vec::new(); budgets.len()];
    for seed in 1..=seeds {
        let mut solver = Mccfr::with_seed(mk(), variant, seed);
        if baseline {
            solver = solver.with_baseline();
        }
        let game = mk();
        let mut done = 0;
        for (slot, &budget) in out.iter_mut().zip(budgets) {
            solver.train(budget - done);
            done = budget;
            slot.push(exploitability(&game, &solver.average_strategy()));
        }
    }
    out
}

/// An exactly solvable game dressed as an [`IndexedGame`], so the production
/// trainer (`SoaMccfr::train_atomic`) can run on it: the cursor is the path of
/// cloned states and the dense index an enumeration of the info sets.
struct Indexed<G: Game> {
    game: G,
    index: HashMap<u64, usize>,
    /// `(info key, action count)` by dense index.
    sets: Vec<(u64, usize)>,
}

impl<G: Game> Indexed<G> {
    fn new(game: G) -> Self {
        let mut this = Self { index: HashMap::new(), sets: Vec::new(), game };
        let mut todo = vec![Game::root(&this.game)];
        while let Some(s) = todo.pop() {
            if this.game.is_terminal(&s) {
                continue;
            }
            if this.game.is_chance(&s) {
                todo.extend(this.game.chance_outcomes(&s).into_iter().map(|(c, _)| c));
                continue;
            }
            let (key, n) = (this.game.info_key(&s), this.game.num_actions(&s));
            if !this.index.contains_key(&key) {
                this.index.insert(key, this.sets.len());
                this.sets.push((key, n));
            }
            todo.extend((0..n).map(|a| this.game.apply(&s, a)));
        }
        this
    }
}

#[derive(Clone, Copy)]
struct Menu(usize);
impl AsRef<[usize]> for Menu {
    fn as_ref(&self) -> &[usize] {
        &[0, 1, 2, 3, 4, 5, 6, 7][..self.0]
    }
}

impl<G: Game> CursorGame for Indexed<G> {
    type Cursor = Vec<G::State>;
    type Action = usize;
    type Actions = Menu;
    fn num_players(&self) -> usize {
        self.game.num_players()
    }
    fn root(&self) -> Vec<G::State> {
        vec![self.game.root()]
    }
    fn is_terminal(&self, c: &Vec<G::State>) -> bool {
        self.game.is_terminal(&c[c.len() - 1])
    }
    fn is_chance(&self, c: &Vec<G::State>) -> bool {
        self.game.is_chance(&c[c.len() - 1])
    }
    fn utility(&self, c: &Vec<G::State>, player: usize) -> f64 {
        self.game.utility(&c[c.len() - 1], player)
    }
    fn current_player(&self, c: &Vec<G::State>) -> usize {
        self.game.current_player(&c[c.len() - 1])
    }
    fn legal(&self, c: &Vec<G::State>) -> Menu {
        Menu(self.game.num_actions(&c[c.len() - 1]))
    }
    fn info_key(&self, c: &Vec<G::State>) -> u64 {
        self.game.info_key(&c[c.len() - 1])
    }
    fn apply(&self, c: &mut Vec<G::State>, a: usize, _action: usize) {
        c.push(self.game.apply(&c[c.len() - 1], a));
    }
    fn undo(&self, c: &mut Vec<G::State>) {
        c.pop();
    }
    fn sample_chance(&self, c: &mut Vec<G::State>, next_unit: impl FnMut() -> f64) {
        c.push(self.game.sample_chance(&c[c.len() - 1], next_unit));
    }
    fn undo_chance(&self, c: &mut Vec<G::State>) {
        c.pop();
    }
}

impl<G: Game> IndexedGame for Indexed<G> {
    fn info_set_capacity(&self) -> usize {
        self.sets.len()
    }
    fn info_set_index(&self, c: &Vec<G::State>) -> usize {
        self.index[&CursorGame::info_key(self, c)]
    }
    fn actions_at(&self, index: usize) -> usize {
        self.sets[index].1
    }
}

/// What [`SampledPruning`] saves and costs, at equal iterations: nodes visited
/// next to exact exploitability.  One thread, so every row is reproducible.
fn prune_sweep<G: Game + Sync>(title: &str, mk: &dyn Fn() -> G, iters: u64, seeds: u64)
where
    G::State: Send,
{
    println!("== {title}: atomic pruning, DCFR 1.5/0.5/2, no baseline, {iters} iters, {seeds} seeds ==");
    let schedule = Variant::Dcfr(Discount { alpha: 1.5, beta: 0.5, gamma: 2.0 });
    let mut full = 0.0;
    for threshold in [None, Some(3000.0), Some(1000.0), Some(300.0)] {
        let (mut nodes, mut expl) = (0.0, Vec::new());
        for i in 0..seeds {
            // Odd seeds: the solver sets the low bit, so 2 and 3 are one seed.
            let mut s: SoaMccfr<Indexed<G>> = SoaMccfr::with_seed(Indexed::new(mk()), schedule, 2 * i + 1);
            if let Some(threshold) = threshold {
                s = s.with_atomic_pruning(SampledPruning { threshold, start: iters / 5 });
            }
            s.train_atomic(iters, 1);
            nodes += s.nodes_visited() as f64;
            let sets = Indexed::new(mk()).sets;
            let average = sets.iter().enumerate().map(|(i, &(key, _))| (key, s.average_strategy_at(i))).collect();
            expl.push(exploitability(&mk(), &average));
        }
        if threshold.is_none() {
            full = nodes;
        }
        let each = expl.iter().map(|e| format!("{e:.5}")).collect::<Vec<_>>().join(" ");
        println!(
            "{:>10}  {:5.1}% of the nodes  exploitability {:.5}  ({each})",
            threshold.map_or("none".into(), |t| format!("-{t}")),
            100.0 * nodes / full,
            mean(&expl)
        );
    }
}

/// Several averages of **one** run of the production trainer, in two regimes:
/// the production discount, under which these small games forget early regret
/// quickly, as the busy lines of a 200 bb run do; and `β = 2`, under which they
/// never do, as its rarely visited info sets do not.
fn averages<G: Game + Sync>(title: &str, mk: &dyn Fn() -> G, iters: u64, seeds: u64)
where
    G::State: Send,
{
    let extra = [
        Averaging { gamma: 1.0, from: 0 },
        Averaging { gamma: 0.0, from: iters / 10 },
        Averaging { gamma: 0.0, from: 0 },
    ];
    println!("== {title}: averages of the same run, {iters} iters, mean of {seeds} seeds ==");
    println!("{:>26}  {:>9} {:>9} {:>9} {:>9}", "", "t^2", "t", "last 90%", "uniform");
    for (regime, beta) in [("forgets early regret", 0.5), ("never forgets it", 2.0)] {
        let schedule = Variant::Dcfr(Discount { alpha: 1.5, beta, gamma: 2.0 });
        let mut expl = vec![Vec::new(); extra.len() + 1];
        for i in 0..seeds {
            // Odd seeds: the solver sets the low bit, so 2 and 3 are one seed.
            let mut s: SoaMccfr<Indexed<G>> =
                SoaMccfr::with_seed(Indexed::new(mk()), schedule, 2 * i + 1).with_extra_averages(&extra);
            s.train_atomic(iters, 1);
            let sets = Indexed::new(mk()).sets;
            for (which, out) in expl.iter_mut().enumerate() {
                let row = |i: usize| {
                    let mut p = Vec::new();
                    let at = s.layout().span(i);
                    let seen = match which {
                        0 => s.average_strategy_into(at, &mut p),
                        w => s.extra_average_strategy_into(w - 1, at, &mut p),
                    };
                    if seen { p } else { s.average_strategy_at(i) }
                };
                let strategy = sets.iter().enumerate().map(|(i, &(key, _))| (key, row(i))).collect();
                out.push(exploitability(&mk(), &strategy));
            }
        }
        let cells: Vec<String> = expl.iter().map(|e| format!("{:>9.5}", mean(e))).collect();
        println!("{regime:>26}  {}", cells.join(" "));
    }
    println!();
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

fn compare<G: Game>(
    title: &str,
    unit: &str,
    mk: &dyn Fn() -> G,
    budgets: &[u64],
    seeds: u64,
    schedules: &[(&'static str, Variant)],
) {
    println!("== {title} — exploitability of the average strategy, {unit}, mean of {seeds} seeds (worst seed) ==");
    print!("{:>16}", "");
    for b in budgets {
        print!("  {:>20}", format!("{b} iters"));
    }
    println!();
    for &(name, variant) in schedules {
        print!("{name:>16}");
        for per_seed in run(mk, variant, budgets, seeds) {
            let worst = per_seed.iter().cloned().fold(f64::MIN, f64::max);
            print!("  {:>20}", format!("{:.5} ({:.5})", mean(&per_seed), worst));
        }
        println!();
    }
    println!();
}

fn main() {
    let arg = |name: &str| std::env::args().any(|a| a == name);
    if arg("prune") {
        let all = !["leduc", "4bb", "12bb"].iter().any(|g| arg(g));
        if all || arg("leduc") {
            prune_sweep("Leduc, chips", &|| Leduc, 400_000, 6);
        }
        if all || arg("4bb") {
            prune_sweep("curated NLHE, 4 bb", &|| curated(4), 400_000, 6);
        }
        if all || arg("12bb") {
            prune_sweep("curated NLHE, 12 bb", &|| curated(12), 400_000, 6);
        }
        return;
    }
    if arg("averages") {
        let all = !["leduc", "12bb", "20bb"].iter().any(|g| arg(g));
        if all || arg("leduc") {
            averages("Leduc, chips", &|| Leduc, 400_000, 3);
        }
        if all || arg("12bb") {
            averages("curated NLHE, 12 bb", &|| curated(12), 400_000, 3);
        }
        if all || arg("20bb") {
            averages("curated NLHE, 20 bb", &|| curated(20), 400_000, 3);
        }
        return;
    }
    if arg("baseline") {
        // What the VR-MCCFR baseline buys at equal iterations: run this mode
        // with and without `no-baseline` and compare.
        let production: Vec<_> = schedules().into_iter().filter(|(n, _)| *n == "DCFR 1.5/0/2").collect();
        let budgets = [25_000, 100_000, 400_000];
        compare("Leduc", "chips", &|| Leduc, &budgets, 6, &production);
        compare("curated NLHE, 4 bb", "bb", &|| curated(4), &budgets, 6, &production);
        compare("curated NLHE, 12 bb", "bb", &|| curated(12), &budgets, 6, &production);
        return;
    }
    if arg("deep") {
        // The follow-up: does the ranking at large budgets hold as the game
        // deepens and the budget grows?  Slow (exact best responses over the
        // 20 bb tree), so fewer seeds and only the three contenders.
        let three: Vec<_> = schedules().into_iter().filter(|(n, _)| !n.contains("/1/")).collect();
        compare("curated NLHE, 12 bb", "bb", &|| curated(12), &[400_000, 1_600_000], 3, &three);
        compare("curated NLHE, 20 bb", "bb", &|| curated(20), &[400_000, 1_600_000], 3, &three);
        return;
    }
    let (budgets, seeds): (&[u64], u64) =
        if arg("quick") { (&[20_000, 80_000], 3) } else { (&[25_000, 100_000, 400_000], 6) };
    let all = schedules();
    compare("Leduc", "chips", &|| Leduc, budgets, seeds, &all);
    compare("curated NLHE, 4 bb", "bb", &|| curated(4), budgets, seeds, &all);
    compare("curated NLHE, 12 bb", "bb", &|| curated(12), budgets, seeds, &all);
}
