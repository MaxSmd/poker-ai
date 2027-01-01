//! One agent for a table where stacks and blinds change from hand to hand.
//!
//! A blueprint knows one stack depth.  [`DepthBots`] holds one [`Bot`] per
//! trained depth and plays each hand with the nearest, at the hand's real
//! [`Stakes`].  Bets are translated in pot fractions and the river is solved
//! at the real stacks, so only the blueprint's own depth is approximate.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use super::bot::{Bot, BotConfig, HandState};
use super::policy::CompactPolicy;
use super::protocol::Stakes;
use crate::abstraction::bucket_map::BucketMap;
use crate::games::blueprint::{BlueprintHoldem, RaiseCaps};

/// Blinds of the abstract game, as `train` sets them.
const ABSTRACT_BB: u32 = 2;
const ABSTRACT_SB: u32 = 1;

const BUCKET_FILES: [&str; 3] = ["flop_buckets.bin", "turn_buckets.bin", "river_buckets.bin"];

/// Bots trained at different depths, shallowest first.
pub struct DepthBots {
    bots: Vec<(u32, Bot)>,
}

/// A hand in progress: the depth chosen for it and that bot's state.
pub struct DepthHand {
    index: usize,
    state: HandState,
}

impl DepthBots {
    /// `bots` as (trained depth in bb, bot), in any order.
    pub fn new(mut bots: Vec<(u32, Bot)>) -> Self {
        assert!(!bots.is_empty(), "at least one depth");
        bots.sort_by_key(|(bb, _)| *bb);
        Self { bots }
    }

    /// Load every `DIR/<N>bb/blueprint_holdem.bin` (what
    /// `scripts/train_depths.sh` writes), or with `average` the extra average
    /// of that γ from the same run.  The bucket maps are loaded once and shared,
    /// so all depths must have been trained on the same files.
    pub fn load(dir: &Path, caps: RaiseCaps, cfg: &BotConfig, average: Option<&str>) -> Result<Self, String> {
        let mut depths: Vec<(u32, PathBuf)> = std::fs::read_dir(dir)
            .map_err(|e| format!("cannot read {}: {e}", dir.display()))?
            .filter_map(|entry| {
                let path = entry.ok()?.path();
                let bb = path.file_name()?.to_str()?.strip_suffix("bb")?.parse().ok()?;
                path.join("blueprint_holdem.bin").exists().then_some((bb, path))
            })
            .collect();
        depths.sort();
        let Some((_, first)) = depths.first() else {
            return Err(format!("no <N>bb/blueprint_holdem.bin under {}", dir.display()));
        };

        let resolve = |d: &Path, file: &str| {
            let path = d.join(file);
            path.canonicalize().map_err(|e| format!("{}: {e}", path.display()))
        };
        let mut maps = Vec::new();
        for file in BUCKET_FILES {
            let shared = resolve(first, file)?;
            for (_, d) in &depths {
                if resolve(d, file)? != shared {
                    return Err(format!("{} is not the {file} of {}: depths must share buckets", d.display(), first.display()));
                }
            }
            maps.push(Arc::new(BucketMap::load(&shared).map_err(|e| format!("{}: {e}", shared.display()))?));
        }

        let mut bots = Vec::new();
        for (i, (bb, d)) in depths.iter().enumerate() {
            let mut game = BlueprintHoldem::new(bb * ABSTRACT_BB, ABSTRACT_BB, ABSTRACT_SB, 0).with_raise_caps(caps);
            for (street, map) in maps.iter().enumerate() {
                game = game.with_street_bucket(street, map.clone());
            }
            let path = strategy_file(d, average)?;
            let policy = CompactPolicy::load(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let game = policy.bind(game).map_err(|e| format!("{}: {e}", path.display()))?;
            let cfg = BotConfig { exact_shoves: true, seed: cfg.seed.wrapping_add(i as u64 * 2), ..cfg.clone() };
            bots.push((*bb, Bot::new(game, policy, cfg)));
        }
        Ok(Self::new(bots))
    }

    /// The trained depths, in big blinds.
    pub fn depths(&self) -> Vec<u32> {
        self.bots.iter().map(|(bb, _)| *bb).collect()
    }

    /// The bots by trained depth, for their lookup and tracking counts.
    pub fn bots(&self) -> impl Iterator<Item = (u32, &Bot)> {
        self.bots.iter().map(|(bb, bot)| (*bb, bot))
    }

    /// Index of the depth nearest to `depth_bb` by ratio: 20 bb is as far
    /// from 10 as from 40.
    fn nearest(&self, depth_bb: f64) -> usize {
        let gap = |bb: u32| (depth_bb / bb as f64).ln().abs();
        (0..self.bots.len()).min_by(|&a, &b| gap(self.bots[a].0).total_cmp(&gap(self.bots[b].0))).expect("not empty")
    }

    /// Stop every search and re-solve after `limit` ([`Bot::limit_time`]).
    pub fn limit_time(&mut self, limit: Option<Duration>) {
        for (_, bot) in &mut self.bots {
            bot.limit_time(limit);
        }
    }

    /// Begin a hand at `pos` (0 = big blind, 1 = small blind) holding `hole`.
    pub fn start_hand(&mut self, pos: u8, hole: [u8; 2], stakes: Stakes) -> DepthHand {
        let index = self.nearest(stakes.depth_bb());
        DepthHand { index, state: self.bots[index].1.start_hand_at(pos, hole, stakes) }
    }

    /// Our move after `action` ([`Bot::act`]).
    pub fn act(&mut self, hand: &mut DepthHand, action: &str, board: &[u8]) -> Result<String, String> {
        self.bots[hand.index].1.act(&mut hand.state, action, board)
    }

    /// The trained depth `hand` is played with, in big blinds.
    pub fn depth_of(&self, hand: &DepthHand) -> u32 {
        self.bots[hand.index].0
    }
}

/// The strategy file of one depth: the training run's own average, or the extra
/// one with weight t^`average`.  Its name ends in the iteration it starts from,
/// which differs by depth, so it is found by γ alone:
/// `blueprint_holdem.avg-0-from-650000000.bin` is average `0`.
fn strategy_file(dir: &Path, average: Option<&str>) -> Result<PathBuf, String> {
    let Some(gamma) = average else { return Ok(dir.join("blueprint_holdem.bin")) };
    let is_it = |name: &str| {
        name.strip_prefix("blueprint_holdem.avg-")
            .and_then(|n| n.strip_suffix(".bin"))
            .is_some_and(|n| n.split("-from-").next() == Some(gamma))
    };
    let found: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("cannot read {}: {e}", dir.display()))?
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(is_it))
        .collect();
    match &found[..] {
        [one] => Ok(one.clone()),
        _ => Err(format!("{} files of average {gamma} in {}, need exactly one", found.len(), dir.display())),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn the_strategy_file_is_found_by_average() {
        let dir = std::env::temp_dir().join(format!("poker_ai_averages_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["blueprint_holdem.bin", "blueprint_holdem.avg-0-from-650000000.bin", "blueprint_holdem.avg-0.5.bin"] {
            std::fs::write(dir.join(name), b"").unwrap();
        }
        let file = |average| strategy_file(&dir, average).map(|p| p.file_name().unwrap().to_str().unwrap().to_owned());
        assert_eq!(file(None).unwrap(), "blueprint_holdem.bin");
        assert_eq!(file(Some("0")).unwrap(), "blueprint_holdem.avg-0-from-650000000.bin");
        assert_eq!(file(Some("0.5")).unwrap(), "blueprint_holdem.avg-0.5.bin");
        assert!(file(Some("1")).is_err(), "no such average");
        std::fs::write(dir.join("blueprint_holdem.avg-0-from-7.bin"), b"").unwrap();
        assert!(file(Some("0")).is_err(), "two of them");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Bots without a blueprint (uniform) at `depths`.
    pub(crate) fn uniform_bots(depths: &[u32], cfg: &BotConfig) -> DepthBots {
        DepthBots::new(
            depths
                .iter()
                .map(|&bb| {
                    let game = BlueprintHoldem::new(bb * ABSTRACT_BB, ABSTRACT_BB, ABSTRACT_SB, 0)
                        .with_raise_caps(RaiseCaps([3, 3, 2, 1]));
                    let cfg = BotConfig { exact_shoves: true, ..cfg.clone() };
                    (bb, Bot::new(game, CompactPolicy::from_entries(vec![]), cfg))
                })
                .collect(),
        )
    }

    #[test]
    fn a_hand_is_played_with_the_nearest_depth() {
        let bots = uniform_bots(&[100, 10, 25, 50], &BotConfig::default());
        assert_eq!(bots.depths(), [10, 25, 50, 100]);
        for (depth, want) in [(200.0, 100), (100.0, 100), (71.0, 100), (70.0, 50), (33.3, 25), (15.0, 10), (0.4, 10)] {
            assert_eq!(bots.bots[bots.nearest(depth)].0, want, "{depth} bb");
        }
    }

    /// A flop shove from 41 bb at a 50 bb blueprint is read as the all-in, so
    /// we call or fold.  Read by size, it passes for a pot-sized bet we could
    /// still raise about one time in five.
    #[test]
    fn a_shove_short_of_the_trained_depth_is_still_a_shove() {
        let stakes = Stakes { small_blind: 50, big_blind: 100, stack: 4_100 };
        for seed in 0..40 {
            let cfg = BotConfig { purify: 0.0, seed: seed * 2 + 1, ..Default::default() };
            let mut bots = uniform_bots(&[50], &cfg);
            let mut hand = bots.start_hand(1, [51, 3], stakes);
            let mv = bots.act(&mut hand, "b1000c/b3100", &[2, 17, 30]).unwrap();
            assert!(mv == "c" || mv == "f", "{mv}");
            let trace = bots.bots[0].1.last_trace().unwrap();
            assert_eq!(trace.moves.len(), 2, "{trace:?}");
        }
    }

    /// A million river iterations would take hours.
    #[test]
    fn a_time_limit_stops_the_river_solve() {
        let cfg = BotConfig { river_iters: 1_000_000, river_cap: 1, ..Default::default() };
        let stakes = Stakes { small_blind: 50, big_blind: 100, stack: 5_000 };
        let mut bots = uniform_bots(&[50], &cfg);
        bots.limit_time(Some(Duration::from_millis(50)));
        let mut hand = bots.start_hand(0, [51, 38], stakes);
        let start = std::time::Instant::now();
        bots.act(&mut hand, "b300c/kk/kb400c/", &[2, 17, 30, 44, 7]).unwrap();
        assert!(start.elapsed() < Duration::from_secs(30), "{:?}", start.elapsed());
    }

    /// Only ratios matter: the same hand with every chip count doubled gets
    /// the same decisions, doubled.
    #[test]
    fn decisions_scale_with_the_blinds() {
        let cfg = BotConfig { river_iters: 20, river_cap: 1, purify: 0.0, seed: 9, ..Default::default() };
        let board = [2u8, 17, 30, 44, 7];
        let line = |k: u32| {
            let stakes = Stakes { small_blind: 100 * k, big_blind: 200 * k, stack: 10_000 * k };
            let mut bots = uniform_bots(&[50], &cfg);
            let mut hand = bots.start_hand(0, [51, 38], stakes);
            let mut answers = vec![];
            for (action, cards) in [
                (format!("b{}", 600 * k), 0),
                (format!("b{}c/", 600 * k), 3),
                (format!("b{}c/kk/kb{}c/", 600 * k, 800 * k), 5),
            ] {
                answers.push(bots.act(&mut hand, &action, &board[..cards]).unwrap());
                // The line goes on as written, whatever was answered.
                hand = bots.start_hand(0, [51, 38], stakes);
            }
            answers
        };
        let doubled = |mv: String| match mv.strip_prefix('b') {
            Some(n) => format!("b{}", 2 * n.parse::<u32>().unwrap()),
            None => mv,
        };
        assert_eq!(line(1).into_iter().map(doubled).collect::<Vec<_>>(), line(2));
    }
}
