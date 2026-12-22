//! Safe search: the re-solving gadget against the blueprint's values (see
//! [`VectorSearchConfig::safe`](super::VectorSearchConfig::safe)).

use std::sync::atomic::Ordering::Relaxed;

use poker_core::state::NO_CARD;

use super::tree::Kind;
use super::walk::Chance;
use super::{cards, ContinuationPolicy, Search, Vector, Weights};
use crate::resolving::belief_state::NUM_COMBOS;

impl<P: ContinuationPolicy> Search<'_, P> {
    /// The safe search's blueprint strategy and gadget.  The gadget starts on
    /// playing the searched game, at the size of the warm start's regrets
    /// (`warm/2` iterations' worth), floored at one iteration's so that
    /// `warm: 0` and `warm: 1` still start there rather than at 50/50 or on
    /// a sliver, and kept positive even when our range is empty.  The seed
    /// decays as at least one prior iteration (`Weights::gadget`), so it
    /// outlasts the first update.  So the opponent first takes its
    /// blueprint value only where the search has driven a hand below it.
    pub(super) fn init_safety(&mut self, pot_bb: f64) {
        if !self.cfg.safe {
            return;
        }
        let k = self.k();
        let visible: Vec<u8> = self.board5.iter().copied().filter(|&c| c != NO_CARD).collect();
        let mut bp = vec![0.0; self.regrets.len()];
        for node in &self.nodes {
            match &node.kind {
                Kind::Decision { player, width, actions, history, at, .. } => {
                    for h in 0..NUM_COMBOS {
                        let row = &mut bp[at + h * width..at + (h + 1) * width];
                        if self.ranges[*player][h] <= 0.0 {
                            row.fill(1.0 / *width as f64);
                            continue;
                        }
                        let key = self.game.key_for(*player, cards(h), &visible, history);
                        self.policy.probs_into(key, actions, row);
                    }
                }
                Kind::Leaf { choice, .. } => {
                    for &at in choice {
                        for h in 0..NUM_COMBOS {
                            bp[at + h * k] = 1.0;
                        }
                    }
                }
                Kind::Fold { .. } => {}
            }
        }
        self.bp_sigma = bp;
        let hero_mass: f64 = self.ranges[self.hero].iter().sum();
        let follow = (pot_bb * hero_mass * (self.cfg.warm as f64 / 2.0).max(1.0)).max(f64::MIN_POSITIVE);
        self.gadget = vec![[0.0, follow]; NUM_COMBOS];
    }

    /// One alternating discounted-CFR update for traverser `p` (on the
    /// current `sigma`).  Safe, the opponent's root reach is thinned by the
    /// gadget, and the opponent's update also values the blueprint on the
    /// same runout and updates the gadget: per hand, the blueprint's value
    /// against the searched game's.
    pub(super) fn iterate(&mut self, p: usize, w: &Weights, chance: &Chance) {
        if !self.cfg.safe {
            self.traverse(p, Some(w), chance, None);
            return;
        }
        let opp = 1 - self.hero;
        let follow = self.follow();
        let reference = (p == opp).then(|| {
            // Moved from `walked` to `ref_walked` (see there).
            let walked = self.walked.each_ref().map(|c| c.load(Relaxed));
            std::mem::swap(&mut self.sigma, &mut self.bp_sigma);
            // Both seats continue with the blueprint, so the biased
            // continuations would be walked only to be multiplied by zero.
            self.walk_k = 1;
            let v = self.traverse(p, None, chance, None);
            self.walk_k = self.k();
            std::mem::swap(&mut self.sigma, &mut self.bp_sigma);
            for ((c, n), r) in self.walked.iter().zip(walked).zip(&mut self.ref_walked) {
                *r += c.swap(n, Relaxed) - n;
            }
            v
        });
        let searched = self.traverse(p, Some(w), chance, Some(&follow));
        if let Some(blueprint) = reference {
            for h in 0..NUM_COMBOS {
                if self.ranges[opp][h] <= 0.0 {
                    continue;
                }
                let (b, s, f) = (blueprint[h], searched[h], follow[h]);
                let ev = (1.0 - f) * b + f * s;
                let [t, fo] = &mut self.gadget[h];
                *t = w.decay_gadget(*t) + b - ev;
                *fo = w.decay_gadget(*fo) + s - ev;
            }
        }
    }

    /// The gadget's current probability of each opponent hand playing the
    /// searched game.
    pub(super) fn follow(&self) -> Vector {
        self.gadget
            .iter()
            .map(|&[t, f]| {
                let (t, f) = (t.max(0.0), f.max(0.0));
                if t + f > 0.0 {
                    f / (t + f)
                } else {
                    0.5
                }
            })
            .collect()
    }
}
