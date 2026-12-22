//! The search tree: the rest of the current betting round, and its warm start.

use poker_core::action::Action;
use poker_core::state::{GameState, NO_CARD};

use super::{cards, ContinuationPolicy, Search, Vector};
use crate::resolving::belief_state::NUM_COMBOS;

pub(super) enum Kind {
    /// `at` locates this node's per-hand regrets/strategy sums
    /// (`at + hand·width + action`); `path` is the action indices from the root.
    Decision {
        player: usize,
        width: usize,
        children: Vec<usize>,
        actions: Vec<Action>,
        history: Vec<u8>,
        at: usize,
    },
    /// Whole-hand net payoff per seat, in big blinds.
    Fold { payoff: [f64; 2] },
    /// The round closed (or an all-in was called): the rest of the hand is
    /// the continuation game.  `choice[p]` locates seat `p`'s per-hand
    /// continuation regrets (`choice[p] + hand·K + c`).
    Leaf {
        gs: GameState,
        history: Vec<u8>,
        sr: u8,
        choice: [usize; 2],
    },
}

pub(super) struct Node {
    pub(super) kind: Kind,
    pub(super) path: Vec<u8>,
}

impl<P: ContinuationPolicy> Search<'_, P> {
    /// Build the rest of the root round.  `size` is the regret-table length
    /// so far.
    pub(super) fn build(
        &mut self,
        gs: GameState,
        sr: u8,
        history: Vec<u8>,
        path: Vec<u8>,
        street: u8,
        size: &mut usize,
    ) -> usize {
        let id = self.nodes.len();
        if gs.is_terminal() && gs.folded != 0 {
            let p = gs.terminal_payoffs();
            let payoff = [p[0] as f64 / self.big_blind, p[1] as f64 / self.big_blind];
            self.nodes.push(Node {
                kind: Kind::Fold { payoff },
                path,
            });
            return id;
        }
        if gs.is_terminal() || gs.street != street {
            let k = self.k();
            let choice = [*size, *size + NUM_COMBOS * k];
            *size += 2 * NUM_COMBOS * k;
            self.nodes.push(Node {
                kind: Kind::Leaf {
                    gs,
                    history,
                    sr,
                    choice,
                },
                path,
            });
            return id;
        }
        let acts = self.game.capped_actions(&gs, sr);
        let width = acts.len();
        let at = *size;
        *size += NUM_COMBOS * width;
        self.nodes.push(Node {
            kind: Kind::Decision {
                player: gs.current_player(),
                width,
                children: Vec::new(),
                actions: acts.to_vec(),
                history: history.clone(),
                at,
            },
            path: path.clone(),
        });
        let mut children = Vec::with_capacity(width);
        for (i, &a) in acts.iter().enumerate() {
            let mut child = gs.clone();
            let (os, ob) = (child.street, child.current_bet);
            child.apply_action(a);
            let csr = self.game.raises_after(sr, os, ob, &child);
            let mut h = history.clone();
            h.push(i as u8);
            let mut pa = path.clone();
            pa.push(i as u8);
            children.push(self.build(child, csr, h, pa, street, size));
        }
        if let Kind::Decision { children: c, .. } = &mut self.nodes[id].kind {
            *c = children;
        }
        id
    }

    /// Seed every root-round decision at the blueprint as `warm` prior
    /// iterations: regrets proportional to the blueprint's probabilities, at
    /// the size `warm` iterations of Linear CFR would have accumulated
    /// (≈ `warm/2` times one iteration's regret, whose scale is the pot times
    /// the opponent's reach mass at the node), and the strategy sum at the
    /// blueprint weighted by our blueprint reach and those iterations' weights.
    pub(super) fn warm_start(&mut self, pot_bb: f64) {
        let t0 = self.cfg.warm;
        if t0 == 0 {
            return;
        }
        let visible: Vec<u8> = self.board5.iter().copied().filter(|&c| c != NO_CARD).collect();
        let prior_weight: f64 = (1..=t0).map(|s| self.cfg.discount.strategy_weight(s)).sum();
        let n = self.nodes.len();
        let mut reach: Vec<Option<[Vector; 2]>> = vec![None; n];
        reach[0] = Some(self.ranges.clone());
        let mut row = Vec::new();
        for id in 0..n {
            let Kind::Decision { player, width, children, actions, history, at } = &self.nodes[id].kind else {
                continue;
            };
            let (pl, width, at) = (*player, *width, *at);
            let r = reach[id].take().unwrap();
            let opp_mass: f64 = r[1 - pl].iter().sum();
            let scale = pot_bb * opp_mass * t0 as f64 / 2.0;
            let mut kids: Vec<[Vector; 2]> = vec![r.clone(); width];
            row.resize(width, 0.0);
            for h in 0..NUM_COMBOS {
                if self.ranges[pl][h] <= 0.0 {
                    continue;
                }
                let key = self.game.key_for(pl, cards(h), &visible, history);
                self.policy.probs_into(key, actions, &mut row);
                for (a, &p) in row.iter().enumerate() {
                    self.regrets[at + h * width + a] = scale * p;
                    self.strat[at + h * width + a] = prior_weight * r[pl][h] * p;
                    kids[a][pl][h] *= p;
                }
            }
            for (&c, kid) in children.iter().zip(kids) {
                reach[c] = Some(kid);
            }
        }
    }
}
