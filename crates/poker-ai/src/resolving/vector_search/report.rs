//! The debug account of a finished search (`--search-debug`).

use std::sync::atomic::Ordering::Relaxed;
use std::time::Duration;

use poker_core::action::Action;
use poker_core::state::NO_CARD;

use super::tree::Kind;
use super::{ContinuationPolicy, Search, Vector};
use crate::resolving::belief_state::combo_cards;

impl<P: ContinuationPolicy> Search<'_, P> {
    /// The debug account: iterations, our hand's mix, our whole range's mix
    /// and the opponent's replies to each of our root actions — search next
    /// to blueprint.
    pub(super) fn report(&self, hero: &[f64], iterations: u64, elapsed: Duration) -> String {
        use std::fmt::Write;
        let fmt = |v: &[f64]| {
            v.iter()
                .map(|x| format!("{x:5.2}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let Kind::Decision {
            children, actions, ..
        } = &self.nodes[0].kind
        else {
            unreachable!()
        };
        let labels = |acts: &[Action]| {
            acts.iter()
                .map(|a| format!("{a:?}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let mut out = String::new();
        let leaves = self
            .nodes
            .iter()
            .filter(|n| matches!(n.kind, Kind::Leaf { .. }))
            .count();
        let _ = writeln!(
            out,
            "vector search: {iterations} iterations in {} ms, {leaves} leaves, root [{}]",
            elapsed.as_millis(),
            labels(actions)
        );
        let per = |i: usize| self.walked[i].load(Relaxed) / iterations.max(1);
        if self.cfg.safe {
            let opp = 1 - self.hero;
            let follow = self.follow();
            let mass: f64 = self.ranges[opp].iter().sum();
            let out_mass: f64 = self.ranges[opp].iter().zip(&follow).map(|(r, f)| r * (1.0 - f)).sum();
            let _ = writeln!(
                out,
                "  safe: {:.2} of the opponent's range takes its blueprint value; \
                 reference walk per iteration {} nodes, {} terminals, {} blueprint rows \
                 (not in the line below)",
                out_mass / mass.max(f64::MIN_POSITIVE),
                self.ref_walked[0] / iterations.max(1),
                self.ref_walked[1] / iterations.max(1),
                self.ref_walked[2] / iterations.max(1)
            );
        }
        let _ = writeln!(
            out,
            "  walk per iteration: {} nodes, {} terminals, {} blueprint rows",
            per(0),
            per(1),
            per(2)
        );
        let _ = writeln!(out, "  our hand:    search [{}]", fmt(hero));
        let (s, b) = self.range_mix(0);
        let _ = writeln!(
            out,
            "  our range:   search [{}]  blueprint [{}]",
            fmt(&s),
            fmt(&b)
        );
        for (a, &c) in children.iter().enumerate() {
            let Kind::Decision {
                player,
                actions: replies,
                ..
            } = &self.nodes[c].kind
            else {
                continue;
            };
            if *player == self.hero {
                continue;
            }
            let (s, b) = self.range_mix(c);
            let _ = writeln!(
                out,
                "  after our {:?}, opponent [{}]:",
                actions[a],
                labels(replies)
            );
            let _ = writeln!(out, "    search [{}]  blueprint [{}]", fmt(&s), fmt(&b));
        }
        out
    }

    /// Range-averaged strategy of `player` at decision node `id`, from the
    /// search and from the blueprint (on the root board).
    fn range_mix(&self, id: usize) -> (Vector, Vector) {
        let Kind::Decision {
            player,
            width,
            at,
            actions,
            history,
            ..
        } = &self.nodes[id].kind
        else {
            unreachable!()
        };
        let visible: Vec<u8> = self
            .board5
            .iter()
            .copied()
            .filter(|&c| c != NO_CARD)
            .collect();
        let (mut s, mut b, mut total) = (vec![0.0; *width], vec![0.0; *width], 0.0);
        let mut row = vec![0.0; *width];
        for (h, &r) in self.ranges[*player].iter().enumerate() {
            let st = &self.strat[at + h * width..at + (h + 1) * width];
            let sum: f64 = st.iter().sum();
            if r <= 0.0 || sum <= 0.0 {
                continue;
            }
            let key = self
                .game
                .key_for(*player, combo_cards(h), &visible, history);
            self.policy.probs_into(key, actions, &mut row);
            for a in 0..*width {
                s[a] += r * st[a] / sum;
                b[a] += r * row[a];
            }
            total += r;
        }
        let norm = |v: Vector| {
            v.into_iter()
                .map(|x| x / total.max(f64::MIN_POSITIVE))
                .collect()
        };
        (norm(s), norm(b))
    }
}
