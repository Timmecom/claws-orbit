use crate::env::{OrbitEnv, StepCaches};
use crate::rule_agents::RuleAgent;

pub struct BleedMid;

impl RuleAgent for BleedMid {
    fn act(
        &mut self,
        env: &OrbitEnv,
        player_id: i32,
        caches: &StepCaches,
    ) -> Vec<(usize, f64, f64)> {
        let mut actions = crate::rule_agents::bleed_basic::BleedBasic.act(env, player_id, caches);
        if actions.is_empty() {
            actions = crate::rule_agents::pressure::PressureAgent.act(env, player_id, caches);
        }
        actions
    }
}
