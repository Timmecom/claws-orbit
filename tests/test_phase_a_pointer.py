import numpy as np
import pytest
import orbit_wars_rs
from orbit_env import RustOrbitWarsVecEnv

def test_phase_a_pointer_actions():
    env = RustOrbitWarsVecEnv(num_envs=1, num_players=2, auto_reset=False)
    obs = env.reset()
    
    # Check that action space is MultiDiscrete
    assert env.action_space.__class__.__name__ == "MultiDiscrete", "Action space should be MultiDiscrete"
    
    # We create a dummy action for player 0: (1, 40, 3)
    # launch=1 for planet 0, target=5, bucket=2 (75%)
    actions = np.zeros((1, 40, 3), dtype=np.int32)
    actions[0, 0, 0] = 1 # launch
    actions[0, 0, 1] = 1 # target (index in the planets list, not ID)
    actions[0, 0, 2] = 2 # 75%
    
    # Get planet 0 ships before step
    state_before = env.env.debug_get_planets(0)
    p0_ships_before = state_before[0][5]
    
    # To ensure it launches, we might need to set ownership to 0 if it isn't, but let's see.
    # We can force the state:
    env.env.debug_set_state(0, 
        planets=[(0, 0, 10.0, 10.0, 5.0, 100.0, 1.0, 10.0, 10.0, False),
                 (5, -1, 50.0, 50.0, 5.0, 10.0, 1.0, 50.0, 50.0, False)],
        fleets=[],
        comets=[],
        angular_velocity=0.0,
        step_count=0,
        next_fleet_id=0,
        next_planet_id=40)
        
    env.step_async(actions)
    obs, rewards, dones, infos = env.step_wait()
    
    # Get state after step
    state_after = env.env.debug_get_planets(0)
    fleets_after = env.env.debug_get_fleets(0)
    
    # Check that a fleet was created
    assert len(fleets_after) == 1, f"Expected 1 fleet, got {len(fleets_after)}"
    fleet = fleets_after[0]
    
    # Check fleet owner and target correctness
    assert fleet[1] == 0 # owner
    assert fleet[5] == 0 # from_planet_id
    
    # 75% of 100 ships is 75 ships
    assert fleet[6] == 75.0, f"Expected 75 ships, got {fleet[6]}"
    
    print("test_phase_a_pointer_actions passed")

if __name__ == "__main__":
    test_phase_a_pointer_actions()