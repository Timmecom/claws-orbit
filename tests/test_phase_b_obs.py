import numpy as np
import pytest
import orbit_wars_rs
from orbit_env import RustOrbitWarsVecEnv

def test_phase_b_obs():
    env = RustOrbitWarsVecEnv(num_envs=1, num_players=2, auto_reset=False)
    obs = env.reset()
    
    assert obs.shape == (1, orbit_wars_rs.OBS_DIM), f"Expected {(1, orbit_wars_rs.OBS_DIM)}, got {obs.shape}"
    
    # OBS_DIM should be 40*17 + 200*16 + 12 = 3892
    assert orbit_wars_rs.OBS_DIM == 3892, f"OBS_DIM should be 3892, got {orbit_wars_rs.OBS_DIM}"
    
    planet_feats = 17
    fleet_feats = 16
    global_feats = 12
    
    # Check that active flag is 1.0 for valid planets
    # Since reset gives some starting planets
    planets_block = obs[0, :40 * planet_feats].reshape(40, planet_feats)
    assert np.any(planets_block[:, 0] == 1.0), "There should be active planets"
    
    # In 2-player game, we should have 1 'is_mine' planet for player 0
    my_planets = planets_block[(planets_block[:, 0] == 1.0) & (planets_block[:, 2] == 1.0)]
    assert len(my_planets) == 1, f"Expected 1 owned planet, got {len(my_planets)}"
    
    # The owned planet should have x_norm=0.5, y_norm=0.5 if it is perfectly centered
    # But wait, ego-centric rotation means player 0 sees their planet at its unrotated position?
    # P0 starts bottom-left, P1 top-right. So P0 sees it at the actual coordinate.
    
    # Launch a fleet to check fleet features
    actions = np.zeros((1, 40, 3), dtype=np.int32)
    # my planet index
    my_idx = np.where(planets_block[:, 2] == 1.0)[0][0]
    target_idx = np.where(planets_block[:, 3] == 1.0)[0][0] # first neutral planet
    
    actions[0, my_idx, 0] = 1 # launch
    actions[0, my_idx, 1] = target_idx
    actions[0, my_idx, 2] = 2 # 75%
    
    env.step_async(actions)
    obs2, _, _, _ = env.step_wait()
    
    # Check fleets block
    fleets_block = obs2[0, 40 * planet_feats : 40 * planet_feats + 200 * fleet_feats].reshape(200, fleet_feats)
    assert np.any(fleets_block[:, 0] == 1.0), "There should be an active fleet"
    
    my_fleets = fleets_block[(fleets_block[:, 0] == 1.0) & (fleets_block[:, 1] == 1.0)]
    assert len(my_fleets) == 1, "There should be 1 owned fleet"
    
    # Check global features
    globals_block = obs2[0, -global_feats:]
    assert globals_block[0] > 0, "Step count should be > 0"
    
    print("test_phase_b_obs passed")

if __name__ == "__main__":
    test_phase_b_obs()