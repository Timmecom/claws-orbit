import numpy as np
import orbit_wars_rs

def main():
    num_envs = 2
    num_agents = 2
    
    # Mirroring your constants
    MAX_PLANETS = orbit_wars_rs.MAX_PLANETS
    PLANET_FEATS = 7

    print("=== 1. Initializing Rust Environment ===")
    env = orbit_wars_rs.VectorizedOrbitWars(
        num_envs=num_envs,
        num_agents=num_agents,
        seed=42,
        auto_reset=True
    )

    print("\n=== 2. Testing reset_learner() ===")
    reset_res = env.reset_learner(0)
    print(f"Returned keys: {list(reset_res.keys())}")
    obs_arr = np.asarray(reset_res["obs"])
    print(f"obs shape: {obs_arr.shape}, dtype: {obs_arr.dtype}")

    print("\n=== 3. Simulating steps until 'done' ===")
    actions = np.zeros((num_envs, num_agents, MAX_PLANETS, 3), dtype=np.float32)
    
    step_count = 0
    while True:
        # Generate random actions in [-1, 1] so fleets actually launch
        actions[...] = np.random.uniform(-1.0, 1.0, size=actions.shape)
        
        # Step the rust engine
        res = env.step_compile(actions, 0)
        step_count += 1
        
        dones = np.asarray(res["done"])
        
        if dones.any():
            print(f"\n🎉 Episode finished at step {step_count}!")
            print("=== 4. Rust Step Output Dictionary ===")
            
            for key, val in res.items():
                v_arr = np.asarray(val)
                print(f"  • '{key}': shape {v_arr.shape}, dtype {v_arr.dtype}")
                # Print actual values for scalars/booleans
                if key in ["reward", "done", "win"]:
                    print(f"      Values: {v_arr}")
            
            # Check for the keys we need
            if "win" not in res:
                print("\n❌ WARNING: Rust is NOT returning a 'win' key! Win rate will always be 0.")
            if "terminal_obs" not in res:
                print("❌ WARNING: Rust is NOT returning 'terminal_obs'! Value bootstrapping is slightly compromised.")

            print("\n=== 5. Observation Layout Analysis (Planet 0) ===")
            # Look at the first environment's observation
            final_obs = np.asarray(res["obs"])[0]
            planet_0 = final_obs[:PLANET_FEATS]
            
            print(f"Raw array for Planet 0: {planet_0}")
            print("\nIf this matches the standard OrbitWars layout, it should look like this:")
            print(f"  Index 0 (ID?)     : {planet_0[0]}")
            print(f"  Index 1 (Owner?)  : {planet_0[1]}  <-- Is this 1.0 (you), -1.0 (enemy), or 0.0 (neutral)?")
            print(f"  Index 2 (X)       : {planet_0[2]}")
            print(f"  Index 3 (Y)       : {planet_0[3]}")
            print(f"  Index 4 (Radius?) : {planet_0[4]}")
            print(f"  Index 5 (Ships?)  : {planet_0[5]}  <-- Does this look like a ship count?")
            print(f"  Index 6 (Prod?)   : {planet_0[6]}")
            
            break
            
        if step_count > 1500:
            print("\nTimed out. The game is taking too long to end with random actions.")
            print(f"Current keys returned by step: {list(res.keys())}")
            break

if __name__ == "__main__":
    main()