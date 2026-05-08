from clawser.clawser.model.decode import GLOBAL_OFFSET, MAX_PLANETS, PLANET_FEATS, decode_centroid, obs_grid


def test_obs_grid_shapes_and_centroid():
    obs = [0.0] * (GLOBAL_OFFSET + 25)
    obs[0] = 1.0
    obs[MAX_PLANETS * PLANET_FEATS] = -1.0
    obs[GLOBAL_OFFSET + 5] = 0.42
    obs[GLOBAL_OFFSET + 6] = 0.58
    obs[GLOBAL_OFFSET + 7] = 0.12

    grid = obs_grid(obs)

    assert len(grid["my_planets"]) == MAX_PLANETS
    assert len(grid["my_planets"][0]) == PLANET_FEATS
    assert len(grid["enemy_planets"]) == MAX_PLANETS
    assert grid["my_planets"][0][0] == 1.0
    assert grid["enemy_planets"][0][0] == -1.0
    assert decode_centroid(grid["globals"]) == {"x": 42.0, "y": 57.99999999999999, "radius": 12.0}
