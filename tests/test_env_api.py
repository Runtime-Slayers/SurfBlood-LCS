"""Gymnasium API compatibility checks across all three environments & observability tiers."""

import pytest
from gymnasium.utils.env_checker import check_env

from microrl_lcs.envs import BifurcationEnv, DoubleGyreEnv, RetinalGraphEnv


@pytest.mark.parametrize("obs_mode", ["blind_local", "eulerian_v", "local_ile", "ftle_prescan", "ftle_oracle", "phase_space"])
def test_double_gyre_obs_modes(obs_mode):
    env = DoubleGyreEnv(obs_mode=obs_mode, max_steps=15, seed=7)
    check_env(env, skip_render_check=True)


def test_bifurcation_and_retinal_check_env():
    check_env(BifurcationEnv(max_steps=15, seed=7), skip_render_check=True)
    check_env(RetinalGraphEnv(cohort="DRIVE", max_steps=15, seed=7), skip_render_check=True)
