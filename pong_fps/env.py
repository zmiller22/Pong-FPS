"""Gym-like environment API for AI agent training."""

import numpy as np
from .game import PongGame, COURT_WIDTH, COURT_LENGTH, NOOP, LEFT, RIGHT
from .renderer import Renderer


class PongFPSEnv:
    """First-person Pong environment with step/reset API.

    Actions: 0=NOOP, 1=LEFT, 2=RIGHT

    Observations include raw pixels and structured game state.
    """

    def __init__(self, screen_width: int = 320, screen_height: int = 240):
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.game = PongGame()
        self.renderer = Renderer(screen_width, screen_height)
        self.action_space = [NOOP, LEFT, RIGHT]

    def reset(self) -> dict:
        """Reset the game and return the initial observation."""
        self.game.reset()
        return self.get_observation()

    def step(self, action: int) -> tuple[dict, float, bool, dict]:
        """Take one step.

        Args:
            action: 0=NOOP, 1=LEFT, 2=RIGHT

        Returns:
            (observation, reward, done, info)
            reward: +1 hit, -1 miss, 0 otherwise
            done: True when lives reach 0
        """
        reward, done = self.game.step(action)
        obs = self.get_observation()
        info = {
            "just_scored": self.game._just_scored,
            "just_missed": self.game._just_missed,
        }
        return obs, reward, done, info

    def get_observation(self) -> dict:
        """Return full observation dictionary."""
        pixels = self.renderer.render(self.game)
        return {
            "pixels": pixels.copy(),
            "ball_pos": (
                self.game.ball_x - self.game.paddle_x,
                self.game.ball_y,
            ),
            "ball_pos_normalized": (
                (self.game.ball_x - self.game.paddle_x) / COURT_WIDTH,
                self.game.ball_y / COURT_LENGTH,
            ),
            "paddle_x": self.game.paddle_x / COURT_WIDTH,
            "ball_velocity": (self.game.ball_vx, self.game.ball_vy),
            "score": self.game.score,
            "lives": self.game.lives,
        }
