"""Gym-like environment API for AI agent training.

This module wraps :class:`~pong_fps.game.PongGame` and
:class:`~pong_fps.renderer.Renderer` behind a familiar
``reset`` / ``step`` / ``observe`` interface inspired by OpenAI Gym.

Each observation is a dictionary containing:

- ``"pixels"`` -- RGB image, shape ``(height, width, 3)``, dtype ``uint8``.
- ``"ball_pos"`` -- ``(dx, y)`` relative ball position in world units.
- ``"ball_pos_normalized"`` -- ``(dx / COURT_WIDTH, y / COURT_LENGTH)``
  normalised to approximately ``[-1, 1] x [0, 1]``.
- ``"paddle_x"`` -- normalised paddle x in ``[0, 1]``.
- ``"ball_velocity"`` -- ``(vx, vy)`` in world units / tick.
- ``"score"`` -- cumulative hits this episode.
- ``"lives"`` -- remaining lives.

This structured observation makes it straightforward to train agents
using either pixel-based (CNN) or state-based (MLP) approaches.
"""

import numpy as np
from .game import PongGame, COURT_WIDTH, COURT_LENGTH, NOOP, LEFT, RIGHT
from .renderer import Renderer


class PongFPSEnv:
    """First-person Pong environment with a Gym-compatible API.

    Wraps the game physics and renderer into a single ``step`` /
    ``reset`` loop that returns observations, rewards, and termination
    signals.

    Parameters
    ----------
    screen_width : int, optional
        Pixel width of the rendered frame, by default 320.
    screen_height : int, optional
        Pixel height of the rendered frame, by default 240.

    Attributes
    ----------
    screen_width : int
        Horizontal pixel resolution.
    screen_height : int
        Vertical pixel resolution.
    game : PongGame
        Underlying game-state object.
    renderer : Renderer
        Perspective-projection renderer.
    action_space : list of int
        Valid action codes: ``[NOOP, LEFT, RIGHT]`` = ``[0, 1, 2]``.
    """

    def __init__(self, screen_width: int = 320, screen_height: int = 240):
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.game = PongGame()
        self.renderer = Renderer(screen_width, screen_height)
        self.action_space = [NOOP, LEFT, RIGHT]

    def reset(self) -> dict:
        """Reset the game to its initial state.

        Returns
        -------
        dict
            Initial observation (see module docstring for keys).
            The ``"pixels"`` value has shape
            ``(screen_height, screen_width, 3)``.
        """
        self.game.reset()
        return self.get_observation()

    def step(self, action: int) -> tuple[dict, float, bool, dict]:
        """Advance the environment by one tick.

        Parameters
        ----------
        action : int
            ``0`` = NOOP, ``1`` = LEFT, ``2`` = RIGHT.

        Returns
        -------
        obs : dict
            Observation after the step.  ``"pixels"`` has shape
            ``(screen_height, screen_width, 3)``, dtype ``uint8``.
        reward : float
            ``+1.0`` on a paddle hit, ``-1.0`` on a miss, ``0.0``
            otherwise.
        done : bool
            ``True`` when lives reach 0 (episode over).
        info : dict
            Diagnostic flags:

            - ``"just_scored"`` (bool) -- paddle hit this tick.
            - ``"just_missed"`` (bool) -- ball missed this tick.
        """
        reward, done = self.game.step(action)
        obs = self.get_observation()
        info = {
            "just_scored": self.game._just_scored,
            "just_missed": self.game._just_missed,
        }
        return obs, reward, done, info

    def get_observation(self) -> dict:
        """Build and return the full observation dictionary.

        Returns
        -------
        dict
            Observation with the following keys:

            ``"pixels"`` : numpy.ndarray
                Shape ``(screen_height, screen_width, 3)``, dtype
                ``uint8``.  A *copy* of the render buffer (safe to
                store across steps).
            ``"ball_pos"`` : tuple of float
                ``(ball_x - paddle_x, ball_y)`` in world units.
                The first element is the horizontal offset of the ball
                from the paddle centre.
            ``"ball_pos_normalized"`` : tuple of float
                Position normalised by court dimensions, approximately
                in ``[-1, 1] x [0, 1]``.
            ``"paddle_x"`` : float
                Paddle centre position normalised to ``[0, 1]``.
            ``"ball_velocity"`` : tuple of float
                ``(vx, vy)`` in world units per tick.
            ``"score"`` : int
                Cumulative paddle hits this episode.
            ``"lives"`` : int
                Remaining lives.
        """
        pixels = self.renderer.render(self.game)  # (screen_height, screen_width, 3)
        return {
            "pixels": pixels.copy(),  # (screen_height, screen_width, 3) uint8
            "ball_pos": (
                self.game.ball_x - self.game.paddle_x,  # horizontal offset (world units)
                self.game.ball_y,                         # depth (world units)
            ),
            "ball_pos_normalized": (
                (self.game.ball_x - self.game.paddle_x) / COURT_WIDTH,  # ~[-1, 1]
                self.game.ball_y / COURT_LENGTH,                         # [0, 1]
            ),
            "paddle_x": self.game.paddle_x / COURT_WIDTH,  # [0, 1]
            "ball_velocity": (self.game.ball_vx, self.game.ball_vy),
            "score": self.game.score,
            "lives": self.game.lives,
        }
