"""Core game state and physics for first-person Pong.

This module owns the authoritative game state and deterministic physics
simulation.  All spatial quantities use a 2D *world-unit* coordinate
system where the court is a rectangle of size
``COURT_WIDTH x COURT_LENGTH`` (200 x 300).

Coordinate conventions
----------------------
- **x-axis** -- Horizontal, left wall at ``x = 0``, right wall at
  ``x = COURT_WIDTH``.
- **y-axis** -- Depth from the player.  The player's paddle is at
  ``y = 0`` and the back wall is at ``y = COURT_LENGTH``.
- Ball velocity ``(ball_vx, ball_vy)`` is in world units per tick.

Action space
------------
Three discrete actions are defined as module-level constants:

==== ======  ===================================
Code Name    Effect
==== ======  ===================================
0    NOOP    No movement
1    LEFT    Move paddle left by ``PADDLE_SPEED``
2    RIGHT   Move paddle right by ``PADDLE_SPEED``
==== ======  ===================================
"""

from dataclasses import dataclass, field
import math
import random

# ---------------------------------------------------------------------------
# Court & object geometry (world units)
# ---------------------------------------------------------------------------
COURT_WIDTH: float = 200.0
"""Width of the court along the x-axis (world units)."""

COURT_LENGTH: float = 300.0
"""Length of the court along the y-axis / depth (world units)."""

PADDLE_WIDTH: float = 40.0
"""Full width of the player paddle (world units)."""

PADDLE_SPEED: float = 4.0
"""Paddle displacement per tick (world units / tick)."""

BALL_RADIUS: float = 5.0
"""Radius of the ball (world units)."""

BALL_SPEED: float = 3.0
"""Initial scalar speed of the ball (world units / tick)."""

STARTING_LIVES: int = 5
"""Number of lives the player starts with."""

# ---------------------------------------------------------------------------
# Discrete action codes
# ---------------------------------------------------------------------------
NOOP: int = 0
"""Action code: do nothing."""

LEFT: int = 1
"""Action code: move paddle left."""

RIGHT: int = 2
"""Action code: move paddle right."""


@dataclass
class PongGame:
    """Complete mutable state for a single game of first-person Pong.

    All positions are expressed in **world units** within the court
    rectangle ``[0, COURT_WIDTH] x [0, COURT_LENGTH]``.  The paddle
    sits at ``y = 0`` (near edge) and slides along the *x*-axis.

    Attributes
    ----------
    ball_x : float
        Horizontal position of the ball centre (world units).
    ball_y : float
        Depth position of the ball centre (world units, 0 = near wall).
    ball_vx : float
        Horizontal component of ball velocity (world units / tick).
    ball_vy : float
        Depth component of ball velocity (world units / tick).
        Positive means moving *away* from the player.
    paddle_x : float
        Centre x-coordinate of the player's paddle (world units).
    score : int
        Cumulative number of successful paddle hits this game.
    lives : int
        Remaining lives; game ends when this reaches 0.
    ball_radius : float
        Collision / rendering radius of the ball (world units).
    """

    ball_x: float = COURT_WIDTH / 2
    ball_y: float = COURT_LENGTH / 2
    ball_vx: float = 0.0
    ball_vy: float = 0.0
    paddle_x: float = COURT_WIDTH / 2
    score: int = 0
    lives: int = STARTING_LIVES
    ball_radius: float = BALL_RADIUS
    _just_scored: bool = field(default=False, repr=False)
    _just_missed: bool = field(default=False, repr=False)

    def __post_init__(self):
        """Initialize the game by launching the ball toward the player."""
        self._launch_ball()

    def _launch_ball(self):
        """Launch the ball from mid-court toward the player.

        The ball spawns at ``(COURT_WIDTH / 2, COURT_LENGTH * 0.6)`` with
        a randomised launch angle uniformly sampled from ``[-0.4, 0.4]``
        radians (~23 degrees).  The velocity vector always has a negative
        *y* component so the ball initially travels *toward* the player.

        Notes
        -----
        The velocity decomposition uses the launch angle *theta*:

        .. math::

            v_x = S \\sin(\\theta), \\quad v_y = -S \\cos(\\theta)

        where *S* = ``BALL_SPEED``.  The negative sign on *v_y* ensures
        the ball moves toward the paddle at ``y = 0``.
        """
        self.ball_x = COURT_WIDTH / 2
        self.ball_y = COURT_LENGTH * 0.6
        angle = random.uniform(-0.4, 0.4)  # radians, ~[-23, +23] degrees
        self.ball_vx = BALL_SPEED * math.sin(angle)
        self.ball_vy = -BALL_SPEED * math.cos(angle)

    def reset(self):
        """Reset the game to its initial state and re-launch the ball.

        The paddle is centred, score is zeroed, lives are restored to
        ``STARTING_LIVES``, and a fresh ball is launched via
        :meth:`_launch_ball`.
        """
        self.paddle_x = COURT_WIDTH / 2
        self.score = 0
        self.lives = STARTING_LIVES
        self._just_scored = False
        self._just_missed = False
        self._launch_ball()

    def step(self, action: int) -> tuple[float, bool]:
        """Advance the simulation by one physics tick.

        The update order is: paddle movement, ball integration, wall
        collisions, then paddle-hit / miss detection.

        Parameters
        ----------
        action : int
            One of ``NOOP`` (0), ``LEFT`` (1), or ``RIGHT`` (2).

        Returns
        -------
        reward : float
            ``+1.0`` on a successful paddle hit, ``-1.0`` on a miss,
            ``0.0`` otherwise.
        done : bool
            ``True`` when lives reach 0 (game over).

        Notes
        -----
        On a paddle hit the ball is reflected with a deflection angle
        proportional to the horizontal offset between ball and paddle
        centre, clamped to ``[-1, 1]`` and scaled by 0.6 rad (~34 deg).
        This gives the player directional control over the return.

        The ball speed (L2 norm of velocity) is conserved across
        reflections -- only direction changes.
        """
        self._just_scored = False
        self._just_missed = False

        # --- Paddle movement (clamped to court bounds) ---
        if action == LEFT:
            self.paddle_x = max(PADDLE_WIDTH / 2, self.paddle_x - PADDLE_SPEED)
        elif action == RIGHT:
            self.paddle_x = min(COURT_WIDTH - PADDLE_WIDTH / 2, self.paddle_x + PADDLE_SPEED)

        # --- Ball integration (simple Euler step) ---
        self.ball_x += self.ball_vx
        self.ball_y += self.ball_vy

        # --- Side-wall collisions (elastic, reflect vx) ---
        if self.ball_x - self.ball_radius <= 0:
            self.ball_x = self.ball_radius
            self.ball_vx = abs(self.ball_vx)
        elif self.ball_x + self.ball_radius >= COURT_WIDTH:
            self.ball_x = COURT_WIDTH - self.ball_radius
            self.ball_vx = -abs(self.ball_vx)

        # --- Back-wall collision (elastic, reflect vy) ---
        if self.ball_y + self.ball_radius >= COURT_LENGTH:
            self.ball_y = COURT_LENGTH - self.ball_radius
            self.ball_vy = -abs(self.ball_vy)

        # --- Player-side (y = 0) hit/miss detection ---
        reward = 0.0
        done = False
        if self.ball_y - self.ball_radius <= 0:
            # Hit test: ball centre within half-paddle-width of paddle centre
            hit = abs(self.ball_x - self.paddle_x) <= PADDLE_WIDTH / 2
            if hit:
                # Deflection: offset in [-1, 1] maps to angle in [-0.6, 0.6] rad
                offset = (self.ball_x - self.paddle_x) / (PADDLE_WIDTH / 2)
                offset = max(-1.0, min(1.0, offset))
                self.ball_y = self.ball_radius
                speed = math.sqrt(self.ball_vx**2 + self.ball_vy**2)
                angle = offset * 0.6  # max ~34 degree deflection
                self.ball_vx = speed * math.sin(angle)
                self.ball_vy = speed * math.cos(angle)  # always positive (away from player)
                self.score += 1
                self._just_scored = True
                reward = 1.0
            else:
                # Miss -- lose a life and re-launch (unless game over)
                self.lives -= 1
                self._just_missed = True
                reward = -1.0
                if self.lives <= 0:
                    done = True
                else:
                    self._launch_ball()

        return reward, done

