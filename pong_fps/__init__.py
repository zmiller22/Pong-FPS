"""First-person Pong game with AI training API.

This package implements a classic Pong game rendered from a first-person
perspective using perspective projection onto a NumPy pixel grid.  The
architecture is split into three layers:

- **game** -- Pure game-state and physics (court, ball, paddle, collision).
- **renderer** -- Perspective projection of the 2D court into an RGB pixel
  buffer of shape ``(height, width, 3)``.
- **env** -- Gym-style ``step`` / ``reset`` / ``observe`` API suitable for
  reinforcement-learning agent training.

A human-playable front-end built on *pygame-ce* is provided by the ``play``
module and can be launched with ``python -m pong_fps``.

Coordinate system
-----------------
The court is a 2D rectangle of size ``COURT_WIDTH x COURT_LENGTH``
(200 x 300 world units).  The player's paddle sits at ``y = 0`` (near
edge), and the back wall is at ``y = COURT_LENGTH`` (far edge).  The
paddle slides along the *x*-axis.

Modules
-------
game
    Core dataclass ``PongGame`` and physics constants.
renderer
    ``Renderer`` class that rasterises the game state.
env
    ``PongFPSEnv`` class exposing a Gym-compatible interface.
play
    ``main()`` entry-point for interactive play via *pygame-ce*.
"""
