"""First-person perspective renderer for Pong.

This module rasterises the 2D game state produced by :mod:`pong_fps.game`
into an RGB pixel buffer of shape ``(height, width, 3)`` using pinhole-
camera perspective projection.

Projection model
----------------
The camera is conceptually placed at the player's paddle position
looking down the court (positive *y* direction).  World-space
*x*-coordinates are projected onto screen *x* via:

.. math::

    \\text{screen}_x = \\frac{W}{2} + \\frac{(x - \\text{paddle}_x) \\cdot f}{d}

where *W* is the screen width, *f* is the focal length derived from the
field of view, and *d* is the depth of the point.  Depth maps linearly
to screen *y*: far objects appear near the top, close objects near the
bottom.

The pixel buffer is a NumPy array and is mutated **in place** during
each :meth:`Renderer.render` call.  Callers who need a stable snapshot
should copy the returned array.
"""

import math
import numpy as np
from .game import PongGame, COURT_WIDTH, COURT_LENGTH, BALL_RADIUS

FOV: float = math.pi / 2
"""Horizontal field of view in radians (90 degrees)."""

# ---------------------------------------------------------------------------
# Palette (RGB uint8 tuples)
# ---------------------------------------------------------------------------
BG_COLOR: tuple[int, int, int] = (0, 0, 0)
"""Background / sky colour (black)."""

WALL_COLOR: tuple[int, int, int] = (255, 255, 255)
"""Side-wall and back-wall colour (white)."""

BALL_COLOR: tuple[int, int, int] = (255, 255, 255)
"""Ball colour (white)."""

FLOOR_COLOR: tuple[int, int, int] = (40, 40, 40)
"""Base floor colour (dark grey); actual shade varies with depth."""


class Renderer:
    """Perspective-projection rasteriser for the Pong court.

    The renderer owns a mutable pixel buffer (NumPy array) and draws
    the court geometry -- floor grid, side walls, back wall, and ball
    -- using simple line and rectangle primitives.

    Parameters
    ----------
    width : int, optional
        Horizontal resolution of the output image in pixels, by default 320.
    height : int, optional
        Vertical resolution of the output image in pixels, by default 240.

    Attributes
    ----------
    width : int
        Screen width in pixels.
    height : int
        Screen height in pixels.
    focal : float
        Focal length in pixel units, derived from ``width`` and ``FOV``.
    pixels : numpy.ndarray
        The mutable RGB frame buffer, shape ``(height, width, 3)``,
        dtype ``uint8``.
    """

    def __init__(self, width: int = 320, height: int = 240):
        self.width = width
        self.height = height
        self.focal = self.compute_focal_length(width)
        self.pixels = np.zeros((height, width, 3), dtype=np.uint8)  # (height, width, 3)

    @staticmethod
    def compute_focal_length(screen_width: int) -> float:
        """Derive focal length from screen width and horizontal FOV.

        Parameters
        ----------
        screen_width : int
            Horizontal pixel resolution.

        Returns
        -------
        float
            Focal length in pixel units, computed as
            ``screen_width / (2 * tan(FOV / 2))``.

        Notes
        -----
        For a 90-degree FOV, ``tan(pi/4) = 1``, so
        ``focal = screen_width / 2``.
        """
        return screen_width / (2 * math.tan(FOV / 2))

    def project_x(self, world_x: float, depth: float, paddle_x: float) -> float:
        """Project a world x-coordinate onto screen x.

        Applies pinhole perspective projection relative to the camera
        position (centred on ``paddle_x``).

        Parameters
        ----------
        world_x : float
            Horizontal position in world units.
        depth : float
            Distance from the camera / paddle along the *y*-axis
            (world units).  Clamped internally to a minimum of 0.5 to
            prevent division by zero at very close range.
        paddle_x : float
            Current paddle centre x-position (world units); acts as the
            camera origin on the x-axis.

        Returns
        -------
        float
            Horizontal pixel coordinate on the screen (may lie outside
            ``[0, width)`` for off-screen points).
        """
        dx = world_x - paddle_x
        depth = max(depth, 0.5)  # avoid division by zero
        return self.width / 2 + dx * self.focal / depth

    def project_y(self, depth: float) -> float:
        """Map world depth to vertical screen coordinate.

        Depth ``0`` (at the paddle) maps to the bottom of the screen
        (``screen_y = height``), while depth ``COURT_LENGTH`` (the far
        wall) maps to the top (``screen_y = 0``).

        Parameters
        ----------
        depth : float
            Depth along the court in world units, range
            ``[0, COURT_LENGTH]``.

        Returns
        -------
        float
            Vertical pixel coordinate (0 = top, ``height`` = bottom).
        """
        t = depth / COURT_LENGTH  # normalised depth in [0, 1]
        return self.height * (1.0 - t)

    def render(self, game: PongGame) -> np.ndarray:
        """Render the current game state into the internal pixel buffer.

        The draw order is: background clear, floor grid, side walls,
        back wall, ball.  The ball is drawn last so it always appears
        on top of the court geometry.

        Parameters
        ----------
        game : PongGame
            Current game state to visualise.

        Returns
        -------
        numpy.ndarray
            The pixel buffer, shape ``(height, width, 3)``, dtype
            ``uint8``.  This is a **reference** to the internal buffer;
            callers who need a persistent snapshot should ``.copy()`` it.
        """
        self.pixels[:] = BG_COLOR  # clear to black -- (height, width, 3)

        self._draw_floor(game.paddle_x)
        self._draw_walls(game.paddle_x)
        self._draw_back_wall(game.paddle_x)
        self._draw_ball(game)

        return self.pixels

    def _draw_floor(self, paddle_x: float):
        """Draw horizontal depth lines on the floor for spatial reference.

        Fifteen evenly-spaced lines are drawn across the court floor.
        Lines further from the camera are darker, simulating simple
        depth-based shading (shade decreases linearly from 60 to 20 as
        depth increases).

        Parameters
        ----------
        paddle_x : float
            Current paddle x-position (camera origin for projection).
        """
        num_lines = 15
        for i in range(1, num_lines + 1):
            depth = (i / num_lines) * COURT_LENGTH
            sy = int(self.project_y(depth))
            if 0 <= sy < self.height:
                # Project left and right wall x-coords at this depth
                left_sx = int(self.project_x(0, depth, paddle_x))
                right_sx = int(self.project_x(COURT_WIDTH, depth, paddle_x))
                # Clamp to screen bounds
                left_sx = max(0, min(self.width - 1, left_sx))
                right_sx = max(0, min(self.width - 1, right_sx))
                if left_sx < right_sx:
                    # Depth-based shading: near lines brighter, far lines dimmer
                    shade = max(20, 60 - int(40 * i / num_lines))
                    self.pixels[sy, left_sx:right_sx + 1] = (shade, shade, shade)  # (span, 3)

    def _draw_walls(self, paddle_x: float):
        """Draw the left and right side walls as converging polylines.

        Each wall is rasterised as 100 short line segments connecting
        successive depth samples along the wall edge.  The perspective
        projection causes the walls to converge toward a vanishing
        point near the top-centre of the screen.

        Parameters
        ----------
        paddle_x : float
            Current paddle x-position (camera origin for projection).
        """
        num_segments = 100
        for i in range(num_segments):
            d1 = (i / num_segments) * COURT_LENGTH
            d2 = ((i + 1) / num_segments) * COURT_LENGTH

            # Left wall (world x = 0)
            lx1 = int(self.project_x(0, max(d1, 0.5), paddle_x))
            ly1 = int(self.project_y(d1))
            lx2 = int(self.project_x(0, max(d2, 0.5), paddle_x))
            ly2 = int(self.project_y(d2))
            self._draw_line(lx1, ly1, lx2, ly2, WALL_COLOR)

            # Right wall (world x = COURT_WIDTH)
            rx1 = int(self.project_x(COURT_WIDTH, max(d1, 0.5), paddle_x))
            ry1 = int(self.project_y(d1))
            rx2 = int(self.project_x(COURT_WIDTH, max(d2, 0.5), paddle_x))
            ry2 = int(self.project_y(d2))
            self._draw_line(rx1, ry1, rx2, ry2, WALL_COLOR)

    def _draw_back_wall(self, paddle_x: float):
        """Draw the far wall as a single horizontal line at maximum depth.

        Parameters
        ----------
        paddle_x : float
            Current paddle x-position (camera origin for projection).
        """
        depth = COURT_LENGTH
        left_sx = int(self.project_x(0, depth, paddle_x))
        right_sx = int(self.project_x(COURT_WIDTH, depth, paddle_x))
        sy = int(self.project_y(depth))
        self._draw_line(left_sx, sy, right_sx, sy, WALL_COLOR)

    def _draw_ball(self, game: PongGame):
        """Draw the ball as a filled rectangle that scales with distance.

        The ball's apparent size follows perspective scaling:
        ``screen_size = ball_radius * focal / depth``.  The result is a
        square blit of ``(2 * half + 1, 2 * half + 1)`` pixels centred
        on the projected ball position, clamped to the screen bounds.

        Parameters
        ----------
        game : PongGame
            Current game state (reads ``ball_x``, ``ball_y``,
            ``ball_radius``, and ``paddle_x``).
        """
        depth = max(game.ball_y, 0.5)  # clamp to avoid division by zero
        sx = self.project_x(game.ball_x, depth, game.paddle_x)
        sy = self.project_y(depth)

        # Perspective scaling: apparent size ~ 1 / depth
        ball_screen_size = game.ball_radius * self.focal / depth
        half = max(1, int(ball_screen_size))  # minimum 1 px radius

        cx, cy = int(sx), int(sy)
        # Clamp blit region to pixel buffer bounds
        y_start = max(0, cy - half)
        y_end = min(self.height, cy + half + 1)
        x_start = max(0, cx - half)
        x_end = min(self.width, cx + half + 1)

        if x_start < x_end and y_start < y_end:
            # Fill rectangular region -- shape (y_span, x_span, 3)
            self.pixels[y_start:y_end, x_start:x_end] = BALL_COLOR

    def _draw_line(self, x1: int, y1: int, x2: int, y2: int, color: tuple):
        """Rasterise a line segment using Bresenham's algorithm.

        Pixels that fall outside the screen bounds are silently skipped.

        Parameters
        ----------
        x1, y1 : int
            Start-point pixel coordinates.
        x2, y2 : int
            End-point pixel coordinates.
        color : tuple of int
            RGB colour as ``(r, g, b)`` with values in ``[0, 255]``.
        """
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        sx = 1 if x1 < x2 else -1
        sy = 1 if y1 < y2 else -1
        err = dx - dy

        while True:
            if 0 <= x1 < self.width and 0 <= y1 < self.height:
                self.pixels[y1, x1] = color  # single pixel write
            if x1 == x2 and y1 == y2:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x1 += sx
            if e2 < dx:
                err += dx
                y1 += sy
