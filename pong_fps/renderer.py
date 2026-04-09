"""First-person perspective renderer for Pong."""

import math
import numpy as np
from .game import PongGame, COURT_WIDTH, COURT_LENGTH, BALL_RADIUS

FOV = math.pi / 2  # 90-degree horizontal field of view

# Colors (RGB)
BG_COLOR = (0, 0, 0)
WALL_COLOR = (255, 255, 255)
BALL_COLOR = (255, 255, 255)
FLOOR_COLOR = (40, 40, 40)


class Renderer:
    def __init__(self, width: int = 320, height: int = 240):
        self.width = width
        self.height = height
        self.focal = self.compute_focal_length(width)
        self.pixels = np.zeros((height, width, 3), dtype=np.uint8)

    @staticmethod
    def compute_focal_length(screen_width: int) -> float:
        return screen_width / (2 * math.tan(FOV / 2))

    def project_x(self, world_x: float, depth: float, paddle_x: float) -> float:
        """Project a world x-coordinate onto screen x given depth from paddle."""
        dx = world_x - paddle_x
        depth = max(depth, 0.5)
        return self.width / 2 + dx * self.focal / depth

    def project_y(self, depth: float) -> float:
        """Map depth (0=near, COURT_LENGTH=far) to screen y (bottom=near, top=far)."""
        t = depth / COURT_LENGTH
        return self.height * (1.0 - t)

    def render(self, game: PongGame) -> np.ndarray:
        """Render the current game state to a pixel grid."""
        self.pixels[:] = BG_COLOR

        self._draw_floor(game.paddle_x)
        self._draw_walls(game.paddle_x)
        self._draw_back_wall(game.paddle_x)
        self._draw_ball(game)

        return self.pixels

    def _draw_floor(self, paddle_x: float):
        """Draw depth lines on the floor for spatial reference."""
        num_lines = 15
        for i in range(1, num_lines + 1):
            depth = (i / num_lines) * COURT_LENGTH
            sy = int(self.project_y(depth))
            if 0 <= sy < self.height:
                # Draw horizontal floor line spanning between walls
                left_sx = int(self.project_x(0, depth, paddle_x))
                right_sx = int(self.project_x(COURT_WIDTH, depth, paddle_x))
                left_sx = max(0, min(self.width - 1, left_sx))
                right_sx = max(0, min(self.width - 1, right_sx))
                if left_sx < right_sx:
                    shade = max(20, 60 - int(40 * i / num_lines))
                    self.pixels[sy, left_sx:right_sx + 1] = (shade, shade, shade)

    def _draw_walls(self, paddle_x: float):
        """Draw converging side walls."""
        num_segments = 100
        for i in range(num_segments):
            d1 = (i / num_segments) * COURT_LENGTH
            d2 = ((i + 1) / num_segments) * COURT_LENGTH

            # Left wall
            lx1 = int(self.project_x(0, max(d1, 0.5), paddle_x))
            ly1 = int(self.project_y(d1))
            lx2 = int(self.project_x(0, max(d2, 0.5), paddle_x))
            ly2 = int(self.project_y(d2))
            self._draw_line(lx1, ly1, lx2, ly2, WALL_COLOR)

            # Right wall
            rx1 = int(self.project_x(COURT_WIDTH, max(d1, 0.5), paddle_x))
            ry1 = int(self.project_y(d1))
            rx2 = int(self.project_x(COURT_WIDTH, max(d2, 0.5), paddle_x))
            ry2 = int(self.project_y(d2))
            self._draw_line(rx1, ry1, rx2, ry2, WALL_COLOR)

    def _draw_back_wall(self, paddle_x: float):
        """Draw the far wall as a horizontal line."""
        depth = COURT_LENGTH
        left_sx = int(self.project_x(0, depth, paddle_x))
        right_sx = int(self.project_x(COURT_WIDTH, depth, paddle_x))
        sy = int(self.project_y(depth))
        self._draw_line(left_sx, sy, right_sx, sy, WALL_COLOR)

    def _draw_ball(self, game: PongGame):
        """Draw the ball as a filled rectangle that scales with distance."""
        depth = max(game.ball_y, 0.5)
        sx = self.project_x(game.ball_x, depth, game.paddle_x)
        sy = self.project_y(depth)

        # Ball screen size scales inversely with depth
        ball_screen_size = game.ball_radius * self.focal / depth
        half = max(1, int(ball_screen_size))

        cx, cy = int(sx), int(sy)
        y_start = max(0, cy - half)
        y_end = min(self.height, cy + half + 1)
        x_start = max(0, cx - half)
        x_end = min(self.width, cx + half + 1)

        if x_start < x_end and y_start < y_end:
            self.pixels[y_start:y_end, x_start:x_end] = BALL_COLOR

    def _draw_line(self, x1: int, y1: int, x2: int, y2: int, color: tuple):
        """Bresenham's line algorithm onto the pixel grid."""
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        sx = 1 if x1 < x2 else -1
        sy = 1 if y1 < y2 else -1
        err = dx - dy

        while True:
            if 0 <= x1 < self.width and 0 <= y1 < self.height:
                self.pixels[y1, x1] = color
            if x1 == x2 and y1 == y2:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x1 += sx
            if e2 < dx:
                err += dx
                y1 += sy
