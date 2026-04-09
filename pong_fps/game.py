"""Core game state and physics for first-person Pong."""

from dataclasses import dataclass, field
import math
import random

COURT_WIDTH = 200.0
COURT_LENGTH = 300.0
PADDLE_WIDTH = 40.0
PADDLE_SPEED = 4.0
BALL_RADIUS = 5.0
BALL_SPEED = 3.0
STARTING_LIVES = 5

# Actions
NOOP = 0
LEFT = 1
RIGHT = 2


@dataclass
class PongGame:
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
        self._launch_ball()

    def _launch_ball(self):
        """Launch ball from center toward the player."""
        self.ball_x = COURT_WIDTH / 2
        self.ball_y = COURT_LENGTH * 0.6
        angle = random.uniform(-0.4, 0.4)
        self.ball_vx = BALL_SPEED * math.sin(angle)
        self.ball_vy = -BALL_SPEED * math.cos(angle)

    def reset(self):
        """Reset full game state."""
        self.paddle_x = COURT_WIDTH / 2
        self.score = 0
        self.lives = STARTING_LIVES
        self._just_scored = False
        self._just_missed = False
        self._launch_ball()

    def step(self, action: int):
        """Advance one physics tick. Returns (reward, done)."""
        self._just_scored = False
        self._just_missed = False

        # Move paddle
        if action == LEFT:
            self.paddle_x = max(PADDLE_WIDTH / 2, self.paddle_x - PADDLE_SPEED)
        elif action == RIGHT:
            self.paddle_x = min(COURT_WIDTH - PADDLE_WIDTH / 2, self.paddle_x + PADDLE_SPEED)

        # Move ball
        self.ball_x += self.ball_vx
        self.ball_y += self.ball_vy

        # Bounce off side walls
        if self.ball_x - self.ball_radius <= 0:
            self.ball_x = self.ball_radius
            self.ball_vx = abs(self.ball_vx)
        elif self.ball_x + self.ball_radius >= COURT_WIDTH:
            self.ball_x = COURT_WIDTH - self.ball_radius
            self.ball_vx = -abs(self.ball_vx)

        # Bounce off back wall
        if self.ball_y + self.ball_radius >= COURT_LENGTH:
            self.ball_y = COURT_LENGTH - self.ball_radius
            self.ball_vy = -abs(self.ball_vy)

        # Check player side
        reward = 0.0
        done = False
        if self.ball_y - self.ball_radius <= 0:
            # Hit if ball is within paddle width (visually: in middle portion of screen)
            hit = abs(self.ball_x - self.paddle_x) <= PADDLE_WIDTH / 2
            if hit:
                # Reflect ball with angle based on paddle offset
                offset = (self.ball_x - self.paddle_x) / (PADDLE_WIDTH / 2)
                offset = max(-1.0, min(1.0, offset))
                self.ball_y = self.ball_radius
                speed = math.sqrt(self.ball_vx**2 + self.ball_vy**2)
                angle = offset * 0.6  # max ~34 degree deflection
                self.ball_vx = speed * math.sin(angle)
                self.ball_vy = speed * math.cos(angle)
                self.score += 1
                self._just_scored = True
                reward = 1.0
            else:
                # Miss
                self.lives -= 1
                self._just_missed = True
                reward = -1.0
                if self.lives <= 0:
                    done = True
                else:
                    self._launch_ball()

        return reward, done

