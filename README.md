# Pong FPS

A first-person Pong game where you look out from the paddle's perspective down the court. The ball appears as a pixel box that grows as it approaches and shrinks as it recedes. Side walls converge toward a vanishing point, creating a corridor-like view.

Includes a gym-style API for training AI agents.

## Installation

Requires Python 3.10+ via [pyenv](https://github.com/pyenv/pyenv).

```bash
# Create and activate virtualenv
pyenv virtualenv 3.14.2 pong-fps
pyenv local pong-fps

# Install
pip install -e .
```

## Play

```bash
python -m pong_fps
```

| Key | Action |
|-----|--------|
| Left arrow | Move paddle left |
| Right arrow | Move paddle right |
| R | Restart (after game over) |
| Escape | Quit |

## How It Works

The game world is a 2D court (200 x 300 units). The player's paddle sits at one end, and the opposite end is a wall. The ball bounces off all four walls. When the ball reaches the player's side, it's a **hit** if the ball is within the paddle width — otherwise you lose a life.

The renderer projects this top-down court into a first-person perspective:
- **Walls** converge toward a vanishing point (90-degree FOV)
- **Ball size** scales inversely with depth — large when close, small when far
- **Floor grid lines** provide depth cues
- Moving the paddle shifts your viewpoint left/right

## AI Training API

```python
from pong_fps.env import PongFPSEnv

env = PongFPSEnv(screen_width=320, screen_height=240)
obs = env.reset()

# Game loop
while True:
    action = 0  # 0=NOOP, 1=LEFT, 2=RIGHT
    obs, reward, done, info = env.step(action)
    if done:
        break
```

### Observation dict

| Key | Type | Description |
|-----|------|-------------|
| `pixels` | `np.ndarray (H, W, 3)` | RGB pixel grid |
| `ball_pos` | `(float, float)` | Ball position relative to paddle `(dx, depth)` |
| `ball_pos_normalized` | `(float, float)` | Normalized to court dimensions |
| `paddle_x` | `float` | Paddle position normalized `[0, 1]` |
| `ball_velocity` | `(float, float)` | Ball velocity `(vx, vy)` |
| `score` | `int` | Successful returns |
| `lives` | `int` | Remaining lives |

### Rewards

| Event | Reward |
|-------|--------|
| Hit (ball returned) | +1 |
| Miss (ball gets past) | -1 |
| Otherwise | 0 |

Episode ends when lives reach 0.

## Project Structure

```
pong_fps/
├── game.py       # Game state and physics (no rendering dependencies)
├── renderer.py   # First-person perspective projection to pixel grid
├── env.py        # Gym-like step/reset/observe API
├── play.py       # Human-playable pygame entry point
└── __main__.py   # python -m pong_fps entry point
```
