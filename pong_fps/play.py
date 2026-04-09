"""Human-playable first-person Pong using *pygame-ce*.

This module provides a ``main()`` function that opens a window, reads
keyboard input, steps the :class:`~pong_fps.env.PongFPSEnv` environment,
and blits the rendered pixel buffer to the screen at 60 FPS.

Controls
--------
- **Left / Right arrow** -- move paddle.
- **R** -- restart after game over.
- **Escape** or close window -- quit.

The internal render resolution is ``320 x 240`` pixels; it is upscaled
by ``SCALE`` (default 2x) to ``640 x 480`` for the display window.
"""

import sys
import pygame
import numpy as np
from .env import PongFPSEnv
from .game import NOOP, LEFT, RIGHT

SCALE: int = 2
"""Integer upscale factor applied to the rendered pixel buffer."""

FPS: int = 60
"""Target frames per second for the game loop."""


def main():
    """Launch the interactive first-person Pong window.

    Creates a :class:`~pong_fps.env.PongFPSEnv`, opens a *pygame-ce*
    display, and runs the event / step / render loop until the player
    quits.  This function does **not** return until the window is
    closed; it calls ``sys.exit()`` on completion.
    """
    env = PongFPSEnv(screen_width=320, screen_height=240)
    obs = env.reset()

    pygame.init()
    screen_w = env.screen_width * SCALE   # display width  (pixels)
    screen_h = env.screen_height * SCALE  # display height (pixels)
    screen = pygame.display.set_mode((screen_w, screen_h))
    pygame.display.set_caption("Pong FPS")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("monospace", 20)

    running = True
    game_over = False

    while running:
        # --- Event handling ---
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
            if game_over and event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                obs = env.reset()
                game_over = False

        # --- Step the environment (unless game is over) ---
        if not game_over:
            keys = pygame.key.get_pressed()
            action = NOOP
            if keys[pygame.K_LEFT]:
                action = LEFT
            elif keys[pygame.K_RIGHT]:
                action = RIGHT

            obs, reward, done, info = env.step(action)
            if done:
                game_over = True

        # --- Blit pixel buffer to the display ---
        pixels = obs["pixels"]  # (height, width, 3) uint8
        # pygame surfarray expects (width, height, 3), so transpose axes 0 and 1
        surf = pygame.surfarray.make_surface(pixels.transpose(1, 0, 2))  # (width, height, 3)
        surf = pygame.transform.scale(surf, (screen_w, screen_h))
        screen.blit(surf, (0, 0))

        # --- HUD overlay ---
        score_text = font.render(f"Score: {obs['score']}  Lives: {obs['lives']}", True, (255, 255, 0))
        screen.blit(score_text, (10, 10))

        if game_over:
            go_text = font.render(f"GAME OVER — Score: {obs['score']}  [R] Restart  [ESC] Quit", True, (255, 80, 80))
            screen.blit(go_text, (screen_w // 2 - go_text.get_width() // 2, screen_h // 2))

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
