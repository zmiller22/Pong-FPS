"""Human-playable first-person Pong with pygame."""

import sys
import pygame
import numpy as np
from .env import PongFPSEnv
from .game import NOOP, LEFT, RIGHT

SCALE = 2  # upscale pixels for visibility
FPS = 60


def main():
    env = PongFPSEnv(screen_width=320, screen_height=240)
    obs = env.reset()

    pygame.init()
    screen_w = env.screen_width * SCALE
    screen_h = env.screen_height * SCALE
    screen = pygame.display.set_mode((screen_w, screen_h))
    pygame.display.set_caption("Pong FPS")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("monospace", 20)

    running = True
    game_over = False

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
            if game_over and event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                obs = env.reset()
                game_over = False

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

        # Render pixel grid to pygame surface
        pixels = obs["pixels"]
        # pixels is (H, W, 3) uint8 — transpose for pygame surfarray (W, H, 3)
        surf = pygame.surfarray.make_surface(pixels.transpose(1, 0, 2))
        surf = pygame.transform.scale(surf, (screen_w, screen_h))
        screen.blit(surf, (0, 0))

        # HUD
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
