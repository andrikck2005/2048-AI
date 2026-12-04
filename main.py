import argparse
import pygame
import sys

from game import BOARD_SIZE, TARGET_TILE, Game2048
from agent import DQNAgent


# Layout
WINDOW_WIDTH = 1160
WINDOW_HEIGHT = 720
BOARD_PIXELS = 640
BOARD_GAP = 8
CELL_PIXELS = (BOARD_PIXELS - 5 * BOARD_GAP) // BOARD_SIZE

# Colors
COLORS = {
    0: (205, 193, 180),
    2: (238, 228, 218),
    4: (237, 224, 200),
    8: (242, 177, 121),
    16: (245, 149, 99),
    32: (246, 124, 95),
    64: (246, 94, 59),
    128: (237, 207, 114),
    256: (237, 204, 97),
    512: (237, 200, 80),
    1024: (237, 197, 63),
    2048: (237, 194, 46),
}
BACKGROUND = (250, 248, 239)
PANEL = (187, 173, 160)
TEXT_DARK = (119, 110, 101)
TEXT_LIGHT = (249, 246, 242)


def draw_tile(surface, value, x, y, font, small_font):
    color = COLORS.get(value, (60, 58, 50))
    pygame.draw.rect(surface, color, (x, y, CELL_PIXELS, CELL_PIXELS), border_radius=8)
    if value:
        text_color = TEXT_DARK if value <= 4 else TEXT_LIGHT
        label_font = font if value < 10000 else small_font
        text = label_font.render(str(value), True, text_color)
        rect = text.get_rect(center=(x + CELL_PIXELS // 2, y + CELL_PIXELS // 2))
        surface.blit(text, rect)


def draw_board(surface, board, font, small_font):
    pygame.draw.rect(surface, PANEL, (20, 20, BOARD_PIXELS, BOARD_PIXELS), border_radius=12)
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            x = 20 + BOARD_GAP + col * (CELL_PIXELS + BOARD_GAP)
            y = 20 + BOARD_GAP + row * (CELL_PIXELS + BOARD_GAP)
            draw_tile(surface, board[row][col], x, y, font, small_font)


def draw_text_panel(surface, game, agent, font, small_font):
    x, y = 680, 20
    panel_width = WINDOW_WIDTH - x - 20
    pygame.draw.rect(surface, PANEL, (x, y, panel_width, 180), border_radius=12)

    title = font.render("2048 AI", True, TEXT_LIGHT)
    surface.blit(title, (x + 20, y + 15))
    lines = [
        f"Score: {game.score}",
        f"Best tile: {game.best_tile}",
        f"Episode: {agent.episode}",
        f"Epsilon: {agent.epsilon:.3f}",
        f"Train steps: {agent.train_steps}",
    ]
    for i, line in enumerate(lines):
        text = small_font.render(line, True, TEXT_LIGHT)
        surface.blit(text, (x + 20, y + 62 + i * 20))


def draw_network(surface, agent):
    weights = agent.network.get_positive_weight_snapshot()
    if not weights:
        return

    x0, y0 = 680, 220
    width = WINDOW_WIDTH - x0 - 20
    height = WINDOW_HEIGHT - y0 - 20
    pygame.draw.rect(surface, (230, 223, 214), (x0, y0, width, height), border_radius=12)

    # Draw a compact representation of the network's input-to-hidden weights.
    input_values, hidden_values = weights
    inset = 18
    panel_y = y0 + inset
    row_h = (height - 2 * inset) // 3

    def draw_layer(values, top, title, cols=16):
        title_surface = pygame.font.Font(None, 22).render(title, True, TEXT_DARK)
        surface.blit(title_surface, (x0 + 12, top))
        grid_y = top + 24
        for i, value in enumerate(values[:cols]):
            col = i % 8
            row = i // 8
            cx = x0 + 24 + col * ((width - 48) // 8)
            cy = grid_y + row * 24
            intensity = max(20, min(245, int(value * 245)))
            color = (245 - intensity // 3, 100 + intensity // 3, 50)
            pygame.draw.circle(surface, color, (cx, cy), 7)

    draw_layer(input_values, panel_y, "Input weights")
    draw_layer(hidden_values, panel_y + row_h, "Hidden weights")

    replay = agent.replay_buffer
    label = pygame.font.Font(None, 22).render(
        f"Replay buffer: {len(replay)} / {replay.capacity}", True, TEXT_DARK
    )
    surface.blit(label, (x0 + 12, y0 + height - 38))


def main():
    parser = argparse.ArgumentParser(description="Run the 2048 AI game.")
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Maximum game updates per second (default: 30).",
    )
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("--fps must be a positive integer")

    pygame.init()
    pygame.display.set_caption("2048 AI")
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    clock = pygame.time.Clock()

    font = pygame.font.Font(None, 58)
    small_font = pygame.font.Font(None, 32)
    panel_font = pygame.font.Font(None, 24)

    game = Game2048(seed=42)
    agent = DQNAgent(game.state_size, 4, seed=42)
    ai_enabled = True

    running = True
    episode_reward = 0.0

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    game.reset()
                    episode_reward = 0.0
                elif event.key == pygame.K_a:
                    ai_enabled = not ai_enabled
                elif event.key == pygame.K_s:
                    agent.save()

        if ai_enabled:
            action = agent.act(game.state())
            old_score = game.score
            moved = game.move(action)
            new_state = game.state()
            reward = (game.score - old_score) / 32.0
            if moved:
                reward += 0.05
            else:
                reward -= 0.2

            agent.remember(game.state_before_move, new_state, action, reward, game.done)
            episode_reward += reward

            if game.done:
                agent.finish_episode(episode_reward)
                game.reset()
                episode_reward = 0.0
            else:
                agent.train()
        else:
            moved = False

        screen.fill(BACKGROUND)
        draw_board(screen, game.board, font, small_font)
        draw_text_panel(screen, game, agent, font, panel_font)
        draw_network(screen, agent)

        ai_label = "AI: ON (A to toggle)" if ai_enabled else "AI: OFF (A to toggle)"
        label = panel_font.render(ai_label, True, TEXT_DARK)
        screen.blit(label, (680, 685))

        pygame.display.flip()
        clock.tick(args.fps)

    agent.save()
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
