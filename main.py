import argparse
import sys

import pygame

from agent import DQNAgent
from game import BOARD_SIZE, Game2048

# Window layout
WINDOW_WIDTH = 1600
WINDOW_HEIGHT = 960
BOARD_X = 20
BOARD_Y = 20
BOARD_PIXELS = 600
BOARD_GAP = 8
CELL_PIXELS = (BOARD_PIXELS - 5 * BOARD_GAP) // BOARD_SIZE
NETWORK_RECT = pygame.Rect(650, 20, 930, 920)
ANIMATION_MS = 180

# Tile colors
COLORS = {
    0: (220, 220, 220),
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
WHITE = (255, 255, 255)
BLACK = (20, 20, 20)
DARK_GRAY = (75, 75, 75)
RED = (190, 45, 45)


def draw_tile(surface, value, x, y, font, small_font, scale=1.0):
    if not value:
        return
    color = COLORS.get(value, (60, 58, 50))
    size = int(CELL_PIXELS * scale)
    rect = pygame.Rect(0, 0, size, size)
    rect.center = (int(x + CELL_PIXELS / 2), int(y + CELL_PIXELS / 2))
    pygame.draw.rect(surface, color, rect, border_radius=max(2, int(8 * scale)))
    text_color = (65, 60, 55) if value <= 4 else WHITE
    label_font = font if value < 10000 else small_font
    text = label_font.render(str(value), True, text_color)
    surface.blit(text, text.get_rect(center=rect.center))


def tile_position(row, col):
    return (
        BOARD_X + BOARD_GAP + col * (CELL_PIXELS + BOARD_GAP),
        BOARD_Y + BOARD_GAP + row * (CELL_PIXELS + BOARD_GAP),
    )


def draw_board(surface, board, font, small_font, animation=None, progress=1.0):
    pygame.draw.rect(surface, (187, 173, 160), (BOARD_X, BOARD_Y, BOARD_PIXELS, BOARD_PIXELS), border_radius=12)
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            x, y = tile_position(row, col)
            pygame.draw.rect(surface, (205, 193, 180), (x, y, CELL_PIXELS, CELL_PIXELS), border_radius=8)

    if animation is not None and progress < 1.0:
        # Move the old tiles smoothly; the resulting board appears when the tween finishes.
        for value, (start_row, start_col), (end_row, end_col) in animation:
            sx, sy = tile_position(start_row, start_col)
            ex, ey = tile_position(end_row, end_col)
            x = sx + (ex - sx) * progress
            y = sy + (ey - sy) * progress
            draw_tile(surface, value, x, y, font, small_font)
    else:
        for row in range(BOARD_SIZE):
            for col in range(BOARD_SIZE):
                if board[row][col]:
                    x, y = tile_position(row, col)
                    draw_tile(surface, board[row][col], x, y, font, small_font)


def point_to_segment_distance(point, start, end):
    px, py = point
    x1, y1 = start
    x2, y2 = end
    dx, dy = x2 - x1, y2 - y1
    length_squared = dx * dx + dy * dy
    if not length_squared:
        return ((px - x1) ** 2 + (py - y1) ** 2) ** 0.5
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / length_squared))
    return ((px - (x1 + t * dx)) ** 2 + (py - (y1 + t * dy)) ** 2) ** 0.5


def draw_network(surface, snapshot, state, mouse_pos, fonts):
    """Draw every neuron and every learned connection; hover a connection for its exact weight."""
    rect = NETWORK_RECT
    pygame.draw.rect(surface, WHITE, rect, border_radius=10)
    pygame.draw.rect(surface, BLACK, rect, width=2, border_radius=10)
    title_font, label_font, tiny_font = fonts
    title = title_font.render("NEURAL NETWORK — веса связей", True, BLACK)
    surface.blit(title, (rect.x + 18, rect.y + 12))
    info = label_font.render(
        "Каждая точка — нейрон; линии — все связи. Наведите мышь на линию, чтобы увидеть точный вес.",
        True,
        DARK_GRAY,
    )
    surface.blit(info, (rect.x + 18, rect.y + 48))

    layer_names = ["ВХОД 16", "СКРЫТЫЙ 1 · 128", "СКРЫТЫЙ 2 · 128", "ВЫХОД 4"]
    x_positions = [rect.x + 70, rect.x + 300, rect.x + 565, rect.x + 835]
    y_top, y_bottom = rect.y + 112, rect.bottom - 72
    layer_sizes = [16, 128, 128, 4]
    positions = []
    for x, count in zip(x_positions, layer_sizes):
        if count == 1:
            ys = [(y_top + y_bottom) / 2]
        else:
            ys = [y_top + i * (y_bottom - y_top) / (count - 1) for i in range(count)]
        positions.append([(x, y) for y in ys])

    best_edge = None
    best_distance = 8.0
    for layer_index, matrix in enumerate(snapshot["weights"]):
        source_nodes = positions[layer_index]
        target_nodes = positions[layer_index + 1]
        max_abs = max(float(abs(matrix).max()), 1e-8)
        for source_index, (sx, sy) in enumerate(source_nodes):
            for target_index, (tx, ty) in enumerate(target_nodes):
                weight = float(matrix[source_index, target_index])
                strength = abs(weight) / max_abs
                color = RED if weight < 0 else (BLACK if strength > 0.35 else (115, 115, 115))
                pygame.draw.line(surface, color, (round(sx), round(sy)), (round(tx), round(ty)), 1)
                if mouse_pos is not None and abs(mouse_pos[0] - (sx + tx) / 2) < 24 and abs(mouse_pos[1] - (sy + ty) / 2) < 24:
                    distance = point_to_segment_distance(mouse_pos, (sx, sy), (tx, ty))
                    if distance < best_distance:
                        best_distance = distance
                        best_edge = (layer_index, source_index, target_index, weight)

    # Draw all neurons over the connections. Fill shade reflects current activation.
    hovered_node = None
    for layer_index, nodes in enumerate(positions):
        name_surface = label_font.render(layer_names[layer_index], True, BLACK)
        surface.blit(name_surface, name_surface.get_rect(center=(x_positions[layer_index], rect.y + 88)))
        activations = snapshot["activations"][layer_index]
        biases = snapshot["biases"]
        for neuron_index, (x, y) in enumerate(nodes):
            activation = float(activations[neuron_index])
            intensity = max(0, min(220, int(abs(activation) * 28)))
            fill = (255 - intensity, 255 - intensity, 255 - intensity)
            pygame.draw.circle(surface, fill, (round(x), round(y)), 4)
            pygame.draw.circle(surface, BLACK, (round(x), round(y)), 4, 1)
            if mouse_pos is not None and (mouse_pos[0] - x) ** 2 + (mouse_pos[1] - y) ** 2 <= 9 ** 2:
                hovered_node = (layer_index, neuron_index, activation)

    # Keep text crisp and readable on white, even where connections are dense.
    if hovered_node is not None:
        layer_index, neuron_index, activation = hovered_node
        bias = float(snapshot["biases"][layer_index][neuron_index]) if layer_index < len(snapshot["biases"]) else 0.0
        text = f"Нейрон {layer_index}:{neuron_index} | activation={activation:.4f} | bias={bias:.4f}"
    elif best_edge is not None:
        layer_index, source_index, target_index, weight = best_edge
        text = f"Связь {layer_index}:{source_index} → {layer_index + 1}:{target_index} | weight={weight:+.6f}"
    else:
        text = "Слои: вход (клетки доски) → 128 → 128 → выход (← → ↑ ↓). Цвет заливки узла — активация."
    pygame.draw.rect(surface, WHITE, (rect.x + 12, rect.bottom - 48, rect.width - 24, 34))
    pygame.draw.rect(surface, BLACK, (rect.x + 12, rect.bottom - 48, rect.width - 24, 34), width=1)
    surface.blit(tiny_font.render(text, True, BLACK), (rect.x + 20, rect.bottom - 42))

    # Input values and output Q-values make the first and last layers interpretable.
    input_text = "Вход: " + "  ".join(f"{i}:{value}" for i, value in enumerate(state))
    surface.blit(tiny_font.render(input_text[:110], True, DARK_GRAY), (rect.x + 18, rect.bottom - 66))
    output_values = snapshot["activations"][-1]
    output_text = "Выход Q: " + "   ".join(
        f"{name}={float(value):.2f}" for name, value in zip(("←", "→", "↑", "↓"), output_values)
    )
    surface.blit(tiny_font.render(output_text, True, BLACK), (rect.x + 550, rect.bottom - 66))


def draw_status(surface, game, agent, ai_enabled, fonts):
    area = pygame.Rect(BOARD_X, BOARD_Y + BOARD_PIXELS + 18, BOARD_PIXELS, WINDOW_HEIGHT - BOARD_PIXELS - BOARD_Y - 38)
    pygame.draw.rect(surface, WHITE, area, border_radius=10)
    pygame.draw.rect(surface, BLACK, area, width=2, border_radius=10)
    title_font, label_font = fonts
    lines = [
        "2048 AI — обучение в реальном времени",
        f"Счёт: {game.score}    Лучшая плитка: {game.best_tile}",
        f"Эпизод: {agent.episode}    Epsilon: {agent.epsilon:.3f}    Шаги обучения: {agent.train_steps}",
        f"ИИ: {'ВКЛ' if ai_enabled else 'ВЫКЛ'} (A — переключить)    R — новая игра    S — сохранить",
        "Плитки плавно перемещаются; скорость ходов задаётся параметром --fps.",
    ]
    for index, line in enumerate(lines):
        font = title_font if index == 0 else label_font
        surface.blit(font.render(line, True, BLACK), (area.x + 18, area.y + 18 + index * 42))


def main():
    parser = argparse.ArgumentParser(description="Run the 2048 AI game.")
    parser.add_argument("--fps", type=int, default=30, help="Game moves per second (default: 30).")
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("--fps must be a positive integer")

    pygame.init()
    pygame.display.set_caption("2048 AI — game and neural network")
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    clock = pygame.time.Clock()
    tile_font = pygame.font.Font(None, 52)
    tile_small_font = pygame.font.Font(None, 38)
    title_font = pygame.font.Font(None, 30)
    label_font = pygame.font.Font(None, 21)
    tiny_font = pygame.font.Font(None, 18)

    game = Game2048(seed=42)
    agent = DQNAgent(game.state_size, 4, seed=42)
    ai_enabled = True
    running = True
    episode_reward = 0.0
    next_move_at = 0
    animation_started = -ANIMATION_MS
    cached_snapshot = None
    snapshot_frame = 0
    move_interval = 1000.0 / args.fps

    while running:
        now = pygame.time.get_ticks()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    game.reset()
                    episode_reward = 0.0
                    animation_started = -ANIMATION_MS
                    next_move_at = now
                elif event.key == pygame.K_a:
                    ai_enabled = not ai_enabled
                    next_move_at = now
                elif event.key == pygame.K_s:
                    agent.save()

        animation_finished = now >= animation_started + ANIMATION_MS
        if ai_enabled and now >= next_move_at and animation_finished:
            action = agent.act(game.state())
            old_score = game.score
            moved = game.move(action)
            new_state = game.state()
            reward = (game.score - old_score) / 32.0
            reward += 0.05 if moved else -0.2
            agent.remember(game.state_before_move, new_state, action, reward, game.done)
            episode_reward += reward

            if game.done:
                agent.finish_episode(episode_reward)
                game.reset()
                episode_reward = 0.0
                animation_started = -ANIMATION_MS
            elif moved:
                animation_started = now
                agent.train()
            next_move_at = now + move_interval

        progress = max(0.0, min(1.0, (now - animation_started) / ANIMATION_MS))
        mouse_pos = pygame.mouse.get_pos()
        if cached_snapshot is None or snapshot_frame >= 4:
            cached_snapshot = agent.network.visualization_snapshot(game.state())
            snapshot_frame = 0
        snapshot_frame += 1

        screen.fill((242, 242, 242))
        draw_board(
            screen,
            game.board,
            tile_font,
            tile_small_font,
            game.last_animations if progress < 1.0 else None,
            progress,
        )
        draw_status(screen, game, agent, ai_enabled, (title_font, label_font))
        draw_network(
            screen,
            cached_snapshot,
            game.state(),
            mouse_pos,
            (title_font, label_font, tiny_font),
        )
        pygame.display.flip()
        # Keep animation/rendering smooth even when game moves are deliberately slow.
        clock.tick(max(30, min(args.fps, 60)))

    agent.save()
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
