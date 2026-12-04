"""Pygame front end for Kropki (Dots).

Humans click intersections. Agent files are loaded with --agent1 / --agent2
and must define choose_move(state). See AGENTS.md.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import pygame

from dots import DotsGame


HERE = Path(__file__).resolve().parent


PLAYER_COLOR = {
    1: (46, 116, 214),
    2: (196, 54, 48),
    3: (36, 140, 92),
    4: (126, 84, 184),
}
BG = (244, 236, 214)
LINE = (196, 176, 140)
INK = (48, 40, 32)
MUTED = (110, 96, 78)
PANEL = (255, 250, 240)


def load_agent(path: str):
    file_path = Path(path).expanduser().resolve()
    if not file_path.is_file():
        raise SystemExit(f"Agent file not found: {file_path}")
    spec = importlib.util.spec_from_file_location(f"agent_{file_path.stem}", file_path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Could not load agent: {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "choose_move", None)):
        raise SystemExit(f"{file_path} must define choose_move(state)")
    return module


def menu():
    """Start menu: pick the game mode. Returns 1, 2, 3 or None (quit)."""
    pygame.init()
    pygame.display.set_caption("Dots")
    width, height = 560, 400
    screen = pygame.display.set_mode((width, height))
    font = pygame.font.SysFont("sans", 30)
    small = pygame.font.SysFont("sans", 18)

    options = [
        ("1. Bots learning", "agent A vs agent B"),
        ("2. Player vs A bot", "you vs agent A"),
        ("3. Player vs B bot", "you vs agent B"),
    ]
    button_w, button_h, gap = 400, 56, 18
    start_y = 130
    buttons = []
    for i in range(len(options)):
        rect = pygame.Rect(0, 0, button_w, button_h)
        rect.center = (width // 2, start_y + i * (button_h + gap))
        buttons.append(rect)

    clock = pygame.time.Clock()
    choice = None
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key in (pygame.K_1, pygame.K_KP1):
                    choice, running = 1, False
                elif event.key in (pygame.K_2, pygame.K_KP2):
                    choice, running = 2, False
                elif event.key in (pygame.K_3, pygame.K_KP3):
                    choice, running = 3, False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for i, rect in enumerate(buttons):
                    if rect.collidepoint(event.pos):
                        choice, running = i + 1, False
                        break

        screen.fill(BG)
        title = font.render("Dots", True, INK)
        screen.blit(title, title.get_rect(center=(width // 2, 48)))
        subtitle = small.render("choose a mode", True, MUTED)
        screen.blit(subtitle, subtitle.get_rect(center=(width // 2, 88)))

        mouse = pygame.mouse.get_pos()
        for i, rect in enumerate(buttons):
            hovered = rect.collidepoint(mouse)
            fill = PANEL if hovered else (235, 226, 202)
            pygame.draw.rect(screen, fill, rect, border_radius=12)
            pygame.draw.rect(screen, LINE, rect, 2, border_radius=12)
            screen.blit(font.render(options[i][0], True, INK), (rect.x + 20, rect.y + 8))
            screen.blit(small.render(options[i][1], True, MUTED), (rect.x + 20, rect.y + 32))

        screen.blit(small.render("Esc to quit", True, MUTED), (24, height - 28))
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    return choice


def nearest_intersection(game: DotsGame, mouse, origin, gap):
    mx, my = mouse
    ox, oy = origin
    col = round((mx - ox) / gap)
    row = round((my - oy) / gap)
    if not game._in_bounds(row, col):
        return None
    x = ox + col * gap
    y = oy + row * gap
    if (mx - x) ** 2 + (my - y) ** 2 > (gap * 0.42) ** 2:
        return None
    return row, col


def draw_game(screen, font, small, game, origin, gap, hover, status, names):
    screen.fill(BG)
    width, height = screen.get_size()
    ox, oy = origin

    screen.blit(font.render("Dots", True, INK), (24, 18))
    for player in range(1, game.players + 1):
        color = PLAYER_COLOR[player]
        label = small.render(f"{names[player]}  {game.scores()[player]}", True, color)
        screen.blit(label, (150 + (player - 1) * 170, 26))

    for row in range(game.rows):
        y = oy + row * gap
        pygame.draw.line(screen, LINE, (ox, y), (ox + (game.cols - 1) * gap, y), 1)
    for col in range(game.cols):
        x = ox + col * gap
        pygame.draw.line(screen, LINE, (x, oy), (x, oy + (game.rows - 1) * gap), 1)

    for base in game.bases:
        color = PLAYER_COLOR[base["player"]]
        fill = (*color, 48)
        patch = pygame.Surface((gap, gap), pygame.SRCALPHA)
        patch.fill(fill)
        for row, col in base["cells"]:
            screen.blit(patch, (ox + col * gap - gap // 2, oy + row * gap - gap // 2))
        for (r1, c1), (r2, c2) in base["edges"]:
            pygame.draw.line(
                screen,
                color,
                (ox + c1 * gap, oy + r1 * gap),
                (ox + c2 * gap, oy + r2 * gap),
                3,
            )

    if hover is not None and not game.game_over:
        row, col = hover
        legal = (row, col) in game.legal_moves()
        color = PLAYER_COLOR[game.current_player] if legal else (160, 80, 70)
        center = (ox + col * gap, oy + row * gap)
        pygame.draw.circle(screen, color, center, 7, 2)

    for row in range(game.rows):
        for col in range(game.cols):
            owner = game.grid[row][col]
            if not owner:
                continue
            center = (ox + col * gap, oy + row * gap)
            pygame.draw.circle(screen, PLAYER_COLOR[owner], center, 6)
            if any((row, col) in game.captured[p] for p in game.captured):
                pygame.draw.circle(screen, INK, center, 9, 1)

    if game.last_move and not game.game_over:
        row, col = game.last_move
        pygame.draw.circle(screen, INK, (ox + col * gap, oy + row * gap), 10, 1)

    screen.blit(small.render(status, True, MUTED), (24, height - 36))

    if game.game_over:
        overlay = pygame.Surface((width, height), pygame.SRCALPHA)
        overlay.fill((244, 236, 214, 170))
        screen.blit(overlay, (0, 0))
        if game.resigned:
            headline = f"{names[game.resigned]} resigns"
            if game.winner != "draw":
                headline += f" — {names[game.winner]} wins"
        elif game.winner == "draw":
            headline = "Draw"
        else:
            headline = f"{names[game.winner]} wins"
        head = font.render(headline, True, INK)
        sub = small.render("R to restart    Esc to quit", True, MUTED)
        panel = pygame.Rect(0, 0, 420, 110)
        panel.center = (width // 2, height // 2)
        pygame.draw.rect(screen, PANEL, panel, border_radius=12)
        screen.blit(head, head.get_rect(center=(panel.centerx, panel.centery - 16)))
        screen.blit(sub, sub.get_rect(center=(panel.centerx, panel.centery + 18)))


def status_line(game, names, note):
    if note:
        return note
    if game.game_over:
        return "Game over. R restarts."
    who = names[game.current_player]
    hint = "click an empty intersection" if "(you)" in who else "is placing"
    return f"{who} — {hint}    S surrender    E end and count"


def play(cols, rows, players, agents, delay_ms):
    pygame.init()
    pygame.display.set_caption("Dots")
    gap = 36 if max(cols, rows) > 14 else 42
    margin_x, margin_top, margin_bottom = 36, 72, 52
    width = margin_x * 2 + (cols - 1) * gap
    height = margin_top + margin_bottom + (rows - 1) * gap
    screen = pygame.display.set_mode((max(width, 640), height))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("sans", 28)
    small = pygame.font.SysFont("sans", 18)
    origin = (margin_x, margin_top)

    names = {}
    for player in range(1, players + 1):
        module = agents[player]
        if module is None:
            names[player] = f"Player {player} (you)"
        else:
            names[player] = str(getattr(module, "NAME", None) or f"Player {player}")

    game = DotsGame(cols, rows, players)
    note = ""
    note_until = 0
    finished = False
    agent_ready_at = pygame.time.get_ticks() + delay_ms
    bots_only = all(agents[p] is not None for p in range(1, players + 1))

    draw_game(screen, font, small, game, origin, gap, None, status_line(game, names, note), names)
    pygame.display.flip()
    pygame.event.pump()

    running = True
    while running:
        now = pygame.time.get_ticks()
        if note and now > note_until:
            note = ""

        hover = None
        human = agents[game.current_player] is None
        if human and not game.game_over:
            hover = nearest_intersection(game, pygame.mouse.get_pos(), origin, gap)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    game.reset()
                    note = ""
                    finished = False
                    agent_ready_at = now + delay_ms
                elif event.key == pygame.K_s and not game.game_over:
                    game.resign()
                elif event.key == pygame.K_e and not game.game_over:
                    game.finish()
            elif (
                event.type == pygame.MOUSEBUTTONDOWN
                and event.button == 1
                and hover is not None
                and human
                and not game.game_over
            ):
                result = game.make_move(hover)
                note, note_until = _note_from_result(result, names, now)
                agent_ready_at = now + delay_ms

        agent = None if game.game_over else agents.get(game.current_player)
        if agent is not None and now >= agent_ready_at:
            try:
                choice = agent.choose_move(game.state())
            except Exception as exc:
                game.skip_turn()
                note = f"Agent error: {exc}. Turn passed."
                note_until = now + 2400
            else:
                result = game.make_move(choice)
                if not result["ok"]:
                    game.skip_turn()
                    note = f"Illegal move: {result['error']}. Turn passed."
                    note_until = now + 1600
                else:
                    note, note_until = _note_from_result(result, names, now)
            agent_ready_at = now + delay_ms

        if game.game_over and not finished:
            for player in range(1, players + 1):
                module = agents.get(player)
                if module is not None and callable(getattr(module, "finish", None)):
                    module.finish(game.state())
            finished = True

        just_finished = bots_only and game.game_over

        draw_game(
            screen,
            font,
            small,
            game,
            origin,
            gap,
            hover,
            status_line(game, names, note),
            names,
        )
        pygame.display.flip()
        if just_finished:
            game.reset()
            note = ""
            finished = False
            agent_ready_at = pygame.time.get_ticks() + delay_ms
        clock.tick(60)

    pygame.quit()


def _note_from_result(result, names, now):
    if not result["ok"]:
        return f"Illegal: {result['error']}", now + 1600
    if result["captured"]:
        who = names[result["player"]]
        n = len(result["captured"])
        word = "dot" if n == 1 else "dots"
        return f"{who} closed a base and surrounded {n} {word}", now + 1600
    return "", 0


def launch_menu(cols, rows, delay, train_cb=None):
    """Show the start menu and run the chosen mode.

    Option 1 calls ``train_cb`` (defaults to the A-vs-B training loop);
    options 2 and 3 open a human-vs-bot game window.
    """
    choice = menu()
    if choice is None:
        return

    if choice == 1:
        if train_cb is None:
            import train
            train_cb = lambda: train.main(["--cols", str(cols), "--rows", str(rows)])
        train_cb()
        return
    if choice == 2:
        agents = {1: None, 2: load_agent(str(HERE / "agent1.py"))}
    elif choice == 3:
        agents = {1: None, 2: load_agent(str(HERE / "agent2.py"))}
    else:
        return
    play(cols, rows, 2, agents, delay)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Kropki (Dots)")
    parser.add_argument("--cols", type=int, default=16, help="intersections across (default 16)")
    parser.add_argument("--rows", type=int, default=12, help="intersections down (default 12)")
    parser.add_argument("--players", type=int, default=2, choices=(2, 3, 4))
    parser.add_argument("--agent1", default=None, help="Python file with choose_move(state)")
    parser.add_argument("--agent2", default=None)
    parser.add_argument("--agent3", default=None)
    parser.add_argument("--agent4", default=None)
    parser.add_argument("--delay", type=int, default=280, help="ms between agent moves")
    args = parser.parse_args(argv)

    paths = {1: args.agent1, 2: args.agent2, 3: args.agent3, 4: args.agent4}

    if any(paths.values()):
        agents = {
            player: load_agent(paths[player]) if paths[player] else None
            for player in range(1, args.players + 1)
        }
        play(args.cols, args.rows, args.players, agents, max(0, args.delay))
        return

    launch_menu(args.cols, args.rows, max(0, args.delay))


if __name__ == "__main__":
    main()
