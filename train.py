"""Trening agentow A i B z podgladem planszy.

Przy HOW_FAST > 10 okno rysuje dopiero koncowy wynik treningu.

    python train.py --games 300                 # HOW_FAST z plikow agentow
    python train.py --games 500 --how-fast 1000 # szybki trening
    python train.py --agent2 random_agent.py    # test przeciw losowemu graczowi
    python train.py --no-window --how-fast 1000 # zupelnie bez okna
"""
import argparse
import csv
import importlib.util
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from dots import DotsGame

def load(path):
    path = os.path.abspath(path)
    spec = importlib.util.spec_from_file_location("agent_" + os.path.splitext(os.path.basename(path))[0], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "choose_move", None)):
        raise SystemExit("%s musi miec choose_move(state)" % path)
    return module


def train_loop(args):
    if args.seed is not None:
        random.seed(args.seed)

    if args.fresh:
        for f in ("agent1_weights.json", "agent2_weights.json", "learner_a_weights.json"):
            path = os.path.join(HERE, f)
            if os.path.exists(path):
                os.remove(path)
                print("usunieto stary plik nauki: %s" % f)

    agents = [load(args.agent1), load(args.agent2)]
    labels = [getattr(m, "NAME", "agent%d" % (i + 1)) for i, m in enumerate(agents)]
    if args.how_fast is not None:
        for m in agents:
            m.HOW_FAST = args.how_fast
    fast_display = max(float(getattr(m, "HOW_FAST", 1)) for m in agents) > 10
    show = not args.no_window

    if show:
        import pygame
        from game import draw_game
        pygame.init()
        pygame.display.set_caption("Dots - trening")
        gap = 36 if max(args.cols, args.rows) > 14 else 42
        mx, mt, mb = 36, 72, 52
        width = mx * 2 + (args.cols - 1) * gap
        height = mt + mb + (args.rows - 1) * gap
        screen = pygame.display.set_mode((max(width, 640), height))
        font = pygame.font.SysFont("sans", 28)
        small = pygame.font.SysFont("sans", 18)

        def render(game, status, names):
            draw_game(screen, font, small, game, (mx, mt), gap, None, status, names)
            pygame.display.flip()

        def alive():
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    return False
            return True

        preview = DotsGame(args.cols, args.rows)
        render(preview, "Start", {1: labels[0], 2: labels[1]})
        if not alive():
            pygame.quit()
            return

    wins = {labels[0]: 0, labels[1]: 0, "remis": 0}
    played = 0
    stop = False
    log_fh = open(args.log, "w", newline="")
    log = csv.writer(log_fh)
    log.writerow(["game", "moves", "winner", "score_%s" % labels[0],
                  "score_%s" % labels[1], "eps_%s" % labels[0],
                  "eps_%s" % labels[1]])
    final_game = DotsGame(args.cols, args.rows)
    final_names = {1: labels[0], 2: labels[1]}
    for g in range(args.games):
        order = (0, 1) if g % 2 == 0 else (1, 0)          # zamiana miejsc co gre
        seats = {1: agents[order[0]], 2: agents[order[1]]}
        names = {1: labels[order[0]], 2: labels[order[1]]}
        game = DotsGame(args.cols, args.rows)
        final_game, final_names = game, names
        moves = 0
        t0 = time.time()
        if show and not fast_display:
            render(game, "Gra %d/%d  start  A=%d B=%d"
                   % (g + 1, args.games, wins[labels[0]], wins[labels[1]]), names)
            if not alive():
                stop = True
                break
        while not game.game_over:
            if show and not alive():
                stop = True
                break
            st = game.state()
            mv = seats[st["current_player"]].choose_move(st)
            if mv is None or not game.make_move(mv)["ok"]:
                game.finish()
                break
            moves += 1
            if show and not fast_display:
                render(game, "Gra %d/%d  ruch %d  gra: %s   A=%d B=%d"
                       % (g + 1, args.games, moves, names[game.current_player],
                          wins[labels[0]], wins[labels[1]]), names)
        if stop:
            break

        st = game.state()
        for m in agents:
            if callable(getattr(m, "finish", None)):
                m.finish(st)
        winner = st["winner"]
        if winner in (1, 2):
            wins[names[winner]] += 1
        else:
            wins["remis"] += 1
        played += 1
        scores = {names[p]: s for p, s in st["scores"].items()}
        epses = {}
        for m, lab in zip(agents, labels):
            b = getattr(m, "brain", None)
            epses[lab] = getattr(b, "eps", 0.0) if b else 0.0
        log.writerow([g + 1, moves, names[winner] if winner in (1, 2) else "remis",
                      st["scores"].get(1, 0), st["scores"].get(2, 0),
                      epses[labels[0]], epses[labels[1]]])
        log_fh.flush()
        print("gra %d/%d: ruchow %d, wynik %s, zwyciezca %s | lacznie %s | %.1fs"
              % (g + 1, args.games, moves, scores,
                 names[winner] if winner in (1, 2) else "remis", wins, time.time() - t0))

    print("Podsumowanie po %d grach: %s" % (played, wins))
    log_fh.close()
    for m in agents:
        b = getattr(m, "brain", None)
        if b:
            b.save()
    if show:
        if fast_display:
            if played:
                status = "Koniec treningu: %d/%d gier | %s | zamknij okno lub Esc" % (
                    played, args.games, wins)
            else:
                status = "Trening przerwany przed pierwsza gra | zamknij okno lub Esc"
            render(final_game, status, final_names)
            pygame.display.set_caption("Dots - wynik treningu")
            while alive():
                time.sleep(0.05)
        pygame.quit()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Trening Dots z podgladem")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--cols", type=int, default=16)
    ap.add_argument("--rows", type=int, default=12)
    ap.add_argument("--agent1", default=os.path.join(HERE, "agent1.py"))
    ap.add_argument("--agent2", default=os.path.join(HERE, "agent2.py"))
    ap.add_argument("--how-fast", type=float, default=None,
                    help="nadpisuje HOW_FAST w obu agentach; > 10 ukrywa ruchy")
    ap.add_argument("--no-window", action="store_true", help="bez okna pygame")
    ap.add_argument("--fresh", action="store_true",
                    help="usun stare pliki wag przed treningiem (reset nauki)")
    ap.add_argument("--seed", type=int, default=None,
                    help="ziarno losowosci dla powtarzalnych treningow")
    ap.add_argument("--log", default=os.path.join(HERE, "training_log.csv"),
                    help="plik CSV z metrykami gier")
    args = ap.parse_args(argv)

    if argv is None or len(argv) == 0:
        import game
        game.launch_menu(args.cols, args.rows, 280, train_cb=lambda: train_loop(args))
        return

    train_loop(args)


if __name__ == "__main__":
    main()
