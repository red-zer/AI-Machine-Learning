"""Bezokienny benchmark agentow Dots.

    python evaluate.py --agent1 agent1.py --agent2 random_agent.py --games 100
    python evaluate.py --agent1 agent1.py --agent2 agent2.py --games 200
"""
import argparse
import importlib.util
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from dots import DotsGame


def load(path):
    path = os.path.abspath(path)
    spec = importlib.util.spec_from_file_location(
        "agent_" + os.path.splitext(os.path.basename(path))[0], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "choose_move", None)):
        raise SystemExit("%s musi miec choose_move(state)" % path)
    return module


def main():
    ap = argparse.ArgumentParser(description="Benchmark Dots")
    ap.add_argument("--agent1", default=os.path.join(HERE, "agent1.py"))
    ap.add_argument("--agent2", default=os.path.join(HERE, "agent2.py"))
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--cols", type=int, default=16)
    ap.add_argument("--rows", type=int, default=12)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    agents = [load(args.agent1), load(args.agent2)]
    labels = [getattr(m, "NAME", os.path.splitext(os.path.basename(
        args.agent1 if i == 0 else args.agent2))[0]) for i, m in enumerate(agents)]
    for m in agents:
        if hasattr(m, "HOW_FAST"):
            m.HOW_FAST = 1000   # bez czekania miedzy ruchami

    wins = {labels[0]: 0, labels[1]: 0, "remis": 0}
    margins = {labels[0]: 0, labels[1]: 0}
    captures = {labels[0]: 0, labels[1]: 0}
    illegal = 0

    for g in range(args.games):
        order = (0, 1) if g % 2 == 0 else (1, 0)
        seats = {1: agents[order[0]], 2: agents[order[1]]}
        names = {1: labels[order[0]], 2: labels[order[1]]}
        game = DotsGame(args.cols, args.rows)
        while not game.game_over:
            st = game.state()
            mv = seats[st["current_player"]].choose_move(st)
            if mv is None or not game.make_move(mv)["ok"]:
                illegal += 1
                game.finish()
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
        for p in (1, 2):
            margins[names[p]] += st["scores"][p]
            captures[names[p]] += sum(
                1 for b in st["bases"] if b["player"] == p
                for (r, c) in b["cells"] if st["grid"][r][c] not in (0, p))
        print("gra %d/%d: zwyciezca %s  wynik %s"
              % (g + 1, args.games,
                 names[winner] if winner in (1, 2) else "remis", st["scores"]))

    print("\nPodsumowanie po %d grach (naprzemienne miejsca):" % args.games)
    for lab in labels:
        n = wins[lab]
        print("  %-8s wygrane %d (%.1f%%)  sredni wynik %.2f  przechwycone %d"
              % (lab, n, 100.0 * n / args.games,
                 margins[lab] / args.games, captures[lab]))
    print("  remisy    %d" % wins["remis"])
    if illegal:
        print("  nielegalne ruchy: %d" % illegal)


if __name__ == "__main__":
    main()
