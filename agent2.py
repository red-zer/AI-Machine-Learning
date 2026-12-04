"""Agent B: SARSA(lambda) (liniowy), inne parametry niz A i start od zerowych wag."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from learner import Learner

NAME = "B"

# HOW_FAST < 5: plansza rysuje sie normalnie, >= 5: tylko koniec kazdej gry.
HOW_FAST = 1

brain = Learner(NAME, os.path.join(HERE, "agent2_weights.json"),
                alpha=0.06, gamma=0.80, lam=0.80, eps_start=0.40, eps_min=0.03,
                eps_decay=0.9997, use_prior=False)


def choose_move(state):
    return brain.safe_choose_move(state, HOW_FAST)


def finish(state):
    brain.finish(state)
