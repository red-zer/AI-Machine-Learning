"""Agent A: SARSA(lambda) (liniowy). Sam mozg jest w learner.py.

Okno z trenowaniem:   python train.py --games 300
Zwykle okno gry:      python game.py --agent1 agent1.py --agent2 agent2.py --delay 0
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from learner import Learner

NAME = "A"

# 1 = ok. 2 ruchy na sekunde, 10 = 10x szybciej, ...
# HOW_FAST < 5: plansza rysuje sie normalnie, >= 5: tylko koniec kazdej gry.
HOW_FAST = 1

brain = Learner(NAME, os.path.join(HERE, "agent1_weights.json"),
                alpha=0.03, gamma=0.90, lam=0.80, eps_start=0.25, eps_min=0.03,
                eps_decay=0.9997, use_prior=True)


def choose_move(state):
    return brain.safe_choose_move(state, HOW_FAST)


def finish(state):
    brain.finish(state)
