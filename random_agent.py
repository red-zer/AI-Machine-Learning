import random


def choose_move(state):
    m = state["legal_moves"]
    return random.choice(m) if m else None
