"""Wspolny mozg uczacy sie dla agent1.py i agent2.py (Dots / Kropki).

SARSA(lambda) z liniowa aproksymacja i sladami (eligibility traces):

    Q(ruch) = suma(waga[i] * cecha[i](ruch))

Nagroda jest ksztaltowana (reward shaping): oprocz zmian prawdziwego wyniku
(+/- punkty za przechwycone kropki) bot dostaje kary i premie za "madre"
granie, m.in. -100 za tworzenie duzej, zbitej kupy kropek (np. 6x5 siatka).

Wagi zapisuja sie do JSON, wiec nauka trwa miedzy partiami.
"""
import atexit
import json
import random
import time

FAST_MODE_FROM = 5      # HOW_FAST >= 5: agent nie czeka miedzy ruchami

# ------------------------------------------------------------- cechy --------
FEATURES = ["bias", "own_near", "enemy_near", "own_r2", "enemy_r2", "enemy_r3",
            "center", "border", "captures", "blocks", "fails_block", "setup",
            "cluster", "density", "isolated", "mobility"]
PRIOR = {"captures": 1.0, "blocks": 0.7, "fails_block": -0.5, "setup": 0.25,
         "own_near": 0.10, "enemy_r3": 0.05, "cluster": -0.3, "density": -0.3,
         "isolated": -0.3, "mobility": 0.1, "center": 0.05, "border": -0.05}

# ---------------------------------------------------------- nagrody ---------
CAPTURE_POINTS = 10.0       # kazda przechwycona kropka (po stronie wyniku)
BIG_PILE_SIZE = 30          # wlasny spójny klaster (8-sasiedztwo) >= tyle
BIG_PILE_WINDOW = (6, 5)    # okno gestosci: 6 rzedow x 5 kolumn
BIG_PILE_DENSITY = 20       # wlasne kropki w oknie >= tyle
BIG_PILE_POINTS = -100.0    # kara za duza kupe kropek
SETUP_POINTS = 20.0         # tworze zagrozenie przechwytu na nastepny ruch
BLOCK_POINTS = 30.0         # blokuje przechwyt przeciwnika
ISOLATED_POINTS = -20.0     # samotna kropka bez wsparcia
BORDER_POINTS = -5.0        # czajenie sie przy krawedzi na starcie
CENTER_POINTS = 5.0         # dobra pozycja w centrum
WIN_POINTS = 100.0
LOSS_POINTS = -100.0
REWARD_SCALE = 100.0        # -100 -> -1.0 w aktualizacji

MAX_SETUP_CANDIDATES = 8


# ------------------------------------------------------------- geometria ----
def active_neighbors(grid, frozen, r, c, rows, cols, owner):
    n = 0
    for rr in range(max(0, r - 1), min(rows, r + 2)):
        for cc in range(max(0, c - 1), min(cols, c + 2)):
            if (rr != r or cc != c) and grid[rr][cc] == owner and not frozen[rr][cc]:
                n += 1
    return n


def victims(grid, frozen, rows, cols, owner, cells):
    """Wlasciciele kropek, ktore zostalyby otoczone, gdyby `owner` polozyl
    kropki na `cells`. Aktywne kropki owner-a to sciany, krawedz planszy
    nie jest sciana (flood fill 4-kierunkowy od brzegu)."""
    wall = [[grid[i][j] == owner and not frozen[i][j] for j in range(cols)]
            for i in range(rows)]
    for r, c in cells:
        wall[r][c] = True
    outside = [[False] * cols for _ in range(rows)]
    stack = []
    for i in range(rows):
        for j in range(cols):
            if (i in (0, rows - 1) or j in (0, cols - 1)) and not wall[i][j]:
                outside[i][j] = True
                stack.append((i, j))
    while stack:
        i, j = stack.pop()
        for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if 0 <= a < rows and 0 <= b < cols and not wall[a][b] and not outside[a][b]:
                outside[a][b] = True
                stack.append((a, b))
    found = []
    for i in range(rows):
        for j in range(cols):
            v = grid[i][j]
            if v and v != owner and not frozen[i][j] and not wall[i][j] and not outside[i][j]:
                found.append(v)
    return found


def own_cluster_size(grid, frozen, rows, cols, me, r, c):
    """Rozmiar 8-spójnego klastra wlasnych kropek po postawieniu kropki na (r, c)."""
    seen = set()
    stack = [(r, c)]
    while stack:
        i, j = stack.pop()
        if (i, j) in seen or not (0 <= i < rows and 0 <= j < cols):
            continue
        if (i, j) != (r, c) and (grid[i][j] != me or frozen[i][j]):
            continue
        seen.add((i, j))
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di or dj:
                    stack.append((i + di, j + dj))
    return len(seen)


def own_density(grid, frozen, rows, cols, me, r, c):
    """Ile wlasnych kropek w oknie BIG_PILE_WINDOW wokol (r, c) (z nowa kropka)."""
    wr, wc = BIG_PILE_WINDOW
    r0, r1 = r - wr // 2, r + wr // 2 + 1
    c0, c1 = c - wc // 2, c + wc // 2 + 1
    n = 1  # nowa kropka
    for i in range(max(0, r0), min(rows, r1)):
        for j in range(max(0, c0), min(cols, c1)):
            if grid[i][j] == me and not frozen[i][j]:
                n += 1
    return n


def score_diff(state, me):
    s = state["scores"]
    others = [v for k, v in s.items() if k != me]
    return s[me] - (max(others) if others else 0)


# ----------------------------------------------------------------- mozg ----
class Learner:
    def __init__(self, name, weights_file, alpha=0.03, gamma=0.9, lam=0.8,
                 eps_start=0.25, eps_min=0.03, eps_decay=0.9997,
                 use_prior=True, save_every=50, base_move_time=0.5):
        self.name = name
        self.file = weights_file
        self.alpha, self.gamma, self.lam = alpha, gamma, lam
        self.eps, self.eps_min, self.eps_decay = eps_start, eps_min, eps_decay
        self.save_every = save_every
        self.base_move_time = base_move_time
        self.w = [PRIOR.get(f, 0.0) if use_prior else 0.0 for f in FEATURES]
        self.trace = [0.0] * len(FEATURES)
        self.decisions = 0
        self.games = 0
        self.prev = None
        self._raw = {}
        self._deep = {}
        self.load()
        atexit.register(self.save)

    # -- zapis / odczyt
    def load(self):
        try:
            with open(self.file, "r") as fh:
                data = json.load(fh)
            if (isinstance(data, dict) and data.get("features") == FEATURES
                    and len(data.get("weights", [])) == len(FEATURES)):
                self.w = [float(x) for x in data["weights"]]
                self.eps = float(data.get("epsilon", self.eps))
                self.decisions = int(data.get("decisions", 0))
                self.games = int(data.get("games", 0))
        except Exception:
            pass    # brak pliku albo inne cechy: start od domyslnych wag

    def save(self):
        try:
            with open(self.file, "w") as fh:
                json.dump({"algorithm": "sarsa-lambda", "features": FEATURES,
                           "weights": self.w, "epsilon": self.eps,
                           "decisions": self.decisions, "games": self.games},
                          fh, indent=1)
        except Exception:
            pass

    def q(self, f):
        return sum(w * x for w, x in zip(self.w, f))

    # -- cechy
    def _setup_value(self, grid, frozen, rows, cols, me, r, c):
        """Ile wrogich kropek moglbym zamknac NASTEPNYM ruchem, gdybym zagral (r, c)."""
        best = 0
        for r2 in range(max(0, r - 2), min(rows, r + 3)):
            for c2 in range(max(0, c - 2), min(cols, c + 3)):
                if (r2, c2) == (r, c) or grid[r2][c2] or frozen[r2][c2]:
                    continue
                n = active_neighbors(grid, frozen, r2, c2, rows, cols, me)
                if max(abs(r2 - r), abs(c2 - c)) == 1:
                    n += 1
                if n < 2:
                    continue
                best = max(best, len(victims(grid, frozen, rows, cols, me, [(r, c), (r2, c2)])))
        return best

    def _compute_deep(self, state, me, move, feats):
        r, c = move
        grid, frozen = state["grid"], state["frozen"]
        rows, cols = state["rows"], state["cols"]
        setup = self._setup_value(grid, frozen, rows, cols, me, r, c)
        cluster = own_cluster_size(grid, frozen, rows, cols, me, r, c)
        density = own_density(grid, frozen, rows, cols, me, r, c)
        feats[move][11] = min(setup, 3) / 3.0
        feats[move][12] = min(cluster, 60) / 60.0
        feats[move][13] = min(density, 30) / 30.0
        self._deep[move] = (setup, cluster, density)

    def build_features(self, state, me):
        grid, frozen = state["grid"], state["frozen"]
        rows, cols = state["rows"], state["cols"]
        opponents = [p for p in range(1, state["players"] + 1) if p != me]
        cy = (rows - 1) / 2.0
        cx = (cols - 1) / 2.0
        self._raw = {}
        self._deep = {}
        for r, c in state["legal_moves"]:
            own1 = en1 = own2 = en2 = en3 = free = 0
            for rr in range(max(0, r - 3), min(rows, r + 4)):
                for cc in range(max(0, c - 3), min(cols, c + 4)):
                    if rr == r and cc == c:
                        continue
                    v = grid[rr][cc]
                    d = max(abs(rr - r), abs(cc - c))
                    if v == 0:
                        if d == 1 and not frozen[rr][cc]:
                            free += 1
                        continue
                    if frozen[rr][cc]:
                        continue
                    if v == me:
                        own2 += d <= 2
                        own1 += d == 1
                    else:
                        en3 += 1
                        en2 += d <= 2
                        en1 += d == 1
            cap = 0
            if own1 >= 2:
                cap = len(victims(grid, frozen, rows, cols, me, [(r, c)]))
            blk = 0
            if en1 >= 2:
                for p in opponents:
                    if active_neighbors(grid, frozen, r, c, rows, cols, p) >= 2:
                        blk += victims(grid, frozen, rows, cols, p, [(r, c)]).count(me)
            dist = max(abs(r - cy) / cy if cy else 0, abs(c - cx) / cx if cx else 0)
            border = 1.0 if (r in (0, rows - 1) or c in (0, cols - 1)) else 0.0
            isolated = 1.0 if (own1 == 0 and own2 == 0) else 0.0
            self._raw[(r, c)] = [own1, en1, own2, en2, en3, cap, blk,
                                 1.0 - dist, border, isolated, free]

        threat = any(v[6] > 0 for v in self._raw.values())
        feats = {}
        for m, (own1, en1, own2, en2, en3, cap, blk, center, border, isolated, free) in self._raw.items():
            feats[m] = [1.0, own1 / 8.0, en1 / 8.0, own2 / 24.0, en2 / 24.0,
                        en3 / 48.0, center, border, min(cap, 3) / 3.0,
                        min(blk, 3) / 3.0, 1.0 if (threat and blk == 0) else 0.0,
                        0.0, 0.0, 0.0, isolated, free / 4.0]

        # drogie cechy (setup/klaster/gestosc) tylko dla obiecujacych ruchow
        cand = [m for m, v in self._raw.items() if v[5] == 0 and v[0] >= 1 and v[4] >= 1]
        random.shuffle(cand)
        cand.sort(key=lambda m: -(self._raw[m][4] + self._raw[m][0]))
        for m in cand[:MAX_SETUP_CANDIDATES]:
            self._compute_deep(state, me, m, feats)
        return feats

    def _early(self, state):
        dots = sum(1 for row in state["grid"] for v in row if v)
        return dots < state["rows"] * state["cols"] * 0.25

    def _shaping_points(self, state, move):
        raw = self._raw[move]
        setup, cluster, density = self._deep[move]
        blk, center, border, isolated = raw[6], raw[7], raw[8], raw[9]
        pts = 0.0
        pts += SETUP_POINTS * min(setup, 3)
        pts += BLOCK_POINTS * min(blk, 3)
        if cluster >= BIG_PILE_SIZE or density >= BIG_PILE_DENSITY:
            pts += BIG_PILE_POINTS
        if isolated:
            pts += ISOLATED_POINTS
        if border and self._early(state):
            pts += BORDER_POINTS
        if center > 0.6:
            pts += CENTER_POINTS
        return pts

    def _reward(self, prev, state, me):
        return CAPTURE_POINTS * (score_diff(state, me) - prev["diff"]) + prev["shaping"]

    # -- wybor ruchu
    def choose_move(self, state, how_fast=1.0):
        t0 = time.time()
        legal = [tuple(m) for m in state["legal_moves"]]
        if not legal:
            return None
        me = state["current_player"]
        dots = sum(1 for row in state["grid"] for v in row if v)
        feats = self.build_features(state, me)
        qs = {m: self.q(f) for m, f in feats.items()}

        # nowa gra albo inne miejsce przy stole: zapomnij niedokonczone przejscie
        if self.prev and (self.prev["me"] != me or dots <= self.prev["dots"]):
            self.prev = None
            self.trace = [0.0] * len(FEATURES)

        random.shuffle(legal)
        move = legal[0] if random.random() < self.eps else max(legal, key=lambda m: qs[m])

        # dopelnij drogie cechy wybranego ruchu (potrzebne do ksztaltowania)
        if move not in self._deep:
            self._compute_deep(state, me, move, feats)

        # SARSA(lambda): aktualizuj poprzedni stan-akcje uzywajac wybranego a'
        if self.prev:
            reward = self._reward(self.prev, state, me)
            delta = max(-5.0, min(5.0, reward / REWARD_SCALE + self.gamma * qs[move] - self.prev["q"]))
            for i in range(len(FEATURES)):
                self.trace[i] += self.prev["f"][i]
            for i in range(len(FEATURES)):
                self.w[i] = max(-5.0, min(5.0, self.w[i] + self.alpha * delta * self.trace[i]))
            for i in range(len(FEATURES)):
                self.trace[i] *= self.gamma * self.lam

        self.prev = {"me": me, "f": feats[move], "q": qs[move],
                     "diff": score_diff(state, me), "dots": dots,
                     "shaping": self._shaping_points(state, move)}
        self.eps = max(self.eps_min, self.eps * self.eps_decay)
        self.decisions += 1
        if self.decisions % self.save_every == 0:
            self.save()

        if how_fast < FAST_MODE_FROM:
            wait = self.base_move_time / float(how_fast) - (time.time() - t0)
            if wait > 0:
                time.sleep(wait)
        return move

    def safe_choose_move(self, state, how_fast=1.0):
        """Nigdy nie rzuca wyjatku: przy bledzie wypisuje go i gra losowo."""
        try:
            return self.choose_move(state, how_fast)
        except Exception:
            import sys
            import traceback
            sys.stderr.write("[agent %s] blad w choose_move:\n" % self.name)
            traceback.print_exc()
            self.prev = None
            legal = state.get("legal_moves") or []
            return tuple(random.choice(legal)) if legal else None

    # -- koniec gry
    def finish(self, state):
        p = self.prev
        if p:
            reward = self._reward(p, state, p["me"])
            w = state.get("winner")
            if w == p["me"]:
                reward += WIN_POINTS
            elif w not in (None, "draw"):
                reward += LOSS_POINTS
            delta = max(-5.0, min(5.0, reward / REWARD_SCALE - p["q"]))
            for i in range(len(FEATURES)):
                self.trace[i] += p["f"][i]
            for i in range(len(FEATURES)):
                self.w[i] = max(-5.0, min(5.0, self.w[i] + self.alpha * delta * self.trace[i]))
            self.trace = [0.0] * len(FEATURES)
            self.prev = None
        self.games += 1
        self.save()
