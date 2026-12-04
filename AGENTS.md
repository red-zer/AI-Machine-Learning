# Writing a Dots (Kropki) agent

The rules live in `dots.py`. The window in `game.py` is optional. Any other `.py` file can play by importing `DotsGame` and calling `make_move`, or by exposing `choose_move(state)` so the window can call it.

This is not Dots and Boxes. You place a dot. You do not draw a side of a square.

## Rules the bot must follow

- The board starts empty. A move puts your dot on one empty intersection.
- Dots one square apart, horizontally, vertically, or diagonally, form a chain. When your chain closes around at least one enemy dot, that inside becomes a base. The game draws the chain.
- Dots inside a base stay on the paper. They are not removed. Nothing inside a base can be played on again.
- The edge of the sheet is not a wall. A chain that is only "closed" because it runs into the border does not capture. A dot sitting on the border cannot be surrounded.
- You cannot close a loop whose new inside has no enemy dot, including a loop that only glues empty intersections onto a base you already have.
- A dot already trapped inside an opponent base is not part of your chain. You cannot link it outward to make interlocking bases.
- There is no bonus turn. After a legal dot, the next player goes.
- The game ends when no legal intersection is left, when a player resigns, or when the players agree to stop and count.
- Default score: +1 for each enemy dot inside your bases, −1 for each of your dots inside an enemy base. Border dots of a base are not inside it. Highest score wins. Equal best scores draw.

## Call `make_move` yourself

```python
from dots import DotsGame

game = DotsGame(16, 12)       # intersections, not squares. Minimum is 3×3.
state = game.state()
result = game.make_move((4, 5))   # row, col
```

`DotsGame(cols, rows, players=2)`. `players` may be 2, 3, or 4.

A move is `(row, col)` or `{"r": row, "c": col}` (`row` / `col` also work). `make_move` always plays for `state["current_player"]`. You do not pass a player id. Illegal moves do not change the board and do not pass the turn.

`game.resign()` concedes for the current player. `game.finish()` stops and counts. `game.scores()` is the current table.

### What `make_move` returns

| Key | Meaning |
|---|---|
| `ok` | `False` if the move was rejected. |
| `error` | `"bad move format"`, `"move out of range"`, `"intersection taken"`, `"inside a base"`, `"empty base"`, or `"game is over"`. `None` on success. |
| `player` | Who just moved. |
| `move` | The intersection that was played, or `None`. |
| `bases` | Bases created by this dot. Each has `player`, `cells`, and `edges`. |
| `captured` | Enemy dots `(row, col)` newly inside those bases. |
| `scores` | `{1: n, 2: n, ...}`. |
| `next_player` | Who must move now. |
| `game_over` | No legal dot left, someone resigned, or the game was finished. |
| `winner` | Player number, `"draw"`, or `None` while the game is running. |
| `state` | Fresh snapshot, same shape as `game.state()`. |

## State dict

`game.state()` is a plain dict. Mutating it does not change the real board.

| Key | Meaning |
|---|---|
| `cols`, `rows` | Intersection counts. |
| `players` | 2, 3, or 4. |
| `current_player` | Whose dot is next. |
| `grid` | `rows` lists of `cols` ints. `0` empty, otherwise the owner. |
| `frozen` | `True` where a base already covers that intersection. You cannot play there. |
| `scores` | Current ±1 score for each player. |
| `legal_moves` | Every empty intersection that does not close an empty base, as `(row, col)`. |
| `bases` | Existing bases: `player`, interior `cells`, and `edges` as pairs of dots. |
| `game_over`, `winner`, `last_move` | End state and the previous intersection. |

Only return a move from `legal_moves`. A cell that would close an empty base is already left out.

## Let the window call your file

```python
def choose_move(state):
    return state["legal_moves"][0]
```

`agents/random_agent.py` is a working example. Return `None` only when `legal_moves` is empty.

```bash
python game.py
python game.py --cols 20 --rows 14
python game.py --players 3
python game.py --agent2 agents/random_agent.py
python game.py --agent1 agents/random_agent.py --agent2 agents/random_agent.py --delay 0
```

- A missing `--agentN` flag means that seat clicks.
- `--delay` is milliseconds between agent dots (default 280).
- In the window: click an intersection, `S` resigns, `E` ends and counts, `R` restarts, `Esc` quits.

The window loads the file with `importlib`, calls `choose_move(state)`, then passes the return value to `make_move`. If `choose_move` is missing, the program exits at startup. If it raises or returns an illegal move during a match, the window shows the error and passes the turn. `make_move` itself never passes the turn on an illegal call. Only the window does, via `skip_turn()`.

Headless match:

```python
import importlib.util
from dots import DotsGame

def load(path):
    spec = importlib.util.spec_from_file_location("agent", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

agent = load("agents/random_agent.py")
game = DotsGame(9, 9)
while not game.game_over:
    result = game.make_move(agent.choose_move(game.state()))
    if not result["ok"]:
        raise SystemExit(result["error"])
print(game.scores(), game.winner)
```
