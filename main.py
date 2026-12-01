"""
Battlesnake: mode-based strategy + trapping + A* + iterative deepening search.

Run it:
    pip install flask
    python main.py
Your snake is then live at http://localhost:8000

HOW IT THINKS (each turn)
1. Pick a MODE from your length (and the enemies' lengths):
      hungry   health < 30            -> get food first, whatever the length
      attack   length >= 10           -> hunt the heads of snakes at least 2 shorter
      pressure length 7-9             -> chase / squeeze enemies, trap them, no head attacks
      grow     length <= 6            -> A* to food, keep away from enemy heads
2. Search ahead with ITERATIVE DEEPENING: look 1 turn ahead, then 2, then 3...
   until the time budget runs out, and keep the answer from the deepest
   search that finished. The search assumes enemies play their most
   dangerous move (paranoid minimax with alpha-beta pruning).
3. Score the positions at the end of the search using the mode:
   space, territory (Voronoi), trapped enemies, A* distance to food, etc.
"""

import heapq
import itertools
import os
import sys
import threading
import time
from collections import deque

from flask import Flask, request, jsonify

app = Flask(__name__)

# Let Python switch threads every 1 ms (default 5 ms), so the safety-net
# thread gets to answer promptly even while a search is busy.
sys.setswitchinterval(0.001)

DIRECTIONS = {
    "up": (0, 1),
    "down": (0, -1),
    "left": (-1, 0),
    "right": (1, 0),
}

# ================= STRATEGY SETTINGS (change these) =================
ATTACK_LENGTH = 10       # length at which attack mode starts
PRESSURE_LENGTH = 7      # length at which pressure mode starts (7-9)
ATTACK_MARGIN = 2        # only attack snakes at least this much shorter
HUNGRY_HEALTH = 30       # below this health, food comes first

LATENCY_BUFFER_MS = 150  # time kept back for the network
# Max thinking time per move. Lower it on a weak host, e.g. THINK_MS=150.
THINK_MS = int(os.environ.get("THINK_MS", 300))
EARLY_STOP = os.environ.get("EARLY_STOP", "1") == "1"
EARLY_STOP_FACTOR = 0.6  # <1 = optimistic guess, so we rarely skip a depth
MAX_GROWTH = 6.0
MAX_DEPTH = 30           # hard cap on search depth
SEARCH_RADIUS = 7        # enemies further than this are treated as still

# How much each thing matters in each mode
WEIGHTS = {
    #            space terr squeeze hunt chase avoid food length health
    "hungry":   dict(space=10, terr=2, squeeze=0, hunt=0,  chase=0, avoid=400, food=60, length=150, health=25),
    "grow":     dict(space=10, terr=3, squeeze=1, hunt=0,  chase=0, avoid=400, food=25, length=300, health=3),
    "pressure": dict(space=10, terr=8, squeeze=8, hunt=0,  chase=6, avoid=300, food=4,  length=60,  health=2),
    "attack":   dict(space=10, terr=6, squeeze=6, hunt=40, chase=0, avoid=300, food=2,  length=30,  health=2),
}
TRAP_BONUS = 20_000      # an enemy is sealed in a space smaller than its body
KILL_BONUS = 100_000     # an enemy died
SELF_TRAP_PENALTY = 50_000
WIN = 1_000_000_000
LOSS = -WIN
# ====================================================================

last_search_info = {}    # filled every turn, handy for logs and tests

# Self-tuning: on a slow or throttled server (like Render's free plan) the
# search can't stop on time, because the server is paused mid-move. So we
# measure how long each move really took and shrink the thinking time when
# moves run late, then grow it back slowly once they're on time again.
budget_scale = 1.0
MIN_SCALE = 0.05


def adapt_budget(took_ms, allowed_ms):
    global budget_scale
    if took_ms > allowed_ms:
        budget_scale = max(MIN_SCALE, budget_scale * min(0.7, allowed_ms / took_ms))
    else:
        budget_scale = min(1.0, budget_scale * 1.1)


# ---------------- Web server: what the game engine calls ----------------

@app.get("/")
def info():
    return jsonify({
        "apiversion": "1",
        "author": "me",
        "color": "#2E8B57",
        "head": "default",
        "tail": "default",
    })


@app.post("/start")
def start():
    print("Game started")
    return "ok"


@app.post("/end")
def end():
    print("Game over")
    return "ok"


@app.post("/move")
def move():
    started = time.perf_counter()        # start the clock before parsing JSON
    game = request.get_json()
    timeout_ms = game.get("game", {}).get("timeout", 500)

    # Safety net: search in a background thread and ALWAYS answer by the hard
    # deadline with the best move from the deepest finished search, even if
    # one calculation runs long or the server stalls for a moment.
    progress, done = {}, threading.Event()

    def search():
        try:
            progress["final"] = choose_move(game, started, progress)
        except Exception as e:                   # never crash a turn
            print(f"search error: {e!r}", flush=True)
        finally:
            done.set()

    threading.Thread(target=search, daemon=True).start()
    hard_deadline = started + (timeout_ms - LATENCY_BUFFER_MS) / 1000
    done.wait(max(0.0, hard_deadline - time.perf_counter()))
    chosen = progress.get("final") or progress.get("move") or safe_fallback(game)
    cut = "final" not in progress

    response = jsonify({"move": chosen})
    took_ms = (time.perf_counter() - started) * 1000
    adapt_budget(took_ms, timeout_ms - LATENCY_BUFFER_MS - 30)
    i = progress.get("info", {})
    print(f"Turn {game['turn']}: {chosen}  mode={i.get('mode')} depth={i.get('depth')} "
          f"took={took_ms:.0f}ms{' (safety net)' if cut else ''} "
          f"next_budget={think_budget_ms(timeout_ms):.0f}ms", flush=True)
    return response


def safe_fallback(game):
    """Last resort if the search hasn't produced anything yet: any legal move."""
    try:
        state = State.from_game(game)
        moves = legal_moves(state, state.snakes[game["you"]["id"]])
        return moves[0] if moves else "up"
    except Exception:
        return "up"


# ---------------- Game state + rules simulation ----------------

class Snake:
    __slots__ = ("id", "body", "health", "alive", "first_meal")

    def __init__(self, id_, body, health, alive=True, first_meal=None):
        self.id, self.body, self.health, self.alive = id_, body, health, alive
        self.first_meal = first_meal      # search turn of first food eaten

    @property
    def head(self):
        return self.body[0]

    @property
    def length(self):
        return len(self.body)

    def copy(self):
        return Snake(self.id, list(self.body), self.health, self.alive, self.first_meal)


class State:
    def __init__(self, width, height, snakes, food, hazards, hazard_damage, ply=0):
        self.width, self.height = width, height
        self.ply = ply                        # turns simulated so far
        self.snakes = snakes                  # id -> Snake
        self.food = food                      # set of (x, y)
        self.hazards = hazards                # set of (x, y), never changes
        self.hazard_damage = hazard_damage

    @classmethod
    def from_game(cls, game):
        board = game["board"]
        snakes = {}
        for s in board["snakes"]:
            body = [(p["x"], p["y"]) for p in s["body"]]
            snakes[s["id"]] = Snake(s["id"], body, s["health"])
        settings = game.get("game", {}).get("ruleset", {}).get("settings", {})
        return cls(
            board["width"], board["height"], snakes,
            {(f["x"], f["y"]) for f in board["food"]},
            {(h["x"], h["y"]) for h in board.get("hazards", [])},
            settings.get("hazardDamagePerTurn", 14),
        )

    def copy(self):
        return State(self.width, self.height,
                     {k: s.copy() for k, s in self.snakes.items()},
                     set(self.food), self.hazards, self.hazard_damage, self.ply)

    def in_bounds(self, p):
        return 0 <= p[0] < self.width and 0 <= p[1] < self.height

    def alive(self):
        return [s for s in self.snakes.values() if s.alive]

    def blocked_squares(self):
        """Squares that will still be snake body next turn."""
        blocked = set()
        for s in self.alive():
            body = s.body
            just_ate = len(body) > 1 and body[-1] == body[-2]
            blocked.update(body if just_ate else body[:-1])
        return blocked


def step(state, moves):
    """Play one turn by the official rules. moves = {snake_id: direction}.
    Snakes not in `moves` stay where they are (used for far-away enemies)."""
    new = state.copy()
    new.ply += 1
    moved = [new.snakes[sid] for sid in moves if new.snakes[sid].alive]

    # 1. Move heads, drop tails, lose health (+ hazard damage)
    for s in moved:
        dx, dy = DIRECTIONS[moves[s.id]]
        hx, hy = s.head
        s.body.insert(0, (hx + dx, hy + dy))
        s.body.pop()
        s.health -= 1
        if s.head in new.hazards and s.head not in new.food:
            s.health -= new.hazard_damage

    # 2. Eat: health back to full, grow by one
    eaten = set()
    for s in moved:
        if s.head in new.food:
            s.health = 100
            s.body.append(s.body[-1])
            eaten.add(s.head)
            if s.first_meal is None:
                s.first_meal = new.ply
    new.food -= eaten

    # 3a. Out of the board or out of health
    for s in moved:
        if not new.in_bounds(s.head) or s.health <= 0:
            s.alive = False

    # 3b. Collisions (decided together, then applied)
    survivors = new.alive()
    dead = set()
    for s in moved:
        if not s.alive:
            continue
        for o in survivors:
            if s.head in o.body[1:]:                       # hit a body (own or other)
                dead.add(s.id)
            elif o.id != s.id and o.head == s.head and s.length <= o.length:
                dead.add(s.id)                             # lost / tied head-to-head
    for sid in dead:
        new.snakes[sid].alive = False
    return new


def legal_moves(state, snake):
    """Moves that don't hit a wall or a body right away (fallback: any move)."""
    blocked = state.blocked_squares()
    hx, hy = snake.head
    moves = [m for m, (dx, dy) in DIRECTIONS.items()
             if state.in_bounds((hx + dx, hy + dy)) and (hx + dx, hy + dy) not in blocked]
    return moves or ["up"]


# ---------------- Mode selection (your strategy) ----------------

class Plan:
    def __init__(self, mode, targets, start_opponents):
        self.mode = mode
        self.targets = targets                 # ids of snakes we may attack
        self.start_opponents = start_opponents
        self.w = WEIGHTS[mode]


def pick_plan(state, me_id):
    me = state.snakes[me_id]
    opps = [s for s in state.alive() if s.id != me_id]

    if me.health < HUNGRY_HEALTH:
        mode = "hungry"
    elif me.length >= ATTACK_LENGTH:
        mode = "attack"
    elif me.length >= PRESSURE_LENGTH:
        mode = "pressure"
    else:
        mode = "grow"

    targets = {o.id for o in opps if me.length >= o.length + ATTACK_MARGIN}
    if mode == "attack" and not targets:
        mode = "pressure"            # nobody is safe to attack -> squeeze instead
    if mode == "pressure" and opps:
        nearest = min(opps, key=lambda o: manhattan(me.head, o.head))
        if me.length < nearest.length:
            mode = "grow"            # shorter than the nearest enemy -> grow first
    return Plan(mode, targets if mode == "attack" else set(), len(opps))


# ---------------- Evaluation of a position ----------------

def evaluate(state, me_id, plan):
    me = state.snakes[me_id]
    opps = [s for s in state.alive() if s.id != me_id]
    w = plan.w
    blocked = state.blocked_squares()
    score = 0

    # Space: never box ourselves in
    my_space = space_around(state, me.head, blocked, limit=me.length * 3)
    if my_space < me.length:
        score -= SELF_TRAP_PENALTY - my_space * 1000
    score += my_space * w["space"]

    # Territory: squares we reach before anyone else (Voronoi)
    territory = voronoi(state, blocked)
    score += territory.get(me_id, 0) * w["terr"]

    longest_opp = max((o.length for o in opps), default=0)
    nearest_dist = None
    for o in opps:
        dist = manhattan(me.head, o.head)
        nearest_dist = dist if nearest_dist is None else min(nearest_dist, dist)

        # Trapping: enemy sealed in a pocket smaller than its body
        o_space = space_around(state, o.head, blocked, limit=o.length * 2)
        if o_space < o.length:
            score += TRAP_BONUS
        score -= territory.get(o.id, 0) * w["squeeze"]

        if o.id in plan.targets and me.length > o.length:
            score -= dist * w["hunt"]                   # attack: get to its head
        elif o.length >= me.length and dist <= 2:
            score -= (3 - dist) * w["avoid"]            # too close to a big head

    # Pressure: stay close to the enemy (chasing), but not on top of it
    if w["chase"] and nearest_dist is not None:
        score -= max(0, nearest_dist - 3) * w["chase"]

    # Kills
    score += (plan.start_opponents - len(opps)) * KILL_BONUS

    # Food via A*
    if w["food"] and state.food:
        path = shortest_path_to_food(me.head, state.food, blocked, state.width, state.height)
        score -= (len(path) - 1) * w["food"] if path else 30 * w["food"]

    # Eating sooner beats eating later (stops the search putting food off)
    if me.first_meal is not None:
        score += (MAX_DEPTH + 1 - me.first_meal) * w["food"] * 5

    # Length (extra push to stay longer than every enemy) and health
    score += me.length * w["length"]
    if me.length <= longest_opp + 1:
        score += me.length * w["length"] // 2
    score += me.health * w["health"]
    if me.head in state.hazards:
        score -= 500
    return score


# ---------------- Iterative deepening + paranoid alpha-beta ----------------

class OutOfTime(Exception):
    pass


class Searcher:
    def __init__(self, me_id, plan, deadline):
        self.me_id, self.plan, self.deadline = me_id, plan, deadline
        self.nodes = 0

    def max_node(self, state, depth, alpha, beta, ply):
        """Our turn to choose: pick the best move."""
        self.nodes += 1
        if time.perf_counter() > self.deadline:
            raise OutOfTime
        me = state.snakes[self.me_id]
        if not me.alive:
            return LOSS + ply * 1000                     # dying later is less bad
        opps = [s for s in state.alive() if s.id != self.me_id]
        if self.plan.start_opponents and not opps:
            return WIN - ply                             # we're the last snake
        if depth == 0:
            return evaluate(state, self.me_id, self.plan)
        best = -float("inf")
        for m in legal_moves(state, me):
            best = max(best, self.min_node(state, m, depth, alpha, beta, ply))
            alpha = max(alpha, best)
            if alpha >= beta:
                break
        return best

    def min_node(self, state, my_move, depth, alpha, beta, ply):
        """Enemies reply: assume they pick what's worst for us."""
        me = state.snakes[self.me_id]
        active = [o for o in state.alive()
                  if o.id != self.me_id and manhattan(o.head, me.head) <= SEARCH_RADIUS]
        options = []
        for o in active:
            ms = legal_moves(state, o)
            # Try moves toward us first: they're the dangerous ones (faster pruning)
            ms.sort(key=lambda m: manhattan(
                (o.head[0] + DIRECTIONS[m][0], o.head[1] + DIRECTIONS[m][1]), me.head))
            options.append(ms)

        worst = float("inf")
        for combo in itertools.product(*options):
            if time.perf_counter() > self.deadline:
                raise OutOfTime
            moves = {self.me_id: my_move}
            moves.update({o.id: m for o, m in zip(active, combo)})
            value = self.max_node(step(state, moves), depth - 1, alpha, beta, ply + 1)
            worst = min(worst, value)
            beta = min(beta, worst)
            if alpha >= beta:
                break
        return worst


def predict_next_depth_ms(depth_ms):
    """Guess how long the next depth will take from how fast the last ones grew.
    Errs on the low side: a wrong low guess only wastes time (like before),
    while a wrong high guess would skip a depth that could have finished."""
    if not EARLY_STOP or len(depth_ms) < 3 or depth_ms[-1] < 1:
        return 0                                    # too little data: keep searching
    # use the smaller of the last two growth rates (the optimistic one)
    growth = min(depth_ms[-1] / max(depth_ms[-2], 0.01),
                 depth_ms[-2] / max(depth_ms[-3], 0.01))
    return depth_ms[-1] * max(1.0, min(growth, MAX_GROWTH)) * EARLY_STOP_FACTOR


def think_budget_ms(timeout_ms):
    """How long the search may think this move."""
    return max(20, min(THINK_MS, timeout_ms - LATENCY_BUFFER_MS) * budget_scale)


def choose_move(game, started=None, progress=None):
    """Pick a move. `progress` (a dict) gets the best move after every finished
    depth, so the web handler can answer on time even if the search runs long."""
    started = started or time.perf_counter()
    timeout_ms = game.get("game", {}).get("timeout", 500)
    budget_ms = think_budget_ms(timeout_ms)
    deadline = started + budget_ms / 1000

    state = State.from_game(game)
    me_id = game["you"]["id"]
    me = state.snakes[me_id]
    plan = pick_plan(state, me_id)
    searcher = Searcher(me_id, plan, deadline)

    # Starting guess: the safe move with the most room
    blocked = state.blocked_squares()
    moves = legal_moves(state, me)
    moves.sort(key=lambda m: -space_around(
        state, (me.head[0] + DIRECTIONS[m][0], me.head[1] + DIRECTIONS[m][1]),
        blocked, limit=me.length * 3))
    best_move, best_score, depth_done = moves[0], None, 0
    if progress is not None:
        progress["move"] = best_move
    depth_ms = []                                   # time each finished depth took
    stopped_early = False

    for depth in range(1, MAX_DEPTH + 1):
        depth_start = time.perf_counter()
        try:
            order = [best_move] + [m for m in moves if m != best_move]
            scores, alpha = {}, -float("inf")
            for m in order:
                scores[m] = searcher.min_node(state, m, depth, alpha, float("inf"), 0)
                alpha = max(alpha, scores[m])
        except OutOfTime:
            break                                   # keep the last finished depth
        best_move = max(scores, key=scores.get)     # ties -> earlier in `order`
        best_score, depth_done = scores[best_move], depth
        if progress is not None:
            progress["move"] = best_move
        now = time.perf_counter()
        depth_ms.append((now - depth_start) * 1000)
        if best_score >= WIN - 1000 or max(scores.values()) <= LOSS + 1_000_000:
            break                                   # result is already certain
        # A depth that runs out of time is thrown away, so don't start one
        # that clearly can't finish: answer now with the same move instead.
        if (now - started) * 1000 + predict_next_depth_ms(depth_ms) > budget_ms:
            stopped_early = True
            break

    last_search_info.clear()
    last_search_info.update(mode=plan.mode, depth=depth_done, score=best_score,
                            budget_ms=budget_ms, depth_ms=depth_ms,
                            stopped_early=stopped_early,
                            nodes=searcher.nodes,
                            time_ms=(time.perf_counter() - started) * 1000)
    if progress is not None:
        progress["info"] = dict(last_search_info)
    return best_move


# ---------------- Grid helpers: flood fill, Voronoi, A* ----------------

def neighbours(p):
    x, y = p
    return ((x, y + 1), (x, y - 1), (x - 1, y), (x + 1, y))


def space_around(state, start, blocked, limit):
    """How many free squares can be reached from `start` (not counting start)."""
    seen, queue, count = {start}, deque([start]), 0
    while queue and count < limit:
        for n in neighbours(queue.popleft()):
            if n not in seen and state.in_bounds(n) and n not in blocked:
                seen.add(n)
                count += 1
                queue.append(n)
    return count


def voronoi(state, blocked):
    """Count, for each snake, the squares it can reach before any other snake."""
    owner, dist, queue = {}, {}, deque()
    for s in state.alive():
        owner[s.head], dist[s.head] = s.id, 0
        queue.append(s.head)
    while queue:
        c = queue.popleft()
        o = owner[c]
        if o is None:
            continue                                # contested square
        for n in neighbours(c):
            if not state.in_bounds(n) or n in blocked:
                continue
            if n not in dist:
                dist[n], owner[n] = dist[c] + 1, o
                queue.append(n)
            elif dist[n] == dist[c] + 1 and owner[n] not in (o, None):
                owner[n] = None                     # reached at the same time: nobody's
    counts = {}
    for p, o in owner.items():
        if o is not None and dist[p] > 0:
            counts[o] = counts.get(o, 0) + 1
    return counts


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def a_star(start, goal, blocked, width, height):
    """
    A* search: shortest path from start to goal on the grid.

    g = steps taken so far, h = Manhattan distance to the goal (never too big,
    so the path found is guaranteed shortest), f = g + h; lowest f goes first.
    Returns [start, ..., goal] or None if the goal can't be reached.
    """
    if start == goal:
        return [start]
    open_heap = [(manhattan(start, goal), 0, start)]
    came_from, best_g = {}, {start: 0}
    while open_heap:
        _, g, current = heapq.heappop(open_heap)
        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return path[::-1]
        if g > best_g.get(current, float("inf")):
            continue
        for n in neighbours(current):
            if not (0 <= n[0] < width and 0 <= n[1] < height):
                continue
            if n in blocked and n != goal:
                continue
            if g + 1 < best_g.get(n, float("inf")):
                best_g[n], came_from[n] = g + 1, current
                heapq.heappush(open_heap, (g + 1 + manhattan(n, goal), g + 1, n))
    return None


def shortest_path_to_food(start, food, blocked, width, height):
    """A* to each food; returns the shortest path found, or None."""
    best = None
    for f in sorted(food, key=lambda f: manhattan(start, f)):
        if best is not None and manhattan(start, f) >= len(best) - 1:
            break
        path = a_star(start, f, blocked, width, height)
        if path is not None and (best is None or len(path) < len(best)):
            best = path
    return best


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"Battlesnake running on http://localhost:{port}")
    app.run(host="0.0.0.0", port=port)