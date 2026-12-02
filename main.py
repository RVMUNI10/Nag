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
ATTACK_LENGTH = 10       # from this length food stops being the priority
PRESSURE_LENGTH = 7      # from this length attacking is allowed (7-9: food + attack)
ATTACK_MARGIN = 2        # only attack snakes at least this much shorter
HUNGRY_HEALTH = 45       # below this health: food first, no attacking
MAX_LENGTH_SHARE = 0     # optional hard cap = board squares / this (0 = off;
                         # tested: a hard cap of 20 lost head-to-heads to longer snakes)
EXCESS_LENGTH_PENALTY = 60   # per segment above the target length (from 10 up)

LATENCY_BUFFER_MS = 150  # time kept back for the network
# Max thinking time per move. Lower it on a weak host, e.g. THINK_MS=150.
THINK_MS = int(os.environ.get("THINK_MS", 300))
EARLY_STOP = os.environ.get("EARLY_STOP", "1") == "1"
EARLY_STOP_FACTOR = 0.6  # <1 = optimistic guess, so we rarely skip a depth
MAX_GROWTH = 6.0
MAX_DEPTH = 30           # hard cap on search depth
SEARCH_RADIUS = 7        # enemies further than this are never treated as attackers
MAX_ADVERSARIES = int(os.environ.get("MAX_ADVERSARIES", 2))  # nearest enemies searched
                         # as attackers; the rest get a quick predicted move

# How much each thing matters in each mode
#   hungry       health < 45           -> food first, never attack
#   grow         length < 7            -> food first
#   grow_attack  length 7-9            -> food still first, attack snakes 2+ shorter
#   attack       length >= 10          -> attack snakes 2+ shorter
#   pressure     length >= 10, nobody 2+ shorter -> squeeze, no head attacks
#   endgame      multi-snake game, one enemy left -> full attack: circle it, cut
#                its space, trap it; no eating until health < 45
#   con_edge     Constrictor, not yet at a wall -> head for the nearest wall
#   con_trap     Constrictor, reached a wall    -> take space, trap enemies
# hazpush: reward for an enemy standing in a hazard (pushes them into it)
WEIGHTS = {
    #               space terr squeeze hunt chase avoid food length health edge hazpush
    "hungry":      dict(space=10, terr=2,  squeeze=0,  hunt=0,  chase=0, avoid=400, food=60, length=150, health=25, edge=0,   hazpush=0),
    "grow":        dict(space=10, terr=3,  squeeze=2,  hunt=0,  chase=0, avoid=400, food=25, length=300, health=3,  edge=0,   hazpush=20),
    "grow_attack": dict(space=10, terr=4,  squeeze=3,  hunt=25, chase=0, avoid=350, food=25, length=250, health=3,  edge=0,   hazpush=25),
    "pressure":    dict(space=10, terr=8,  squeeze=8,  hunt=0,  chase=6, avoid=300, food=4,  length=60,  health=2,  edge=0,   hazpush=30),
    "attack":      dict(space=10, terr=6,  squeeze=6,  hunt=40, chase=0, avoid=300, food=2,  length=30,  health=2,  edge=0,   hazpush=30),
    "endgame":     dict(space=10, terr=12, squeeze=12, hunt=40, chase=8, avoid=300, food=8, length=30,  health=2,  edge=0,   hazpush=30),
    "con_edge":    dict(space=10, terr=6,  squeeze=4,  hunt=0,  chase=0, avoid=400, food=0,  length=0,   health=0,  edge=300, hazpush=0),
    "con_trap":    dict(space=10, terr=12, squeeze=10, hunt=0,  chase=0, avoid=400, food=0,  length=0,   health=0,  edge=0,   hazpush=0),
}
HAZARD_SELF = 40         # x hazard damage: cost of our head standing in a hazard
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


# How many snakes each game started with (to spot "one enemy left" endgames)
GAME_START_SNAKES = {}


def remember_start_snakes(game):
    gid = game.get("game", {}).get("id")
    n = len(game.get("board", {}).get("snakes", []))
    if gid is not None:
        GAME_START_SNAKES[gid] = max(GAME_START_SNAKES.get(gid, 0), n)
        game["_start_snakes"] = GAME_START_SNAKES[gid]


@app.post("/start")
def start():
    remember_start_snakes(request.get_json())
    print("Game started")
    return "ok"


@app.post("/end")
def end():
    GAME_START_SNAKES.pop(request.get_json().get("game", {}).get("id"), None)
    print("Game over")
    return "ok"


@app.post("/move")
def move():
    started = time.perf_counter()        # start the clock before parsing JSON
    game = request.get_json()
    remember_start_snakes(game)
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
    __slots__ = ("id", "body", "health", "alive", "first_meal", "first_edge")

    def __init__(self, id_, body, health, alive=True, first_meal=None, first_edge=None):
        self.id, self.body, self.health, self.alive = id_, body, health, alive
        self.first_meal = first_meal      # search turn of first food eaten
        self.first_edge = first_edge      # search turn we first reached a wall

    @property
    def head(self):
        return self.body[0]

    @property
    def length(self):
        return len(self.body)

    def copy(self):
        return Snake(self.id, list(self.body), self.health, self.alive,
                     self.first_meal, self.first_edge)


class State:
    def __init__(self, width, height, snakes, food, hazards, hazard_damage, ply=0,
                 constrictor=False, full_search=False, start_snakes=0):
        self.width, self.height = width, height
        self.start_snakes = start_snakes      # snakes at the start of the game
        # Royale/Constrictor: search EVERY nearby enemy as an attacker (tested
        # stronger there); Standard: only the nearest MAX_ADVERSARIES.
        self.full_search = full_search
        self.constrictor = constrictor        # every snake grows every turn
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
        ruleset = game.get("game", {}).get("ruleset", {})
        settings = ruleset.get("settings", {})
        return cls(
            board["width"], board["height"], snakes,
            {(f["x"], f["y"]) for f in board["food"]},
            {(h["x"], h["y"]) for h in board.get("hazards", [])},
            settings.get("hazardDamagePerTurn", 14),
            constrictor="constrictor" in ruleset.get("name", "").lower(),
            full_search=any(k in ruleset.get("name", "").lower()
                            for k in ("royale", "constrictor")) or bool(board.get("hazards")),
            start_snakes=game.get("_start_snakes", len(board["snakes"])),
        )

    def copy(self):
        return State(self.width, self.height,
                     {k: s.copy() for k, s in self.snakes.items()},
                     set(self.food), self.hazards, self.hazard_damage, self.ply,
                     self.constrictor, self.full_search, self.start_snakes)

    def on_edge(self, p):
        return p[0] in (0, self.width - 1) or p[1] in (0, self.height - 1)

    def edge_distance(self, p):
        return min(p[0], p[1], self.width - 1 - p[0], self.height - 1 - p[1])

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
            # In Constrictor tails never move, so the whole body stays blocked
            blocked.update(body if just_ate or self.constrictor else body[:-1])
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
        if new.constrictor:                  # Constrictor: grow every turn, full health
            s.body.append(s.body[-1])
            s.health = 101
            if s.first_edge is None and new.on_edge(s.head):
                s.first_edge = new.ply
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


def predict_move(state, snake, blocked=None):
    """Cheap guess for a non-attacking enemy: the safe move with the most free
    squares around it (hungry snakes lean toward the nearest food)."""
    if blocked is None:
        blocked = state.blocked_squares()
    best, best_score = None, None
    hungry = snake.health < 40 and state.food
    for m in legal_moves(state, snake, blocked):
        dx, dy = DIRECTIONS[m]
        p = (snake.head[0] + dx, snake.head[1] + dy)
        score = sum(1 for n in neighbours(p) if state.in_bounds(n) and n not in blocked)
        if hungry:
            score -= min(manhattan(p, f) for f in state.food) * 0.5
        if best_score is None or score > best_score:
            best, best_score = m, score
    return best or "up"


def legal_moves(state, snake, blocked=None):
    """Moves that don't hit a wall or a body right away (fallback: any move)."""
    if blocked is None:
        blocked = state.blocked_squares()
    hx, hy = snake.head
    moves = [m for m, (dx, dy) in DIRECTIONS.items()
             if state.in_bounds((hx + dx, hy + dy)) and (hx + dx, hy + dy) not in blocked]
    return moves or ["up"]


# ---------------- Mode selection (your strategy) ----------------

class Plan:
    def __init__(self, mode, targets, start_opponents, length_target=None):
        self.mode = mode
        self.targets = targets                 # ids of snakes we may attack
        self.start_opponents = start_opponents
        self.w = dict(WEIGHTS[mode])
        # From length 10 (attack/pressure): only grow to `length_target`.
        # Longer bodies just trap themselves at the end of the game.
        self.length_target = length_target
        if length_target is not None:
            self.w["food"] = 0


def pick_plan(state, me_id):
    me = state.snakes[me_id]
    opps = [s for s in state.alive() if s.id != me_id]

    if state.constrictor:
        # Phase 1: get to a wall. Phase 2 (any part of our body touched a wall,
        # and in Constrictor the body never moves): take space and trap enemies.
        reached_wall = any(state.on_edge(p) for p in me.body)
        return Plan("con_trap" if reached_wall else "con_edge", set(), len(opps))

    targets = {o.id for o in opps if me.length >= o.length + ATTACK_MARGIN}
    if me.health < HUNGRY_HEALTH:
        mode = "hungry"                        # food first, never attack
    elif state.start_snakes >= 3 and len(opps) == 1:
        mode = "endgame"                       # last enemy standing: go for the kill
    elif me.length < PRESSURE_LENGTH:
        mode = "grow"
    elif me.length < ATTACK_LENGTH:
        mode = "grow_attack"                   # food first, attack 2+ shorter snakes
    else:
        mode = "attack" if targets else "pressure"
    if mode == "pressure" and opps:
        nearest = min(opps, key=lambda o: manhattan(me.head, o.head))
        if me.length < nearest.length:
            mode = "grow"                      # shorter than the nearest enemy -> grow
    hunting = mode in ("attack", "grow_attack", "endgame")
    length_target = None
    if mode in ("attack", "pressure", "endgame"):
        # Grow only to 2 longer than the longest enemy: enough to win
        # head-to-heads, without a huge body that traps itself.
        longest = max((o.length for o in opps), default=0)
        length_target = max(ATTACK_LENGTH, longest + ATTACK_MARGIN)
        if MAX_LENGTH_SHARE:
            length_target = min(length_target, max(ATTACK_LENGTH,
                                state.width * state.height // MAX_LENGTH_SHARE))
        if me.length < length_target:
            length_target = None               # still need to grow: keep eating
    return Plan(mode, targets if hunting else set(), len(opps), length_target)


# ---------------- Evaluation of a position ----------------

def evaluate(state, me_id, plan):
    me = state.snakes[me_id]
    opps = [s for s in state.alive() if s.id != me_id]
    w = plan.w
    blocked = state.blocked_squares()
    score = 0

    # Space: never box ourselves in. Tail-aware: a body square counts as free
    # if we'd only get there after that part of the body has moved away.
    free_at = body_free_times(state)
    my_space = timed_space(state, me.head, free_at, limit=me.length * 3)
    if my_space < me.length:
        score -= SELF_TRAP_PENALTY - my_space * 1000
    score += my_space * w["space"]

    # Territory: squares we reach before anyone else (Voronoi).
    # Hazard squares don't count, so we value SAFE ground for ourselves and
    # squeezing enemies' safe ground pushes them toward the hazards.
    territory = voronoi(state, blocked, state.hazards)
    score += territory.get(me_id, 0) * w["terr"]

    # Constrictor phase 1: head for the nearest wall, the sooner the better
    if w["edge"]:
        if me.first_edge is not None:
            score += (MAX_DEPTH + 1 - me.first_edge) * w["edge"]
        else:
            score -= state.edge_distance(me.head) * w["edge"]

    longest_opp = max((o.length for o in opps), default=0)
    nearest_dist = None
    for o in opps:
        dist = manhattan(me.head, o.head)
        nearest_dist = dist if nearest_dist is None else min(nearest_dist, dist)

        # Trapping: enemy sealed in a pocket smaller than its body
        o_space = timed_space(state, o.head, free_at, limit=o.length * 2)
        if o_space < o.length:
            score += TRAP_BONUS
        score -= territory.get(o.id, 0) * w["squeeze"]

        if o.id in plan.targets and me.length >= o.length + ATTACK_MARGIN:
            score -= dist * w["hunt"]                   # attack: get to its head
        elif o.length >= me.length and dist <= 2:
            score -= (3 - dist) * w["avoid"]            # too close to a big head

        # Hazards: reward enemies standing in them (more when they're weak)
        if w["hazpush"] and o.head in state.hazards:
            score += w["hazpush"] * state.hazard_damage * (2 if o.health < 50 else 1)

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
    if plan.length_target is not None:
        # Long enough: extra length is a cost, not a bonus (don't eat for nothing)
        score += plan.length_target * w["length"]
        score -= max(0, me.length - plan.length_target) * EXCESS_LENGTH_PENALTY
    else:
        score += me.length * w["length"]
        if me.length <= longest_opp + 1:
            score += me.length * w["length"] // 2
    score += me.health * w["health"]
    if me.head in state.hazards:                        # keep ourselves safe
        score -= HAZARD_SELF * state.hazard_damage * (2 if me.health < 50 else 1)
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
        enemies = sorted((o for o in state.alive() if o.id != self.me_id),
                         key=lambda o: manhattan(o.head, me.head))
        limit = len(enemies) if state.full_search else MAX_ADVERSARIES
        active = [o for o in enemies[:limit]
                  if manhattan(o.head, me.head) <= SEARCH_RADIUS]
        # Everyone else makes one predicted move instead of every possible one:
        # far fewer combinations, so the search sees more turns ahead.
        blocked = state.blocked_squares()
        predicted = {} if state.full_search else {
            o.id: predict_move(state, o, blocked) for o in enemies if o not in active}
        options = []
        for o in active:
            ms = legal_moves(state, o, blocked)
            # Try moves toward us first: they're the dangerous ones (faster pruning)
            ms.sort(key=lambda m: manhattan(
                (o.head[0] + DIRECTIONS[m][0], o.head[1] + DIRECTIONS[m][1]), me.head))
            options.append(ms)

        worst = float("inf")
        for combo in itertools.product(*options):
            if time.perf_counter() > self.deadline:
                raise OutOfTime
            moves = {self.me_id: my_move}
            moves.update(predicted)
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

_ADJ_CACHE = {}


def adjacency(width, height):
    """For each square, its on-board neighbours (built once per board size)."""
    adj = _ADJ_CACHE.get((width, height))
    if adj is None:
        adj = {}
        for x in range(width):
            for y in range(height):
                adj[(x, y)] = tuple(n for n in ((x, y + 1), (x, y - 1), (x - 1, y), (x + 1, y))
                                    if 0 <= n[0] < width and 0 <= n[1] < height)
        _ADJ_CACHE[(width, height)] = adj
    return adj


def neighbours(p):
    x, y = p
    return ((x, y + 1), (x, y - 1), (x - 1, y), (x + 1, y))


def space_around(state, start, blocked, limit):
    """How many free squares can be reached from `start` (not counting start)."""
    if not state.in_bounds(start):
        return 0
    adj = adjacency(state.width, state.height)
    seen, queue, count = {start}, deque([start]), 0
    while queue and count < limit:
        for n in adj[queue.popleft()]:
            if n not in seen and n not in blocked:
                seen.add(n)
                count += 1
                queue.append(n)
    return count


def body_free_times(state):
    """For each body square: how many turns until it's free (tail end first)."""
    free_at = {}
    for sn in state.alive():
        n = len(sn.body)
        stays = state.constrictor                  # Constrictor tails never move
        for i, p in enumerate(sn.body):
            t = 10_000 if stays else n - i
            if free_at.get(p, 0) < t:
                free_at[p] = t
    return free_at


def timed_space(state, start, free_at, limit):
    """Like space_around, but a body square is passable if we reach it no
    earlier than the turn that body part moves away (escaping via tails)."""
    if not state.in_bounds(start):
        return 0
    adj = adjacency(state.width, state.height)
    seen, queue, count = {start}, deque([(start, 0)]), 0
    while queue and count < limit:
        c, d = queue.popleft()
        for n in adj[c]:
            if n in seen:
                continue
            t = free_at.get(n)
            if t is not None and d + 1 < t:
                continue
            seen.add(n)
            count += 1
            queue.append((n, d + 1))
    return count


def voronoi(state, blocked, skip=frozenset()):
    """Count, for each snake, the squares it can reach before any other snake.
    Squares in `skip` (hazards) are passed through but not counted."""
    adj = adjacency(state.width, state.height)
    owner, dist, queue = {}, {}, deque()
    for sn in state.alive():
        owner[sn.head], dist[sn.head] = sn.id, 0
        queue.append(sn.head)
    while queue:
        c = queue.popleft()
        o = owner[c]
        if o is None or c not in adj:
            continue                                # contested square
        dn = dist[c] + 1
        for n in adj[c]:
            if n in blocked:
                continue
            d = dist.get(n)
            if d is None:
                dist[n], owner[n] = dn, o
                queue.append(n)
            elif d == dn and owner[n] is not None and owner[n] != o:
                owner[n] = None                     # reached at the same time: nobody's
    counts = {}
    for p, o in owner.items():
        if o is not None and dist[p] > 0 and p not in skip:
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
    adj = adjacency(width, height)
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
        for n in adj.get(current, ()):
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