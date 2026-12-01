"""
Test your Battlesnake without a server or the website.

Put this file in the same folder as main.py, then run:
    python test_snake.py

Each test draws a small board, asks your snake for a move,
and checks it didn't pick a move that would kill it.

Board key:
    0 1 2 3 ...  = your snake (0 is the head, then each body segment in order)
    a b c d ...  = enemy snake (a is the head, then its body in order)
    *            = food
    .            = empty
"""

from main import choose_move, a_star


def board_from_picture(picture, health=100):
    """Turn an ASCII picture into the JSON the game engine would send."""
    rows = [r.strip() for r in picture.strip().splitlines()]
    height, width = len(rows), len(rows[0])
    food, me, enemy = [], {}, {}
    for row_index, row in enumerate(rows):
        y = height - 1 - row_index          # the top row is the highest y
        for x, ch in enumerate(row):
            if ch == "*":
                food.append({"x": x, "y": y})
            elif ch.isdigit():
                me[int(ch)] = {"x": x, "y": y}
            elif ch.isalpha():
                enemy[ch] = {"x": x, "y": y}

    def snake(id_, parts, hp):
        body = [parts[k] for k in sorted(parts)]
        return {"id": id_, "health": hp, "length": len(body),
                "head": body[0], "body": body}

    you = snake("me", me, health)
    snakes = [you]
    if enemy:
        snakes.append(snake("enemy", enemy, 100))
    return {
        "turn": 1,
        "board": {"width": width, "height": height, "food": food, "snakes": snakes},
        "you": you,
    }


TESTS = [
    {
        "name": "Doesn't drive into the wall",
        "picture": """
            012..
            .....
            .....
        """,
        "bad": {"up", "left", "right"},   # up/left = off the board, right = own body
    },
    {
        "name": "Doesn't bite its own body",
        "picture": """
            .....
            .234.
            .105.
            ...6.
        """,
        "bad": {"up", "left", "right"},   # only down is free
    },
    {
        "name": "Avoids a head-to-head with a bigger snake",
        "picture": """
            ......
            abcd..
            ......
            012...
            ......
        """,
        "bad": {"up", "left", "right"},   # up = enemy head could land there too
    },
    {
        "name": "Doesn't enter a dead-end pocket",
        "picture": """
            .345...
            .2.6...
            .107...
            .......
            .......
        """,
        "bad": {"up", "left"},            # up leads into a 1-square trap
    },
    {
        "name": "Goes for food when hungry",
        "picture": """
            .....
            *01..
            ..2..
            .....
        """,
        "health": 10,
        "bad": {"up", "down", "right"},   # only left reaches the food
    },
    {
        "name": "A*: takes the real shortest way around a wall to food",
        "picture": """
            .......
            ...a...
            ...b...
            *..c.01
            ...d...
            ...e...
            ...f...
        """,
        "health": 10,
        # The top route is 11 steps (starves at health 10). The enemy's tail
        # retreats each turn, so the search finds a shorter way below.
        "bad": {"right"},
    },
]


def show(picture):
    for line in picture.strip().splitlines():
        print("      " + line.strip())


def run():
    passed = 0
    for test in TESTS:
        game = board_from_picture(test["picture"], test.get("health", 100))
        move = choose_move(game)
        ok = move not in test["bad"]
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  {test['name']}  -> moved {move}")
        if not ok:
            show(test["picture"])
    print(f"\n{passed}/{len(TESTS)} tests passed")


def test_a_star():
    """Check A* finds the true shortest path, going around obstacles."""
    print("\nA* path tests")
    checks = []

    # Open 5x5 board: corner to corner is 8 steps
    path = a_star((0, 0), (4, 4), set(), 5, 5)
    checks.append(("Open board, corner to corner = 8 steps", len(path) - 1 == 8))

    # Wall at x=2 from y=0..3, gap only at the top (y=4)
    wall = {(2, 0), (2, 1), (2, 2), (2, 3)}
    path = a_star((0, 0), (4, 0), wall, 5, 5)
    checks.append(("Goes around a wall (4 up + 4 across + 4 down = 12)",
                   path is not None and len(path) - 1 == 12))
    checks.append(("Path never steps on the wall",
                   path is not None and not (set(path) & wall)))
    checks.append(("Each step moves exactly one square",
                   all(abs(a[0]-b[0]) + abs(a[1]-b[1]) == 1
                       for a, b in zip(path, path[1:]))))

    # Goal completely sealed off
    sealed = {(3, 4), (4, 3)}
    checks.append(("Returns None when the goal can't be reached",
                   a_star((0, 0), (4, 4), sealed, 5, 5) is None))

    passed = 0
    for name, ok in checks:
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    print(f"{passed}/{len(checks)} A* tests passed")


if __name__ == "__main__":
    run()
    test_a_star()