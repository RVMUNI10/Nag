# Nag
BattleSnake Nag 1.0

## Test locally
```
pip install -r requirements.txt
python "Test snake.py"        # board tests
python main.py                # server on http://localhost:8000
```

Full local games with the official engine (needs Go):
```
go install github.com/BattlesnakeOfficial/rules/cli/battlesnake@latest
battlesnake play -W 11 -H 11 --name a --url http://localhost:8000 --name b --url http://localhost:8000 -v
```

## Go live on play.battlesnake.com

### 1. Deploy to Render (free, from this GitHub repo)
1. Sign in at https://render.com with GitHub.
2. New + → **Blueprint** → pick this repo. Render reads `render.yaml`.
   (Or New + → Web Service, build `pip install -r requirements.txt`,
   start `gunicorn -w 2 -b 0.0.0.0:$PORT main:app`, region Oregon.)
3. When it's live, open the URL (e.g. `https://nag-battlesnake.onrender.com`).
   You should see `{"apiversion":"1", ...}`.

Free Render instances sleep after 15 minutes idle and take ~30-60 s to wake.
Open the URL in a browser just before you start a game, or the first moves
may time out. A paid instance (or Railway / Fly.io) avoids this.

### 2. Register the snake
1. Log in at https://play.battlesnake.com.
2. **Battlesnakes → Create Battlesnake**, give it a name, paste the Render URL.
3. Use **Refresh** on the snake page to check the server responds.

### 3. Play
- **Create Game** → add your snake plus a few public snakes → Start.
- Watch the replay; the Render **Logs** tab shows each turn's mode, depth and time.
- Once it's solid, join the global **arena / leaderboard** from the snake's page.
