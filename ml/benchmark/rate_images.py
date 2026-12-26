"""Score the benchmark pictures in the browser, without knowing the method.

    python ml/benchmark/rate_images.py

Keys: 1 to 5 = score and go to the next picture, arrows = move, 0 = erase.
Every score is saved at once in results/ratings.csv: stop and come back any time.
The page is only visible from this computer.
"""

import argparse
import csv
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

RESULTS = Path(__file__).resolve().parents[2] / "results"
COLUMNS = ["rating_id", "picture", "rating"]

PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>Rate the pictures</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; height: 100vh; display: flex; flex-direction: column;
         align-items: center; gap: 12px; padding: 14px;
         font: 16px system-ui, sans-serif; background: #f3f4f6; color: #1f2937; }
  #bar { width: min(1280px, 100%); height: 8px; border-radius: 4px; background: #d1d5db; }
  #fill { height: 100%; width: 0; border-radius: 4px; background: #2563eb; }
  #top { width: min(1280px, 100%); display: flex; justify-content: space-between; }
  #picture { flex: 1; min-height: 0; max-width: 100%; object-fit: contain;
             background: white; border-radius: 8px; }
  .row { display: flex; gap: 8px; flex-wrap: wrap; justify-content: center; }
  button { font: inherit; padding: 10px 16px; border: 2px solid #9ca3af;
           border-radius: 8px; background: white; color: inherit; cursor: pointer; }
  button:hover { border-color: #2563eb; }
  button.chosen { background: #2563eb; border-color: #2563eb; color: white; }
  #message { min-height: 1.3em; margin: 0; }
  #message.error { color: #b91c1c; font-weight: 600; }
</style>
<div id="top"><span id="position"></span><span id="count"></span></div>
<div id="bar"><div id="fill"></div></div>
<img id="picture" alt="Photo before and after the removal">
<div class="row" id="scores"></div>
<div class="row">
  <button id="back">&larr; Back</button>
  <button id="erase">Erase (0)</button>
  <button id="next">Next &rarr;</button>
  <button id="todo">Next without score</button>
</div>
<p id="message"></p>
<script>
const LABELS = ["Bad", "Poor", "Fair", "Good", "Excellent"];
const get = id => document.getElementById(id);
let items = [], now = 0, busy = false;

function say(text, error = false) {
  get("message").textContent = text;
  get("message").className = error ? "error" : "";
}
function show(index) {
  now = Math.max(0, Math.min(items.length - 1, index));
  const item = items[now];
  const done = items.filter(i => i.rating).length;
  get("picture").src = "/picture/" + item.id;
  get("position").textContent = `Picture ${now + 1} of ${items.length}`;
  get("count").textContent = `${done} scored`;
  get("fill").style.width = 100 * done / items.length + "%";
  [...get("scores").children].forEach((button, i) =>
    button.classList.toggle("chosen", item.rating === i + 1));
  if (items[now + 1]) new Image().src = "/picture/" + items[now + 1].id;
}
function nextTodo() {
  const order = items.map((_, i) => (now + 1 + i) % items.length);
  const found = order.find(i => !items[i].rating);
  if (found === undefined) say("Everything is scored. You can close this page.");
  else show(found);
}
async function rate(rating) {
  if (busy) return;
  busy = true;
  const item = items[now];
  try {
    const answer = await fetch("/rate", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({id: item.id, rating}),
    });
    if (!answer.ok) throw new Error(await answer.text());
    item.rating = rating;
    say(rating ? `Saved: ${rating}` : "Score erased");
    show(rating ? now + 1 : now);
    if (items.every(i => i.rating))
      say("Everything is scored. You can close this page.");
  } catch (error) {
    say("NOT saved. Is the program still running? " + error.message, true);
  }
  busy = false;
}
LABELS.forEach((label, i) => {
  const button = document.createElement("button");
  button.textContent = `${i + 1} ${label}`;
  button.onclick = () => rate(i + 1);
  get("scores").append(button);
});
get("back").onclick = () => show(now - 1);
get("next").onclick = () => show(now + 1);
get("erase").onclick = () => rate(null);
get("todo").onclick = nextTodo;
document.onkeydown = event => {
  if (event.repeat || event.ctrlKey || event.metaKey || event.altKey) return;
  if (event.key === "ArrowLeft") show(now - 1);
  else if (event.key === "ArrowRight") show(now + 1);
  else if (event.key === "0") rate(null);
  else if ("12345".includes(event.key)) rate(Number(event.key));
};
fetch("/items").then(answer => answer.json()).then(data => {
  items = data;
  const first = items.findIndex(i => !i.rating);
  show(first < 0 ? 0 : first);
}).catch(error => say("Cannot load the pictures: " + error.message, true));
</script>
</html>
"""


class Ratings:
    """The pictures to score and ratings.csv, always kept identical."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.path = self.folder / "ratings.csv"
        self.lock = Lock()
        template = self.folder / "ratings_template.csv"
        if not template.exists():
            raise SystemExit(f"{template} not found: run run_benchmark.py first.")
        self.rows = {row["rating_id"]: row for row in self._read(template)}
        if self.path.exists():
            for row in self._read(self.path):
                if row["rating_id"] in self.rows:
                    self.rows[row["rating_id"]]["rating"] = row["rating"]

    @staticmethod
    def _read(path):
        with open(path, newline="", encoding="utf-8") as file:
            return list(csv.DictReader(file))

    def items(self):
        return [
            {"id": code, "rating": int(float(row["rating"])) if row["rating"] else None}
            for code, row in self.rows.items()
        ]

    def picture(self, code):
        return (self.folder / self.rows[code]["picture"]).read_bytes()

    def rate(self, code, rating):
        if code not in self.rows:
            raise ValueError("unknown picture")
        if rating is not None and (type(rating) is not int or not 1 <= rating <= 5):
            raise ValueError("a score is a whole number from 1 to 5")
        with self.lock:
            self.rows[code]["rating"] = "" if rating is None else str(rating)
            # Write then rename: a crash cannot leave a half-written file.
            partial = self.path.with_suffix(".part")
            with open(partial, "w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, COLUMNS)
                writer.writeheader()
                writer.writerows(self.rows.values())
            partial.replace(self.path)


def make_server(ratings, port):
    class Handler(BaseHTTPRequestHandler):
        def answer(self, body, kind="text/plain; charset=utf-8", status=200):
            body = body if isinstance(body, bytes) else body.encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            code = self.path.removeprefix("/picture/")
            if self.path == "/":
                self.answer(PAGE, "text/html; charset=utf-8")
            elif self.path == "/items":
                self.answer(json.dumps(ratings.items()), "application/json")
            elif code in ratings.rows:  # only known pictures, never any other file
                self.answer(ratings.picture(code), "image/jpeg")
            else:
                self.answer("not found", status=404)

        def do_POST(self):
            # Other web sites cannot send this type here without permission.
            if self.headers.get("Content-Type") != "application/json":
                return self.answer("JSON expected", status=415)
            try:
                length = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(length))
                ratings.rate(data["id"], data["rating"])
            except (ValueError, KeyError, TypeError) as error:
                return self.answer(str(error), status=400)
            self.answer("saved")

        def log_message(self, *_):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description="Score the pictures in the browser.")
    parser.add_argument("--folder", type=Path, default=RESULTS)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    server = make_server(Ratings(args.folder), args.port)
    address = f"http://127.0.0.1:{server.server_port}"
    print(f"Open {address}  (Ctrl+C to stop, every score is already saved)", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
