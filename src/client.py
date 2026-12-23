"""Python client for the local simulation console, standard library only."""
import json
from urllib.request import Request, urlopen


class Client:
    def __init__(self, port=8765):
        self.url = f"http://127.0.0.1:{int(port)}"

    def _request(self, path, data=None):
        body = None if data is None else json.dumps(data).encode()
        req = Request(self.url + path, body, {"Content-Type":"application/json"})
        with urlopen(req, timeout=120) as r:
            return r.read() if path.endswith(".jpg") else json.load(r)

    def reset(self, task, seed=0, model="sandbox", mode="code"):
        return self._request("/reset", dict(task=task, seed=seed, model=model, mode=mode))

    def state(self):
        return self._request("/state")

    def start(self):
        """Reveal a scored task and start the wall clock. Sandbox starts on reset."""
        return self._request("/start", {})

    def image(self, camera="view"):
        """Get main, side, or both at a single physics tick as one JPEG."""
        if camera not in ("view", "side", "pair"):
            raise ValueError("Use 'view', 'side' or 'pair'")
        return self._request(f"/{camera}.jpg")

    def run(self, code):
        """Submit multiple robot commands in one HTTP request."""
        return self._request("/code", {"code":code})

    def python(self, source):
        """Run a program on the Python console and inspect output and python_error."""
        return self._request("/python", {"code":source})

    def stop(self):
        """Stop a running program without submitting or resetting the scene."""
        return self._request("/stop", {})

    def finish(self, calls=None):
        return self._request("/finish", {"calls":calls})
