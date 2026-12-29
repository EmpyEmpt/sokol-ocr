"""Measure the Sokol CLI in isolated, warm full-page sessions on this Mac."""

from contextlib import contextmanager
import hashlib
import json
import math
import os
import select
import statistics
import subprocess
import sys
import time

from interactive import materialize
import macos_resources as assets

# Each shape votes once. Blank is a false-positive guard, routes checks all readers.
CASES = ("mixed", "line", "panel", "dense")
GUARDS = ("blank", "routes")
REPEATS = 21
WARMUP = 3
GRAPH = "Interactive.mlpackage"
ROWS_GRAPH = "FastRows.mlpackage"


def probes():
    # Build and calibration must not cause font lookup or download prompts.
    images = assets.ROOT / "tools/mac_probes"
    return {
        **{k: images / (k + ".png") for k in CASES + ("blank",)},
        "routes": assets.ROOT / "tools/world/prewarm.png",
    }


def profile_args(policy):
    device = policy.removeprefix("interactive-").removeprefix("rows-")
    args = ["--angles", "--stream", "--device", device, "--world-packs", "SokolPacks"]
    if device != policy:
        args += ["--model", ROWS_GRAPH if policy.startswith("rows-") else GRAPH]
    return args


def semantic_digest(page):
    # Exclude floating-point confidences. Compare word and line rectangles, text,
    # reading order and tags, including the page-level language.
    lines = [
        [
            row["text"],
            row["rect"],
            row["language"],
            row["script"],
            [[word["text"], word["rect"]] for word in row["words"]],
        ]
        for row in page["lines"]
    ]
    content = [page["text"], page["language"], page["script"], lines]
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def response(pipe):
    # A model open or device driver can fail without producing a stream reply.
    end = time.monotonic() + 90
    data = bytearray()
    while not data.endswith(b"\n"):
        if not select.select([pipe], [], [], max(0, end - time.monotonic()))[0]:
            raise RuntimeError("no response in 90 s")
        block = os.read(pipe.fileno(), 65536)
        if not block:
            raise RuntimeError("reader stopped before a complete response")
        data.extend(block)
    return data


def settle(proc, home, panel):
    # Auto persists its device only once preparation finishes. Warm request
    # counts alone can reward accelerators for racing a still-cold CPU worker.
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        saved = list((home / "Library/Caches/sokol-ocr").glob("device-*"))
        if len(saved) == 1:
            choice = saved[0].read_text().strip()
            proc.stdin.write(panel)
            proc.stdin.flush()
            if json.loads(response(proc.stdout)).get("backend") == choice:
                return choice
        time.sleep(0.1)
    return None


def read(proc, name, request):
    started = time.perf_counter_ns()
    proc.stdin.write(request)
    proc.stdin.flush()
    payload = response(proc.stdout)
    elapsed = (time.perf_counter_ns() - started) / 1e6
    page = json.loads(payload)
    if page.get("id") != name or page.get("recognizer") != "sokol+local-packs" or not page.get("angles"):
        raise RuntimeError("invalid or unrouted read")
    if bool(page["lines"]) != (name != "blank"):
        raise RuntimeError(f"unexpected text coverage on {name}")
    return elapsed, page


def resident_kib(proc):
    # Snapshot after the last timed response while Core ML still retains
    # specialized graphs. No extra work runs inside the latency interval.
    try:
        value = int(subprocess.check_output(
            ["/bin/ps", "-p", str(proc.pid), "-o", "rss="],
            stderr=subprocess.DEVNULL, timeout=2,
        ))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return value if value > 0 else None


@contextmanager
def session(dist, home, messages, policy, startup):
    env = dict(
        PATH="/usr/bin:/bin",
        LANG="en_US.UTF-8",
        HOME=str(home),
        CFFIXED_USER_HOME=str(home),
        TMPDIR=str(home) + "/",
    )
    started = time.perf_counter_ns()
    with subprocess.Popen(
        [dist / "sokol", *profile_args(policy)],
        cwd=dist,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:
        try:
            record = {}
            for i in range(WARMUP):
                if i == WARMUP - 1 and policy == "auto":
                    record["auto_preference"] = settle(proc, home, messages["panel"])
                for name, request in messages.items():
                    read(proc, name, request)
                    if i == 0 and name == "mixed":
                        record["first_mixed_ms"] = (time.perf_counter_ns() - started) / 1e6
            startup.setdefault(policy, []).append(record)
            yield proc
            record["end_rss_kib"] = resident_kib(proc)
            proc.stdin.close()
            if proc.wait(timeout=10):
                raise RuntimeError("unsuccessful reader exit")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


class Samples:
    def __init__(self, strict):
        self.exact = {k: set() for k in CASES + GUARDS} if strict else {}
        self.times = {k: [] for k in CASES}
        self.signatures = {k: set() for k in CASES + GUARDS}
        self.routes = [0] * 8
        self.backends = set()
        self.counts = {}

    def add(self, name, elapsed, page):
        self.signatures[name].add(semantic_digest(page))
        if self.exact:
            # The four-width graph is optional. Reject even confidence drift
            # from Auto on any measured response, including the guard images.
            output = {key: page[key] for key in (
                "text", "lines", "language", "script", "language_confidence", "language_ambiguous",
            )}
            self.exact[name].add(hashlib.sha256(json.dumps(output, sort_keys=True).encode()).hexdigest())
        self.counts[name] = len(page["lines"])
        for route, n in enumerate(page["profile"]["expert_regions"]):
            self.routes[route] += n
        if name in self.times:
            self.times[name].append(elapsed)
            self.backends.add(page["backend"])

    def report(self):
        if not all(self.routes):
            raise RuntimeError("not all eight script routes were exercised")
        medians = {k: statistics.median(v) for k, v in self.times.items()}
        pooled = sorted(t for times in self.times.values() for t in times)
        return {
            "backends": sorted(self.backends),
            "line_counts": self.counts,
            "routed_regions": self.routes,
            "output_sha256": {k: sorted(v) for k, v in self.signatures.items()},
            "exact_sha256": {k: sorted(v) for k, v in self.exact.items()},
            "median_ms": medians,
            "p95_ms": pooled[math.ceil(0.95 * len(pooled)) - 1],
            "score_ms": statistics.geometric_mean(medians.values()),
            "samples_ms": self.times,
        }


def paired(auto, candidate, messages, reverse, strict):
    # One request at a time. Pair equal inputs, alternate who goes first, and
    # reverse the entire schedule to control for shared load and thermal drift.
    baseline, trial = Samples(strict), Samples(strict)
    pair = [(auto, baseline), (candidate, trial)]
    for i in range(REPEATS):
        k = i % len(CASES)
        for name in CASES[k:] + CASES[:k] + GUARDS:
            for proc, sample in pair[::-1] if (i % 2) != reverse else pair:
                try:
                    sample.add(name, *read(proc, name, messages[name]))
                except (RuntimeError, BrokenPipeError) as err:
                    if proc is auto:
                        raise ValueError(f"Auto failed: {err}") from err
                    raise
    return {"auto": baseline.report(), "candidate": trial.report()}


def stability(runs, preferences):
    baselines = [p["auto"] for passes in runs.values() for p in passes]
    if (
        not baselines
        or None in preferences
        or len(set(preferences)) != 1
        or any(t["backends"] != [preferences[0]] for t in baselines)
    ):
        return "Auto did not settle on one backend"
    reference = baselines[0]["output_sha256"]
    if any(len(digests) != 1 for digests in reference.values()) or any(
        t["output_sha256"] != reference for t in baselines
    ):
        return "Auto varied during measurement"
    return None


def decision(passes):
    if len(passes) != 2:
        return "missing paired measurements"
    exact = passes[0]["auto"]["exact_sha256"]
    if exact and (
        any(len(values) != 1 for values in exact.values())
        or any(run["exact_sha256"] != exact for pair in passes for run in pair.values())
    ):
        return "recognition output, including confidence, differed from Auto"
    for pair in passes:
        baseline, trial = pair["auto"], pair["candidate"]
        reference = baseline["output_sha256"]
        if trial["output_sha256"] != reference:
            return "text, geometry or language differed from Auto"
        if trial["score_ms"] > 0.95 * baseline["score_ms"]:
            return "less than 5% lower latency"
        if trial["p95_ms"] > 1.10 * baseline["p95_ms"]:
            return "pooled p95 regression over 10%"
        if any(trial["median_ms"][k] > 1.15 * baseline["median_ms"][k] for k in CASES):
            return "page median regression over 15%"
    return "eligible"


def choose_stream(eligible, startup):
    """Use retained memory to resolve latency differences under the 5% gate."""
    fastest = min(eligible, key=eligible.get, default="auto")
    if len(eligible) < 2:
        return fastest, fastest
    close = {k for k, ratio in eligible.items() if ratio <= 1.05 * eligible[fastest]}
    rss = {k: [r["end_rss_kib"] for r in startup[k]] for k in close}
    if any(len(values) != 2 or None in values for values in rss.values()):
        return fastest, fastest
    smaller = [
        k for k in close
        if all(a <= 0.95 * b for a, b in zip(rss[k], rss[fastest]))
    ]
    chosen = min(smaller, key=lambda k: (max(rss[k]), eligible[k], k), default=fastest)
    return chosen, fastest


def tune(dist, work, fast_rows=False):
    images = probes()
    messages = {
        name: (json.dumps({"id": name, "path": str(path)}) + "\n").encode() for name, path in images.items()
    }
    home = work / "home"
    (home / "Library/Caches").mkdir(parents=True)
    policies = ["coreml", "coreml-cpu", "coreml-gpu", "coreml-neural"]
    devices = tuple(policies)
    decisions = {"auto": "reference"}
    if assets.sha(materialize.DEFAULT_WEIGHTS) == materialize.FILES[materialize.WEIGHTS]:
        materialize.materialize(dist / GRAPH, materialize.DEFAULT_WEIGHTS)
        policies += ["interactive-" + policy for policy in policies]
    else:
        decisions["interactive"] = "different primary weights"
    if fast_rows:
        policies += ["rows-" + device for device in devices]
    runs = {policy: [] for policy in policies}
    startup = {}
    for reverse in (False, True):
        with session(dist, home, messages, "auto", startup) as auto:
            for policy in reversed(policies) if reverse else policies:
                if policy in decisions:
                    continue
                print(f"Comparing {policy} with Auto on synthetic PNGs...", file=sys.stderr, flush=True)
                try:
                    with session(dist, home, messages, policy, startup) as trial:
                        strict = policy.startswith("rows-")
                        runs[policy].append(paired(auto, trial, messages, reverse, strict))
                except (RuntimeError, subprocess.TimeoutExpired, BrokenPipeError) as err:
                    decisions[policy] = "unavailable: " + str(err)
    eligible = {}
    preferences = [s["auto_preference"] for s in startup["auto"]]
    warning = stability(runs, preferences)
    for policy, trials in runs.items():
        if policy not in decisions:
            decisions[policy] = warning or decision(trials)
            if decisions[policy] == "eligible":
                eligible[policy] = statistics.geometric_mean(
                    t["candidate"]["score_ms"] / t["auto"]["score_ms"] for t in trials
                )
    selected, fastest = choose_stream(eligible, startup)
    return {
        "selected": selected,
        "lowest_latency_ratio": fastest,
        "used_rss_tiebreak": selected != fastest,
        "decisions": decisions,
        "warmup_rounds": WARMUP,
        "timed_rounds": REPEATS,
        "timed_pages": CASES,
        "passes": runs,
        "startup": startup,
        "eligible_latency_ratios": eligible,
        "interactive_files": {str(k): v for k, v in materialize.FILES.items()},
        "probe_sha256": {k: assets.sha(v) for k, v in images.items()},
    }
