"""
Customer Segmentation using K-Means Clustering
Artificial Intelligence Course Project - Group 3

Each customer is described by two features:
    - Annual Income (k$)
    - Spending Score (1-100)
K-Means groups customers with similar behaviour into K segments, so that a
business can target every segment with a suitable marketing strategy.

The algorithm is implemented from scratch using only the Python standard
library (no scikit-learn / NumPy needed).

Optional AI feature: the final segments are sent to Google Gemini, which
writes a customer persona and a marketing action for every segment. It needs
a free API key from https://aistudio.google.com/apikey, read from (in order):
    1. the GEMINI_API_KEY environment variable
    2. a .env file next to this program containing  GEMINI_API_KEY=your-key
    3. hidden input, when the program asks for it in a terminal
Without a key, the program uses its built-in rule-based strategies.

Run:  python3 kmeans_customer_segmentation.py
"""

import gc
import getpass
import json
import math
import os
import random
import ssl
import sys
import textwrap
import time
import urllib.error
import urllib.request

SEED = 42
DATASET_SIZES = [5, 10, 20]
DEFAULT_K = 3
K_VALUES = [2, 3, 4, 5]
ELBOW_K_RANGE = range(1, 9)
ELBOW_THRESHOLD = 0.05
SCALING_SIZES = [5, 10, 20, 100, 1000]
MAX_ITERATIONS = 100
TOLERANCE = 1e-4
TIMING_BATCHES = 5

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")
GEMINI_BACKUP_MODEL = "gemini-3.5-flash-lite"
BUSY_STATUS_CODES = {429, 500, 503}
GEMINI_URL = ("https://generativelanguage.googleapis.com/v1beta/models/"
              "{model}:generateContent")
GEMINI_TIMEOUT = 60
ENV_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
KEY_PLACEHOLDER = "paste-your-key-here"

# Typical customer groups (income, spending) used to generate realistic data
SEGMENT_PROFILES = [
    (25, 20),   # low income,  low spending
    (25, 80),   # low income,  high spending
    (55, 50),   # average customers
    (85, 85),   # high income, high spending
    (85, 15),   # high income, low spending
]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def generate_customers(n, seed=SEED):
    """Return a list of n customers, each one a dict {id, income, score}."""
    rng = random.Random(seed)
    customers = []
    for i in range(n):
        cx, cy = SEGMENT_PROFILES[i % len(SEGMENT_PROFILES)]
        income = round(min(max(rng.gauss(cx, 7), 15), 140))
        score = round(min(max(rng.gauss(cy, 7), 1), 100))
        customers.append({"id": f"C{i + 1:02d}", "income": income, "score": score})
    return customers


def to_points(customers):
    return [(c["income"], c["score"]) for c in customers]


# ---------------------------------------------------------------------------
# K-Means algorithm
# ---------------------------------------------------------------------------

def squared_distance(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def nearest_centroid(point, centroids):
    best_index, best_dist = 0, math.inf
    for j, c in enumerate(centroids):
        d = squared_distance(point, c)
        if d < best_dist:
            best_index, best_dist = j, d
    return best_index


def mean_point(points):
    count = len(points)
    return tuple(sum(values) / count for values in zip(*points))


def init_centroids(points, k, rng):
    """K-Means++ initialisation: spread the first centroids far apart."""
    centroids = [rng.choice(points)]
    while len(centroids) < k:
        d2 = [min(squared_distance(p, c) for c in centroids) for p in points]
        total = sum(d2)
        if total == 0:
            centroids.append(rng.choice(points))
            continue
        r = rng.uniform(0, total)
        acc = 0.0
        for p, weight in zip(points, d2):
            acc += weight
            if acc >= r:
                centroids.append(p)
                break
    return [tuple(map(float, c)) for c in centroids]


def kmeans(points, k, max_iterations=MAX_ITERATIONS, tol=TOLERANCE, seed=SEED):
    """Cluster points into k groups. Returns centroids, labels and statistics."""
    if not 1 <= k <= len(points):
        raise ValueError("k must be between 1 and the number of points")

    rng = random.Random(seed)
    centroids = init_centroids(points, k, rng)          # List of tuples

    for iteration in range(1, max_iterations + 1):
        # Step 1 - Assignment: each point goes to its nearest centroid
        labels = [nearest_centroid(p, centroids) for p in points]   # List
        clusters = {j: [] for j in range(k)}                        # Dictionary
        for p, label in zip(points, labels):
            clusters[label].append(p)

        # Step 2 - Update: each centroid moves to the mean of its points
        new_centroids = [mean_point(clusters[j]) if clusters[j] else centroids[j]
                         for j in range(k)]

        shift = max(math.sqrt(squared_distance(a, b))
                    for a, b in zip(centroids, new_centroids))
        centroids = new_centroids
        if shift <= tol:
            break

    labels = [nearest_centroid(p, centroids) for p in points]

    # Number clusters by centroid (income, then score) for readable output
    order = sorted(range(k), key=lambda j: centroids[j])
    new_index = {old: new for new, old in enumerate(order)}
    centroids = [centroids[j] for j in order]
    labels = [new_index[label] for label in labels]

    inertia = sum(squared_distance(p, centroids[label])
                  for p, label in zip(points, labels))
    sizes = [labels.count(j) for j in range(k)]
    return {"centroids": centroids, "labels": labels, "sizes": sizes,
            "inertia": inertia, "iterations": iteration}


# ---------------------------------------------------------------------------
# Interpretation of the segments
# ---------------------------------------------------------------------------

def level(value, low, high):
    return "Low" if value < low else "High" if value > high else "Medium"


def segment_name(centroid):
    income, score = centroid
    return f"{level(income, 40, 70)} income / {level(score, 35, 65)} spending"


STRATEGIES = {
    ("High", "High"): "VIP: loyalty program, premium offers",
    ("High", "Low"): "Potential: personalised promotions",
    ("Low", "High"): "Impulsive: discounts and bundles",
    ("Low", "Low"): "Budget: low-cost deals",
}


def strategy(centroid):
    key = (level(centroid[0], 40, 70), level(centroid[1], 35, 65))
    return STRATEGIES.get(key, "Standard: regular campaigns")


# ---------------------------------------------------------------------------
# AI insights with the Google Gemini API (needs an API key)
# ---------------------------------------------------------------------------

def read_env_file(path=ENV_FILE):
    """Return the NAME=value pairs of a .env file (empty if the file is missing)."""
    values = {}
    try:
        with open(path, encoding="utf-8") as env_file:
            for line in env_file:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                name, value = line.split("=", 1)
                name = name.strip()
                if name.startswith("export "):
                    name = name[len("export "):].strip()
                values[name] = value.strip().strip("'\"")
    except FileNotFoundError:
        pass
    return values


def get_api_key():
    """Read the key from GEMINI_API_KEY, then the .env file, or ask for it.

    The key is never written in the code or printed, so the source file can be
    shared safely; the .env file is excluded from Git by .gitignore.
    """
    key = (os.environ.get("GEMINI_API_KEY", "").strip()
           or read_env_file().get("GEMINI_API_KEY", ""))
    if key == KEY_PLACEHOLDER:
        key = ""
    if not key and sys.stdin.isatty():
        key = getpass.getpass("Enter your Gemini API key "
                              "(or press Enter to skip the AI feature): ").strip()
    return key or None


def build_prompt(n, result):
    lines = []
    for j, (income, score) in enumerate(result["centroids"]):
        lines.append(f"Cluster {j + 1}: {result['sizes'][j]} customers, average "
                     f"income {income:.1f}k$, average spending score "
                     f"{score:.1f}/100")
    return (
        "You are a marketing analyst. A K-Means model grouped "
        f"{n} shopping-mall customers by Annual Income (k$) and Spending Score "
        f"(1-100) into {len(result['centroids'])} segments:\n"
        + "\n".join(lines)
        + "\n\nFor every cluster write exactly one line in this format:\n"
        "Cluster <number> | <persona name, max 4 words> | "
        "<one marketing action, max 14 words>\n"
        "Plain text only, no markdown, no extra lines."
    )


def ssl_context():
    """Use certifi's certificates when installed: Python from python.org on
    macOS has no CA certificates until 'Install Certificates.command' is run."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def ask_gemini(prompt, api_key, model=GEMINI_MODEL):
    """Send the prompt to Gemini's REST API and return the generated text."""
    body = json.dumps({"contents": [{"role": "user",
                                     "parts": [{"text": prompt}]}]})
    request = urllib.request.Request(
        GEMINI_URL.format(model=model), data=body.encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key})
    with urllib.request.urlopen(request, timeout=GEMINI_TIMEOUT,
                                context=ssl_context()) as response:
        data = json.load(response)
    parts = data["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()


def ask_gemini_with_backup(prompt, api_key):
    """Try the main model, then the backup model if the first one is busy.

    Returns (model used, generated text).
    """
    models = [GEMINI_MODEL]
    if GEMINI_BACKUP_MODEL != GEMINI_MODEL:
        models.append(GEMINI_BACKUP_MODEL)
    for i, model in enumerate(models):
        try:
            return model, ask_gemini(prompt, api_key, model)
        except urllib.error.HTTPError as e:
            if e.code not in BUSY_STATUS_CODES or i == len(models) - 1:
                raise
            print(f"{model} is busy (HTTP {e.code}), trying {models[i + 1]} ...")


def parse_insights(text, k):
    """Turn 'Cluster N | persona | action' lines into {N: (persona, action)}."""
    insights = {}
    for line in text.splitlines():
        cells = [c.strip(" *-") for c in line.split("|")]
        if len(cells) == 3 and cells[0].lower().startswith("cluster"):
            number = "".join(ch for ch in cells[0] if ch.isdigit())
            if number and 1 <= int(number) <= k:
                insights[int(number)] = (cells[1], cells[2])
    return insights


def error_message(error):
    if isinstance(error, urllib.error.HTTPError):
        try:
            detail = json.load(error)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            detail = error.reason
        return f"HTTP {error.code}: {detail}"
    if isinstance(error, urllib.error.URLError):
        if "CERTIFICATE_VERIFY_FAILED" in str(error.reason):
            return ("SSL certificates are missing - on macOS run 'Install "
                    "Certificates.command' in your Python folder, or "
                    "'pip3 install certifi'")
        return f"network error: {error.reason}"
    return f"unexpected response: {error!r}"


# ---------------------------------------------------------------------------
# Timing helper
# ---------------------------------------------------------------------------

def timed_kmeans(points, k):
    """Run K-Means many times and return the result with its time per run (ms).

    Like Python's timeit, we keep the best batch average with the garbage
    collector paused, so background noise does not distort the comparison.
    """
    result = kmeans(points, k)
    repeats = max(5, 2000 // len(points))
    best = math.inf
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(TIMING_BATCHES):
            t0 = time.perf_counter()
            for _ in range(repeats):
                kmeans(points, k)
            best = min(best, (time.perf_counter() - t0) / repeats)
    finally:
        if gc_was_enabled:
            gc.enable()
    result["time_ms"] = best * 1000
    return result


def header(title):
    print("=" * 74)
    print(title)
    print("=" * 74)


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def part1_segment_customers():
    header(f"PART 1: Customer segmentation with K = {DEFAULT_K} "
           f"for 5, 10 and 20 customers")
    print("Features: Annual Income (k$) and Spending Score (1-100), "
          f"seed = {SEED}\n")

    results = {}
    for n in DATASET_SIZES:
        customers = generate_customers(n)
        result = timed_kmeans(to_points(customers), DEFAULT_K)
        results[n] = (customers, result)

        print(f"--- {n} customers, K = {DEFAULT_K} ---")
        columns = 2 if n > 10 else 1
        rows = math.ceil(n / columns)
        print("   " + "    ".join(["ID   Income  Score  Cluster"] * columns))
        for r in range(rows):
            cells = []
            for col in range(columns):
                i = r + col * rows
                if i < n:
                    c = customers[i]
                    cells.append(f"{c['id']:<5}{c['income']:>6}{c['score']:>7}"
                                 f"{result['labels'][i] + 1:>9}")
            print("   " + "    ".join(cells))

        print(f"\n   {'Cluster':<9}{'Size':<6}{'Centroid':<16}Segment")
        for j, centroid in enumerate(result["centroids"]):
            text = f"({centroid[0]:.1f}, {centroid[1]:.1f})"
            print(f"   {j + 1:<9}{result['sizes'][j]:<6}{text:<16}"
                  f"{segment_name(centroid)}")
        print(f"\n   Iterations: {result['iterations']}   "
              f"Inertia (WCSS): {result['inertia']:.2f}   "
              f"Time: {result['time_ms']:.4f} ms\n")
    return results


def part2_compare_k():
    header("PART 2: Effect of the number of clusters K (parameter)")
    print(f"{'Customers':<12}{'K':>3}{'Iterations':>13}{'Inertia (WCSS)':>17}"
          f"{'Avg dist':>11}{'Time (ms)':>12}")
    print("-" * 74)

    rows = []
    for n in DATASET_SIZES:
        points = to_points(generate_customers(n))
        for k in K_VALUES:
            if k > n:
                continue
            r = timed_kmeans(points, k)
            avg = math.sqrt(r["inertia"] / n)
            rows.append({"n": n, "k": k, "avg_dist": avg, **r})
            print(f"{n:<12}{k:>3}{r['iterations']:>13}{r['inertia']:>17.2f}"
                  f"{avg:>11.2f}{r['time_ms']:>12.4f}")
        print("-" * 74)
    return rows


def find_elbow(ks, inertias, threshold=ELBOW_THRESHOLD):
    """Smallest K after which one more cluster removes less than `threshold`
    of the total inertia (the inertia with K = 1)."""
    total = inertias[0]
    for i in range(len(ks) - 1):
        if (inertias[i] - inertias[i + 1]) / total < threshold:
            return ks[i]
    return ks[-1]


def part3_elbow_method():
    n = DATASET_SIZES[-1]
    header(f"PART 3: Elbow method - choosing the best K for {n} customers")
    points = to_points(generate_customers(n))
    ks = list(ELBOW_K_RANGE)
    inertias = [kmeans(points, k)["inertia"] for k in ks]

    print(f"{'K':>3}  {'Inertia (WCSS)':>15}")
    for k, inertia in zip(ks, inertias):
        bar = "#" * max(1, round(inertia / inertias[0] * 45))
        print(f"{k:>3}  {inertia:>15.2f}  {bar}")

    best_k = find_elbow(ks, inertias)
    print(f"\nElbow point: K = {best_k} (adding another cluster removes less "
          f"than {ELBOW_THRESHOLD:.0%} of the total inertia)")

    final = kmeans(points, best_k)
    print(f"\nFinal segments for {n} customers with K = {best_k}:")
    print(f"   {'Cluster':<9}{'Size':<6}{'Centroid':<16}{'Segment':<33}Strategy")
    for j, centroid in enumerate(final["centroids"]):
        text = f"({centroid[0]:.1f}, {centroid[1]:.1f})"
        print(f"   {j + 1:<9}{final['sizes'][j]:<6}{text:<16}"
              f"{segment_name(centroid):<33}{strategy(centroid)}")
    print()
    return {"ks": ks, "inertias": inertias, "best_k": best_k, "final": final}


def part4_scalability():
    header(f"PART 4: Scalability - execution time as the data grows (K = {DEFAULT_K})")
    print(f"{'Customers':>10}{'Iterations':>12}{'Time (ms)':>12}"
          f"{'Time / (n*k*i) (us)':>22}")
    print("-" * 56)

    rows = []
    for n in SCALING_SIZES:
        r = timed_kmeans(to_points(generate_customers(n)), DEFAULT_K)
        unit = r["time_ms"] * 1000 / (n * DEFAULT_K * r["iterations"])
        rows.append({"n": n, "unit_us": unit, **r})
        print(f"{n:>10}{r['iterations']:>12}{r['time_ms']:>12.4f}{unit:>22.4f}")
    print()
    return rows


def part5_analysis(k_rows, elbow, scaling):
    header("PART 5: Analysis of the results")

    for n in DATASET_SIZES:
        group = [r for r in k_rows if r["n"] == n]
        first, last = group[0], group[-1]
        drop = (1 - last["inertia"] / first["inertia"]) * 100
        print(f"- {n} customers: increasing K from {first['k']} to {last['k']} "
              f"reduced inertia by {drop:.1f}%")
        print(f"  and changed time from {first['time_ms']:.4f} ms "
              f"to {last['time_ms']:.4f} ms.")

    groups = len(SEGMENT_PROFILES)
    verdict = "matching" if elbow["best_k"] == groups else "while the data has"
    print(f"\n- The elbow method chose K = {elbow['best_k']} for "
          f"{DATASET_SIZES[-1]} customers, {verdict} the")
    print(f"  {groups} customer groups used to generate the data.")

    mid, large = scaling[-2], scaling[-1]
    per_iter_mid = mid["time_ms"] / mid["iterations"]
    per_iter_large = large["time_ms"] / large["iterations"]
    print(f"\n- From {mid['n']} to {large['n']} customers (x{large['n'] // mid['n']}):"
          f" iterations went {mid['iterations']} -> {large['iterations']},")
    print(f"  time per iteration grew x{per_iter_large / per_iter_mid:.1f} "
          f"and total time grew x{large['time_ms'] / mid['time_ms']:.1f}.")
    print("  Time per iteration grows almost linearly with n, as predicted by")
    print("  O(n * k * d); total time also depends on the number of iterations i.")
    print("  Small inputs look relatively slower because of fixed overhead.")
    print("- A larger K always lowers inertia, but too many clusters are hard")
    print("  to use in marketing; the elbow point balances accuracy and simplicity.")


def part6_ai_insights(elbow, api_key):
    n = DATASET_SIZES[-1]
    final = elbow["final"]
    k = len(final["centroids"])
    header(f"PART 6: AI marketing insights for the {k} final segments (Gemini API)")

    insights, error, seconds, model = {}, None, None, GEMINI_MODEL
    if api_key:
        print(f"Model: {GEMINI_MODEL}")
        print(f"Sending the {k} segment summaries (averages only, no personal "
              "data) to Gemini ...")
        t0 = time.perf_counter()
        try:
            model, text = ask_gemini_with_backup(build_prompt(n, final), api_key)
            insights = parse_insights(text, k)
            seconds = time.perf_counter() - t0
            if len(insights) != k:
                error = "the answer was not in the expected format"
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError,
                ValueError) as e:
            error = error_message(e)
        if error:
            print(f"Gemini request failed ({error}).")
            print("Falling back to the built-in rule-based strategies.\n")
        else:
            print(f"Answer received in {seconds:.1f} s\n")
    else:
        print("No API key found (no GEMINI_API_KEY in the environment or .env file).")
        print("Using the built-in rule-based strategies instead.")
        print("To enable: create a .env file with  GEMINI_API_KEY=your-key")
        print("Free key: https://aistudio.google.com/apikey\n")

    use_ai = bool(api_key) and not error
    rows = []
    for j, centroid in enumerate(final["centroids"], start=1):
        if use_ai:
            persona, action = insights[j]
        else:
            persona, _, action = strategy(centroid).partition(": ")
        rows.append({"cluster": j, "size": final["sizes"][j - 1],
                     "segment": segment_name(centroid),
                     "persona": persona, "action": action})
        print(f"Cluster {j}: {final['sizes'][j - 1]} customers, "
              f"{segment_name(centroid)}")
        print(f"   Persona : {persona}")
        print(textwrap.fill(action, width=72, initial_indent="   Action  : ",
                            subsequent_indent=" " * 13))
        print()
    print("Source: " + (f"Google Gemini ({model})" if use_ai
                        else "built-in rule-based strategies"))
    return {"use_ai": use_ai, "model": model, "error": error,
            "seconds": seconds, "rows": rows, "has_key": bool(api_key)}


def main():
    api_key = get_api_key()
    part1_segment_customers()
    k_rows = part2_compare_k()
    elbow = part3_elbow_method()
    scaling = part4_scalability()
    part5_analysis(k_rows, elbow, scaling)
    part6_ai_insights(elbow, api_key)


if __name__ == "__main__":
    main()
