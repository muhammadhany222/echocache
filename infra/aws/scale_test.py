"""Auto Scaling demonstration (rubric B6). Run from AWS CloudShell (has boto3 + your IAM credentials):
    python3 scale_test.py http://<alb-dns>:8000 --minutes 25 --concurrency 6
Sends uncached requests (mode=no_cache -> every request runs the LLM, i.e. CPU-heavy) through the ALB while
recording, every 30 s, the ASG desired/in-service instance count, request throughput and latency.
Writes scale_test.csv (+ uploads to S3 results/cloud_perf/ if --bucket is given)."""
import argparse, csv, json, random, threading, time, urllib.request
import boto3

QUESTIONS = [f"Explain topic number {i} about cloud computing in two sentences." for i in range(10000)]


def worker(api, stop, stats, lock):
    while not stop.is_set():
        q = random.choice(QUESTIONS) + f" ({random.random():.6f})"
        body = json.dumps({"prompt": q, "mode": "no_cache"}).encode()
        t = time.time()
        try:
            req = urllib.request.Request(f"{api}/ask", body, {"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=300).read(); ok = True
        except Exception:
            ok = False
        with lock:
            stats.append((time.time(), time.time() - t, ok))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("api"); ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--concurrency", type=int, default=6); ap.add_argument("--asg", default="echocache-asg")
    ap.add_argument("--bucket", default=None)
    a = ap.parse_args()
    asg = boto3.client("autoscaling")
    stop, stats, lock = threading.Event(), [], threading.Lock()
    ts = [threading.Thread(target=worker, args=(a.api, stop, stats, lock), daemon=True) for _ in range(a.concurrency)]
    for t in ts: t.start()
    rows, t0 = [], time.time()
    while time.time() - t0 < a.minutes * 60:
        time.sleep(30)
        g = asg.describe_auto_scaling_groups(AutoScalingGroupNames=[a.asg])["AutoScalingGroups"][0]
        inservice = sum(1 for i in g["Instances"] if i["LifecycleState"] == "InService")
        now = time.time()
        with lock:
            recent = [s for s in stats if s[0] > now - 30]
        r = dict(t_min=round((now - t0) / 60, 1), desired=g["DesiredCapacity"], in_service=inservice,
                 req_per_min=len(recent) * 2, ok_share=round(sum(s[2] for s in recent) / max(1, len(recent)), 2),
                 mean_latency_s=round(sum(s[1] for s in recent) / max(1, len(recent)), 1))
        rows.append(r); print(r, flush=True)
    stop.set()
    with open("scale_test.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if a.bucket:
        boto3.client("s3").upload_file("scale_test.csv", a.bucket, "results/cloud_perf/scale_test.csv")
    print("saved scale_test.csv")


if __name__ == "__main__":
    main()
