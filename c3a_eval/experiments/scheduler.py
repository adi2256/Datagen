"""Memory-aware job runner for run_eval.py (replaces queue.sh when plug-in and GAN jobs are mixed).

usage: python experiments/scheduler.py JOBFILE [--budget-gb 13] [--max-procs 4] [--log-dir DIR]
Job file lines: "PART SPLIT ARM..." (as queue.sh), run in file order. Plug-in jobs are counted as
4.5 GB, others as 2.8 GB. Already running run_eval.py processes (also ones started elsewhere) count
toward the budget. A job is started only when it fits.
"""
import os, sys, time, subprocess, argparse

EVAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cost(args):
    return 4.5 if "plugin" in args else 2.8


def running():
    out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout.splitlines()
    return [l for l in out if "experiments/run_eval.py" in l and l.startswith("python")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs"); ap.add_argument("--budget-gb", type=float, default=13.0)
    ap.add_argument("--max-procs", type=int, default=4); ap.add_argument("--log-dir", default=os.path.expanduser("~/logs"))
    ap.add_argument("--data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "c3a_generator", "data", "wt5_board5.npz"))
    a = ap.parse_args()
    jobs = [l.split() for l in open(a.jobs) if l.strip() and not l.startswith("#")]
    os.makedirs(a.log_dir, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1")
    while jobs:
        r = running()
        used = sum(cost(l) for l in r)
        part, split, *arms = jobs[0]
        c = cost(" ".join(arms))
        if len(r) < a.max_procs and used + c <= a.budget_gb:
            cmd = ["python", "-W", "ignore", os.path.join(EVAL, "experiments", "run_eval.py"), a.data,
                   os.path.join(EVAL, "results"), "--part", part, "--splits", split, "--arms", *arms, "--threads", "1"]
            subprocess.Popen(cmd, cwd=os.path.expanduser("~"), env=env, start_new_session=True,
                             stdout=open(os.path.join(a.log_dir, part + ".log"), "a"), stderr=subprocess.STDOUT)
            print(time.strftime("%H:%M:%S"), "started", part, flush=True)
            jobs.pop(0)
            time.sleep(20)
        else:
            time.sleep(30)
    print("all jobs started", flush=True)


if __name__ == "__main__":
    main()
