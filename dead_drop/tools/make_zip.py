"""Build the submission zip: agent.py + modules, trace.log, ml_report.md, README.md (+ pre-trained models).
Usage:  python tools/make_zip.py [out.zip]
The kit files (sim.py, maps/, data/) are not included; the scorer supplies its own."""
import os, sys, zipfile

INCLUDE = ["agent.py", "grid.py", "README.md", "ml_report.md", "roc.png", "trace.log", "requirements.txt",
           "kb/__init__.py", "kb/propositional.py", "kb/fol.py", "kb/resolution.py",
           "intel/__init__.py", "intel/classifier.py", "intel/threshold.py", "intel/cluster.py",
           "intel/regression.py", "intel/fuse.py", "intel/models.pkl",
           "ui/index.html", "ui/how.html", "ui/style.css", "ui/replay.js"]

def main(out="dead_drop_submission.zip"):
    missing = [f for f in INCLUDE if not os.path.exists(f)]
    if missing: sys.exit(f"missing files: {missing}")
    if "____" in open("README.md", encoding="utf-8").read():
        print("WARNING: README.md still has ____ placeholders (team name / roles)")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in INCLUDE: z.write(f, f)
    print(f"wrote {out} ({len(INCLUDE)} files, {os.path.getsize(out) // 1024} KB)")

if __name__ == "__main__":
    main(*sys.argv[1:])
