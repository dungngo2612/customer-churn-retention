"""Build a clean, allowlisted Railway context. No local databases or credentials."""
from pathlib import Path
import shutil
import subprocess
import tempfile

root = Path(__file__).resolve().parents[2]
stage = Path(tempfile.mkdtemp(prefix="nhom10-railway-"))
paths = subprocess.check_output(
    ["git", "ls-files", "-z", "--", "src", "app-cua-toi/web", "data/telco_churn.csv",
     "artifacts/bundles/catboost-20261018T130222-seed42"], cwd=root
).decode().split("\0")
required = {"src/churn_retention/entrypoints/tabler/public_demo.py",
            "data/telco_churn.csv", "app-cua-toi/web/index.html",
            "artifacts/bundles/catboost-20261018T130222-seed42/model.pkl"}
if missing := required.difference(paths):
    raise RuntimeError(f"Missing tracked files: {sorted(missing)}")
for rel in filter(None, paths):
    source = root / rel
    if source.is_symlink() or source.suffix.lower() not in {
        ".py", ".csv", ".pkl", ".json", ".yaml", ".css", ".js", ".html", ".svg", ".ttf", ".txt"
    } and source.name != "LICENSE":
        raise ValueError(f"Unexpected file: {rel}")
    destination = stage / rel
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
for name in ("Dockerfile", "requirements-demo.txt", "railway.toml"):
    shutil.copyfile(Path(__file__).with_name(name), stage / name)
print(stage)
