# CELL 23 | Run the additional analyses. Aggregate results only are written to OUTPUT_DIR/extra_results
# Run Cell 22 first. Cell 22 must end with the line "Written to /content/private_exports".
# Needs three names from the main notebook: OUTPUT_DIR, N_BOOT (1000 in the manuscript) and RANDOM_SEED (2026 in the manuscript).
# REPO_DIR is the folder that holds this repository. In Colab:  !git clone <repository URL> /content/icu-diabetes-lab-complications
# A full run takes roughly 10 to 25 minutes with 1,000 resamples. Leave the tab open.
import os, sys, subprocess, shutil
print("Cell 23 started", flush=True)

for _need in ("OUTPUT_DIR", "N_BOOT", "RANDOM_SEED"):
    if _need not in globals():
        raise RuntimeError(f"'{_need}' is not defined. Run the setup cells of the main notebook first.")
REPO_DIR = globals().get("REPO_DIR", "/content/icu-diabetes-lab-complications")
EXPORT_DIR = globals().get("EXPORT_DIR", "/content/private_exports")
SCRIPT_PATH = os.path.join(REPO_DIR, "additional_analyses", "additional_analyses.py")
RESULT_DIR = os.path.join(OUTPUT_DIR, "extra_results")

if not os.path.exists(SCRIPT_PATH):
    raise RuntimeError(f"{SCRIPT_PATH} was not found. Clone the repository into {REPO_DIR} or set REPO_DIR.")
for _f in ("mimic.csv", "nwicu.csv", "eicu.csv", "cutoffs.json"):
    if not os.path.exists(os.path.join(EXPORT_DIR, _f)):
        raise RuntimeError(f"{_f} is not in {EXPORT_DIR}. Run Cell 22 first and wait until it prints 'Written to'.")
os.makedirs(RESULT_DIR, exist_ok=True)

cmd = [sys.executable, "-u", SCRIPT_PATH,
       "--mimic", f"{EXPORT_DIR}/mimic.csv", "--nwicu", f"{EXPORT_DIR}/nwicu.csv", "--eicu", f"{EXPORT_DIR}/eicu.csv",
       "--cutoffs", f"{EXPORT_DIR}/cutoffs.json", "--out", RESULT_DIR, "--n-boot", str(N_BOOT), "--seed", str(RANDOM_SEED)]
print("Running the analyses. Progress lines appear below; this takes a while ...", flush=True)
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for _line in proc.stdout:
    print(_line, end="", flush=True)
if proc.wait() != 0:
    raise RuntimeError("The analysis script stopped. Read the message printed just above.")

print("\nFinished. Aggregate result tables:", ", ".join(sorted(os.listdir(RESULT_DIR))))
_zip = shutil.make_archive(os.path.join(os.path.dirname(RESULT_DIR), "extra_results"), "zip", RESULT_DIR)
print("Zipped to", _zip, flush=True)
try:
    from google.colab import files
    files.download(_zip)
except Exception as _e:
    print("Automatic download did not start (" + str(_e) + "). In Colab, open the Files panel, find the zip and download it.")
print("Share only this zip of aggregate tables. Never share the private_exports folder; delete it when you have finished: shutil.rmtree(EXPORT_DIR)")
