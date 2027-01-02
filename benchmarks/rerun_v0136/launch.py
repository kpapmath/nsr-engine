"""Launch the rerun lanes detached (setsid) so they outlive this shell."""
import os, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; REPO = H.parents[1]
RUN = Path(os.environ.get("NSR_RUN_DIR", H)).resolve()   # results + logs go here
for lane in sys.argv[1:]:
    (RUN / "logs").mkdir(parents=True, exist_ok=True)
    log = RUN / "logs" / f"lane{lane}.log"
    with log.open("ab") as fh:
        fh.write(f"\n=== launched {time.strftime('%Y-%m-%d %H:%M:%S')} lane {lane} ===\n".encode())
        p = subprocess.Popen(["/bin/sh", str(H / "lanes.sh"), lane], cwd=str(REPO), stdout=fh,
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    print(f"lane {lane}: pid {p.pid} -> {log}")
