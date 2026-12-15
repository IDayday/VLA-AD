from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parents[2]
pool=root/"src/infra/pool_tasks.py"
for version, split, prio in [(1,"TEST",24),(2,"TEST",24),(2,"NAVHARD",25)]:
    name=f"clock-v{version}-{split.lower()}"
    args=[sys.executable,"-B",str(pool),"submit","--name",name,"--gpus","0","--cpus","52","--mem-gb","188","--priority",str(prio),
          "--timeout-seconds","6300","--require-status","results/projection/clock-smoke/acceptance.json=accepted"]
    for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        args+=["--env",f"{var}=1"]
    for path in ["score_clock.py","score_main.py","clock_policy.py","comparators.py","method.py"]:
        args+=["--code","src/projection/"+path]
    args+=["--code","src/operators.py","--","{python}","-B","src/projection/score_clock.py","--version",str(version),"--split",split,
           "--workers","48","--output","results/projection/"+name]
    subprocess.run(args,cwd=root,check=True,stdout=subprocess.DEVNULL)
    print("submitted",name,flush=True)
