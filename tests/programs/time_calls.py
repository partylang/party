# Values must survive calls into the clock (the system call once wrote into
# whatever the third argument register pointed at).
import time

seen = []
for name in ["first", "second", "third"]:
    start = time.perf_counter()
    stamp = time.time()
    elapsed = time.perf_counter() - start
    seen.append(f"{name:<8}|")
    print(f"{name:<8}|", name, elapsed >= 0.0, stamp > 1.7e9, time.time_ns() > 0)
print(seen)
