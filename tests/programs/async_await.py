# async def, await, async with, async for, and asyncio's run, sleep, gather and create_task
import asyncio
from asyncio import gather, sleep


class Resource:
    def __init__(self, name):
        self.name = name
        self.log = []

    async def __aenter__(self):
        self.log.append("open " + self.name)
        await asyncio.sleep(0.001)
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await asyncio.sleep(0.001)
        self.log.append("close " + self.name)

    async def read(self, n):
        await asyncio.sleep(0.001 * n)
        return self.name * n


async def numbers(n):
    for i in range(n):
        yield i * i


async def worker(name, delay, times):
    for i in range(times):
        print(name, "step", i)
        await asyncio.sleep(delay)
    return len(name) * times


async def add(a, b):
    return a + b


async def ticker(log, label, n):
    for i in range(n):
        log.append(f"{label}{i}")
        await sleep(0)


async def countdown(n):
    total = 0
    while await add(n, 0) > 0:
        total += n
        n -= 1
    return total


async def main():
    print("start")
    results = await asyncio.gather(worker("a", 0.02, 3), worker("bb", 0.03, 2))
    print("gathered", results)
    task = asyncio.create_task(worker("ccc", 0.01, 2))
    print("task started")
    await asyncio.sleep(0.05)
    value = await task
    print("task gave", value, await add(value, 1) * 2, await add("x", "y"))
    await gather(worker("quiet", 0.0, 1), asyncio.sleep(0.01))

    log = []
    background = asyncio.create_task(ticker(log, "t", 3))
    await ticker(log, "m", 3)
    await background
    print(log)

    async with Resource("r") as res:
        text = await res.read(3)
        print("read", text, res.log)
    print(res.log)

    squares = []
    async for n in numbers(5):
        squares.append(n)
    print(squares, await countdown(4))

    jobs = [asyncio.create_task(add(i, i)) for i in range(4)]
    print(await asyncio.gather(*jobs))
    if await add(1, 1) == 2:
        print("two")
    return "done"


async def plain():
    return 7


print(asyncio.run(main()), asyncio.run(plain()))
asyncio.run(worker("last", 0.0, 2))
