"""More of PArty's own standard library modules: bisect, heapq, keyword."""
import bisect
import heapq
import keyword
from heapq import heappop, heappush

# bisect
scores = [10, 20, 20, 30, 45]
print(bisect.bisect_left(scores, 20), bisect.bisect_right(scores, 20), bisect.bisect(scores, 5), bisect.bisect(scores, 99))
print(bisect.bisect_left(scores, 20, 2), bisect.bisect_right(scores, 30, 0, 3), bisect.bisect_left([], 1))
for value in [25, 5, 50, 20]:
    bisect.insort(scores, value)
bisect.insort_left(scores, 20)
print(scores)
names = ["bob", "eve"]
for name in ["dan", "al", "zed", "bob"]:
    bisect.insort(names, name)
print(names, bisect.bisect_left(names, "cy"), bisect.bisect(names, "bob"))
grades = "FDCBA"
print([grades[bisect.bisect([60, 70, 80, 90], s)] for s in [33, 99, 77, 70, 89, 90, 100]])

# heapq
heap = []
for n in [5, 3, 8, 1, 9, 2, 7]:
    heappush(heap, n)
print(heap, heappop(heap), heappop(heap), heap, heapq.heappushpop(heap, 4), heapq.heapreplace(heap, 6), heap)
data = [9, 4, 7, 1, 8, 2, 6, 3, 5, 0]
heapq.heapify(data)
print(data, [heappop(data) for _ in range(4)], data)
print(heapq.nsmallest(3, [5, 1, 4, 2, 3]), heapq.nlargest(2, [5, 1, 4, 2, 3]), heapq.nsmallest(9, [2, 1]))
tasks = []
heappush(tasks, (2, "write"))
heappush(tasks, (1, "plan"))
heappush(tasks, (3, "ship"))
heappush(tasks, (1, "idea"))
order = []
while tasks:
    priority, task = heappop(tasks)
    order.append(f"{priority}:{task}")
print(order)
words = ["pear", "fig", "apple", "kiwi"]
heapq.heapify(words)
print(words, heappop(words), heapq.heappushpop(words, "date"), words)
try:
    heappop([1][1:])
except IndexError as e:
    print("caught:", e)

# keyword
print(keyword.iskeyword("while"), keyword.iskeyword("While"), keyword.iskeyword("print"), "lambda" in keyword.kwlist)
print([w for w in ["if", "iff", "None", "none", "async", "match"] if keyword.iskeyword(w)], keyword.issoftkeyword("match"))
