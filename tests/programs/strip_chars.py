s = "  xx--hello, world--xx  \n"
print(repr(s.strip()), repr(s.lstrip()), repr(s.rstrip()), repr(s.strip().strip("x")), repr(s.strip().strip("x-")),
      repr("0001230".lstrip("0")), repr("1.5000".rstrip("0")), repr("abc".strip("")), repr("aaa".strip("a")),
      repr("ébcé".strip("é")), repr("path/to/".rstrip("/")), repr(" a ".strip(" ")), "www.example.com".strip("w.com"))
chars = "xy"
print(repr("xyhixy".strip(chars)), repr("".strip("a")))
