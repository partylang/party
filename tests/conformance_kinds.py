"""Syntax kinds PArty compiles without a lowering method of their own."""
ELSEWHERE = {"Nonlocal": "rewritten into cells before lowering (party/vals.py)",
             "FormattedValue": "the {...} of an f-string, in expr_JoinedStr",
             "Slice": "the a:b of a subscript, in expr_Subscript",
             "Starred": "*x in calls, assignment targets and list, tuple and set displays",
             "TryStar": "except*, rewritten into an ordinary try before lowering (party/vals.py)",
             "TemplateStr": "t\"...\", rewritten into a Template(...) call before lowering (party/vals.py)",
             "Interpolation": "the {...} of a template string, likewise"}
