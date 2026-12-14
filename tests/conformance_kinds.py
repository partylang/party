"""Syntax kinds PArty compiles without a lowering method of their own."""
ELSEWHERE = {"Nonlocal": "rewritten into cells before lowering (party/vals.py)",
             "FormattedValue": "the {...} of an f-string, in expr_JoinedStr",
             "Slice": "the a:b of a subscript, in expr_Subscript",
             "Starred": "*x in calls, assignment targets and list, tuple and set displays"}
