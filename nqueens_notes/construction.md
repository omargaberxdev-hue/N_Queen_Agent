# Closed-form placement (works when n % 6 is NOT 2 or 3)
Let m = n if n is even, else n - 1.
Board = [2, 4, 6, ..., m] followed by [1, 3, 5, ..., m - 1]; if n is odd, append n.
Examples: n=6 ->; n=7 ->; n=10 ->.
If n % 6 is 2 or 3 (n = 8, 9, 14, 15, ...) this pattern has diagonal collisions.
Use backtracking, or start from the pattern and repair it with check_partial.
