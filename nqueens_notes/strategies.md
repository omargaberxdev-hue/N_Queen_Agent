# Search and repair strategies
Board encoding: entry i = column (1..n) of the queen in row i+1, 0 = empty row.
Two queens in rows r1 < r2 attack each other if they share a column or |c1 - c2| == r2 - r1.

Backtracking: fill rows top to bottom. Keep three sets: used columns, used (r - c)
diagonals, used (r + c) diagonals. Try columns left to right; on a dead end, undo the
last row and try its next column.

Check your work: call check_partial after every few placements. It lists attacking row pairs.

Repair instead of restart: if only a few pairs conflict, move one queen of a conflicting
pair to a column that removes the conflict. Never throw away a nearly valid board.

Do not resubmit a board that was already rejected.
