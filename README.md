# Verso

*Finnish: sprout.*

**A newborn sheet of columns that grows its own long-range wires out of surprise. Give it little room and a long memory, and it develops a critical period.**

![Wiring, moving worlds, and what closes the window](figure.png)

## Where it comes from

- [CorticalTransformer](https://github.com/anttiluode/CorticalTransformer): connected columns, on a lattice fixed by hand.
- [Luotain2](https://github.com/anttiluode/Luotain2): what a rule fails to predict points to the missing connection.
- [Tottumus](https://github.com/anttiluode/Tottumus): surprise also tells you that a different rule is running.

Luotain2's long connections are shared by a whole field, so each frame gives thousands of looks at the same one. Here every wire is
individual: one sender, one receiver, one delay. That gives one look per moment, among about 197,000 possible wires.

## How it lives

256 columns are born with neighbour wires only. The world has hidden rules. Each rule switches on 24 long wires of its own, and the rule
changes about every 40 moments without notice.

| | |
|---|---|
| **Day** | every column predicts its next moment, guessing from past surprise which rule is running |
| **Night: sort** | it replays its life and asks which moments belonged together |
| **Night: sprout** | within each kind of moment, it asks which far column matches what is still unexplained |
| **Night: prune** | each wire is worth the surprise it saved over the remembered life; the budget keeps the best |

It is never told the rules, how many there are, or when they change.

### Why sorting matters

A wire in use a fraction *p* of the time, with partial correlation ρ while in use, among *M* candidates, needs roughly

- mixed experience: T ≈ 2 ln M / (p²ρ²)
- sorted experience: T ≈ 2 ln M / (pρ²)

But rules can only be told apart by the wires already grown. So the first few wires come slowly. Once enough of one rule's wires exist to
recognise it, they expose the rest.

## Results (20 December 2026)

**Growing up.** Four rules, 96 wires, eight lives of 14 nights (1,500 moments each):

| | wires after 7 nights | after 14 | 90% of wires reached on night |
|---|---:|---:|---|
| never sorts | 29 | 84 | 14 in two lives, not reached in six |
| **works the rules out itself** | **68** | **96** | **7 to 11** |
| told the rules | 96 | 96 | 4 or 5 |

- All eight self-sorting sheets settled on exactly four kinds of moment and found all 96 wires. One of the eight also kept a single false wire.
- Single lives stall, then jump: one went 3, 3, 3, 3, 3, 41, 96 over seven nights.
- At the end they removed 65% of the avoidable surprise. A sheet told the running rule removed 90%. Part of that gap is the
  time it takes to notice a change.

**Moving.** Grow up in one world (three rules, 72 wires), then move to another with none of the same wires. Wires for the new world after
12 nights there, average of six lives:

| nights old at the move | 72 wires, remembers everything | room for both worlds | 72 wires, remembers 6 nights |
|---:|---:|---:|---:|
| 0 | 72 | 72 | 72 |
| 4 | 72 | 72 | 72 |
| 8 | **11** | 72 | 72 |
| 12 | **0** | 72 | 64 |

- **No age or clock is written anywhere in the code.** Old wires have a lifetime of saved surprise behind them, and a new wire must beat that to get a place.
- **It takes both limits.** Give it room, or let it forget, and the window stays open.
- **The window narrows; it does not shut.** In longer lives, sheets moved at 8 nights had half the new wires after 15 to 19 nights. Sheets
  moved at 12 needed 22 to 26, and one of the four had not got there in 26. A newborn needs 3 to 7. Relearning took about twice as long as the
  life already lived.
- **With room, age costs nothing.** Sheets moved at 12 nights wired the new world about as fast as newborns and kept all of the old one.

## Limits

- The window follows from a rule I chose: keep the wires with the most lifetime value. A different pruning rule would behave differently. What
  was not planned is how it depends on age, and that it needs both limits.
- The world is linear, every column is visible, there is no sensor noise, and all wires are equally strong.
- Night replay uses the stored past frames themselves. A brain has no such recording.
- The search is ordinary partial correlation, and the sorting is a hidden Markov model. The combination is what is being tried, and I have not
  searched for earlier work on it.
- Columns here only predict. They are not the attention columns of CorticalTransformer, and there is no task, action or reward.
- Real critical periods involve inhibition, molecular brakes and much else. This is one way such a window can arise, not evidence that brains do it.

## Run

```bat
python3.13 -m unittest -v test_verso
python3.13 raise_one.py self 0 14
python3.13 twins.py small 8 0
python3.13 summary.py
python3.13 figure.py
```

`summary.py` prints every number above from the saved lives in `runs/`.

*Built by Claude (Opus 5.5) with Antti Luode.*
