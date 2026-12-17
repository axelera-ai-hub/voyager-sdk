# Decision models

A decision model reads a document and the questions about it, and returns a probability for
each option a question supplies. It answers in one prefill and generates no text. The device
graph is the backbone's (a decoder, prefill only); the head that scores the options runs on
the host.

## Layout

```
decision/                        FLAT: a decision model per directory
  d1_2b/                         a card: its tag and its checkpoint
  shared/kev.py                  Kev's request shapes, rows and pointer head
  shared/kev_calibration.py      Kev's own calibration rows
  shared/kev_card.py             the seams every Kev card shares
  shared/report_sweep.py         the perf rows `axzoo report` measures, one copy or several
  shared/entry.py                the decision driver: build is the backbone's, run prints the
                                 decisions, benchmark times one; no eval (the zoo's)
```

## Commands

```bash
python -m model_axscript.decision list                               # every decision tag
python -m model_axscript.decision build     <tag>                    # compile the backbone
python -m model_axscript.decision run       <tag> '<request JSON>'   # a probability per option
python -m model_axscript.decision run       <tag> '<request JSON>' --fp32  # and the fp32 reference's
python -m model_axscript.decision benchmark <tag>                    # one decision, timed
```

The door has no `eval` verb: score a decision card with `axzoo eval <card> --backend axscript`.
`run` and `benchmark` refuse the build flags by name, since they load what `build` compiled.

## Your own weights

| Flag | Decision |
|---|---|
| `--weights` a hub id or a local checkpoint directory | yes: the head and tokenizer are read from that checkpoint too |
| `--head` your own output head | no: the card's host head is read from the checkpoint |
| `--calibration` your own corpus | text-backbone cards only: the card names its own corpus by default; d1-2B's two-tower build refuses it by name |
