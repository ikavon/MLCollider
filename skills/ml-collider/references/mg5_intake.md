# Complete MG5 intake

Use `scripts/prepare_inputs.py --mode mg5` on the study root. The inventory
walks every run banner, locates the run's final event file (Delphes ROOT,
LHCO, or LHE; inside the run directory or next to it in `Events/`), and for
`*_decayed_*` runs pairs it with the sibling production banner.

Scan points are read from `m<N>gev`-style names, or from `<value>_<nevents>`
run names when the trailing number equals the banner event count (e.g. an
ALP mass scan `1000_100000`). Anything else is grouped as `shared` and must
be reviewed with the user.

Treat as extracted evidence:

- event-file absolute path and format;
- banner paths;
- integrated weight in pb converted to fb;
- event count, beam energies, `event_norm`;
- generate and decay commands;
- ROOT branch values as diagnostics.

Treat as unconfirmed until the user reviews it:

- signal/background role;
- scan-point interpretation when naming is ambiguous;
- which physical cross section belongs in Ns/Nb;
- whether a final banner includes every branching/filter factor required by
  the user's formula.

Preferred safe conventions:

1. `after_decay`: use final banner cross section and BR=1.
2. `before_decay`: use production banner cross section and explicit sourced BR.

Never sum a constant ROOT/LHE weight when `event_norm=average`, and never
double-count a BR. W-tag is optional and analysis-specific.
