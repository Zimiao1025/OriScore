# Input format

Each invocation consumes one CSV containing a single interaction modality.
The default columns are:

| column | meaning |
|---|---|
| `uid` | unique, filesystem-safe case identifier |
| `receptor` | receptor sequence; comma separates polymer chains |
| `partner` | partner sequence or ligand SMILES |

Default molecular roles are:

| modality | receptor | partner |
|---|---|---|
| PL | protein | ligand SMILES |
| PP | protein | protein |
| PN | protein | RNA |
| NL | RNA | ligand SMILES |

DNA is supported by overriding `--receptor-type` or `--partner-type` with
`dna`.  Custom column names can be supplied through `--uid-column`,
`--receptor-column`, and `--partner-column`.

CSV fields containing commas (multi-chain sequences or SMILES) must be quoted.
All chains are folded in the order supplied.  OriScore Stage 1 only consumes
the two directed cross-interface pair blocks and is therefore independent of
ESMC single-token embeddings.
