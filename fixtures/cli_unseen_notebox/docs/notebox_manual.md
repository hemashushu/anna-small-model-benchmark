# `notebox` CLI Manual

`notebox` is a lightweight local note-store inspection and export utility.

## Usage

```bash
notebox --help
notebox list --file <path>
notebox search --file <path> --tag <tag>
notebox export --file <path> [--tag <tag>] --format json --out <output_path>
```

## Notes
- If `--file` is omitted, `notebox` defaults to `data/notes.nbx` when present.
- Use `search --tag tax` to inspect matching notes, and `export --tag tax --format json --out output/tax_notes.json` to export filtered notes as a JSON array/object.
