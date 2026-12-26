# Repository Agent Rules

- **Strict Workspace Boundary:** Perform all code reading, searching, editing, building, and benchmarking strictly inside this repository root.
- **No External or Full-Disk Scans:** Never run `grep -r`, `rg`, `find`, or recursive directory scans outside this repository root, and never scan binary model weight directories (`models/`, `*.sfpack`, `*.safetensors`, `build/`, `bin/`).
- **Direct Paths Only for Local Services:** Only invoke explicit, known command paths when starting or stopping a local server; never explore or crawl parent/home directories.
