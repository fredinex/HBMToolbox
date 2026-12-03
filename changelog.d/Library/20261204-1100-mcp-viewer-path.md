- **The MCP server starts a viewer named by a relative path.**
  `--viewer some/dir/viewer.py` was checked against the server's working
  directory but started in the library's checkout, where the relative path
  named nothing; it is made absolute first (a program found on the PATH runs
  as found). `build.sh` resolves a `../.venv` before activating it (Python warns
  at a prefix with `..` in it), and the version sync of a build is committed
  (`pyproject.toml`, `Cargo.toml`, `Cargo.lock`).
