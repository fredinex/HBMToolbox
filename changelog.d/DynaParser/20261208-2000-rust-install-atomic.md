- **The Rust parser's `build.sh` installs the extension atomically**: copied
  beside the old one and renamed over it, instead of `cp` into the existing
  file. A running process that had the old `.so` mapped crashed at its next
  call into the extension (seen in a background refresh calling
  `scan_blocks`); now it keeps the old version until restarted.
