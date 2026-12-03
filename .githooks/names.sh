# Sourced by pre-commit and commit-msg: names that must not appear anywhere in
# the repository -- code, comments, docs, changelog, commit messages. The repo
# is meant to go public; see CLAUDE.md, "Conventions".
#
# The pattern is kept encoded so this file does not itself carry the names.
# Decode it to read or extend the list:  base64 -d <<< "$NAMES_B64"

NAMES_B64='YW5zeXN8c3lub3BzeXN8ZHluYW1vcmV8KF58W15bOmFscGhhOl1dKShoYW5zfGhlaWRpKShbXls6YWxwaGE6XV18JCk='

# names_found: read text on stdin, print the offending lines, succeed if any.
names_found() {
    grep -n -i -E "$(base64 -d <<< "$NAMES_B64")"
}
