#!/bin/bash
# Puts an antialiasing technique into the game while it runs. The renderer notices it within a second.
#
#   publish-technique.sh <folder> [<name> [<label>]]
#         The folder has technique.txt and the shaders, as crates/ffxivk-upscale/techniques/ffxivk. The name is that of the file, by
#         default that of the folder: small letters, digits and `-`. The same name again changes the technique that is there, and
#         `ffxivk` takes the place of the one in the renderer. The label is what the player sees, by default as technique.txt says.
#         The launcher also shows the line `# about:` from there.
#   publish-technique.sh --remove <name>
#   publish-technique.sh --list
#
# FFXIVK_TECHNIQUES is the folder where they go, by default `antialiasing` next to the renderer's log.
set -euo pipefail
fail() {
    echo "$*" >&2
    exit 1
}
data=${XDG_DATA_HOME-}
[[ $data == /* ]] || data=$HOME/.local/share
to=${FFXIVK_TECHNIQUES:-$data/ffxivk-launcher/antialiasing}
log=$(dirname "$to")/ffxivk.log

is_name() { [[ $1 =~ ^[a-z0-9-]{1,32}$ ]] || fail "$1 cannot be the name of a technique."; }

# What the renderer says after the first lines of its log that begins like this.
answer() {
    pgrep -x ffxiv_dx11.exe > /dev/null || { echo "No game runs. It counts from its next start on."; return; }
    local text
    for _ in $(seq 30); do
        text=$(tail -n "+$(($2 + 1))" "$log" 2> /dev/null | grep -F " antialiasing $1" || true)
        [[ $text ]] && { echo "$text"; [[ $text != *" antialiasing $1 is not taken:"* ]]; return; }
        sleep 0.2
    done
    fail "The renderer says nothing. It could be one that does not look for techniques."
}
# So that nobody takes the answer to somebody else for their own. This ends with the script.
take_turns() { exec {turn}< "$to" && flock -w 60 "$turn" || fail "Somebody else publishes all the time."; }
lines() { if [[ -f $log ]]; then wc -l < "$log"; else echo 0; fi; }

case ${1-} in
--list)
    for file in "$to"/*.aa; do
        [[ -f $file ]] && echo "$(basename "$file" .aa): $(grep -a -m 1 '^name ' "$file" | cut -d' ' -f2-)"
    done
    exit
    ;;
--remove)
    [[ $# == 2 ]] || fail "Which one?"
    is_name "$2"
    [[ -f $to/$2.aa ]] || fail "There is no ${2-name} in $to."
    take_turns
    before=$(lines)
    rm "$to/$2.aa"
    # In the place of our own comes the one in the renderer.
    if [[ $2 == ffxivk ]]; then answer "$2 (built in)" "$before"; else answer "$2 is gone" "$before"; fi
    exit
    ;;
esac
if [[ $# -lt 1 || $# -gt 3 || ! -f $1/technique.txt ]]; then
    sed -n '2,/^set /{/^#/s/^# \{0,1\}//p}' "$0" >&2
    exit 2
fi
name=${2:-$(basename "$(readlink -f "$1")")}
is_name "$name"

# That line comes from here, and what is after it would not count.
if grep -qE '^[[:space:]]*data[[:space:]]*$' "$1/technique.txt"; then fail "There is a line \`data\` in $1/technique.txt."; fi

new=$(mktemp -d)
whole=
trap 'rm -rf "$new" "$whole"' EXIT
# This also ends the last line, if that is missing. The id is only known later.
awk -v label="${3-}" '/^id / { next } label != "" && /^name / { print "name " label; next } { print }' "$1/technique.txt" > "$new/head"
: > "$new/codes"
for shader in $(awk '$1 == "pass" && !seen[$2]++ { print $2 }' "$new/head"); do
    glslc --target-env=vulkan1.4 -O -o "$new/code" "$1/$shader.comp"
    spirv-val --target-env vulkan1.4 "$new/code"
    echo "shader $shader $(stat -c %s "$new/code")" >> "$new/head"
    cat "$new/code" >> "$new/codes"
done
mkdir -p "$to"
# Only then, as the renderer knows a new file by its time and its size, and two could be written at the same time.
take_turns
whole=$(mktemp "$to/.new-XXXXXX")
id=${whole##*-}
printf 'id %s\ndata\n' "$id" >> "$new/head"
cat "$new/head" "$new/codes" > "$whole"
chmod 644 "$whole"
before=$(lines)
# The renderer finds the old one or the new one, and never half of one.
mv "$whole" "$to/$name.aa"
answer "$name ($id)" "$before"
