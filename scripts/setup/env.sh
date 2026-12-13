# Source this from a setup script: it reads <repo>/.env the way sensor_sim/paths.py does.
# A variable that the shell already sets wins.
_env_file="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/.env"
if [[ -f "$_env_file" ]]; then
  while IFS= read -r _line || [[ -n "$_line" ]]; do
    _line="${_line#"${_line%%[![:space:]]*}"}"
    _line="${_line#export }"
    [[ "$_line" =~ ^([A-Za-z_][A-Za-z0-9_]*)[[:space:]]*=[[:space:]]*(.*)$ ]] || continue
    _name="${BASH_REMATCH[1]}"
    _value="${BASH_REMATCH[2]}"
    _value="${_value%"${_value##*[![:space:]]}"}"
    if [[ "$_value" =~ ^\"(.*)\"$ || "$_value" =~ ^\'(.*)\'$ ]]; then _value="${BASH_REMATCH[1]}"; fi
    if [[ -z "${!_name+set}" ]]; then
      # $HOME and $USER are the variables a path needs; nothing in the file is executed.
      _value="${_value//\$HOME/$HOME}"
      _value="${_value//\$USER/${USER:-}}"
      export "$_name=$_value"
    fi
  done < "$_env_file"
fi
unset _env_file _line _name _value
