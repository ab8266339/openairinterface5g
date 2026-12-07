# SPDX-License-Identifier: LicenseRef-CSSL-1.0

# Per-domain sysfs controls from the platform uncore driver. Never change a maximum or the IO domain.
floor_root=/sys/devices/system/cpu/intel_uncore_frequency
floor_snapshot(){
  local run=$1 d="$floor_root/uncore00" io="$floor_root/uncore01" f="$1/uncore_before.txt"
  test ! -e "$f"
  test "$(cat "$d/package_id") $(cat "$d/domain_id") $(xargs < "$d/agent_types")" = '0 0 core cache memory'
  test "$(cat "$io/package_id") $(cat "$io/domain_id") $(xargs < "$io/agent_types")" = '0 4 io'
  printf '%s %s %s %s\n' "$(cat "$d/min_freq_khz")" "$(cat "$d/max_freq_khz")" "$(cat "$io/min_freq_khz")" "$(cat "$io/max_freq_khz")" > "$f.tmp"
  grep -qx '800000 2300000 800000 2300000' "$f.tmp"
  mv "$f.tmp" "$f"
}
floor_check(){
  local target=$1 d="$floor_root/uncore00" io="$floor_root/uncore01"
  [[ "$(cat "$d/min_freq_khz") $(cat "$d/max_freq_khz") $(cat "$io/min_freq_khz") $(cat "$io/max_freq_khz")" == "$target 2300000 800000 2300000" ]]
}
floor_set(){
  local target=$1
  case "$target" in 800000|2000000|2300000) ;; *) return 1;; esac
  if [[ "$(cat "$floor_root/uncore00/min_freq_khz")" != "$target" ]];then printf '%s\n' "$target" > "$floor_root/uncore00/min_freq_khz" || return 1;fi
  floor_check "$target"
}
floor_restore(){
  local run=$1 f="$1/uncore_before.txt"
  [[ -e "$f" ]] || return 0
  [[ -f "$f" && ! -L "$f" ]] && grep -qx '800000 2300000 800000 2300000' "$f" || return 1
  if floor_set 800000;then printf 'uncore_restore_exit=0\nuncore00=800000-2300000\nuncore01=800000-2300000\n' > "$run/uncore_restore.txt";return 0;fi
  printf 'uncore_restore_exit=1\n' > "$run/uncore_restore.txt";return 1
}
