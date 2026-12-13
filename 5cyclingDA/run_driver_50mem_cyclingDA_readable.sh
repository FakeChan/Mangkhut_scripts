#!/usr/bin/env bash
#BSUB -J cycle_50mem_3hourly
#BSUB -q serial
#BSUB -n 1
#BSUB -oo cycle_50mem_3hourly.out
#BSUB -eo cycle_50mem_3hourly.err
#
# Bash 总控制器：group/filter -> 00/03/06 -> 观测 -> DART -> WRF。
# 时间/LACC、科学输入、产物和 JSON 检查点与相邻 Python 版共用定义。
# 所有开关、路径和资源设置仍集中在下方；与原版一样用 MODE 选择模式。
# MODE=DRY_RUN bash 本脚本：只读、输出与原版相同的 JSON 计划。
# MODE=PREFLIGHT bash 本脚本：只读检查；RUN 才创建目录并向 LSF 提交作业。
# Bash 显式控制成员、重试、任务终止和恢复；Python 仅处理精确文件操作。
# 必须与 run_driver_50mem_cyclingDA.sh 一起部署；后者作为工具库，不执行主流程。
# 旧的“纯文本 marker / experiment.meta”目录不受支持；请使用新的 RUN_ROOT。
# 原版 JSON 目录可用 RESUME=1 继续；首次采用 Bash 时会增加控制脚本版本记录。
# 00/03/06 同化；3/3/3 h 预报至09 UTC。LACC NR 与 H(x) 窗口一致。
# 全部运行产物在 RUN_ROOT；生产源码/输入只读，冻结海洋按原版精确复制。
set -Eeuo pipefail

# ======================= user configuration ================================
export MODE="${MODE:-RUN}"                          # RUN / PREFLIGHT / DRY_RUN
export PROJECT_ROOT="${PROJECT_ROOT:-/share/home/lililei1/kcfu/tc_mangkhut}"
export SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/lililei1/kcfu/tc_mangkhut}"
export RUN_ROOT="${RUN_ROOT:-${SCRATCH_ROOT}/5cyclingDA/50mem_3hourly}"
export INITIAL_PRIOR_DIR="${INITIAL_PRIOR_DIR:-${PROJECT_ROOT}/4assimilation/0mem_all_time/cyclingDA/10_00_00}"
export HISTORY_ROOT="${HISTORY_ROOT:-${SCRATCH_ROOT}/2ens_free_fcst}"
export BC_ROOT="${BC_ROOT:-${PROJECT_ROOT}/1icbc}"
export IC_ROOT="${IC_ROOT:-${PROJECT_ROOT}/1icbc}"
BC_PATTERN_DEFAULT='mem{mem:03d}/BC/wrfbdy_d01_mem{mem:03d}'   # 按原版格式串展开成员编号
IC_PATTERN_DEFAULT='mem{mem:03d}/IC/wrfinput_2018091000_mem{mem:03d}'
export BC_PATTERN="${BC_PATTERN:-${BC_PATTERN_DEFAULT}}"
export IC_PATTERN="${IC_PATTERN:-${IC_PATTERN_DEFAULT}}"
export NR_ROOT="${NR_ROOT:-${PROJECT_ROOT}/NR_wrfout/2domain}"
export DART_TEMPLATE_DIR="${DART_TEMPLATE_DIR:-${PROJECT_ROOT}/4assimilation/2DART/run_dir}"
export DART_WORK="${DART_WORK:-/share/home/lililei1/kcfu/models/DART_main/models/wrf/work}"
export WRF_EM_REAL="${WRF_EM_REAL:-/share/home/lililei1/kcfu/models/real_WRF_WPS/V4.1/WRF-4.1/test/em_real}"
export RTTOV_ROOT="${RTTOV_ROOT:-/share/home/lililei1/kcfu/models/rttov123}"
export PYTHON_EXE="${PYTHON_EXE:-/share/home/lililei1/kcfu/anaconda/envs/wrf/bin/python}"

export RUN_GROUP_1="${RUN_GROUP_1:-1}"              # 无海洋更新、无海洋模式
export RUN_GROUP_2="${RUN_GROUP_2:-1}"              # 跑海洋模式、不更新
export RUN_GROUP_3="${RUN_GROUP_3:-1}"              # 海洋更新 + 海洋模式
export RUN_EAKF="${RUN_EAKF:-1}"
export RUN_QCF_RHF="${RUN_QCF_RHF:-1}"
export HX_STATE_DOMAIN="${HX_STATE_DOMAIN:-d02}"    # 物理网格；观测标签仍写 d01
export ASSIM_CHANNEL="${ASSIM_CHANNEL:-4}"
export OBS_ERR_STD="${OBS_ERR_STD:-0.5}"             # 单时刻 K；LACC 用 /sqrt(3)
export CLEAR_SKY_THRESHOLD="${CLEAR_SKY_THRESHOLD:-0.2}"
export HGT_OBS="${HGT_OBS:-85000}"                  # Pa
export RESUME="${RESUME:-0}"
export POLL_SECONDS="${POLL_SECONDS:-30}"
export MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-172800}"
export MAX_WRF_ATTEMPTS="${MAX_WRF_ATTEMPTS:-3}"
export DART_QUEUE="${DART_QUEUE:-largemem}"
export DART_TASKS="${DART_TASKS:-120}"
export WRF_QUEUE="${WRF_QUEUE:-mpi}"
export WRF_TASKS="${WRF_TASKS:-144}"
export TASKS_PER_NODE="${TASKS_PER_NODE:-24}"
export DART_MPI="${DART_MPI:-mpirun}"
export WRF_MPI="${WRF_MPI:-mpiexec.hydra}"
# 相邻原版只作为精确工具库加载，不调用其主流程。
export READABLE_DRIVER_SOURCE="${READABLE_DRIVER_SOURCE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")}"
export REFERENCE_DRIVER="${REFERENCE_DRIVER:-$(dirname "$READABLE_DRIVER_SOURCE")/run_driver_50mem_cyclingDA.sh}"
# ===========================================================================
# 主流程在 Bash；cycle_tool 只做精确的数据/元数据操作，不调用原版控制器。
# 两份 driver 必须位于同一目录。Python 依赖与原版完全相同。

# ============================== 总控制：实验 × 四个时次 ==============================
main() {
  # 内部进程状态只属于本次调用，不接受外部环境中的同名状态。
  TOOLS_ACTIVE=0 TOOLS_PID="" TOOLS_AREA=""
  local values
  values=$(cycle_tool config-env) || die "invalid configuration"
  eval "$values"
  case $MODE in
    DRY_RUN) plan ;;
    PREFLIGHT) preflight ;;
    RUN) run ;;
    *) die "MODE must be RUN, PREFLIGHT or DRY_RUN" ;;
  esac
}

run() {
  preflight
  mkdir -p "$RUN_ROOT"
  exec 9> "$RUN_ROOT/.driver.lock"
  # Python 和 Bash 的 flock 均使用同一个系统锁；不新增外部 flock 命令依赖。
  cycle_tool_lock "$RUN_ROOT/.driver.lock" 9
  trap stop_cycle_tools EXIT
  start_cycle_tools
  local g f
  for g in $SELECTED_GROUPS; do
    for f in $FILTERS; do run_experiment "$g" "$f"; done
  done
}

run_experiment() {
  set_experiment "$1" "$2"
  init_experiment
  log "Starting $EXP_NAME"
  local c current obs_checkpoint values
  for ((c=0; c<CYCLE_COUNT; c++)); do
    set_cycle "$c"
    current=$(experiment_signature)
    [[ $current == "$SIG" ]] || die "external inputs/runtime dependencies changed: $ROOT"
    obs_checkpoint=$ROOT/obs/$CTAG/done.json
    if have_done "$obs_checkpoint" "$SIG:$CTAG:observations" "$RESUME"; then
      values=$(cycle_tool obs-paths "$obs_checkpoint" "$ROOT" "$CYCLE_INDEX")
      eval "$values"
    else
      produce_observations
      cycle_tool save-observations "$obs_checkpoint" "$SIG:$CTAG:observations" "$ROOT/obs/$CTAG" "$OBS_STANDARD" "$OBS_LACC"
    fi
    assimilate
    forecast
  done
  cycle_tool complete "$ROOT" "$SIG"
  log "Completed $EXP_NAME: final free forecast reaches $CEND_STAMP"
}

set_experiment() {
  GROUP=$1 FILTER=$2
  UPDATE_OCEAN=0 RUN_OCEAN=1
  [[ $GROUP -eq 3 ]] && UPDATE_OCEAN=1
  [[ $GROUP -eq 1 ]] && RUN_OCEAN=0
  EXP_NAME="oceanAssim${UPDATE_OCEAN}Run${RUN_OCEAN}/${FILTER}"
  ROOT="$RUN_ROOT/$EXP_NAME"
}

set_cycle() {
  CYCLE_INDEX=$1
  local values
  values=$(cycle_tool cycle-env "$1") || die "invalid cycle $1"
  eval "$values"
}

init_experiment() {
  local record
  record=$(cycle_tool init "$GROUP" "$FILTER") || die "experiment initialization failed"
  IFS=$'\t' read -r ROOT SIG <<< "$record"
}

preflight() { cycle_tool preflight; }

plan() { cycle_tool plan; }

# ============================== 观测生产：STANDARD + LACC ==============================
produce_observations() {
  local work=$ROOT/obs/$CTAG m t source target mode mem
  [[ ! -e $work ]] || rm -rf "$work"
  prepare_producer "$work"
  for m in $MEMBER_IDS; do
    printf -v mem '%03d' "$m"
    for t in $LACC_STAMPS; do
      source=$(cycle_tool input-source "$ROOT" "$CYCLE_INDEX" "$t" "$HX_STATE_DOMAIN" "$m")
      check_state "$source" "$t" TSK OM_TMP
      target=$ROOT/hx_inputs/$CTAG/mem$mem/wrfout_${HX_STATE_DOMAIN}_${t}
      link_readonly "$source" "$target"
    done
  done
  for mode in STANDARD LACC; do
    log "$EXP_NAME $CTAG: generating $mode truth, H(x), mask and obs_seq"
    run_producer "$mode" "$work/$mode.log"
  done
  OBS_STANDARD=$PRODUCER/4assimilation/1convert_obs/run_dir/obs_seq.STANDARD.$CTAG
  OBS_LACC=$PRODUCER/4assimilation/1convert_obs/run_dir/obs_seq.LACC.${CTAG}_nr_sst_direction
  require_file "$OBS_STANDARD"
  require_file "$OBS_LACC"
}

prepare_producer() { PRODUCER=$(cycle_tool producer "$1"); }

run_producer() {
  local mode=$1 logfile=$2
  (
    local values
    values=$(cycle_tool observation-env "$ROOT" "$CYCLE_INDEX" "$mode") || exit 1
    eval "$values"
    bash "$PRODUCER/4assimilation/1convert_obs/run_single_assimilation_test.sh"
  ) > "$logfile" 2>&1 || die "observation producer failed ($mode); log: $logfile"
}

# ============================== 同化：两次读取同一 prior，移植各自更新量 ==============================
assimilate() {
  local dest=$ROOT/analysis/$CTAG sig="$SIG:$CTAG:analysis" ocean_work="" template=input.nml.air atm_work
  if have_done "$dest/done.json" "$sig" "$RESUME"; then
    log "$EXP_NAME $CTAG: verified full WRF analysis checkpoint"
    return
  fi
  if [[ $UPDATE_OCEAN -eq 1 ]]; then
    run_dart_stage ocean input.nml.inflateOcean "$OBS_LACC"
    ocean_work=$DART_WORKDIR
    template=input.nml.all
  fi
  # 两次同化均读取同一 prior；只移植第一次的海洋和第二次的大气。
  run_dart_stage atmosphere "$template" "$OBS_STANDARD"
  atm_work=$DART_WORKDIR
  mkdir -p "$dest"
  local dom m mem name tmp
  local -a outputs=()
  for dom in d01 d02; do
    for m in $MEMBER_IDS; do
      printf -v mem '%03d' "$m"
      name=$dom.mem$mem tmp=$dest/analysis_$dom.mem$mem.tmp
      copy_file "$(prior_path "$CSTAMP" "$dom" "$m")" "$tmp"
      ncks -A -v "$ATM_VARS" "$atm_work/output_$name" "$tmp"
      if [[ -n $ocean_work ]]; then ncks -A -v "$OCEAN_VARS" "$ocean_work/output_$name" "$tmp"; fi
      check_state "$tmp" "$CSTAMP" ${ATM_VARS//,/ } ${OCEAN_VARS//,/ }
      mv "$tmp" "$dest/analysis_$name"
      outputs+=("$dest/analysis_$name")
    done
  done
  write_done "$dest/done.json" "$sig" "${outputs[@]}"
  log "$EXP_NAME $CTAG: complete 50-member, two-domain analysis"
}

run_dart_stage() {
  local stage=$1 template=$2 obs=$3
  local area=$ROOT/dart/$CTAG/$stage
  local work=$area/work sig="$SIG:$CTAG:$stage" ocean=1 status listing path
  [[ $template == input.nml.air ]] && ocean=0
  if have_done "$area/done.json" "$sig" "$RESUME"; then
    log "$EXP_NAME $CTAG: verified DART $stage checkpoint"
    validate_dart_outputs "$work" "$ocean" >/dev/null
    DART_WORKDIR=$work
    return
  fi
  if [[ -e $work/failed && $RESUME -eq 1 ]]; then mv "$work" "$area/failed_$(cycle_tool nonce)"; fi
  if [[ ! -e $work/lsf_job.json ]]; then
    [[ ! -e $work ]] || rm -rf "$work"
    mkdir -p "$work"
    link_readonly "$DART_WORK/filter" "$work/filter"
    link_readonly "$DART_TEMPLATE_DIR/rttov_sensor_db.csv" "$work/rttov_sensor_db.csv"
    link_readonly "$DART_TEMPLATE_DIR/rtcoef_noaa_18_amsua.dat" "$work/rtcoef_noaa_18_amsua.dat"
    if [[ $FILTER == QCF_RHF ]]; then copy2 "$DART_TEMPLATE_DIR/qceff_table_fkc.csv" "$work/qceff_table_fkc.csv"; fi
    local dom m p mem
    for dom in d01 d02; do
      : > "$work/input_list_$dom.txt"
      : > "$work/output_list_$dom.txt"
      for m in $MEMBER_IDS; do
        printf -v mem '%03d' "$m"
        p=$(prior_path "$CSTAMP" "$dom" "$m")
        check_state "$p" "$CSTAMP"
        printf '%s\n' "$p" >> "$work/input_list_$dom.txt"
        printf 'output_%s.mem%s\n' "$dom" "$mem" >> "$work/output_list_$dom.txt"
      done
      link_readonly "$(prior_path "$CSTAMP" "$dom" 1)" "$work/wrfinput_$dom"
    done
    copy2 "$obs" "$work/obs_seq.out"
    copy2 "$DART_TEMPLATE_DIR/$template" "$work/template.nml"
    render_dart_namelist "$DART_TEMPLATE_DIR/$template" "$work" "$stage"
  fi
  dart_job_script "$work" "$work/job.sh"
  local jobid
  jobid=$(lsf_submit "$work" "$(job_name "$stage")" "$DART_TASKS" "$DART_QUEUE")
  if lsf_wait "$jobid" 0; then :; else
    status=$?
    if [[ $status -eq 2 ]]; then printf 'LSF job %s failed or timed out and stopped\n' "$jobid" > "$work/failed"; fi
    die "DART job $jobid did not complete successfully"
  fi
  if [[ ! -f $work/dart_done ]]; then
    printf 'missing successful-completion marker\n' > "$work/failed"
    die "DART job $jobid: missing successful-completion marker"
  fi
  if ! listing=$(validate_dart_outputs "$work" "$ocean" 2>&1); then
    printf '%s\n' "$listing" > "$work/failed"
    die "DART output validation failed; see $work/failed"
  fi
  local -a outputs=()
  while IFS= read -r path; do outputs+=("$path"); done <<< "$listing"
  write_done "$area/done.json" "$sig" "${outputs[@]}" "$work/input.nml" "$work/template.nml" "$work/obs_seq.out" "$obs"
  DART_WORKDIR=$work
}

dart_job_script() { cycle_tool dart-script "$1" > "$2"; }

render_dart_namelist() { cycle_tool dart-namelist "$1" "$2" "$3" "$ROOT" "$CYCLE_INDEX" "$GROUP" "$FILTER"; }

validate_dart_outputs() { cycle_tool validate-dart "$1" "$CYCLE_INDEX" "$2"; }

# ============================== 预报：准备、提交、终止验证、失败成员重试、归档 ==============================
forecast() {
  local identity="$SIG:$CTAG" checkpoint=$ROOT/wrfout/$CTAG/done.json
  if have_done "$checkpoint" "$identity:forecast" "$RESUME"; then
    log "$EXP_NAME $CTAG: verified archived WRF forecast checkpoint"
    return
  fi
  local jobs=$ROOT/jobs/$CTAG m jf area job listing members status st i attempt existing=0 count done_count path moment dom
  local -a ready=() prev_state=() states=() pending=() outputs=()
  for m in $MEMBER_IDS; do ready[$m]=0; prev_state[$m]=DONE; done
  # 已有数组必须先证明全部终止，才允许清理/重试成员目录。
  for jf in "$jobs"/attempt_*/lsf_job.json; do
    [[ -f $jf ]] || continue
    listing=$(cycle_tool job-members "$jf")
    IFS=$'\t' read -r job members <<< "$listing"
    states=()
    if lsf_wait "$job" 1 $members; then
      for m in $members; do states+=(DONE); done
    else
      status=$?
      [[ $status -eq 2 ]] || die "cannot prove previous WRF array $job is terminal"
      listing=$(lsf_states "$job" $members)
      while IFS= read -r st; do states+=("$st"); done <<< "$listing"
    fi
    i=0
    for m in $members; do prev_state[$m]=${states[$i]:-NONE}; i=$((i+1)); done
  done
  for m in $MEMBER_IDS; do
    if [[ ${prev_state[$m]} == DONE ]] && member_ready "$m" "$identity"; then ready[$m]=1; fi
  done
  # glob 在首次运行目录不存在时为空；不让 find 的退出码中断首个预报。
  for area in "$jobs"/attempt_*; do if [[ -e $area || -L $area ]]; then existing=$((existing+1)); fi; done
  for ((attempt=existing+1; attempt<=MAX_WRF_ATTEMPTS; attempt++)); do
    pending=()
    for m in $MEMBER_IDS; do if [[ ${ready[$m]} -ne 1 ]]; then pending+=("$m"); fi; done
    ((${#pending[@]})) || break
    for m in "${pending[@]}"; do prepare_wrf_member "$m"; done
    printf -v area '%s/attempt_%02d' "$jobs" "$attempt"
    mkdir -p "$area"
    wrf_job_script "$ROOT/run_wrf/$CTAG" "$identity" "$area/job.sh"
    job=$(lsf_submit "$area" "$(job_name "wrf$attempt")" "$WRF_TASKS" "$WRF_QUEUE" "${pending[@]}")
    states=()
    if lsf_wait "$job" 1 "${pending[@]}"; then
      for m in "${pending[@]}"; do states+=(DONE); done
    else
      status=$?
      [[ $status -eq 2 ]] || die "cannot prove WRF array $job is terminal; keep member files intact"
      listing=$(lsf_states "$job" "${pending[@]}")
      while IFS= read -r st; do states+=("$st"); done <<< "$listing"
    fi
    i=0
    for m in "${pending[@]}"; do
      if [[ ${states[$i]:-NONE} == DONE ]] && member_ready "$m" "$identity"; then
        archive_member "$m" "$identity"
        ready[$m]=1
      fi
      i=$((i+1))
    done
    done_count=0
    for m in $MEMBER_IDS; do if [[ ${ready[$m]} -eq 1 ]]; then done_count=$((done_count+1)); fi; done
    log "$EXP_NAME $CTAG: WRF attempt $attempt, $done_count/50 members complete"
  done
  for m in $MEMBER_IDS; do [[ ${ready[$m]} -eq 1 ]] || die "$EXP_NAME $CTAG: WRF failed after $MAX_WRF_ATTEMPTS attempts: mem$m"; done
  for m in $MEMBER_IDS; do
    archive_member "$m" "$identity"
    printf -v area '%s/wrfout/%s/%03d' "$ROOT" "$CTAG" "$m"
    listing=$(expected_wrf_files "$area")
    while IFS=$'\t' read -r path moment; do outputs+=("$path"); done <<< "$listing"
    for dom in d01 d02; do outputs+=("$(prior_path "$CEND_STAMP" "$dom" "$m")"); done
  done
  write_done "$checkpoint" "$identity:forecast" "${outputs[@]}"
}

prepare_wrf_member() {
  local m=$1 mem work archive keep f dom src entry listing
  printf -v mem '%03d' "$m"
  work=$ROOT/run_wrf/$CTAG/$mem archive=$ROOT/wrfout/$CTAG/$mem
  if [[ -e $work ]]; then
    keep=$ROOT/logs/$CTAG/${mem}_$(cycle_tool nonce)
    mkdir -p "$keep"
    for f in "$work"/rsl.*; do if [[ -f $f ]]; then copy2 "$f" "$keep/$(basename "$f")"; fi; done
    rm -rf "$work"
  fi
  [[ ! -e $archive ]] || rm -rf "$archive"
  mkdir -p "$work"
  listing=$(cycle_tool static)
  while IFS= read -r entry; do link_readonly "$entry" "$work/$(basename "$entry")"; done <<< "$listing"
  for dom in d01 d02; do
    src=$ROOT/analysis/$CTAG/analysis_$dom.mem$mem
    check_state "$src" "$CSTAMP"
    copy_file "$src" "$work/wrfinput_$dom"
  done
  copy_file "$(bc_path "$m")" "$work/wrfbdy_d01"
  link_readonly "$(bc_path "$m")" "$work/wrfbdy_d01_orig"
  link_readonly "$DART_WORK/update_wrf_bc" "$work/update_wrf_bc"
  copy2 "$PROJECT_ROOT/0necessay_files/input.nml" "$work/input.nml"
  render_wrf_namelist "$work"
  (cd "$work" && ./update_wrf_bc) > "$work/update_bc.log" 2>&1 || die "update_wrf_bc failed: $work"
  link_readonly "$(ic_path "$m")" "$work/wrfinput_d01_gfs"
  for dom in d01 d02; do
    (cd "$work" && "$PYTHON_EXE" "$PROJECT_ROOT/0necessay_files/ad_omini_$dom.py") \
      > "$work/ad_omini_$dom.log" 2>&1 || die "ad_omini_$dom.py failed: $work"
    check_state "$work/wrfinput_$dom" "$CSTAMP" OM_TINI OM_SINI
  done
}

member_ready() {
  local status
  if cycle_tool member-ready "$ROOT" "$CYCLE_INDEX" "$1" "$2"; then return 0; else status=$?; fi
  [[ $status -eq 3 ]] && return 1
  die "WRF member checkpoint changed: $1"
}

archive_member() {
  local m=$1 identity=$2 mem work archive f path moment dom listing
  printf -v mem '%03d' "$m"
  work=$ROOT/run_wrf/$CTAG/$mem archive=$ROOT/wrfout/$CTAG/$mem
  if ! have_done "$archive/member_done.json" "$identity" 1; then
    mkdir -p "$archive"
    for f in "$work"/wrfout_d0*; do
      [[ -e $f ]] || continue
      [[ ! -e $archive/$(basename "$f") ]] || die "conflicting WRF archive file: $f"
      mv "$f" "$archive/"
    done
    local -a outputs=()
    listing=$(expected_wrf_files "$archive")
    while IFS=$'\t' read -r path moment; do
      check_state "$path" "$moment" TSK
      outputs+=("$path")
    done <<< "$listing"
    for dom in d01 d02; do
      publish_next_prior "$dom" "$m" "$archive/wrfout_${dom}_$CEND_STAMP"
      outputs+=("$(prior_path "$CEND_STAMP" "$dom" "$m")")
    done
    write_done "$archive/member_done.json" "$identity" "${outputs[@]}"
  fi
}

publish_next_prior() { cycle_tool publish-prior "$ROOT" "$CYCLE_INDEX" "$@"; }

expected_wrf_files() { cycle_tool expected "$1" "$CYCLE_INDEX"; }

wrf_job_script() { cycle_tool wrf-script "$1" "$2" > "$3"; }

render_wrf_namelist() { cycle_tool wrf-namelist "$1" "$CYCLE_INDEX" "$GROUP" "$FILTER"; }

# ============================== LSF：提交记录与明确的终止状态 ==============================
lsf_submit() {
  local work=$1 name=$2 tasks=$3 queue=$4
  shift 4
  local record=$work/lsf_job.json label=$name joined status=0 jobid
  if [[ -f $record ]]; then cycle_tool job-id "$record"; return; fi
  mkdir -p "$work" || return 1
  if (($#)); then
    joined=$(IFS=,; printf '%s' "$*")
    label="$name[$joined]"
  fi
  # 此函数由 job=$(...) 调用；旧 Bash 在命令替换中会清除 errexit。
  # 写入意图失败必须显式返回，绝不能提交一个没有恢复记录的作业。
  cycle_tool submitting "$record" "$name" "$@" || return 1
  (cd "$work" && bsub -J "$label" -n "$tasks" -q "$queue" -R "span[ptile=$TASKS_PER_NODE]" \
    -oo "$work/job_%I.out" -eo "$work/job_%I.err" < job.sh) > "$work/submission.log" 2>&1 || status=$?
  jobid=$(cycle_tool submitted "$record" "$status" "$work/submission.log") || return 1
  log "LSF submitted $label: job $jobid" >&2
  printf '%s\n' "$jobid"
}

lsf_wait() {
  local job=$1 allow=$2
  shift 2
  local started=$SECONDS unknown=0 listing st pending exited absent invalid n stopped
  while :; do
    listing=$(lsf_states "$job" "$@") || return 1
    pending=0 exited=0 absent=0 invalid=0
    while IFS= read -r st; do
      case $st in
        DONE) ;;
        EXIT) exited=1 ;;
        PEND|RUN|PSUSP|USUSP|SSUSP|WAIT) pending=1 ;;
        NONE) absent=1 ;;
        *) invalid=1 ;;
      esac
    done <<< "$listing"
    if [[ $absent -eq 1 ]]; then
      unknown=$((unknown + 1))
      if [[ $unknown -ge 5 ]]; then
        printf 'ERROR: cannot determine LSF job %s state; refusing unknown success\n' "$job" >&2
        return 1
      fi
    else
      unknown=0
      if [[ $pending -eq 0 && $invalid -eq 0 ]]; then
        [[ $exited -eq 0 ]] && return 0
        printf 'ERROR: LSF job %s reached EXIT\n' "$job" >&2
        return 2
      fi
      if [[ $invalid -eq 1 ]]; then
        printf 'ERROR: unexpected LSF state for %s: %s\n' "$job" "$listing" >&2
        return 1
      fi
    fi
    if ((SECONDS - started >= MAX_WAIT_SECONDS)); then
      lsf_cancel "$job"
      for ((n=0; n<12; n++)); do
        listing=$(lsf_states "$job" "$@") || return 1
        stopped=1
        while IFS= read -r st; do [[ $st == DONE || $st == EXIT ]] || stopped=0; done <<< "$listing"
        if [[ $stopped -eq 1 ]]; then
          printf 'ERROR: LSF job %s timed out and was stopped\n' "$job" >&2
          return 2
        fi
        sleep "$((POLL_SECONDS < 5 ? POLL_SECONDS : 5))"
      done
      printf 'ERROR: LSF job %s timed out; cannot prove termination; keep work intact\n' "$job" >&2
      return 1
    fi
    sleep "$POLL_SECONDS"
  done
}

lsf_states() { cycle_tool lsf-states "$@"; }

lsf_cancel() {
  [[ $1 =~ ^[0-9]+$ ]] || die "invalid numeric LSF job ID: $1"
  bkill -r "$1" >/dev/null 2>&1 || true
}

# ============================== 文件与元数据操作接口 ==============================
require_file() { cycle_tool require "$1"; }

check_state() { cycle_tool state "$@"; }

check_boundary() { cycle_tool boundary "$1"; }

link_readonly() { cycle_tool link "$@"; }

copy_file() { cycle_tool copy-file "$@"; }

copy2() { cycle_tool copy2 "$@"; }

write_done() { cycle_tool save "$@"; }

have_done() {
  local status
  if cycle_tool done "$@"; then return 0; else status=$?; fi
  [[ $status -eq 3 ]] && return 1
  die "checkpoint verification failed: $1"
}

prior_path() { cycle_tool prior "$ROOT" "$@"; }

bc_path() { cycle_tool bc "$1"; }

ic_path() { cycle_tool ic "$1"; }

job_name() { cycle_tool job-name "$ROOT" "$CYCLE_INDEX" "$1"; }

experiment_signature() { cycle_tool signature "$GROUP" "$FILTER"; }

log() { printf '%s %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*"; }

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# ============================== 精确工具进程：配置/NetCDF/JSON/namelist，Bash 保持控制权 ==============================
cycle_tool() {
  if [[ ${TOOLS_ACTIVE:-0} != 1 ]]; then cycle_tools_python "$@"; return; fi
  local status output errors
  printf '%s\0' "$#" "$@" >&7 || die "metadata worker request failed"
  IFS= read -r -d '' status <&6 || die "metadata worker exited"
  IFS= read -r -d '' output <&6 || die "metadata worker output incomplete"
  IFS= read -r -d '' errors <&6 || die "metadata worker error response incomplete"
  printf '%s' "$output"
  printf '%s' "$errors" >&2
  return "$status"
}

start_cycle_tools() {
  TOOLS_SUBSHELL=$BASH_SUBSHELL
  TOOLS_ACTIVE=0 TOOLS_PID="" TOOLS_AREA=""
  # FIFO 属于本机进程通信，不放在可能不支持 FIFO 的并行数据盘。
  TOOLS_AREA=$(mktemp -d /tmp/cycle50_tools.XXXXXX) || die "cannot create private utility directory"
  mkfifo "$TOOLS_AREA/requests" "$TOOLS_AREA/responses" || die "cannot create utility pipes"
  cycle_tools_python --worker "$TOOLS_AREA/requests" "$TOOLS_AREA/responses" &
  TOOLS_PID=$!
  # 首次用双向描述符避免启动失败时卡在 FIFO open；READY 后仅保留正确端点，
  # 因而工具进程中途退出时，正常读操作仍能收到 EOF 而不是永久等候。
  exec 7<> "$TOOLS_AREA/requests"
  exec 6<> "$TOOLS_AREA/responses"
  local ready attempt limit=$((MAX_WAIT_SECONDS < 30 ? MAX_WAIT_SECONDS : 30))
  for ((attempt=0; attempt<limit; attempt++)); do
    if IFS= read -r -d '' -t 1 ready <&6; then break; fi
    kill -0 "$TOOLS_PID" 2>/dev/null || die "metadata worker failed during startup"
  done
  [[ ${ready:-} == READY ]] || die "metadata worker did not become ready"
  exec 7> "$TOOLS_AREA/requests"
  exec 6< "$TOOLS_AREA/responses"
  TOOLS_ACTIVE=1
}

stop_cycle_tools() {
  [[ -n ${TOOLS_AREA:-} && $BASH_SUBSHELL == "${TOOLS_SUBSHELL:-0}" ]] || return 0
  if [[ ${TOOLS_ACTIVE:-0} == 1 ]]; then
    (trap '' PIPE; printf '%s\0' 1 __STOP__ >&7) 2>/dev/null || true
  elif [[ -n ${TOOLS_PID:-} ]]; then
    kill "$TOOLS_PID" 2>/dev/null || true
  fi
  TOOLS_ACTIVE=0
  exec 7>&-
  exec 6<&-
  if [[ -n ${TOOLS_PID:-} ]]; then wait "$TOOLS_PID" || true; fi
  rm -rf "$TOOLS_AREA"
  TOOLS_PID="" TOOLS_AREA=""
}

cycle_tool_lock() {
  # 对继承的 fd 加锁；锁随 Bash 持有的同一 open-file description 保留。
  "$PYTHON_EXE" - "$1" "$2" <<'PY_CYCLE_LOCK'
import fcntl
import sys
try:
    fcntl.flock(int(sys.argv[2]), fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    print("ERROR: another driver owns RUN_ROOT: " + sys.argv[1], file=sys.stderr)
    sys.exit(1)
PY_CYCLE_LOCK
}

cycle_tools_python() {
  local launch=command
  # 后台 PID 必须就是 Python 工具进程，避免中间 shell 退出后留下孤儿进程。
  [[ $1 == --worker ]] && launch=exec
  "$launch" "$PYTHON_EXE" - "$REFERENCE_DRIVER" "$@" <<'PY_CYCLE_TOOLS'
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import sys
import time
import types
import contextlib
import io

cached_ref = None
cached_cfg = None

def main():
    global cached_ref, cached_cfg
    source = Path(sys.argv[1]).absolute()
    if cached_ref is None:
        text = source.read_text()
        body = text.split("<<'CYCLE_PYTHON'\n", 1)[1].rsplit("\nCYCLE_PYTHON", 1)[0]
        ref = types.ModuleType("cycle50_reference_utilities")
        ref.__file__ = str(source)
        sys.modules[ref.__name__] = ref
        exec(compile(body, str(source), "exec"), ref.__dict__)
        # Loading as a library never enters the original main/run controller.
        os.environ["CYCLE_DRIVER_SOURCE"] = str(source)
        cached_cfg = ref.Config.from_env()
        cached_ref = ref
    ref, cfg = cached_ref, cached_cfg
    command, args = sys.argv[2], sys.argv[3:]
    def moment(value):
        return ref.datetime.strptime(value, "%Y-%m-%d_%H:%M:%S").replace(tzinfo=ref.timezone.utc)
    def cycle(index):
        return ref.cycles()[int(index)]
    def emit_env(values):
        for key, value in values.items():
            print("export " + key + "=" + shlex.quote(str(value)))
    def control_identity():
        p = Path(os.environ["READABLE_DRIVER_SOURCE"])
        return {**ref.file_identity(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    def guard_control(root):
        record = root / "experiment.json"
        if record.exists():
            old = json.loads(record.read_text()).get("readable_driver")
            if old is not None and old != control_identity():
                raise ref.DriverError(f"Bash controller changed: {root}; choose a new RUN_ROOT")
    if command == "config-env":
        emit_env({"SELECTED_GROUPS": " ".join(map(str, cfg.groups)),
                  "FILTERS": " ".join(cfg.filters), "MEMBER_IDS": " ".join(map(str, ref.MEMBERS)),
                  "CYCLE_COUNT": len(ref.cycles()), "RESUME": int(cfg.resume),
                  "ATM_VARS": ref.ATM_VARS, "OCEAN_VARS": ref.OCEAN_VARS,
                  "POLL_SECONDS": cfg.poll, "MAX_WAIT_SECONDS": cfg.max_wait,
                  "MAX_WRF_ATTEMPTS": cfg.wrf_attempts, "DART_TASKS": cfg.dart_tasks,
                  "WRF_TASKS": cfg.wrf_tasks, "TASKS_PER_NODE": cfg.ptile})
    elif command == "plan":
        print(json.dumps(ref.plan(cfg), indent=2))
    elif command == "preflight":
        ref.preflight(cfg)
    elif command == "cycle-env":
        c = cycle(args[0])
        emit_env({"CSTAMP": ref.stamp(c.time), "CEND_STAMP": ref.stamp(c.end), "CTAG": c.tag,
                  "CYCLE_HOURS_H": c.hours, "LACC_STAMPS": " ".join(map(ref.stamp, c.lacc_times))})
    elif command == "state":
        ref.validate_state(Path(args[0]), moment(args[1]), args[2:])
    elif command == "boundary":
        ref.validate_boundary(Path(args[0]))
    elif command == "require":
        ref.require_file(Path(args[0]))
    elif command == "link":
        ref.link_readonly(Path(args[0]), Path(args[1]))
    elif command == "copy-file":
        ref.shutil.copyfile(Path(args[0]), Path(args[1]))
    elif command == "copy2":
        ref.shutil.copy2(Path(args[0]), Path(args[1]))
    elif command == "done":
        if not ref.checkpoint_ok(Path(args[0]), args[1], args[2] == "1"):
            return 3  # absent checkpoint, not a malformed/changed one
    elif command == "save":
        ref.save_checkpoint(Path(args[0]), args[1], list(map(Path, args[2:])))
    elif command == "init":
        exp = ref.Experiment(int(args[0]), args[1])
        root = cfg.root / exp.name
        guard_control(root)
        root, signature = ref.initialize_experiment(cfg, exp)
        path = root / "experiment.json"
        record = json.loads(path.read_text())
        record["readable_driver"] = control_identity()
        ref.atomic_json(path, record)
        print(str(root) + "\t" + signature)
    elif command == "signature":
        exp = ref.Experiment(int(args[0]), args[1])
        guard_control(cfg.root / exp.name)
        print(ref.experiment_signature(cfg, exp)[0])
    elif command == "producer":
        print(ref.prepare_producer(cfg, Path(args[0])))
    elif command == "observation-env":
        before = dict(os.environ)
        env = ref.observation_environment(cfg, Path(args[0]), cycle(args[1]), args[2])
        for key in before.keys() - env.keys():
            print("unset " + key)
        emit_env({k: v for k, v in env.items() if before.get(k) != v})
    elif command == "input-source":
        print(ref.input_source(cfg, Path(args[0]), cycle(args[1]), moment(args[2]), args[3], int(args[4])))
    elif command == "save-observations":
        marker, signature, work = Path(args[0]), args[1], Path(args[2])
        outputs = [p for p in work.rglob("*") if p.is_file() and p.stat().st_size]
        ref.save_checkpoint(marker, signature, outputs)
        saved = json.loads(marker.read_text())
        saved["obs_files"] = {"STANDARD": args[3], "LACC": args[4]}
        ref.atomic_json(marker, saved)
    elif command == "obs-paths":
        marker, root, c = Path(args[0]), Path(args[1]), cycle(args[2])
        base = root / "obs" / c.tag / "producer/4assimilation/1convert_obs/run_dir"
        files = {"STANDARD": str(base / f"obs_seq.STANDARD.{c.tag}"),
                 "LACC": str(base / f"obs_seq.LACC.{c.tag}_nr_sst_direction")}
        files.update(json.loads(marker.read_text()).get("obs_files", {}))
        emit_env({"OBS_STANDARD": files["STANDARD"], "OBS_LACC": files["LACC"]})
    elif command == "dart-namelist":
        ref.prepare_dart_namelist(Path(args[3]), cycle(args[4]), args[2], Path(args[0]),
                                  Path(args[1]), ref.Experiment(int(args[5]), args[6]))
    elif command == "validate-dart":
        work, c, ocean = Path(args[0]), cycle(args[1]), args[2] == "1"
        outputs = ref.validate_dart_outputs(work, c, ocean)
        if ref.dart_prior_inflation_overrides(work / "template.nml", c):
            outputs += ref.dart_prior_inflation_outputs(work, c.time, work, ocean)
        for path in outputs:
            print(path)
    elif command == "dart-script":
        print(ref.dart_job_script(cfg, Path(args[0])), end="")
    elif command == "wrf-script":
        print(ref.wrf_job_script(cfg, Path(args[0]), args[1]), end="")
    elif command == "wrf-namelist":
        c, exp = cycle(args[1]), ref.Experiment(int(args[2]), args[3])
        overrides = {"time_control.run_days": "0", "time_control.run_hours": str(c.hours),
                     "time_control.run_minutes": "0", "time_control.run_seconds": "0",
                     "time_control.history_interval": "30, 30", "time_control.frames_per_outfile": "1, 1",
                     "time_control.restart": ".false.", "time_control.input_from_file": ".true., .true.",
                     "domains.max_dom": "2", "physics.sf_ocean_physics": str(2 if exp.run_ocean else 0)}
        for prefix, t in (("start", c.time), ("end", c.end)):
            for part in ("year", "month", "day", "hour", "minute", "second"):
                overrides[f"time_control.{prefix}_{part}"] = f"{getattr(t, part)}, {getattr(t, part)}"
        ref.write_namelist(cfg.project / "0necessay_files/namelist.input.ens", Path(args[0]) / "namelist.input", overrides)
    elif command == "static":
        for path in ref.wrf_static_entries(cfg):
            print(path)
    elif command == "bc":
        print(cfg.bc(int(args[0])))
    elif command == "ic":
        print(cfg.ic(int(args[0])))
    elif command == "prior":
        print(ref.prior_file(Path(args[0]), moment(args[1]), args[2], int(args[3])))
    elif command == "expected":
        for p, t in ref.expected_wrf_files(Path(args[0]), cycle(args[1])):
            print(str(p) + "\t" + ref.stamp(t))
    elif command == "member-ready":
        if not ref.member_ready(Path(args[0]), cycle(args[1]), int(args[2]), args[3]):
            return 3
    elif command == "publish-prior":
        ref.publish_next_prior(Path(args[0]), cycle(args[1]), args[2], int(args[3]), Path(args[4]))
    elif command == "job-name":
        print(ref.job_name(Path(args[0]), cycle(args[1]), args[2]))
    elif command == "job-id":
        record = json.loads(Path(args[0]).read_text())
        if record.get("state") == "SUBMITTING":
            raise ref.DriverError(f"submission interrupted without confirmed job ID: {args[0]}; reconcile with LSF")
        print(record["job_id"])
    elif command == "job-members":
        record = json.loads(Path(args[0]).read_text())
        if record.get("state") == "SUBMITTING":
            raise ref.DriverError(f"unconfirmed array submission; reconcile with LSF: {args[0]}")
        print(str(record["job_id"]) + "\t" + " ".join(map(str, record["members"])))
    elif command == "submitting":
        ref.atomic_json(Path(args[0]), {"state": "SUBMITTING", "name": args[1], "members": list(map(int, args[2:]))})
    elif command == "submitted":
        record, status, output = Path(args[0]), int(args[1]), Path(args[2]).read_text()
        found = re.findall(r"Job\s*<(\d+)>", output)
        if status or len(found) != 1:
            raise ref.DriverError(f"unconfirmed LSF submission; reconcile {record} before retrying: {output}")
        saved = json.loads(record.read_text())
        saved.update(state="SUBMITTED", job_id=found[0])
        ref.atomic_json(record, saved)
        print(found[0])
    elif command == "lsf-states":
        for state in ref.LSF(cfg).states(args[0], tuple(map(int, args[1:]))):
            print(state if state is not None else "NONE")
    elif command == "complete":
        ref.atomic_json(Path(args[0]) / "complete.json", {"signature": args[1], "last_forecast": ref.stamp(ref.cycles()[-1].end)})
    elif command == "nonce":
        print(time.time_ns())
    else:
        raise ref.DriverError("unknown metadata operation: " + command)
    return 0

def invoke():
    try:
        return main()
    except Exception as exc:
        print("ERROR: " + str(exc), file=sys.stderr)
        return 1

def receive(stream):
    value = bytearray()
    while True:
        char = stream.read(1)
        if not char:
            return None
        if char == b"\0":
            return value.decode("utf-8", "surrogateescape")
        value.extend(char)

if sys.argv[2] == "--worker":
    base_argv = sys.argv[:2]
    with open(sys.argv[3], "rb") as requests, open(sys.argv[4], "wb", buffering=0) as responses:
        responses.write(b"READY\0")
        while True:
            count = receive(requests)
            if count is None:
                break
            arguments = [receive(requests) for _ in range(int(count))]
            if any(a is None for a in arguments) or arguments == ["__STOP__"]:
                break
            sys.argv = base_argv + arguments
            output, errors = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                status = invoke()
            for field in (str(status), output.getvalue(), errors.getvalue()):
                responses.write(field.encode("utf-8", "surrogateescape") + b"\0")
else:
    sys.exit(invoke())
PY_CYCLE_TOOLS
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then main "$@"; fi
