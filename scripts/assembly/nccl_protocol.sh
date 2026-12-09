#!/usr/bin/env bash
# 正式 worker 与短测共用的 NCCL 协议选择；auto 必须清除继承的强制值。
assembly_set_nccl_proto() {
  case "${1:-}" in
    ll) export NCCL_PROTO=LL ;;
    auto) unset NCCL_PROTO ;;
    *) printf '错误：nccl_proto 只支持 ll 或 auto\n' >&2; return 2 ;;
  esac
}

# 可 source 后调用函数，也可作为命令包装器：bash 本文件 auto python ...
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  if (($# < 2)); then
    printf '用法：bash nccl_protocol.sh ll|auto COMMAND [ARGS...]\n' >&2
    exit 2
  fi
  assembly_set_nccl_proto "$1" || exit "$?"
  shift
  exec "$@"
fi
