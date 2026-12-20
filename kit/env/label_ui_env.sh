# source <kit>/env/label_ui_env.sh   (bash/zsh)
_k="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
[ -f "$_k/env/label_ui_local.sh" ] && . "$_k/env/label_ui_local.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_LINK_MODE=copy UV_OFFLINE=1
alias label-ui-primary="bash $_k/scripts/start_primary.sh" label-ui-fallback="bash $_k/scripts/start_fallback.sh" label-ui-stop="bash $_k/scripts/stop.sh"
unset _k
