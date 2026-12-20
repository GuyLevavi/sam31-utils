# source <kit>/env/label_ui_env.fish   (fish)
set -l _k (path resolve (status dirname)/..)
if test -f $_k/env/label_ui_local.sh
    for line in (grep '^export ' $_k/env/label_ui_local.sh | string replace -r '^export ' '')
        set -l kv (string split -m1 = $line)
        set -l v (string trim -c "'\"" -- $kv[2])
        set v (string replace -r '^\$\{\w+:-(.*)\}$' '$1' -- $v)   # ${X:-default} -> default
        set -q $kv[1]; or set -gx $kv[1] $v
    end
end
set -gx HF_HUB_OFFLINE 1; set -gx TRANSFORMERS_OFFLINE 1; set -gx UV_LINK_MODE copy; set -gx UV_OFFLINE 1
alias label-ui-primary "bash $_k/scripts/start_primary.sh"
alias label-ui-fallback "bash $_k/scripts/start_fallback.sh"
alias label-ui-stop "bash $_k/scripts/stop.sh"
