#!/bin/sh
# entropy-codec (ecdc) installer
#
# Pipe to a shell:
#   curl -fsSL https://raw.githubusercontent.com/acharneski/entropy-codec/main/install.sh | sh
#
# Or source directly in your current shell (also updates PATH immediately):
#   . /dev/stdin <<EOF
#   $(curl -fsSL https://raw.githubusercontent.com/acharneski/entropy-codec/main/install.sh)
#   EOF
#   # In bash/zsh:
#   source <(curl -fsSL https://raw.githubusercontent.com/acharneski/entropy-codec/main/install.sh)
#
# Environment variables:
#   ENTROPY_CODEC_VERSION      Pin a specific release tag (e.g. v0.1.0). Defaults to latest.
#   ENTROPY_CODEC_INSTALL_DIR  Installation directory. Defaults to ${XDG_BIN_HOME:-$HOME/.local/bin}.
#   ENTROPY_CODEC_REPO         GitHub owner/repo. Defaults to acharneski/entropy-codec.
#   ENTROPY_CODEC_SKIP_VERIFY  Set to 1 to skip SHA-256 checksum verification.
#   ENTROPY_CODEC_MODIFY_PATH  Set to 1 to append to shell rc file without prompting,
#                              or 0 to skip modifying shell rc files.
#   GITHUB_TOKEN               Optional GitHub token for API fallback requests.

# Wrapped in functions so partial downloads never execute and sourcing never
# calls `exit` or mutates the caller's shell options.

_ecdc_log() {
    printf '%s\n' "entropy-codec: $*"
}

_ecdc_err() {
    printf '%s\n' "entropy-codec: error: $*" >&2
}

_ecdc_have() {
    command -v "$1" >/dev/null 2>&1
}

_ecdc_usage() {
    cat <<'EOF'
Usage: install.sh [OPTIONS]

Install the latest entropy-codec (ecdc) release from GitHub for this OS and architecture.

Options:
  --local               Build and install ecdc + ecar from the local workspace (auto when run inside repo)
  --remote              Force downloading a prebuilt GitHub release even inside a local checkout
  --version <tag>       Install a specific release tag (e.g. v0.1.0; implies --remote)
  --install-dir <dir>   Target directory for the binaries (default: ~/.local/bin)
  --repo <owner/repo>   GitHub repository (default: acharneski/entropy-codec)
  --skip-verify         Skip SHA-256 checksum verification
  --modify-path         Append install directory to shell rc file without prompting
  --no-modify-path      Do not modify shell rc files or prompt
  --with-kit            Also install the Node.js ecdc-analyze.mjs kit into install-dir
  -h, --help            Show this help message

Environment variables:
  ENTROPY_CODEC_VERSION
  ENTROPY_CODEC_INSTALL_DIR
  ENTROPY_CODEC_REPO
  ENTROPY_CODEC_SKIP_VERIFY
  ENTROPY_CODEC_MODIFY_PATH
  ENTROPY_CODEC_WITH_KIT
  GITHUB_TOKEN
EOF
}

_ecdc_detect_target() {
    _ecdc_os="$(uname -s 2>/dev/null)" || return 1
    _ecdc_arch="$(uname -m 2>/dev/null)" || return 1

    # Detect Apple Silicon running under Rosetta 2
    if [ "$_ecdc_os" = "Darwin" ] && [ "$_ecdc_arch" = "x86_64" ]; then
        if [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || printf '0')" = "1" ]; then
            _ecdc_arch="arm64"
        fi
    fi

    case "$_ecdc_arch" in
        x86_64|amd64)
            _ecdc_arch_norm="x86_64"
            ;;
        aarch64|arm64)
            _ecdc_arch_norm="aarch64"
            ;;
        *)
            _ecdc_err "unsupported architecture: ${_ecdc_arch} (OS: ${_ecdc_os})"
            _ecdc_err "you can build from source with: cargo install --git https://github.com/${_ecdc_repo} entropy-codec-cli"
            return 1
            ;;
    esac

    case "$_ecdc_os" in
        Linux)
            _ecdc_target="${_ecdc_arch_norm}-unknown-linux-gnu"
            _ecdc_archive_ext="tar.gz"
            _ecdc_bin_ext=""
            ;;
        Darwin)
            _ecdc_target="${_ecdc_arch_norm}-apple-darwin"
            _ecdc_archive_ext="tar.gz"
            _ecdc_bin_ext=""
            ;;
        MINGW*|MSYS*|CYGWIN*)
            if [ "$_ecdc_arch_norm" != "x86_64" ]; then
                _ecdc_err "unsupported Windows architecture: ${_ecdc_arch}"
                return 1
            fi
            _ecdc_target="x86_64-pc-windows-msvc"
            _ecdc_archive_ext="zip"
            _ecdc_bin_ext=".exe"
            ;;
        *)
            _ecdc_err "unsupported operating system: ${_ecdc_os}"
            _ecdc_err "you can build from source with: cargo install --git https://github.com/${_ecdc_repo} entropy-codec-cli"
            return 1
            ;;
    esac

    return 0
}

_ecdc_download() {
    _ecdc_dl_url="$1"
    _ecdc_dl_out="$2"

    if _ecdc_have curl; then
        curl -fsSL --retry 3 "$_ecdc_dl_url" -o "$_ecdc_dl_out"
    elif _ecdc_have wget; then
        wget -qO "$_ecdc_dl_out" "$_ecdc_dl_url"
    else
        _ecdc_err "either curl or wget is required to download releases"
        return 1
    fi
}

_ecdc_resolve_latest_version() {
    _ecdc_latest_url="https://github.com/${_ecdc_repo}/releases/latest"
    _ecdc_tag=""

    # Prefer the web redirect to avoid unauthenticated GitHub API rate limits.
    if _ecdc_have curl; then
        _ecdc_effective="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "$_ecdc_latest_url" 2>/dev/null || true)"
        case "$_ecdc_effective" in
            */releases/tag/*)
                _ecdc_tag="${_ecdc_effective##*/releases/tag/}"
                _ecdc_tag="${_ecdc_tag%%\?*}"
                _ecdc_tag="${_ecdc_tag%%#*}"
                ;;
        esac
    fi

    # Fallback to the GitHub Releases API.
    if [ -z "$_ecdc_tag" ]; then
        _ecdc_api_url="https://api.github.com/repos/${_ecdc_repo}/releases/latest"
        _ecdc_api_json=""
        if _ecdc_have curl; then
            if [ -n "${GITHUB_TOKEN:-}" ]; then
                _ecdc_api_json="$(curl -fsSL -H "Authorization: Bearer ${GITHUB_TOKEN}" -H "Accept: application/vnd.github+json" "$_ecdc_api_url" 2>/dev/null || true)"
            else
                _ecdc_api_json="$(curl -fsSL -H "Accept: application/vnd.github+json" "$_ecdc_api_url" 2>/dev/null || true)"
            fi
        elif _ecdc_have wget; then
            if [ -n "${GITHUB_TOKEN:-}" ]; then
                _ecdc_api_json="$(wget -qO- --header="Authorization: Bearer ${GITHUB_TOKEN}" --header="Accept: application/vnd.github+json" "$_ecdc_api_url" 2>/dev/null || true)"
            else
                _ecdc_api_json="$(wget -qO- --header="Accept: application/vnd.github+json" "$_ecdc_api_url" 2>/dev/null || true)"
            fi
        else
            _ecdc_err "either curl or wget is required"
            return 1
        fi

        _ecdc_tag="$(printf '%s\n' "$_ecdc_api_json" | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
    fi

    if [ -z "$_ecdc_tag" ]; then
        _ecdc_err "could not determine the latest release for ${_ecdc_repo}"
        _ecdc_err "verify that a release exists at https://github.com/${_ecdc_repo}/releases or set ENTROPY_CODEC_VERSION"
        return 1
    fi

    _ecdc_version="$_ecdc_tag"
    return 0
}

_ecdc_sha256() {
    _ecdc_hash_file="$1"
    if _ecdc_have sha256sum; then
        sha256sum "$_ecdc_hash_file" | awk '{print $1}'
    elif _ecdc_have shasum; then
        shasum -a 256 "$_ecdc_hash_file" | awk '{print $1}'
    elif _ecdc_have openssl; then
        openssl dgst -sha256 "$_ecdc_hash_file" | awk '{print $NF}'
    else
        return 1
    fi
}

_ecdc_verify_checksum() {
    _ecdc_archive_path="$1"
    _ecdc_archive_name="$2"
    _ecdc_sums_path="$3"

    if [ "$_ecdc_skip_verify" = "1" ]; then
        return 0
    fi

    if [ ! -f "$_ecdc_sums_path" ]; then
        _ecdc_log "warning: SHA256SUMS.txt not available; skipping checksum verification"
        return 0
    fi

    _ecdc_expected="$(awk -v name="$_ecdc_archive_name" '$2 == name || $2 == "*" name {print $1; exit}' "$_ecdc_sums_path")"
    if [ -z "$_ecdc_expected" ]; then
        _ecdc_log "warning: ${_ecdc_archive_name} not listed in SHA256SUMS.txt; skipping checksum verification"
        return 0
    fi

    _ecdc_actual="$(_ecdc_sha256 "$_ecdc_archive_path" 2>/dev/null || true)"
    if [ -z "$_ecdc_actual" ]; then
        _ecdc_log "warning: no sha256 tool found (sha256sum/shasum/openssl); skipping checksum verification"
        return 0
    fi

    if [ "$_ecdc_actual" != "$_ecdc_expected" ]; then
        _ecdc_err "SHA-256 checksum mismatch for ${_ecdc_archive_name}"
        _ecdc_err "  expected: ${_ecdc_expected}"
        _ecdc_err "  actual:   ${_ecdc_actual}"
        return 1
    fi

    _ecdc_log "verified SHA-256 checksum"
    return 0
}

_ecdc_extract() {
    _ecdc_ext_archive="$1"
    _ecdc_ext_dest="$2"

    case "$_ecdc_archive_ext" in
        tar.gz)
            if ! _ecdc_have tar; then
                _ecdc_err "tar is required to extract ${_ecdc_ext_archive}"
                return 1
            fi
            tar -xzf "$_ecdc_ext_archive" -C "$_ecdc_ext_dest"
            ;;
        zip)
            if _ecdc_have unzip; then
                unzip -q "$_ecdc_ext_archive" -d "$_ecdc_ext_dest"
            elif _ecdc_have 7z; then
                7z x -y "-o${_ecdc_ext_dest}" "$_ecdc_ext_archive" >/dev/null
            elif _ecdc_have tar; then
                tar -xf "$_ecdc_ext_archive" -C "$_ecdc_ext_dest"
            else
                _ecdc_err "unzip, 7z, or bsdtar is required to extract ${_ecdc_ext_archive}"
                return 1
            fi
            ;;
        *)
            _ecdc_err "unsupported archive format: ${_ecdc_archive_ext}"
            return 1
            ;;
    esac
}

_ecdc_detect_rc_file() {
    _ecdc_shell_name="${SHELL:-}"
    _ecdc_shell_name="${_ecdc_shell_name##*/}"

    case "$_ecdc_shell_name" in
        zsh)
            _ecdc_rc_file="${ZDOTDIR:-${HOME}}/.zshrc"
            _ecdc_path_line="export PATH=\"${_ecdc_install_dir}:\$PATH\""
            ;;
        bash)
            if [ "$_ecdc_os" = "Darwin" ]; then
                if [ -f "${HOME}/.bash_profile" ] || [ ! -f "${HOME}/.bashrc" ]; then
                    _ecdc_rc_file="${HOME}/.bash_profile"
                else
                    _ecdc_rc_file="${HOME}/.bashrc"
                fi
            else
                if [ -f "${HOME}/.bashrc" ] || [ ! -f "${HOME}/.bash_profile" ]; then
                    _ecdc_rc_file="${HOME}/.bashrc"
                else
                    _ecdc_rc_file="${HOME}/.bash_profile"
                fi
            fi
            _ecdc_path_line="export PATH=\"${_ecdc_install_dir}:\$PATH\""
            ;;
        fish)
            _ecdc_rc_file="${XDG_CONFIG_HOME:-${HOME}/.config}/fish/config.fish"
            _ecdc_path_line="set -gx PATH \"${_ecdc_install_dir}\" \$PATH"
            ;;
        ksh|mksh)
            if [ -f "${HOME}/.kshrc" ]; then
                _ecdc_rc_file="${HOME}/.kshrc"
            else
                _ecdc_rc_file="${HOME}/.profile"
            fi
            _ecdc_path_line="export PATH=\"${_ecdc_install_dir}:\$PATH\""
            ;;
        *)
            _ecdc_rc_file="${HOME}/.profile"
            _ecdc_path_line="export PATH=\"${_ecdc_install_dir}:\$PATH\""
            ;;
    esac
}

_ecdc_append_path_to_rc() {
    _ecdc_rc_dir="${_ecdc_rc_file%/*}"
    if [ -n "$_ecdc_rc_dir" ] && [ "$_ecdc_rc_dir" != "$_ecdc_rc_file" ]; then
        mkdir -p "$_ecdc_rc_dir" || {
            _ecdc_err "failed to create directory: ${_ecdc_rc_dir}"
            return 1
        }
    fi

    if {
        printf '\n# Added by entropy-codec installer\n'
        printf '%s\n' "$_ecdc_path_line"
    } >> "$_ecdc_rc_file"; then
        _ecdc_log "added ${_ecdc_install_dir} to ${_ecdc_rc_file}"
        _ecdc_log "restart your shell or run: . \"${_ecdc_rc_file}\""
        return 0
    else
        _ecdc_err "failed to update ${_ecdc_rc_file}"
        return 1
    fi
}

_ecdc_configure_path() {
    # Normalize trailing slash on install dir (unless it is "/").
    _ecdc_norm_dir="$_ecdc_install_dir"
    while [ "$_ecdc_norm_dir" != "/" ]; do
        case "$_ecdc_norm_dir" in
            */) _ecdc_norm_dir="${_ecdc_norm_dir%/}" ;;
            *) break ;;
        esac
    done
    _ecdc_install_dir="$_ecdc_norm_dir"

    case ":${PATH}:" in
        *":${_ecdc_install_dir}:"*|*":${_ecdc_install_dir}/:"*)
            return 0
            ;;
    esac

    # Export PATH so sourcing this script makes the binary available immediately.
    PATH="${_ecdc_install_dir}:${PATH}"
    export PATH

    _ecdc_detect_rc_file

    if [ -f "$_ecdc_rc_file" ] && grep -Fq "$_ecdc_path_line" "$_ecdc_rc_file" 2>/dev/null; then
        _ecdc_log ""
        _ecdc_log "${_ecdc_install_dir} is not yet in your current PATH, but ${_ecdc_rc_file} already configures it."
        _ecdc_log "Restart your shell or run: . \"${_ecdc_rc_file}\""
        return 0
    fi

    _ecdc_log ""
    _ecdc_log "${_ecdc_install_dir} is not in your PATH."

    case "$_ecdc_modify_path" in
        1|yes|true)
            _ecdc_append_path_to_rc || true
            return 0
            ;;
        0|no|false)
            _ecdc_log "Add the following line to ${_ecdc_rc_file}:"
            _ecdc_log "  ${_ecdc_path_line}"
            return 0
            ;;
    esac

    _ecdc_reply=""
    if [ -t 0 ]; then
        printf '%s' "entropy-codec: append '${_ecdc_path_line}' to ${_ecdc_rc_file}? [Y/n] "
        IFS= read -r _ecdc_reply || _ecdc_reply="n"
    elif ( : </dev/tty && : >/dev/tty ) 2>/dev/null; then
        printf '%s' "entropy-codec: append '${_ecdc_path_line}' to ${_ecdc_rc_file}? [Y/n] " >/dev/tty
        IFS= read -r _ecdc_reply </dev/tty || _ecdc_reply="n"
    else
        _ecdc_log "Add the following line to ${_ecdc_rc_file}:"
        _ecdc_log "  ${_ecdc_path_line}"
        return 0
    fi

    case "$_ecdc_reply" in
        ""|[Yy]|[Yy][Ee][Ss])
            _ecdc_append_path_to_rc || true
            ;;
        *)
            _ecdc_log "Skipped updating ${_ecdc_rc_file}. To add it manually, append:"
            _ecdc_log "  ${_ecdc_path_line}"
            ;;
    esac
    return 0
}

_ecdc_cleanup() {
    if [ -n "${_ecdc_tmpdir:-}" ] && [ -d "${_ecdc_tmpdir}" ]; then
        rm -rf "$_ecdc_tmpdir"
    fi
    unset _ecdc_repo _ecdc_version _ecdc_install_dir _ecdc_skip_verify _ecdc_modify_path \
        _ecdc_os _ecdc_arch _ecdc_arch_norm _ecdc_target _ecdc_archive_ext _ecdc_bin_ext \
        _ecdc_dl_url _ecdc_dl_out _ecdc_latest_url _ecdc_tag _ecdc_effective \
        _ecdc_api_url _ecdc_api_json _ecdc_hash_file _ecdc_archive_path _ecdc_archive_name \
        _ecdc_sums_path _ecdc_expected _ecdc_actual _ecdc_ext_archive _ecdc_ext_dest \
        _ecdc_tmpdir _ecdc_base_url _ecdc_stage_name _ecdc_stage_dir \
        _ecdc_bin _ecdc_bin_name \
        _ecdc_shell_name _ecdc_rc_file _ecdc_path_line _ecdc_reply _ecdc_rc_dir _ecdc_norm_dir \
        2>/dev/null || true
}

entropy_codec_install() {
    if [ -n "${ZSH_VERSION:-}" ]; then
        setopt local_options null_glob
    fi

    _ecdc_repo="${ENTROPY_CODEC_REPO:-acharneski/entropy-codec}"
    _ecdc_version="${ENTROPY_CODEC_VERSION:-}"
    _ecdc_install_dir="${ENTROPY_CODEC_INSTALL_DIR:-${XDG_BIN_HOME:-${HOME}/.local/bin}}"
    _ecdc_skip_verify="${ENTROPY_CODEC_SKIP_VERIFY:-0}"
    _ecdc_modify_path="${ENTROPY_CODEC_MODIFY_PATH:-}"
    _ecdc_with_kit="${ENTROPY_CODEC_WITH_KIT:-0}"
    _ecdc_local_mode="${ENTROPY_CODEC_LOCAL:-auto}"
    _ecdc_tmpdir=""

    while [ $# -gt 0 ]; do
        case "$1" in
            --local)
                _ecdc_local_mode="1"
                shift
                ;;
            --remote)
                _ecdc_local_mode="0"
                shift
                ;;
            --version)
                if [ $# -lt 2 ]; then
                    _ecdc_err "--version requires a value"
                    _ecdc_cleanup
                    return 1
                fi
                _ecdc_version="$2"
                _ecdc_local_mode="0"
                shift 2
                ;;
            --install-dir)
                if [ $# -lt 2 ]; then
                    _ecdc_err "--install-dir requires a value"
                    _ecdc_cleanup
                    return 1
                fi
                _ecdc_install_dir="$2"
                shift 2
                ;;
            --repo)
                if [ $# -lt 2 ]; then
                    _ecdc_err "--repo requires a value"
                    _ecdc_cleanup
                    return 1
                fi
                _ecdc_repo="$2"
                shift 2
                ;;
            --skip-verify)
                _ecdc_skip_verify="1"
                shift
                ;;
            --modify-path)
                _ecdc_modify_path="1"
                shift
                ;;
            --no-modify-path)
                _ecdc_modify_path="0"
                shift
                ;;
            --with-kit)
                _ecdc_with_kit="1"
                shift
                ;;
            -h|--help)
                _ecdc_usage
                _ecdc_cleanup
                return 0
                ;;
            *)
                _ecdc_err "unknown option: $1 (use --help for usage)"
                _ecdc_cleanup
                return 1
                ;;
        esac
    done

    if ! _ecdc_detect_target; then
        _ecdc_cleanup
        return 1
    fi

    # Auto-detect local workspace checkout when no explicit release version was requested.
    if [ "$_ecdc_local_mode" = "auto" ]; then
        if [ -z "$_ecdc_version" ] && [ -f "./Cargo.toml" ] && [ -f "./crates/entropy-codec-cli/Cargo.toml" ] && _ecdc_have cargo; then
            _ecdc_local_mode="1"
        else
            _ecdc_local_mode="0"
        fi
    fi

    if [ "$_ecdc_local_mode" = "1" ]; then
        if ! _ecdc_have cargo; then
            _ecdc_err "--local requires cargo in PATH"
            _ecdc_cleanup
            return 1
        fi
        _ecdc_log "building local workspace release binaries (ecdc, ecar)..."
        if ! cargo build --release -p entropy-codec-cli --bin ecdc --bin ecar; then
            _ecdc_err "cargo build failed"
            _ecdc_cleanup
            return 1
        fi
        if ! mkdir -p "$_ecdc_install_dir"; then
            _ecdc_err "failed to create install directory: ${_ecdc_install_dir}"
            _ecdc_cleanup
            return 1
        fi
        _ecdc_installed_bins=""
        for _ecdc_b in ecdc ecar; do
            _ecdc_bin_name="${_ecdc_b}${_ecdc_bin_ext}"
            _ecdc_bin="./target/release/${_ecdc_bin_name}"
            if [ -f "$_ecdc_bin" ]; then
                if _ecdc_have install; then
                    install -m 755 "$_ecdc_bin" "${_ecdc_install_dir}/${_ecdc_bin_name}" || {
                        _ecdc_err "failed to install ${_ecdc_bin_name} to ${_ecdc_install_dir}"
                        _ecdc_cleanup
                        return 1
                    }
                else
                    cp "$_ecdc_bin" "${_ecdc_install_dir}/${_ecdc_bin_name}" && chmod 755 "${_ecdc_install_dir}/${_ecdc_bin_name}" || {
                        _ecdc_err "failed to install ${_ecdc_bin_name} to ${_ecdc_install_dir}"
                        _ecdc_cleanup
                        return 1
                    }
                fi
                _ecdc_installed_bins="${_ecdc_installed_bins:+${_ecdc_installed_bins}, }${_ecdc_bin_name}"
            fi
        done
        _ecdc_log "installed local build (${_ecdc_installed_bins}) to ${_ecdc_install_dir}"
        if [ "$_ecdc_with_kit" = "1" ] && [ -f "./scripts/ecdc-analyze.mjs" ]; then
            if _ecdc_have install; then
                install -m 755 "./scripts/ecdc-analyze.mjs" "${_ecdc_install_dir}/ecdc-analyze.mjs" || true
            else
                cp "./scripts/ecdc-analyze.mjs" "${_ecdc_install_dir}/ecdc-analyze.mjs" && chmod 755 "${_ecdc_install_dir}/ecdc-analyze.mjs" || true
            fi
            _ecdc_log "installed ecdc-analyze.mjs to ${_ecdc_install_dir}"
        fi
        _ecdc_cargo_bin="${CARGO_HOME:-${HOME}/.cargo}/bin"
        if [ "$_ecdc_cargo_bin" != "$_ecdc_install_dir" ] && [ -d "$_ecdc_cargo_bin" ]; then
            for _ecdc_b in ecdc ecar; do
                _ecdc_bin_name="${_ecdc_b}${_ecdc_bin_ext}"
                if [ -f "${_ecdc_cargo_bin}/${_ecdc_bin_name}" ] && [ -f "${_ecdc_install_dir}/${_ecdc_bin_name}" ]; then
                    if cp "${_ecdc_install_dir}/${_ecdc_bin_name}" "${_ecdc_cargo_bin}/${_ecdc_bin_name}" 2>/dev/null; then
                        chmod 755 "${_ecdc_cargo_bin}/${_ecdc_bin_name}" 2>/dev/null || true
                        _ecdc_log "updated shadowed ${_ecdc_cargo_bin}/${_ecdc_bin_name}"
                    else
                        _ecdc_log "warning: stale ${_ecdc_cargo_bin}/${_ecdc_bin_name} may shadow ${_ecdc_install_dir}/${_ecdc_bin_name}"
                    fi
                fi
            done
        fi
        _ecdc_configure_path
        _ecdc_cleanup
        return 0
    fi

    if [ -z "$_ecdc_version" ]; then
        _ecdc_log "resolving latest release from ${_ecdc_repo}..."
        if ! _ecdc_resolve_latest_version; then
            _ecdc_cleanup
            return 1
        fi
    else
        case "$_ecdc_version" in
            v*) ;;
            *) _ecdc_version="v${_ecdc_version}" ;;
        esac
    fi

    _ecdc_stage_name="entropy-codec-${_ecdc_version}-${_ecdc_target}"
    _ecdc_archive_name="${_ecdc_stage_name}.${_ecdc_archive_ext}"
    _ecdc_base_url="${ENTROPY_CODEC_DOWNLOAD_BASE_URL:-https://github.com/${_ecdc_repo}/releases/download/${_ecdc_version}}"

    _ecdc_tmpdir="$(mktemp -d 2>/dev/null || mktemp -d -t entropy-codec)" || {
        _ecdc_err "failed to create temporary directory"
        _ecdc_cleanup
        return 1
    }

    _ecdc_log "downloading ${_ecdc_archive_name}..."
    if ! _ecdc_download "${_ecdc_base_url}/${_ecdc_archive_name}" "${_ecdc_tmpdir}/${_ecdc_archive_name}"; then
        _ecdc_err "failed to download ${_ecdc_base_url}/${_ecdc_archive_name}"
        _ecdc_cleanup
        return 1
    fi

    if [ "$_ecdc_skip_verify" != "1" ]; then
        _ecdc_download "${_ecdc_base_url}/SHA256SUMS.txt" "${_ecdc_tmpdir}/SHA256SUMS.txt" 2>/dev/null || true
        if ! _ecdc_verify_checksum "${_ecdc_tmpdir}/${_ecdc_archive_name}" "$_ecdc_archive_name" "${_ecdc_tmpdir}/SHA256SUMS.txt"; then
            _ecdc_cleanup
            return 1
        fi
    fi

    _ecdc_log "extracting ${_ecdc_archive_name}..."
    mkdir -p "${_ecdc_tmpdir}/extract" || {
        _ecdc_err "failed to create extraction directory"
        _ecdc_cleanup
        return 1
    }
    if ! _ecdc_extract "${_ecdc_tmpdir}/${_ecdc_archive_name}" "${_ecdc_tmpdir}/extract"; then
        _ecdc_err "failed to extract ${_ecdc_archive_name}"
        _ecdc_cleanup
        return 1
    fi

    _ecdc_stage_dir="${_ecdc_tmpdir}/extract/${_ecdc_stage_name}"
    if [ ! -d "$_ecdc_stage_dir" ]; then
        _ecdc_stage_dir="${_ecdc_tmpdir}/extract"
    fi

    if ! mkdir -p "$_ecdc_install_dir"; then
        _ecdc_err "failed to create install directory: ${_ecdc_install_dir}"
        _ecdc_cleanup
        return 1
    fi

    _ecdc_bin_name="ecdc${_ecdc_bin_ext}"
    _ecdc_bin="${_ecdc_stage_dir}/${_ecdc_bin_name}"
    if [ ! -f "$_ecdc_bin" ]; then
        _ecdc_err "${_ecdc_bin_name} binary not found in ${_ecdc_archive_name}"
        _ecdc_cleanup
        return 1
    fi

    if _ecdc_have install; then
        if ! install -m 755 "$_ecdc_bin" "${_ecdc_install_dir}/${_ecdc_bin_name}"; then
            _ecdc_err "failed to install ${_ecdc_bin_name} to ${_ecdc_install_dir}"
            _ecdc_cleanup
            return 1
        fi
    else
        if ! cp "$_ecdc_bin" "${_ecdc_install_dir}/${_ecdc_bin_name}" || ! chmod 755 "${_ecdc_install_dir}/${_ecdc_bin_name}"; then
            _ecdc_err "failed to install ${_ecdc_bin_name} to ${_ecdc_install_dir}"
            _ecdc_cleanup
            return 1
        fi
    fi

    _ecdc_installed_bins="${_ecdc_bin_name}"
    _ecdc_ecar_name="ecar${_ecdc_bin_ext}"
    if [ -f "${_ecdc_stage_dir}/${_ecdc_ecar_name}" ]; then
        if _ecdc_have install; then
            install -m 755 "${_ecdc_stage_dir}/${_ecdc_ecar_name}" "${_ecdc_install_dir}/${_ecdc_ecar_name}" || true
        else
            cp "${_ecdc_stage_dir}/${_ecdc_ecar_name}" "${_ecdc_install_dir}/${_ecdc_ecar_name}" && chmod 755 "${_ecdc_install_dir}/${_ecdc_ecar_name}" || true
        fi
        _ecdc_installed_bins="${_ecdc_installed_bins}, ${_ecdc_ecar_name}"
    fi

    if [ "$_ecdc_with_kit" = "1" ]; then
        if [ -f "${_ecdc_stage_dir}/ecdc-analyze.mjs" ]; then
            cp "${_ecdc_stage_dir}/ecdc-analyze.mjs" "${_ecdc_install_dir}/ecdc-analyze.mjs" && chmod 755 "${_ecdc_install_dir}/ecdc-analyze.mjs" || true
            _ecdc_installed_bins="${_ecdc_installed_bins}, ecdc-analyze.mjs"
        elif _ecdc_download "${_ecdc_base_url}/ecdc-analyze.mjs" "${_ecdc_tmpdir}/ecdc-analyze.mjs" 2>/dev/null; then
            cp "${_ecdc_tmpdir}/ecdc-analyze.mjs" "${_ecdc_install_dir}/ecdc-analyze.mjs" && chmod 755 "${_ecdc_install_dir}/ecdc-analyze.mjs" || true
            _ecdc_installed_bins="${_ecdc_installed_bins}, ecdc-analyze.mjs"
        fi
    fi

    _ecdc_log "installed ${_ecdc_version} (${_ecdc_installed_bins}) to ${_ecdc_install_dir}"

    _ecdc_configure_path

    _ecdc_cleanup
    return 0
}

entropy_codec_install "$@"
