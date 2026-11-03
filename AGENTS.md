# Runtime resource policy

- Until the user explicitly changes this instruction, use **physical GPUs 0 and 1 only** for all new GPU work in this project.
- Do not launch work on GPUs 2 or 3, even if idle. New launchers must enforce the allowlist `[0, 1]` and record physical GPU identity.
- Processes named `GPU` followed by digits are reclaimable dummy loads. Do not stop their tmux sessions.
- Keep frozen historical workers and their evidence unchanged. Some historical launchers enumerate four GPUs; do not use those launchers for new GPU campaigns under this policy.
- Remove disposable smoke payloads and completed logs after preserving the audit, selection evidence and any data needed for the chosen full run.
