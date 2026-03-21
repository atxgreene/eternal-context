# codebase-memory-mcp local usage

Backed by `mcporter` config at `config/mcporter.json`.

## Indexed projects
- `C-Users-austi-.openclaw-workspace-repos-bookish-adventure`
- `C-Users-austi-.openclaw-workspace-repos-openclaw-workspace-backup`

## Examples

List projects:

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\codebase-memory-mcp.ps1 list_projects
```

Architecture for workspace backup repo:

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\codebase-memory-mcp.ps1 get_architecture project=C-Users-austi-.openclaw-workspace-repos-openclaw-workspace-backup
```

Search graph:

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\codebase-memory-mcp.ps1 search_graph project=C-Users-austi-.openclaw-workspace-repos-openclaw-workspace-backup label=Function name_pattern=.*agent.*
```

Re-index a repo:

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\codebase-memory-mcp.ps1 index_repository repo_path=C:\Users\austi\.openclaw\workspace\repos\bookish-adventure
```

## Notes
- Native OpenClaw config injection from the upstream repo is incompatible with this local OpenClaw build.
- Current working path is `mcporter` sidecar integration, which avoids breaking gateway config.
