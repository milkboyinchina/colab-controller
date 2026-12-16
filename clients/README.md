# clients/

Templates for client harnesses. `colabctl up` renders them into `clients-out/`
in the checkout root with the live endpoint substituted, so a client config
never needs editing between sessions.

## Placeholders

| Placeholder | Substituted with |
|---|---|
| `{{BASE_URL}}` | `http://127.0.0.1:<TUNNEL_PORT>/v1` |
| `{{MODEL}}` | the tier actually served, e.g. `UD-Q2_K_XL` |
| `{{FAMILY}}` | e.g. `qwen4` |
| `{{CONTEXT}}` | the context window, e.g. `65536` |
| `{{API_KEY}}` | `not-needed` (the engine has no key set by default) |

## Shipped

| Directory | For |
|---|---|
| `opencode/` | opencode — merge the block into `providers` |
| `pi/` | Pi (pi.dev) — merge the provider into `~/.pi/agent/models.json` |
| `dsh/` | DeepSeek Harness — merge into `$DSH_HOME/profiles/<profile>/cordis.patch.yml` |
| `openai-generic/` | any OpenAI-compatible client — source the `env` file |
| `litellm/` | LiteLLM proxy — run with `--config config.yaml` |
| `continue/` | Continue.dev — merge into the `models` array |
| `aider/` | Aider — source the `env` file |

## Adding one

Create `<harness>/<file>` with any of the placeholders above. No code change is
needed; `colabctl clients` picks it up on the next run.

Keep it boring: only the placeholders, no invented settings. A wrong config is
worse than no config.
