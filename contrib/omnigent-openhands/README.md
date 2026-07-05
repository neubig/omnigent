# omnigent-openhands

Community harness plugin that lets Omnigent run turns through the
[OpenHands Software Agent SDK](https://github.com/OpenHands/software-agent-sdk).

```bash
pip install omnigent omnigent-openhands
```

After installation, Omnigent discovers the plugin at startup and accepts:

```yaml
executor:
  type: omnigent
  config:
    harness: openhands
  model: openai/gpt-5.5
  auth:
    type: api_key
    api_key: $OPENAI_API_KEY
```

The harness uses an OpenHands local SDK conversation and registers lightweight
workspace shell/file tools inside the plugin. Tool calls are executed inside
OpenHands and are mirrored back to Omnigent as observed tool events.

This package intentionally depends on `openhands-sdk` without `openhands-tools`
for now. Current `openhands-tools` releases resolve to a transitive
`websockets>=15` dependency, while this Omnigent branch pins `websockets<15`.

## Configuration

The plugin spawn-env builder reads the Omnigent agent spec and sets:

- `HARNESS_OPENHANDS_MODEL`
- `HARNESS_OPENHANDS_API_KEY`
- `HARNESS_OPENHANDS_BASE_URL`
- `HARNESS_OPENHANDS_CWD`
- `HARNESS_OPENHANDS_ENABLE_BROWSER`
- `HARNESS_OPENHANDS_ENABLE_SUB_AGENTS`

If no explicit API key is supplied, the OpenHands SDK falls back to its normal
environment-variable provider resolution, such as `OPENAI_API_KEY`.
