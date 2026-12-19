# Using DynaLM with Continue (VS Code)

This guide covers connecting the [Continue](https://www.continue.dev/) VS Code extension to a local DynaLM server using its OpenAI-compatible API endpoint.

## 1. Start the DynaLM server

Start DynaLM with an increased context window and quantized KV cache to avoid token-limit errors from Continue:

### Windows (PowerShell)
```powershell
& "$env:LOCALAPPDATA\Programs\DynaLM\bin\dynalm.exe" serve qwen2.5:1.5b --ctx 8192 --kv q8_0
```

### macOS / Linux
```bash
dynalm serve qwen2.5:1.5b --ctx 8192 --kv q8_0
```

Confirm the server is listening on `http://127.0.0.1:8000` (and Studio is available at `http://127.0.0.1:8000/studio`).

## 2. Configure Continue (`config.yaml`)

Open your Continue config file (`~/.continue/config.yaml` on Linux/macOS, or `$HOME\.continue\config.yaml` on Windows) and add your local DynaLM model:

```yaml
name: Main Config
version: 1.0.0
schema: v1
models:
  - name: DynaLM (qwen2.5:1.5b)
    provider: openai
    model: qwen2.5:1.5b
    apiBase: http://127.0.0.1:8000/v1
    apiKey: dynalm-local
    defaultCompletionOptions:
      contextLength: 4096
      maxTokens: 1024
    roles:
      - chat
      - edit
      - autocomplete
```

Save the file (`Ctrl+S`). Continue reloads `config.yaml` automatically.

## 3. Test the connection

1. Open the Continue panel in VS Code (`Ctrl+L`).
2. Select **DynaLM (qwen2.5:1.5b)** from the model dropdown.
3. Send a test prompt (e.g., `Write hello world in Python`).

## Troubleshooting

### `prompt + max_new_tokens exceeds the KV cache capacity`
Continue sends a large default token budget that can exceed DynaLM's default 4096-token KV cache (`--ctx N|auto`). To fix this:
- Start `dynalm serve` with a larger context, `--ctx 8192` or `--ctx auto` (sized from free RAM), and `--kv q8_0` (which halves KV cache memory).
- Set `defaultCompletionOptions` (`contextLength` and `maxTokens`) in `config.yaml`.

### Changes to `--ctx` do not take effect
If an older `dynalm.exe` process is still bound to port `8000`, your new flags will not serve requests. On Windows (PowerShell), check and stop the stale process:

```powershell
Get-NetTCPConnection -LocalPort 8000 -ErrorAction SilentlyContinue | Select-Object LocalAddress,LocalPort,OwningProcess,State
Stop-Process -Id <PID> -Force
```
