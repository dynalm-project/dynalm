# Using DynaLM with Continue (VS Code)

This guide covers connecting the [Continue](https://www.continue.dev/) VS Code extension to a local DynaLM server using its OpenAI-compatible API endpoint.

## 1. Start the DynaLM server

Start DynaLM with an increased context window and quantized KV cache to avoid token-limit errors from Continue:

### Windows (PowerShell)
```powershell
& "$env:LOCALAPPDATA\Programs\DynaLM\bin\dynalm.exe" serve qwen2.5:1.5b --ctx 8192 --kv q8_0