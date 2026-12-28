@echo off
rem Startet Agent-Venus-125B TQ als lokalen Server: http://127.0.0.1:8080 (OpenAI-kompatibel unter /v1)
rem Die drei Modelldateien gehoeren in den Ordner "venus" neben dieser Datei.
cd /d "%~dp0"
llama-server.exe -m venus\Sakura-Agent-Venus-125BA6B-TQ-38GB.gguf ^
  --ple venus\Sakura-Agent-Venus-125BA6B-NGRAM-IQ4_NL.gguf ^
  --mmproj venus\mmproj-Sakura-Agent-Venus-125BA6B-F16.gguf ^
  -ngl 999 -fa on -ub 512 -c 65536 -np 1 -ctk q8_0 -ctv q8_0 --jinja --temp 1.0 --top-p 0.95 --top-k 20 --host 127.0.0.1 --port 8080
pause
