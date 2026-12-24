@echo off
rem Startet Hy4.1-flash TQ als lokalen Server: http://127.0.0.1:8080 (OpenAI-kompatibel unter /v1)
rem Die zwei Modelldateien gehoeren in den Ordner "hy41" neben dieser Datei.
cd /d "%~dp0"
llama-server.exe -m hy41\Sakura-Hy4.1-flash-TQK7-40GB.gguf ^
  --ple hy41\Sakura-Hy4.1-flash-NGRAM-IQ4_NL.gguf ^
  -ngl 999 -fa on -ub 512 -c 16384 -np 1 --jinja --temp 0.9 --top-p 1.0 --host 127.0.0.1 --port 8080
pause
