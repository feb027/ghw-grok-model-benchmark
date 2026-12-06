# MLH GHW Open Source Week — Line-Crossing Counter Benchmark

Benchmark suite comparing three AI coding models (Grok 4.7 High Fast, Grok 4.6 High Fast, and Composer 2.5 Fast) on an identical bidirectional line-crossing people counter prompt, paired with an automated pure-Python benchmark runner (un_benchmark.py) generated with **GitHub Copilot**.

## Automated Runner Output
| Run | LOC | Time (ms) | Status |
|---|---:|---:|---|
| run-1 | 280 | 239.09 | PASS |
| run-2 | 206 | 1136.60 | PASS |
| run-3 | 192 | 360.75 | PASS |

## Run
```bash
python run_benchmark.py
```
