## Excel分析の再現

`uv` 環境で次を実行します。

```bash
uv run python main.py
```

`chat.txt` の分析を `2026年度.xlsx` の24か月分のシートから再計算し、
結果を `analysis_output/` に出力します。2023年4月のKinoko氏による大量投稿49件は、
Excel側ですでに除外済みです。