# 発表資料

`presentation.md` は Marp のスライドです。VS Code の Marp 拡張でプレビューし、PDF などにエクスポートできます。既存の結果図を `../report/figures/` と `../results/figures/` から参照するため、フォルダごと移動するときは参照先も含めてください。

`figures/matrix-workflow.drawio.svg` は draw.io の編集データを埋め込んだ SVG です。diagrams.net や対応する VS Code 拡張で開いて編集できます。SVG として直接表示している図と編集データは同じ内容ですが、編集・保存後の表示はエディタの SVG 書き出しに従います。

## GitHub Actions で PDF を生成

スライド、参照する図、またはワークフローの変更を push / pull request すると、`Build slides PDF` が `slides/presentation.pdf` を生成します。デフォルトブランチへの push と、デフォルトブランチでの手動実行では、PDF に差分があれば GitHub Actions が自動でコミット・push します。PDF の変更だけではワークフローを再実行しません。

pull request とその他のブランチでは自動コミットせず、生成した PDF を **Actions → Build slides PDF → 実行結果 → Artifacts → presentation-pdf** からダウンロードできます。自動 push には Actions の書き込み権限と、デフォルトブランチへの push を許可する設定が必要です。ワークフローとスライド・参照画像をリポジトリに push した後に利用できます。
