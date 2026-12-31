# jun-transformer-lab v0.2.0

実際に学習した小型Decoder-only Transformerの内部を日本語のローカルWeb UIで観察する教育用ツール。

## 起動（macOS / Python 3.10以上）

ZIPを展開し、ターミナルで展開先へ移動します。

```bash
cd ~/Downloads/jun-transformer-lab
python3 -m jun_transformer_lab
```

ブラウザに `http://127.0.0.1:8769/` を直接入力し、ターミナルに表示される Session token を入力。
「内部を解析」を押してください。停止は Ctrl+C。別のポートは `--port 8770`。
実行時はPython標準ライブラリだけ使用し、Ollamaや外部API、パッケージのインストールは不要です。

## 観察できるもの

1. 単語/記号トークンとID（BOSを含む最大16トークン、語彙外はUNK）。
2. 学習済み単語埋め込み＋学習済み位置埋め込み。
3. 2ヘッドの実際のQ、K、V、QK内積÷√8、因果マスク、Softmax、重み付きV合計。
4. Head結合、出力射影、残差、LayerNorm、ReLU FFN、残差、LayerNorm。
5. 最終位置の語彙LogitsとTemperature適用後の確率。上位10件、全語彙に対して正規化。
6. Greedyまたは乱数シード付きSamplingの連続生成。EOSまたは特殊トークン、コンテキスト/ステップ上限で停止。
7. 元の33訓練文・語彙、訓練損失曲線。

入力例: `the sky is` → `blue` → `.` → EOS（Greedy、Temperature 1）。
Attention表の行はQuery、列はKey。未来位置はマスクされ、重み0。Attention重みは因果的な説明やモデルの真の推論理由を保証しない。

## モデル

1ブロック、埋め込み16次元、2ヘッド（各8次元）、FFN32次元、学習済み位置埋め込み16位置、4,429パラメータ（語彙サイズはUIで確認）。33の独自英語文を次トークン予測で全バッチAdam学習（seed 17、500ステップ）。訓練損失4.1381 → 0.5447（自然対数クロスエントロピー）。全パラメータを学習し、実際の重みをJSONに同梱。訓練・モデルの再作成にはNumPyが必要（通常の推論には不要）。

```bash
python3 -m pip install numpy
python3 tools/train.py
```

学習用勾配の数値差分スポット検証を実施。留保データなし、言語能力・汎化性能は未評価。英語単語/記号による単純なtokenizer（BPEではない）、日本語の学習なし。実モデルへの接続やOllama/ChatGPT内部の取得、GPU対応、複数層、RoPE、KV cacheは未実装。実際の大型モデルの構造や学習性能を代表するものではありません。

## 安全設計

127.0.0.1のみ待受、毎起動ランダムセッショントークン、Host/Origin厳格照合、固定APIと静的ファイル許可リスト、制限付きJSON入力、CSP、no-store、外部通信なし、入力/回答の永続保存なし。入力はコードとして実行しません。UIはテキストDOM生成のみ。共有サーバーや外部公開には適しません。ローカルマシン上の悪意あるプロセスからの隔離は保証しません。

## テスト

```bash
python3 -S -m unittest discover -s tests -v
node --check jun_transformer_lab/static/app.js
```

検証対象: Token、Embedding、Attentionの確率・未来マスク、QK内積・V合計、因果性、LayerNorm・Logits、予測・生成、入力制限、HTTP認証・Origin・Host・CSP・JSON。
実ブラウザによる描画・スマートフォン実機・Mac上での起動、GitHub Actionsの実行は未確認。

## v0.2.0 推論アニメーション

内部解析の後、推論アニメーションパネルで6段階（Token → Embedding → Q/K/V → Attention → FFN → Softmax）を再生できます。
再生・一時停止、前後のステップ、任意ステップへの移動、先頭へ戻る、0.5×/1×/2×速度を搭載。
数値は解析した実モデルのベクトル・Attention・Logitsから得られる確率を使用します。Attentionの線幅は重みに基づき、未来のKeyはマスクとして表示。選択トークンとHeadは既存の詳細画面に連動します。
最終段階の候補は最大確率を表示しており、Sampling生成結果とは区別されます。
アニメーションの速度や粒子は説明用の演出で、実際の処理時間・物理的なデータ転送・モデルの思考を再現するものではありません。符号色は緑（正）/紫（負）、濃さは各ベクトル内の相対的な絶対値です。
OSの動きを減らす設定では段階内の動きを抑えます。実ブラウザ描画とMac実機は未検証です。

```bash
node tests/test_animation.js
```
JavaScriptのテストはNode上の模擬DOM/Canvasを用いた操作・数値・描画呼び出しの確認であり、ブラウザの描画品質テストではありません。
