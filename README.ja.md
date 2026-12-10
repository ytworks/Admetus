# Admetus

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)

[English](README.md) | **日本語**

Admetus は SMILES から ADMET 特性を予測します。公開データセットごとに LightGBM の fold
アンサンブルを 1 つ学習し、特徴量は Morgan フィンガープリントと 2D ファーマコフォアシグネチャの
連結です。CLI は人間よりもプログラムが使うことを前提にしており、自己記述的・非対話・終了コードが
安定しています。

SMILES の列を持つ CSV を渡すと予測列を追記します。それ以外の列は、受け取ったままバイト単位で
変えずに返します。

> **状態: バージョン 0.1。** 全 29 エンドポイントの学習済みバンドルを
> [`models-v0.1.0`](https://github.com/ytworks/Admetus/releases/tag/models-v0.1.0) として
> 公開しています。`admetus models pull --all` が各アーカイブを検証しながら導入します。
> インターフェースは今後変わることがあります。

- [特長](#特長)
- [仕組み](#仕組み)
- [必要なもの](#必要なもの)
- [インストール](#インストール)
- [クイックスタート](#クイックスタート)
- [CLI リファレンス](#cli-リファレンス)
- [出力列](#出力列)
- [エンドポイント](#エンドポイント)
- [ベンチマーク](#ベンチマーク)
- [OpenADMET](#openadmet)
- [設定](#設定)
- [制限](#制限)
- [開発](#開発)
- [参考文献](#参考文献)
- [ライセンス](#ライセンス)

## 特長

- **29 エンドポイント**、公開データセットごとに 1 モデル。Therapeutics Data Commons の ADMET
  ベンチマークグループの 22 データセットと、さらに 7 件の公開 ADMET データセット。
- **第二のソース。** `admetus openadmet` が、OpenADMET data-catalogs のデポジションを同じ方法で
  学習した 46 エンドポイントを提供します。レジストリと models ディレクトリは別です。
- **他の列には手を付けません。** 引用符・改行コード・BOM・文字エンコーディング・列名の重複・
  列順はすべてそのまま残ります。解釈するのは SMILES 列だけです。
- **失敗した分子は報告し、別の分子に置き換えません。** パースできない入力は予測セルが空になり
  理由が入ります。実行自体は失敗になりません。
- **ハイパーパラメータの自動チューニング**を、モデルを交差検証するのと同じ分割の
  上で行います。study は SQLite に保存され再開できます。
- **数値に誠実であること。** 報告する指標にはすべてブートストラップ信頼区間を付け、交差検証スコアは
  偏りがあるものとして記録し性能としては報告せず、小規模データセットには過大に読まないための印を
  付けます。
- **プログラムのための設計。** `admetus endpoints --json` が全エンドポイントと出力列を説明するので、
  呼び出し側はこのファイルを読まずに呼び出しを組み立てられます。`admetus doctor` は 1 回の呼び出しで
  「予測できるか、できないなら何を直すか」を答えます。

## 仕組み

エンドポイントごとに個別に学習します。データセット間で化合物も単位もアッセイも共有していないためです。

1. **公開された行をそのままパースする。** SMILES は RDKit に渡すだけで、他に何もしません。塩の
   除去も電荷の中和も重複除去もありません。したがって同じ分子を指す 2 行は 2 行のまま残り、
   分割の両側に入り得ます。どの程度起きるかは後述の「限界」に記載しています。
2. **特徴量化する。** Morgan フィンガープリントと 2D ファーマコフォアシグネチャを連結します。
   ファーマコフォア側は 2 点または 3 点のファーマコフォア特徴の組と各ペアのトポロジカル距離を
   列挙するので、1 ビットが「ドナーとアクセプターが 4〜5 結合離れ、芳香環が両方から 6〜7 結合」
   のような意味を持ちます。
3. **ランダムに 20% をホールドアウトし**（seed 固定）、残りを fold に分ける。fold ごとに
   1 モデルを学習し、各モデルは自分の検証行で early stopping する。アンサンブルはその平均で、
   モデル間のばらつきを予測値の隣に出す。
4. **fold ごとに個別にチューニングして学習する。** 自動チューナーを fold ごとに 1 回実行し、
   その fold の検証行を watchlist として使い、チューナーが選んだ booster をアンサンブルの
   メンバーにする。したがって fold ごとにパラメータが異なり、試行数も fold ごとになる。
5. **1 度だけ測る。** ホールドアウトした 20% を 1 度だけ採点し、エンドポイント固有の指標と
   ブートストラップ区間で報告する。

データには途中で他に何もしません。標準化なし、重複の畳み込みなし、ラベル変換なし、出力の
クランプなし、列の枝刈りなし、確率の校正なし。ラベルは公開されたままの値で、LightGBM には
89,852 列のベクトルをそのまま渡します。これらはいずれも一度ここで実装して削除したもので、
複数は実測で有害でした。各々の代償は `docs/benchmark.md` に記録しています。

## 必要なもの

- Python 3.12 または 3.13
- OpenMP ランタイム。LightGBM の wheel はこれにリンクしていますが同梱していないため、無いと
  最初の予測が何も説明しない `dlopen` エラーで失敗します。`admetus doctor` が直し方を示します。
- macOS (arm64 または x86_64) もしくは Linux (amd64 または arm64)
- 全エンドポイントで予測する場合、メモリ 3 GB 程度

## インストール

macOS では先に OpenMP ランタイムを入れます。

```bash
brew install libomp
```

Debian / Ubuntu では次のとおりです。

```bash
sudo apt-get install -y libgomp1
```

そのうえでパッケージを入れます。

```bash
uv pip install -e '.[train]'
```

実際に予測できる状態かを確認します。

```bash
admetus doctor
```

### Docker

イメージには OpenMP ランタイムが入っているので、ほかに何も必要ありません。

```bash
docker run --rm -v "$PWD:/data" ghcr.io/ytworks/admetus:latest endpoints
```

予測にはバンドルも必要です。イメージは `/models` から読むので、バンドルのあるディレクトリを
マウントしてください。`/data` だけをマウントすると `/models` は空のボリュームのままで、
モデルが見つかりません。

```bash
docker run --rm -v "$PWD:/data" -v "$PWD/models:/models" ghcr.io/ytworks/admetus:latest predict -i /data/in.csv -o /data/out.csv --endpoint dili
```

## クイックスタート

予測できるものと、どのモデルが手元にあるかを一覧します。

```bash
admetus endpoints
```

データセットを取得してモデルを学習します。各データセットの digest はレジストリにピン留めしてあるので、
一致しないファイルは採用せず拒否します。

```bash
admetus data fetch --endpoint dili
```

```bash
admetus train --endpoint dili --time-budget 600
```

ファイルを使わず 1 構造だけ予測します。

```bash
admetus predict --smiles 'CC(=O)Oc1ccccc1C(=O)O' --endpoint dili --json
```

CSV に対して予測し、列を追記してレポートを書き出します。

```bash
admetus predict -i compounds.csv -o predicted.csv --endpoint dili --report report.json
```

全エンドポイントを学習します。数時間かかり、既にモデルがあるものはスキップし、再開できます。

```bash
admetus train --all --time-budget 900
```

再開で study の trial を再利用するのは、それらが同じ fold に属すると示せる場合だけです。study は
trial が依存する設定で命名されますが、そのうちの fold 署名を、位置ではなくデータセットの行で
fold を識別するよう修正しました。したがってこの変更前に中断した実行は 1 度だけゼロからチューニング
し、置いていった trial 数を警告で示します。旧名はどの分割を測ったのか確定できない（それが修正した
欠陥そのものです）ため、それらの trial は引き継ぎません。

公式プロトコルを実行します。ベンチマークグループが公開している分割の学習側で学習し、その
テストセットをシードごとに 1 回だけ採点します。リーダーボードと比較できるのはこの数値で、
`admetus evaluate` が報告するのは本プロジェクト自身のランダムホールドアウトです。

```bash
admetus benchmark fetch
```

```bash
admetus benchmark run --all --time-budget 300 --report official.json
```

手元のバンドルをリリース用にまとめ、公開済みのものを導入します。

```bash
admetus models package --out dist/models
```

```bash
admetus models pull --all
```

## CLI リファレンス

ログは標準エラー、データは標準出力に出るので、出力はパイプできます。`--json` は機械可読な
オブジェクトを 1 つだけ出力します。対話的に尋ねることはありません。

| コマンド | 内容 |
|---|---|
| `admetus doctor` | この環境で予測できるか、できないなら何を直すかを答える |
| `admetus endpoints` | 全エンドポイントをタスク・指標・単位・出力列とともに一覧する |
| `admetus data fetch` | 公開データセットを取得し、ピン留めした digest と照合する |
| `admetus data info` | 正規化後のデータセットを説明する |
| `admetus train` | 1 つ以上のエンドポイントをチューニングして学習する |
| `admetus evaluate` | 学習時に記録したホールドアウト指標を報告する |
| `admetus benchmark fetch` | ベンチマークグループが公開する学習/テスト分割を取得する |
| `admetus benchmark run` | その分割の上で公式の 5 シードのプロトコルを実行する |
| `admetus predict` | CSV に予測列を追記する |
| `admetus models list` | 手元のモデルバンドルを一覧し、必要なら検証する |
| `admetus models show` | バンドルの記録をすべて出力する |
| `admetus models package` | digest のマニフェスト付きでバンドルをリリース用にまとめる |
| `admetus models pull` | 公開済みバンドルを、各アーカイブを検証しながら導入する |

エンドポイントを選ぶコマンドはすべて、繰り返し指定できる `--endpoint KEY` と `--all` を取ります。

### 終了コード

| コード | 意味 |
|---|---|
| 0 | 成功。予測が空の行があっても変わらない |
| 1 | 予期しない内部エラー |
| 2 | 使い方または入力の誤り |
| 3 | モデルバンドルが無い、または検証に失敗 |
| 4 | `--strict` 指定時のみ、または全行が失敗した場合 |
| 5 | ネットワークまたはダウンロードの失敗。再試行が効くか判断できるように区別している |
| 130 | 中断 |

### 環境変数

パスや資源を指定するフラグにはすべて対応する環境変数があります。砂箱の中の呼び出し側はコマンド行を
書き換えるより環境変数を設定するためです: `ADMETUS_MODELS_DIR`、`ADMETUS_DATA_DIR`、
`ADMETUS_CACHE_DIR`、`ADMETUS_JOBS`。第二のソースは独自の変数を読みます:
`ADMETUS_OPENADMET_MODELS_DIR` と `ADMETUS_OPENADMET_DATA_DIR` で、既定は第一の
ソースの中ではなく隣のディレクトリです。

## 出力列

既定ではエンドポイントごとに 3 列を、行の末尾に追記します。

| 列 | 意味 |
|---|---|
| `<key>` | 予測値。fold モデル間の平均。分類では LightGBM が出す確率で、**校正はしていません**。回帰では公開されている尺度の上での値 |
| `<key>_ens_sd` | fold アンサンブル間の不一致。log 尺度のエンドポイントでは `<key>_sd_log10` という名前になる。log 値の標準偏差は公開単位での標準偏差ではないため |

さらに `admetus_error` 列が、分子を使えなかったときの理由を持ちます。

`--column-prefix` はすべてに接頭辞を付けるので、自分の列との衝突を構造的に不可能にできます。

以前はここに適用領域フラグと conformal 予測区間がありました。どちらも削除しました。実測すると
フラグは 29 エンドポイント中 16 で情報を持たず（`dili` は水を圏内と判定しました）、区間は回帰 9
エンドポイント中 8 で過剰にカバーし使用に耐えませんでした。どちらも要件になく、安全装置に見えて
そうでない列は、列が無いより悪いからです。

`<key>_ens_sd` をあえて「信頼度」と呼んでいません。これは fold ごとのモデルがどれだけ食い違うかを
測るもので、不確かさの一成分にすぎず、分類では予測値そのものの関数にほぼなってしまいます。

## エンドポイント

29 エンドポイント。official と記した 22 件が Therapeutics Data Commons の ADMET ベンチマーク
グループのデータセットです。

| 領域 | エンドポイント |
|---|---|
| 吸収 | `caco2`, `pampa`, `hia`, `pgp`, `bioavailability` |
| 分布 | `lipophilicity`, `solubility`, `bbb`, `ppbr`, `vdss` |
| 代謝 | `cyp1a2_veith`, `cyp2c9_veith`, `cyp2c19_veith`, `cyp2d6_veith`, `cyp3a4_veith`, `cyp2c9_substrate`, `cyp2d6_substrate`, `cyp3a4_substrate` |
| 排泄 | `half_life`, `clearance_hepatocyte`, `clearance_microsome` |
| 毒性 | `ld50`, `herg`, `herg_karim`, `ames`, `dili`, `carcinogens`, `skin_reaction`, `tox21_nr_ar` |

`admetus endpoints --json` が各エンドポイントの完全な説明を返します。単位・指標・追加する出力列・
ローカルにモデルがあるかどうかを含みます。

複数の列をまとめて読む前に知っておくべきことが 3 つあります。

- `herg` と `herg_karim` は同じアッセイの別キュレーションで、化合物が大きく重複しています。
  この 2 列は独立した証拠ではありません。実用の予測には 20 倍大きい `herg_karim` を、公開
  リーダーボードとの比較には `herg` を使ってください。
- CYP 阻害の 5 パネルは同じスクリーニングライブラリ由来なので、誤差も適用範囲の判定も相関します。
- `tox21_nr_ar` はアンドロゲン受容体という 1 つのアッセイで、一般的な毒性ではありません。

## ベンチマーク

以下の数値はすべて、このリポジトリで再現できる実行で測ったものです。推定値はひとつもなく、
空欄を埋めてもいません。

### ホールドアウト（ランダム 20%）

分割は参照実装のものです。`train_test_split(test_size=0.2, random_state=0)` の後、学習側を
3 fold に分けます。ホールドアウトした 5 分の 1 は学習後に 1 度だけ採点し、区間はブートストラップ
2,000 回で求めます。ここに対して選択は一切行いません（ハイパーパラメータも特徴量空間も）。
選択に使った交差検証スコアは各バンドルに「biased」と明記して記録してあり、どこにも引用しません。

| Endpoint | Task | Metric | Held-out | 95% CI | n |
|---|---|---|---|---|---|
| `caco2` | regression | mae | 0.3042 | [0.2673, 0.3426] | 182 |
| `pampa` | classification | auroc | 0.7550 | [0.6867, 0.8244] | 407 |
| `hia` | classification | auroc | 0.9948 | [0.9809, 1.0000] | 116 |
| `pgp` | classification | auroc | 0.9468 | [0.9172, 0.9724] | 244 |
| `bioavailability` | classification | auroc | 0.7549 | [0.6330, 0.8680] | 128 |
| `lipophilicity` | regression | mae | 0.5167 | [0.4853, 0.5478] | 840 |
| `solubility` | regression | mae | 0.7797 | [0.7442, 0.8171] | 1996 |
| `bbb` | classification | auroc | 0.9244 | [0.8900, 0.9551] | 408 |
| `ppbr` | regression | mae | 8.2552 | [7.2838, 9.3094] | 323 |
| `vdss` | regression | spearman | 0.3051 | [0.1762, 0.4290] | 226 |
| `cyp2c9_veith` | classification | auprc | 0.8362 | [0.8108, 0.8606] | 2419 |
| `cyp2d6_veith` | classification | auprc | 0.7587 | [0.7210, 0.7953] | 2626 |
| `cyp3a4_veith` | classification | auprc | 0.8791 | [0.8614, 0.8963] | 2466 |
| `cyp1a2_veith` | classification | auprc | 0.9318 | [0.9207, 0.9426] | 2516 |
| `cyp2c19_veith` | classification | auprc | 0.8758 | [0.8570, 0.8940] | 2533 |
| `cyp2c9_substrate` | classification | auprc | 0.3871 | [0.2440, 0.5763] | 134 |
| `cyp2d6_substrate` | classification | auprc | 0.5282 | [0.3830, 0.6996] | 134 |
| `cyp3a4_substrate` | classification | auroc | 0.6455 | [0.5495, 0.7342] | 134 |
| `half_life` | regression | spearman | 0.4355 | [0.2826, 0.5668] | 134 |
| `clearance_hepatocyte` | regression | spearman | 0.4269 | [0.3136, 0.5283] | 243 |
| `clearance_microsome` | regression | spearman | 0.6278 | [0.5430, 0.6984] | 221 |
| `ld50` | regression | mae | 0.4391 | [0.4197, 0.4590] | 1477 |
| `herg` | classification | auroc | 0.8667 | [0.7965, 0.9270] | 131 |
| `herg_karim` | classification | auroc | 0.9240 | [0.9137, 0.9334] | 2689 |
| `ames` | classification | auroc | 0.9027 | [0.8872, 0.9177] | 1456 |
| `dili` | classification | auroc | 0.8793 | [0.7920, 0.9465] | 95 |
| `carcinogens` | classification | auprc | 0.8164 | [0.5499, 0.9753] | 56 |
| `skin_reaction` | classification | auroc | 0.7778 | [0.6567, 0.8874] | 81 |
| `tox21_nr_ar` | classification | auprc | 0.5257 | [0.4111, 0.6287] | 1452 |

学習は `admetus train --all --time-budget 240`、すなわち fold あたり 240 秒のチューニングで、
エンドポイントあたり 12 分です。1 行の再現は `admetus train --endpoint dili --time-budget 240`、
読み出しは `admetus evaluate` です。

### 公式プロトコル

TDC ADMET ベンチマークグループの 22 エンドポイントを、各データセットが公開している `train_val`
分割で学習し、公開 `test` 分割で採点します。5 シードで、集計はリーダーボードと同じ方式です。
各シードのスコアを小数 3 桁に丸めてから平均し、標準偏差は**母標準偏差**で、結果も丸めます。

| Endpoint | Metric | Official protocol | Seeds | Test rows scored | Comparable |
|---|---|---|---|---|---|
| `caco2` | mae | 0.3220 +/- 0.0040 | 5 | 182 | yes |
| `hia` | auroc | 0.9700 +/- 0.0070 | 5 | 117 | yes |
| `pgp` | auroc | 0.9220 +/- 0.0030 | 5 | 245 | yes |
| `bioavailability` | auroc | 0.7110 +/- 0.0170 | 5 | 128 | yes |
| `lipophilicity` | mae | 0.5920 +/- 0.0070 | 5 | 840 | yes |
| `solubility` | mae | 0.9410 +/- 0.0050 | 5 | 1995 of 1997 | no: 1995 of 1997 published test row(s) were scored; the rest could not be featurized |
| `bbb` | auroc | 0.8860 +/- 0.0050 | 5 | 406 | yes |
| `ppbr` | mae | 8.1580 +/- 0.1040 | 5 | 559 | yes |
| `vdss` | spearman | 0.3760 +/- 0.0530 | 5 | 226 | yes |
| `cyp2c9_veith` | auprc | 0.7670 +/- 0.0070 | 5 | 2419 | yes |
| `cyp2d6_veith` | auprc | 0.6980 +/- 0.0030 | 5 | 2626 | yes |
| `cyp3a4_veith` | auprc | 0.8680 +/- 0.0040 | 5 | 2467 | yes |
| `cyp2c9_substrate` | auprc | 0.3880 +/- 0.0200 | 5 | 135 | yes |
| `cyp2d6_substrate` | auprc | 0.6820 +/- 0.0280 | 5 | 135 | yes |
| `cyp3a4_substrate` | auroc | 0.6210 +/- 0.0120 | 5 | 135 | yes |
| `half_life` | spearman | 0.3050 +/- 0.0190 | 5 | 135 | yes |
| `clearance_hepatocyte` | spearman | 0.3310 +/- 0.0350 | 5 | 243 | yes |
| `clearance_microsome` | spearman | 0.5090 +/- 0.0390 | 5 | 221 | yes |
| `ld50` | mae | 0.6430 +/- 0.0020 | 5 | 1478 | yes |
| `herg` | auroc | 0.8550 +/- 0.0080 | 5 | 132 | yes |
| `ames` | auroc | 0.8430 +/- 0.0020 | 5 | 1457 | yes |
| `dili` | auroc | 0.8790 +/- 0.0260 | 5 | 96 | yes |

110 回の実行、tuner の試行 13,698 回、4 プロセス並列で計算時間 5.7 時間。この表を生成した
レポートは [docs/official-protocol-report.json](docs/official-protocol-report.json) に置いて
あるので、実行を繰り返さなくても表は再生成できます。実行自体をやり直す場合は
`admetus benchmark fetch` の後に次を実行します。

```bash
admetus benchmark run --all --time-budget 60 --report official.json
```

この表と併せて読むべきことが 4 つあります。

- **チューニング予算が、公開バンドルのものと同じではありません。** これは fold あたり 60 秒、
  ホールドアウトの表は 240 秒です。2 つの列は分割だけでなく学習予算も異なり、どちらかが
  もう一方の訂正というわけではありません。
- **ばらつきはシード間のもので、シードが動かす範囲はリーダーボードより狭いです。** ここで
  シードが動かすのは学習側内部の fold 割り当てと、それを通じたハイパーパラメータおよび
  アンサンブルです。`train_val` を train と valid に再サンプリングすることはしません。
  平均は比較できますが、標準偏差はその理由でリーダーボードの項目より狭く出ます。
- **22 件のうち 21 件がリーダーボード比較可**です。`solubility` は不可です。公開テスト 1,997 行
  のうち特徴量化できたのは 1,995 行で、1,995 行のスコアは 1,997 行のスコアではありません。
  失敗した 2 行は黙って落とさず報告します。
- **シードごとに、その実行の中でチューニングします。** 本プロジェクト自身の全データ分割で
  チューニングしたハイパーパラメータを流用すると、公式テスト化合物が探索の内側に入ります。
  それはこのプロトコルが防ぐために存在する比較そのものです。

どちらの表も `python scripts/benchmark_tables.py --models-dir models` で再生成します。バンドルから
読み出すので手打ちしません。2 つの README は同じ数値を持つ必要があり、CI が数値セルを全件比較します。

### 公開リーダーボードとの比較

上の表はこのプロジェクト自身が公式プロトコルを実行した結果です。その比較相手で
ある TDC リーダーボードの値を、公開エントリのあるエンドポイントについて並べます。
リーダーボードの行は
[tdcommons.ai](https://tdcommons.ai/benchmark/admet_group/overview/) からの引用で、
ここで測定したものではありません。

| | Caco2 | Lipo | AqSol | PPBR | CYP2C9 | CYP2D6 | CYP3A4 | hERG | AMES | DILI |
|---|---|---|---|---|---|---|---|---|---|---|
| 指標 | MAE | MAE | MAE | MAE | AUPRC | AUPRC | AUPRC | AUROC | AUROC | AUROC |
| **Admetus** | **0.322** | **0.592** | **0.941** | **8.158** | **0.767** | **0.698** | **0.868** | **0.855** | **0.843** | **0.879** |
| リーダーボード 1 位 | 0.256 | 0.456 | 0.741 | 7.440 | 0.859 | 0.790 | 0.916 | 0.880 | 0.871 | 0.956 |
| リーダーボード 3 位 | 0.276 | 0.470 | 0.775 | 7.660 | 0.829 | 0.723 | 0.902 | 0.874 | 0.869 | 0.919 |
| 1 位との差 | +0.066 | +0.136 | +0.200 | +0.718 | -0.092 | -0.092 | -0.048 | -0.025 | -0.028 | -0.077 |

**10 件すべてで 1 位に負けており、3 位にも全件負けています。** 最も近いのは hERG と
AMES で 0.03 弱、最も遠いのは溶解度で、最良エントリより MAE が 27% 大きい。上位は
グラフネットワークと事前学習モデル (MapLight + GNN、MiniMol、ContextPred、Chemprop)
で、こちらは Morgan フィンガープリントに 2D ファーマコフォアシグネチャを連結して
LightGBM に渡したものです。

`solubility` の行だけは厳密な同条件ではありません。公開テスト 1,997 行のうち
featurize できたのが 1,995 行なので、2 つの列は同じ化合物の集合に対するものでは
ありません。上の表で comparable が `no` になっているのはその理由です。


### 読み方

- 600 行未満のデータセットは記録に `low_confidence` が付き、区間がその理由を示します。
  `carcinogens` は 56 行のテストで 0.8164、95% 区間は 0.5499〜0.9753 です。
- `cyp2c9_substrate` と `cyp2d6_substrate` は 134 行・陽性少数での AUPRC です。点推定ではなく
  区間を読んでください。
- ホールドアウト列は「行」のホールドアウトスコアであり、「分子」のホールドアウトではありません。
  重複除去をしないので、2 回公開された分子は両側に入り得ます。Caco-2 のテスト 182 行のうち
  26 行は、学習行と同じ特徴量ベクトルを持ちます。
- 交差検証スコアは性能ではなく、29 エンドポイント全件でホールドアウトと食い違います。pooled
  out-of-fold がホールドアウトより良く出るのは 6 件（最大は `cyp2d6_substrate` の 0.1847 差、
  out-of-fold 0.7128 対ホールドアウト 0.5282）、残り 23 件では悪く出ます。絶対差の中央値は
  0.028 です。悪く出る方が多いのは、out-of-fold が 1 行あたり booster 1 つの予測である一方、
  出荷する予測が 3 つの平均だからです。いずれにせよモデルを選んだスコアなので、biased と
  記録し、どこにも報告しません。

スループット・メモリ・削除した各段の代償といったエンジニアリング面の測定値は
[docs/benchmark.md](docs/benchmark.md) にあります。

## OpenADMET

[OpenADMET `data-catalogs`](https://github.com/OpenADMET/data-catalogs) のデポジションを
同じパイプラインで学習した第二のモデル群で、`admetus openadmet` から提供します。
**46 エンドポイント、152,978 行。**

2 つのモデル群は意図的に分離しています。レジストリ、models ディレクトリ、
マニフェストがそれぞれ別で、エンドポイントキーが素であることはテストで固定して
います。バンドルは自分がどのソース由来かを記録し、別ルートでは拒否されます。
`herg` という列が、ある実行では一方のアッセイを、次の実行では別のアッセイを
意味する、ということが起こりません。

```bash
admetus openadmet endpoints
admetus openadmet data fetch --all
admetus openadmet train --all --time-budget 240
admetus openadmet predict -i molecules.csv -o out.csv --all
```

これらのデータセットは parquet なので、読むには training extra が必要です:
`pip install 'admetus[train]'`。推論経路は変わりません。`loader` は `predict` から
import されないので `pyarrow` は遅延 import であり、`uvx admetus predict` は
これまでと同じ大きさのままです。

データの出どころ、何を除外しそれはなぜか、そして deposition guidelines が約束して
いるのにファイルが満たしていないことは
[docs/data-sources.md](docs/data-sources.md) にあります。

### ホールドアウト（ランダム 20%）

| Endpoint | Task | Metric | Held-out | 95% CI | n | Spearman |
|---|---|---|---|---|---|---|
| `caco2_papp_all` | regression | mae | 9.3136 | [8.5025, 10.2525] | 1099 | 0.6200 |
| `caco2_papp_ab` | regression | mae | 0.4157 | [0.3898, 0.4406] | 778 | 0.6961 |
| `caco2_papp_ba` | regression | mae | 0.3623 | [0.3234, 0.4008] | 339 | 0.6063 |
| `mdck_papp_ab` | regression | mae | 5.6741 | [5.0065, 6.4431] | 303 | 0.6973 |
| `mdck_papp_all` | regression | mae | 7.8606 | [6.6319, 9.6160] | 416 | 0.6018 |
| `mdck_papp_ba` | regression | mae | 9.9125 | [7.7443, 12.3950] | 95 | 0.7851 |
| `logd` | regression | mae | 0.4993 | [0.4853, 0.5138] | 5285 | 0.8794 |
| `ppb_human` | regression | mae | 0.3747 | [0.3549, 0.3954] | 1001 | 0.7752 |
| `ppb_mouse` | regression | mae | 0.3789 | [0.3425, 0.4156] | 343 | 0.7268 |
| `ahr_ec50` | regression | mae | 0.6991 | [0.5331, 0.9195] | 61 | 0.7133 |
| `car_ec50` | regression | mae | 0.5668 | [0.3851, 0.7705] | 29 | 0.6237 |
| `fxr_ec50` | regression | mae | 0.4004 | [0.3705, 0.4321] | 586 | 0.8144 |
| `lxr_alpha_ec50` | regression | mae | 0.4045 | [0.3458, 0.4628] | 135 | 0.7245 |
| `pxr_ec50` | regression | mae | 0.4217 | [0.3614, 0.4828] | 131 | 0.7162 |
| `vdr_ec50` | regression | mae | 0.8387 | [0.6462, 1.0498] | 41 | 0.7924 |
| `ahr_ic50` | regression | mae | 0.7121 | [0.4521, 1.0200] | 21 | 0.4662 |
| `cyp1a2_ic50` | regression | mae | 0.4876 | [0.4449, 0.5346] | 314 | 0.7185 |
| `cyp2b6_ic50` | regression | mae | 0.5357 | [0.4267, 0.6537] | 42 | 0.2698 |
| `cyp2c19_ic50` | regression | mae | 0.4321 | [0.3882, 0.4785] | 316 | 0.5149 |
| `cyp2c8_ic50` | regression | mae | 0.4462 | [0.3632, 0.5367] | 92 | 0.4758 |
| `cyp2c9_ic50` | regression | mae | 0.4185 | [0.3872, 0.4515] | 564 | 0.5930 |
| `cyp2d6_ic50` | regression | mae | 0.4768 | [0.4416, 0.5143] | 589 | 0.6554 |
| `cyp3a4_ic50` | regression | mae | 0.3876 | [0.3666, 0.4087] | 1089 | 0.7169 |
| `fxr_ic50` | regression | mae | 0.4210 | [0.3369, 0.5178] | 75 | 0.7209 |
| `herg_ic50` | regression | mae | 0.3876 | [0.3719, 0.4045] | 1916 | 0.7335 |
| `lxr_alpha_ic50` | regression | mae | 0.4992 | [0.4248, 0.5772] | 95 | 0.8617 |
| `pxr_ic50` | regression | mae | 0.4236 | [0.3108, 0.5456] | 42 | 0.7898 |
| `vdr_ic50` | regression | mae | 0.3059 | [0.2320, 0.3938] | 72 | 0.9264 |
| `cyp2c9_ki` | regression | mae | 0.5785 | [0.4210, 0.7616] | 26 | 0.7159 |
| `cyp2d6_ki` | regression | mae | 0.6394 | [0.4477, 0.8501] | 24 | 0.5167 |
| `cyp3a4_ki` | regression | mae | 0.8623 | [0.4729, 1.3402] | 32 | 0.5705 |
| `herg_ki` | regression | mae | 0.3747 | [0.3350, 0.4141] | 297 | 0.7992 |
| `lxr_alpha_ki` | regression | mae | 0.5535 | [0.4345, 0.6717] | 54 | 0.2472 |
| `ahr_permissive` | regression | mae | 0.6629 | [0.5422, 0.7933] | 84 | 0.6708 |
| `car_permissive` | regression | mae | 0.6503 | [0.5090, 0.8067] | 46 | 0.4878 |
| `cyp1a2_permissive` | regression | mae | 0.4023 | [0.3869, 0.4178] | 2229 | 0.6278 |
| `cyp2c9_permissive` | regression | mae | 0.4160 | [0.3995, 0.4331] | 2157 | 0.4790 |
| `cyp2d6_permissive` | regression | mae | 0.4539 | [0.4345, 0.4742] | 1762 | 0.5377 |
| `cyp3a4_permissive` | regression | mae | 0.3410 | [0.3303, 0.3527] | 3279 | 0.6159 |
| `fxr_permissive` | regression | mae | 0.3879 | [0.3625, 0.4154] | 655 | 0.8579 |
| `herg_permissive` | regression | mae | 0.3901 | [0.3746, 0.4060] | 2282 | 0.7331 |
| `lxr_alpha_permissive` | regression | mae | 0.4541 | [0.4108, 0.5003] | 242 | 0.7641 |
| `pxr_permissive` | regression | mae | 0.4378 | [0.3922, 0.4870] | 191 | 0.6971 |
| `vdr_permissive` | regression | mae | 0.4338 | [0.3558, 0.5113] | 111 | 0.9352 |
| `ahr_tox21` | regression | mae | 0.4458 | [0.4130, 0.4791] | 604 | 0.3158 |
| `pxr_tox21` | regression | mae | 0.3132 | [0.2845, 0.3416] | 667 | 0.5029 |

**MAE 列は各エンドポイント自身の単位であり、行をまたいで比較できません。**
大半は既に対数側にあります（pChEMBL、logD、`LogPapp`、`LogUnbound`）が、
`caco2_papp_all` と 3 つの `mdck_*` は線形の `10^-6 cm/s` で公開されており裾が長い
ため、他が 0.x のところで MAE が 2 桁になります。これは単位の話でモデルの話では
ありません。Spearman 列は尺度に依存しないので、縦に読むならこちらです。
`admetus openadmet endpoints` が *(small dataset)* と印を付けるエンドポイントは
ラベル付き 600 行未満で、点推定ではなく区間のほうを読むべきものです。

### PXR チャレンジ、公開リーダーボードとの比較

このうち 1 エンドポイントには、第三者がスコアを再現できる公開リーダーボードが
あります。PXR blind challenge は固定分割を公開し、100 エントリを MAE で順位付けして
Spearman ρ を併記しています。

```bash
admetus openadmet benchmark fetch --endpoint pxr
admetus openadmet benchmark run --endpoint pxr --seeds 5 --time-budget 60 --report pxr.json
```

**何を採点するかが効きます。そしてこのプロジェクトは最初それを誤りました。**
チャレンジはテストセットを 2 回に分けて開示しました。第 1 フェーズ終了時に
Analog Set 1 の 253 化合物、終了時に Analog Set 2 の 260 化合物です。主催者は
最終順位を *Analog Set 2 のみ* で評価しています。Analog Set 1 は最終フェーズを通じて
参加者の手元にあったので、学習側に属します。513 件すべてを採点すること — この表の
最初の版がそうしていました — は、参加者が学習に使えた 253 行を数値に混ぜることで
あり、リーダーボードが順位付けしている量を測っていません。下の実行は
4,392 化合物で学習し、260 化合物を採点しています。

| | MAE（低いほど良い） | Spearman ρ |
|---|---|---|
| **Admetus** | **0.5660 +/- 0.0112** | **0.6410 +/- 0.0236** |
| リーダーボード 1 位 `matcha-croissant` | 0.4061 +/- 0.0280 | 0.8269 +/- 0.0280 |
| リーダーボード 2 位 `AIDD-LiLab` | 0.4092 +/- 0.0281 | 0.8245 +/- 0.0283 |
| リーダーボード 10 位 `Rasayan-ai` | 0.4192 +/- 0.0302 | 0.8080 +/- 0.0297 |

**2 つの `+/-` は同じ量ではありません。** リーダーボード側は採点化合物に対する
ブートストラップ、Admetus 側は 5 シード間の母標準偏差です。後者は学習側の中での
fold 割り当てを動かすものなので、化合物ブートストラップよりはるかに狭く出ます。
比較すべきは同じ 260 化合物に対するブートストラップ（2,000 回、5 シードの
平均）で、**MAE [0.5050, 0.6297]** です。リーダーボードの区間と比べるならこちらで、
シード間のばらつきではありません。

**大きく負けています。それが結果です。** 0.5660 対 0.4061 は僅差ではなく、
Spearman の差は較正だけでなく順位付けそのものが劣っていることを示します。
Morgan フィンガープリントに 2D ファーマコフォアシグネチャを連結して LightGBM に
渡す構成は、このチャレンジでは competitive ではありません。

リーダーボードの行は引用であって、ここで測定したものではありません。OpenADMET が
公開した順位で、tier 1 は 100 エントリ中 28 件です。

差を隠しているものも、膨らませているものもありません。公開された 260 行は
全件採点しています。チューニング予算は fold あたり 60 秒で、出荷バンドルの 240 秒では
ありません。予算を増やせば数値は動きますが、MAE 0.17 分は動きません。そしてその
260 化合物は、ここに登録した 4 つの ChEMBL PXR デポジションの**どれにも
現れません**（標準化 InChIKey で重複 0）。良く見せている漏洩もありません。

他のエンドポイントはすべて上のホールドアウトで報告します。分割を自分で作って
リーダーボードの隣にスコアを並べれば、比較できないものが比較できるものとして
読まれてしまいます。

### 同一物性、2 つのキュレーション

これらのうちいくつかは、TDC 側のエンドポイントと同じ物性を測っています。
背後のキュレーションが違います。単位と指標が一致する組は並べる価値がありますが、
テストセットは別の化合物なので**列を引き算することはできません**。これは
1 つのパイプラインの下にある 2 つのデータセットの比較であって、2 つのパイプラインの
比較ではありません。

| Property | OpenADMET endpoint | Held-out | TDC endpoint | Held-out | TDC official protocol |
|---|---|---|---|---|---|
| ChEMBL curation against the AstraZeneca dataset | `logd` | 0.4993 (n=5285) | `lipophilicity` | 0.5167 (n=840) | 0.5920 +/- 0.0070 |
| apical to basolateral, both in log10(cm/s) | `caco2_papp_ab` | 0.4157 (n=778) | `caco2` | 0.3042 (n=182) | 0.3220 +/- 0.0040 |

### 比較対象が存在しないもの

埋めずに、そのまま書きます。ChEMBL キュレーション群には公開分割が無いので、
数値は上のホールドアウトだけで、それ以上のことは言えません。OpenADMET の
ExpansionRx リーダーボードは intermediate 版しか公開されておらず、エンドポイント別の
内訳も、指標 MA-RAE の式も示されていません。Polaris `antiviral-admet-2025` は
終了済みですが公開スコア表が無く、分割の cutoff 日も示されていないので再現できません。

## 設定

特徴量空間は全エンドポイントで 1 つです。Morgan 半径 6・2,048 ビットに 2 点および 3 点の
薬理フォアシグネチャを連結した 89,852 列で、選ぶ余地はなく、選ぶためのフラグもありません。

データセットの大きさから決まるものは 2 つだけ残っており、どちらも特徴量空間には触れません。
学習側が支えられる fold 数と、指標を点推定として読めない小ささかどうか（`low_confidence`）です。

| フラグ | 既定 | 変わるもの |
|---|---|---|
| `--folds` | 3 | 学習側の fold 数、つまりアンサンブルのメンバー数 |
| `--time-budget` | 900 | **1 fold** のチューニングの実時間上限（秒） |
| `--seed` | 0 | ホールドアウトの分割とチューナーのサンプラー |
| `--jobs` | 0 | LightGBM のスレッド数。0 は LightGBM に任せる |

## 制限

- **モデルは fold あたり 240 秒のチューニング予算で学習しています。** 予算を増やせば、より良い
  パラメータが見つかるエンドポイントもあり得ます。公開しているバンドルはこの予算で到達した結果です。
- **2D のみ。** コンフォマーを生成しないので、立体化学はモデルから見えません。鏡像異性体は同じ
  予測値になります。
- **ホールドアウトの数値は「学習に使っていない行」での成績で、「未知の構造」での成績ではありません。**
  参照実装と同じく、重複を含めて公開されたままの行を分割します。したがって同じ分子が両側に現れ得ます。
  Caco-2・シード 0 では **テスト 182 行のうち 26 行が学習側の行と同一の特徴ベクトル**です。
  参照実装が測っているとおり「適合に使っていない行での成績」として読み、「見たことのない化学構造での
  成績」とは読まないでください。
- **適用領域フラグはありません。** 以前はありましたが、実測で 29 エンドポイント中 16 で情報を
  持たなかったため、安全装置に見える状態で残すより削除しました。入力分子が学習データに似ているか
  を示す出力は無いので、創薬対象から外れた化学構造を扱う場合は呼び出し側で判断してください。
- **予測区間はありません。** conformal 区間がありましたが、回帰 9 エンドポイント中 8 で過剰に
  カバーし使えませんでした。残るのは `<key>_ens_sd` で、これは食い違いの尺度であり誤差範囲では
  ありません。
- **交差検証スコアには偏りがあり**、そのように記録しています。報告するのはホールドアウトの数値だけです。
- **小規模データセット。** 4 つのエンドポイントは化合物が 600 件未満で、テストセットが 120 分子を
  下回り、指標の区間が広くなります。これらには `low_confidence` の印が付きます。
- **探索空間は自動チューナーが持っています。** その `feature_fraction` のグリッドは 0.4 から始まり、
  非常に疎な二値行列には高すぎます。またチューナーは LightGBM 自身の希少列フィルタを無効にします。
  明示的な列枝刈りがそれを補い、エンドポイントごとに記録されます。

## 開発

```bash
uv sync --all-extras
```

```bash
uv run ruff check . && uv run pytest
```

テストはネットワークを必要としません。データセットは同梱せず取得する方式で、テストはフィクスチャを
使います。`slow` を付けたテストは小さなモデルを学習し、チューナーを通します。

```bash
uv run pytest -m 'not slow'
```

```bash
python scripts/check_readme_pair.py
```

## 参考文献

データは Therapeutics Data Commons のもので Harvard Dataverse から、および OpenADMET の
data-catalogs リポジトリのもので、そのデポジションは ChEMBL と PubChem に由来します。
データセットの
出典・引用・ライセンスは [docs/data-sources.md](docs/data-sources.md) にまとめてあり、大半は
CC BY 4.0 です。

- Huang et al., *Therapeutics Data Commons: Machine Learning Datasets and Tasks for Drug Discovery
  and Development*, NeurIPS 2021. [arXiv:2102.09548](https://arxiv.org/abs/2102.09548)
- Huang et al., *Artificial intelligence foundation for therapeutic science*, Nature Chemical
  Biology, 2022. [doi:10.1038/s41589-022-01131-2](https://doi.org/10.1038/s41589-022-01131-2)
- Ke et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS 2017.
- Akiba et al., *Optuna: A Next-generation Hyperparameter Optimization Framework*, KDD 2019.
  [arXiv:1907.10902](https://arxiv.org/abs/1907.10902)
- Bemis and Murcko, *The Properties of Known Drugs. 1. Molecular Frameworks*, Journal of Medicinal
  Chemistry, 1996.
- Rogers and Hahn, *Extended-Connectivity Fingerprints*, Journal of Chemical Information and
  Modeling, 2010.
- [RDKit](https://www.rdkit.org/) を化学情報処理に使っています。2D ファーマコフォアシグネチャも含みます。
- [OpenADMET](https://openadmet.org/) `data-catalogs`、CC BY 4.0、ChEMBL と PubChem に由来。
  PXR blind challenge の分割とリーダーボードは
  [doi:10.5281/zenodo.21786098](https://doi.org/10.5281/zenodo.21786098)。

## ライセンス

Apache-2.0。[LICENSE](LICENSE) を参照してください。データセットにはそれぞれのライセンスがあり、
[docs/data-sources.md](docs/data-sources.md) にまとめています。
