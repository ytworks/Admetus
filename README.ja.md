# Admetus

[![CI](https://github.com/ytworks/Admetus/actions/workflows/ci.yml/badge.svg)](https://github.com/ytworks/Admetus/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)
[![Models](https://img.shields.io/badge/models-v0.1.0-blue.svg)](https://github.com/ytworks/Admetus/releases/tag/models-v0.1.0)

[English](README.md) | **日本語**

Admetus は SMILES から ADMET 特性を予測します。公開データセットごとに LightGBM の fold
アンサンブルを 1 つ学習し、特徴量は Morgan フィンガープリントと 2D ファーマコフォアシグネチャの
連結です。CLI は人間よりもプログラムが使うことを前提にしており、自己記述的・非対話・終了コードが
安定しています。

SMILES の列を持つ CSV を渡すと予測列を追記します。それ以外の列は、受け取ったままバイト単位で
変えずに返します。

```bash
admetus models pull --all
admetus predict -i compounds.csv -o predicted.csv --all
```

> **状態: バージョン 0.1。インターフェースは今後変わることがあります。** 全 29 エンドポイントの
> 学習済みバンドルを
> [`models-v0.1.0`](https://github.com/ytworks/Admetus/releases/tag/models-v0.1.0) として
> 公開しています。`admetus models pull --all` が各アーカイブを検証しながら導入します。これらは
> 公開された ADMET 実測値に当てはめた統計モデルで、研究用途のものです。アッセイの代わりにはならず、
> 臨床判断や規制対応に使えることを検証したものでもありません。

- [特長](#特長)
- [必要なもの](#必要なもの)
- [インストール](#インストール)
- [クイックスタート](#クイックスタート)
- [仕組み](#仕組み)
- [CLI リファレンス](#cli-リファレンス)
- [出力列](#出力列)
- [エンドポイント](#エンドポイント)
- [ベンチマーク](#ベンチマーク)
- [設定](#設定)
- [制限](#制限)
- [開発](#開発)
- [貢献](#貢献)
- [引用](#引用)
- [参考文献](#参考文献)
- [ライセンス](#ライセンス)

## 特長

- **29 エンドポイント**、公開データセットごとに 1 モデル。Therapeutics Data Commons の ADMET
  ベンチマークグループの 22 データセットと、さらに 7 件の公開 ADMET データセット。
- **学習済みモデルを公開し、検証して導入します。** `admetus models pull --all` が 29 バンドルを
  導入します。各アーカイブは digest のマニフェストと照合し、列空間や golden フィンガープリントが
  インストールと食い違うバンドルは、予測に使う前に拒否します。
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
- **予測だけなら依存は小さいまま。** 予測に必要なのは RDKit・LightGBM・NumPy・SciPy・click・
  PyYAML です。pandas・Optuna・scikit-learn は `train` の extra にあり、予測の経路はそのどれも
  import しません。

## 必要なもの

- Python 3.12 または 3.13
- OpenMP ランタイム。LightGBM の wheel はこれにリンクしていますが同梱していないため、無いと
  最初の予測が何も説明しない `dlopen` エラーで失敗します。`admetus doctor` が直し方を示します。
- macOS (arm64 または x86_64) もしくは Linux (amd64 または arm64)
- メモリを決めるのは読み込むバンドルの数で、予測する行数ではありません。全 29 エンドポイントの
  実行は 9,982 分子で最大 778 MiB、3 分子でも 686 MiB、1 エンドポイントなら 234 MiB でした。
  測定した環境とコマンドは [docs/benchmark.md](docs/benchmark.md) にあります。
- ディスク: 公開している 29 バンドルはダウンロード 42 MB、展開後は約 200 MB です。

## インストール

macOS では先に OpenMP ランタイムを入れます。

```bash
brew install libomp
```

Debian / Ubuntu では次のとおりです。

```bash
sudo apt-get install -y libgomp1
```

そのうえでパッケージを入れます。PyPI には未公開なので、チェックアウトから入れてください。

```bash
git clone https://github.com/ytworks/Admetus.git
cd Admetus
uv pip install -e .
```

予測はこれだけで動きます。学習・チューニング・公式プロトコルには `train` の extra が必要で、
pandas・Optuna・scikit-learn はそこに入っています。

```bash
uv pip install -e '.[train]'
```

実際に予測できる状態かを確認します。

```bash
admetus doctor
```

`doctor` は予測できるとき 0、インストールは正常でバンドルが無いとき 3（新しいチェックアウトの
通常の状態）、インストール自体が壊れているとき 1 を返します。自動化された呼び出し側は 0 と 3 を
許容し、それ以外で失敗させてください。

### Docker

イメージには OpenMP ランタイムが入っているので、ほかに何も必要ありません。`v*` タグを push すると
`Publish image` ワークフローが `ghcr.io/ytworks/admetus` に公開しますが、今あるタグはモデルの
リリースだけです。バージョンタグを切るまでは、このリポジトリの Dockerfile からビルドしてください。

```bash
docker build -f docker/Dockerfile -t admetus .
```

```bash
docker run --rm -v "$PWD:/data" admetus endpoints
```

予測にはバンドルも必要です。イメージは `/models` から読むので、バンドルのあるディレクトリを
マウントしてください。`/data` だけをマウントすると `/models` は空のボリュームのままで、
モデルが見つかりません。

```bash
docker run --rm -v "$PWD:/data" -v "$PWD/models:/models" admetus predict -i /data/in.csv -o /data/out.csv --endpoint dili
```

## クイックスタート

公開しているモデルを導入します。各アーカイブは展開前にリリースのマニフェストの digest と照合し、
導入後のバンドルはローダー自身の検証にも通します。

```bash
admetus models pull --all
```

予測できるものと、どのモデルが手元にあるかを一覧します。

```bash
admetus endpoints
```

ファイルを使わず 1 構造だけ予測します。

```bash
admetus predict --smiles 'CC(=O)Oc1ccccc1C(=O)O' --endpoint dili --json
```

CSV に対して予測し、列を追記してレポートを書き出します。`--all` はモデルがある全エンドポイントを
予測し、`--strict` は分子が 1 つでも失敗したら終了コードを 0 以外にします。

```bash
admetus predict -i compounds.csv -o predicted.csv --endpoint dili --report report.json
```

学習が必要なのは、バンドルを再現する場合か、作り方を変える場合だけです。まずデータセットを
取得します。各データセットの digest はレジストリにピン留めしてあるので、一致しないファイルは
採用せず拒否します。

```bash
admetus data fetch --endpoint dili
```

```bash
admetus train --endpoint dili --time-budget 600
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

手元のバンドルを digest のマニフェスト付きでリリース用にまとめます。同じバンドルを 2 回
パッケージすると、バイト単位で同一のアーカイブになります。

```bash
admetus models package --out dist/models
```

## 仕組み

エンドポイントごとに個別に学習します。データセット間で化合物も単位もアッセイも共有していないためです。

1. **公開された行をそのままパースする。** SMILES は RDKit に渡すだけで、他に何もしません。塩の
   除去も電荷の中和も重複除去もありません。したがって同じ分子を指す 2 行は 2 行のまま残り、
   分割の両側に入り得ます。どの程度起きるかは後述の「制限」に記載しています。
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
複数は実測で有害でした。各々の代償は [docs/benchmark.md](docs/benchmark.md) に記録しています。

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

サポートするインターフェースはコマンドラインです。パッケージは import でき `admetus.__version__`
は安定していますが、Python API は安定ではなく、パイプラインと一緒に変わります。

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
`ADMETUS_CACHE_DIR`、`ADMETUS_JOBS`。

## 出力列

エンドポイントごとに 2 列を行の末尾に追記し、ファイル全体に対して `admetus_error` 列を 1 つ
足します。したがって `admetus predict --all` は予測列 58 列とエラー列 1 列を追加します。

| 列 | 意味 |
|---|---|
| `<key>` | 予測値。fold モデル間の平均。分類では LightGBM が出す確率で、**校正はしていません**。回帰では公開されている尺度の上での値 |
| `<key>_ens_sd` | fold アンサンブル間の不一致。log 尺度のエンドポイントでは `<key>_sd_log10` という名前になる。log 値の標準偏差は公開単位での標準偏差ではないため |
| `admetus_error` | その分子を使えなかった理由。使えた場合は空 |

`--column-prefix` はすべてに接頭辞を付けるので、自分の列との衝突を構造的に不可能にできます。

以前はここに適用領域フラグと conformal 予測区間がありました。どちらも削除しました。実測すると
フラグは 29 エンドポイント中 16 で情報を持たず（`dili` は水を圏内と判定しました）、区間は回帰 9
エンドポイント中 8 で過剰にカバーし使用に耐えませんでした。どちらも要件になく、安全装置に見えて
そうでない列は、列が無いより悪いからです。

`<key>_ens_sd` をあえて「信頼度」と呼んでいません。これは fold ごとのモデルがどれだけ食い違うかを
測るもので、不確かさの一成分にすぎず、分類では予測値そのものの関数にほぼなってしまいます。

## エンドポイント

29 エンドポイント。印の無い 22 件が Therapeutics Data Commons の ADMET ベンチマークグループの
データセットで、後述の公式プロトコルを実行できるのはこの 22 件です。† を付けた 7 件は、公開された
分割の無い別の公開データセットです。

| 領域 | エンドポイント |
|---|---|
| 吸収 | `caco2`, `pampa`†, `hia`, `pgp`, `bioavailability` |
| 分布 | `lipophilicity`, `solubility`, `bbb`, `ppbr`, `vdss` |
| 代謝 | `cyp1a2_veith`†, `cyp2c9_veith`, `cyp2c19_veith`†, `cyp2d6_veith`, `cyp3a4_veith`, `cyp2c9_substrate`, `cyp2d6_substrate`, `cyp3a4_substrate` |
| 排泄 | `half_life`, `clearance_hepatocyte`, `clearance_microsome` |
| 毒性 | `ld50`, `herg`, `herg_karim`†, `ames`, `dili`, `carcinogens`†, `skin_reaction`†, `tox21_nr_ar`† |

`admetus endpoints --json` が各エンドポイントの完全な説明を返します。単位・指標・追加する出力列・
ローカルにモデルがあるかどうかを含みます。

複数の列をまとめて読む前に知っておくべきことが 3 つあります。

- `herg` と `herg_karim` は同じアッセイの別キュレーションで、化合物が大きく重複しています。
  この 2 列は独立した証拠ではありません。実用の予測には 20 倍大きい `herg_karim` を、公開
  リーダーボードとの比較には `herg` を使ってください。
- CYP 阻害の 5 パネルは同じスクリーニングライブラリ由来なので、誤差も相関します。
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

これは `models-v0.1.0` リリースが出荷しているバンドルです。学習は
`admetus train --all --time-budget 240`、すなわち fold あたり 240 秒のチューニングで、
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

22 エンドポイント × 5 シードは実時間で数時間になるので、この実行はエンドポイントを分けて
プロセスに分散し、各レポートをマージできます。

```bash
python scripts/merge_benchmark_reports.py shard-1.json shard-2.json shard-3.json -o official.json
```

マージは、同じエンドポイントを採点した 2 つのレポートを拒否します（2 つの測定値のどちらかを選ぶ
ことは、このプロジェクトが数値に対して唯一しないことです）。また、シード・チューニングの有無・
fold あたりの予算・分割アーカイブの digest が食い違うシャードも拒否します。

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

## 設定

特徴量空間は全エンドポイントで 1 つです。Morgan 半径 6・2,048 ビットに 2 点および 3 点の
ファーマコフォアシグネチャを連結した 89,852 列で、選ぶ余地はなく、選ぶためのフラグもありません。

データセットの大きさから決まるものは 2 つだけ残っており、どちらも特徴量空間には触れません。
学習側が支えられる fold 数と、指標を点推定として読めない小ささかどうか（`low_confidence`）です。

| フラグ | 既定 | 変わるもの |
|---|---|---|
| `--folds` | 3 | 学習側の fold 数、つまりアンサンブルのメンバー数 |
| `--time-budget` | 900 | **1 fold** のチューニングの実時間上限（秒） |
| `--seed` | 0 | ホールドアウトの分割とチューナーのサンプラー |
| `--jobs` | 0 | LightGBM のスレッド数。0 は LightGBM に任せる |

## 制限

- **研究用途です。** これらは公開された ADMET 実測値に当てはめた統計モデルで、絞り込みや
  順位付けには役立ちます。アッセイの代わりにはならず、臨床判断や規制対応に使えることを検証した
  ものでもありません。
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
- **確率は校正していません。** 分類の列は LightGBM が出す確率そのものです。校正は試して削除
  しました。out-of-fold 予測に当てはめた Platt の傾きが `carcinogens` で -37.6 になり、順位を
  反転させました。
- **交差検証スコアには偏りがあり**、そのように記録しています。報告するのはホールドアウトの数値だけです。
- **小規模データセット。** 4 つのエンドポイントは化合物が 600 件未満で、テストセットが 120 分子を
  下回り、指標の区間が広くなります。これらには `low_confidence` の印が付きます。
- **探索空間は自動チューナーが持っています。** その `feature_fraction` のグリッドは 0.4 から始まり、
  非常に疎な二値行列には高すぎます。またチューナーは LightGBM 自身の希少列フィルタを無効にします。
  それを補うものはもうありません。この事実が正当化していた明示的な列枝刈りは、参照実装が枝刈りを
  しないこと、そして参照実装に合わせた方が実測で良かったことから削除しました。どの実行を
  どれと比較してよいかは [docs/benchmark.md](docs/benchmark.md) に書いてあります。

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

2 つの README は互いに照合されます。見出しの構成、コードブロックの中のコマンド、リンク、そして
表の数値セルすべてです。

```bash
python scripts/check_readme_pair.py
```

上の精度の表は手で書き換えるのではなく、バンドルから生成します。

```bash
python scripts/benchmark_tables.py --models-dir models --official docs/official-protocol-report.json
```

## 貢献

Issue と Pull Request を歓迎します。ここでのレビューが何を求めるかは、ほぼ 2 つの方針で
説明できます。どちらを出す前にも知っておく価値があります。

**参照実装が仕様です。** 特徴量化・分割・アンサンブル・出力を定義しているのは `models.py` と
`Carcinogens_Lagunin` ノートブックです。それを超えるものは追加であり、追加は依頼があり、さらに
実測で価値があると示されて初めて残ります。最初のブランチのレビュー指摘は、どれも
特徴量化→学習→予測の経路にはありませんでした。すべてその上に足した層にあり、それらの層の多くは
また消えています。各々の代償は [docs/benchmark.md](docs/benchmark.md) に記録しています。

**測っていない数値は入りません。** 精度の表はバンドルから生成し、2 つの README は同じ数値を持ち、
CI が数値セルを全件比較します。推定も、プレースホルダも、もっともらしい数字での穴埋めもしません。

そのうえで実務的な規則です。

- 2 つの README は一緒に変更します。それを確認するのが `scripts/check_readme_pair.py` です。
- テストはネットワークに触れてはいけません。データセットは同梱せず取得し、テストはフィクスチャを
  使います。
- 現在の挙動を主張しているテストは契約です。変更でテストが落ちたら、挙動とテストのどちらが
  間違っているかを判断し、どちらなのかをコミットメッセージに書いてください。
- `ruff`、行長 120 列。コミットメッセージは `<type>: <description>`。
- バグ報告は、実行したコマンドそのもの、`admetus doctor --json` の出力、プラットフォームと
  Python のバージョンが揃っていると一番役立ちます。

## 引用

Admetus が公開成果に寄与した場合は、ソフトウェアと、モデルの学習に使ったデータセットの両方を
引用してください。データセットごとの引用は
[docs/data-sources.md](docs/data-sources.md) にまとめてあります。

```bibtex
@software{admetus,
  title = {Admetus: ADMET property prediction from SMILES},
  author = {ytworks},
  year = {2026},
  url = {https://github.com/ytworks/Admetus}
}
```

## 参考文献

データは Therapeutics Data Commons のもので、Harvard Dataverse から取得しています。データセットの
出典・引用・ライセンスは [docs/data-sources.md](docs/data-sources.md) にまとめてあり、大半は
CC BY 4.0 です。

- Huang et al., *Therapeutics Data Commons: Machine Learning Datasets and Tasks for Drug Discovery
  and Development*, NeurIPS 2021. [arXiv:2102.09548](https://arxiv.org/abs/2102.09548)
- Huang et al., *Artificial intelligence foundation for therapeutic science*, Nature Chemical
  Biology, 2022. [doi:10.1038/s41589-022-01131-2](https://doi.org/10.1038/s41589-022-01131-2)
- Ke et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS 2017.
- Akiba et al., *Optuna: A Next-generation Hyperparameter Optimization Framework*, KDD 2019.
  [arXiv:1907.10902](https://arxiv.org/abs/1907.10902)
- Rogers and Hahn, *Extended-Connectivity Fingerprints*, Journal of Chemical Information and
  Modeling, 2010.
- [RDKit](https://www.rdkit.org/) を化学情報処理に使っています。2D ファーマコフォアシグネチャも含みます。

## ライセンス

Apache-2.0。[LICENSE](LICENSE) を参照してください。公開しているモデルバンドルは
[docs/data-sources.md](docs/data-sources.md) に挙げたデータセットで学習しており、それらには
それぞれのライセンスがあります。
