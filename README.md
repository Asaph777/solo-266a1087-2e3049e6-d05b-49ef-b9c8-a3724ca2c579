# 分布式梯度聚合 API（单训练任务）

多卡混合精度训练的单任务聚合服务。各卡把**平均梯度分片**和**本卡样本数**按训练步上报；
收齐所有卡的所有分片后，按样本数加权做一次 SGD 更新。任一卡上报当前步梯度溢出，
整步在所有卡上跳过，权重不变。

纯 Python 实现：FastAPI + NumPy，无外部数据库，状态全部在进程内存中。

## 语义约定

| 主题 | 行为 |
| --- | --- |
| 乱序 | 上报可任意乱序，按 `(step, card_id, shard_id)` 归位 |
| 重传 | 同一卡同一片只计一次；重复上报返回 `duplicate`，先到的内容生效（first-wins） |
| 溢出 | 任一卡对当前步上报 `overflow=true`：清空本步缓冲、权重不变、立即推进到下一步 |
| 更新溢出 | 各卡梯度都有限，但加权求和中间量溢出：按精确算术重算最终权重。最终权重仍在该范围则正常更新（保留正负大梯度抵消后的余量）；任一分片最终权重超出 float64 范围则整步跳过 |
| 迟到旧步 | 属于旧步的普通分片一律拒绝（`409 stale_step`）；被跳过步的溢出通知保持幂等 |
| 未来步 | 上报步号大于当前步，拒绝（`409 future_step`），不影响当前状态 |
| 内存上限 | 内存只保留当前步的分片，最多 `num_cards × num_shards` 条；步进时整批释放 |
| 权重发布 | 每次 SGD 更新构造不可变新版本并原子切换；跳过步不发布新版本 |
| 下载快照 | `/weights` 在请求开始时拷贝当前最新整版权重，之后更新立即发布，无须等下载结束 |

加权聚合（每个分片独立计算）：

```
agg[shard] = Σ_card gradient[card,shard] * sample_count[card] / Σ_card sample_count[card]
w_new      = w_published - learning_rate * agg
```

### 溢出与跳步

跳步有两种来源，语义一致：**整步只推进一次**，权重与版本号都不变，`/submit` 与
`/status` 都报告该步 `skipped`，`/weights` 与 `/weights.npy` 继续返回上一版有效权重
和原版本号。

1. **显式溢出**：某张卡上报 `overflow=true`（该卡梯度本身非有限）。
2. **更新溢出**：所有上报梯度都是有限值，但按上面的公式算出的最终权重超出
   float64 有限范围。此时服务不直接采用可能已变成 `inf`/`NaN` 的中间结果，而是用
   精确有理数（整数）算术重算该步：
   - 若每个最终权重都仍落在 `±float64 max` 内，则**正常更新**。这保留了诸如
     `+MAX` 与 `-MAX` 相互抵消后剩下的有限量，即使 `count × gradient` 这类中间
     乘积已经溢出。
   - 若任一分片的最终权重超出范围，则整步跳过，发布上一版有效权重。

跳过步之后，训练端从该版有效权重继续下一步；迟到到已跳过步的普通分片仍按
`409 stale_step` 拒收，重复的溢出通知保持幂等。

精确重算按分片、逐权重进行，临时对象只与 `shard_size` 成正比。常规训练步（中间量
不溢出）全程使用 NumPy 批量运算。

## 本地配置

配置文件路径由环境变量 `AGG_CONFIG_PATH` 指定，默认 `config/task.json`：

```json
{
  "num_cards": 4,
  "shard_size": 2,
  "learning_rate": 0.1,
  "initial_weights": { "values": [1.0, 2.0, 3.0, 4.0] }
}
```

- `num_cards`：卡数（正整数）
- `shard_size`：每个分片长度（正整数；权重总长度必须能被它整除）
- `learning_rate`：学习率（正数）
- `initial_weights`：初始权重，三种写法
  - `{"values": [...]}`：直接给一维数组
  - `{"shape": 100, "fill": 0.0}`：按形状和填充值生成
  - `{"file": "weights.npy"}`：从相对/绝对路径的 `.npy` 文件加载（相对配置文件目录）

## 启动

### Docker Compose

```bash
docker compose up --build
```

配置目录以只读卷挂载进容器，改卡数/权重/分片/学习率后重启即可，无需重新构建镜像。
单 uvicorn worker 是有意为之：任务状态在进程内存中，多 worker 会各自持有独立状态。

### 本地运行

```bash
pip install -r requirements.txt
AGG_CONFIG_PATH=config/task.json uvicorn app.main:app --host 0.0.0.0 --port 8000
```

启动后交互文档在 `http://localhost:8000/docs`。

## API

### `POST /submit`

上报一个梯度分片或一次溢出通知。

普通分片：

```json
{
  "step": 0,
  "card_id": 2,
  "shard_id": 0,
  "sample_count": 128,
  "gradient": [0.13, -0.07]
}
```

溢出通知（`gradient` / `sample_count` 可省略）：

```json
{ "step": 0, "card_id": 2, "shard_id": 0, "overflow": true }
```

响应 `200`，`status` 取值：

- `accepted`：分片已收，本步尚未齐
- `duplicate`：重复上报，原内容保留
- `updated`：本卡本片收齐了全步，已完成一次加权 SGD 并发布新权重版本
- `skipped`：本步被跳过（显式溢出或更新结果超出 float64 范围），已推进到下一步；
  权重与版本号不变

错误：`409 stale_step` / `409 future_step` / `422` 各类参数与数值校验错误。

> 各卡梯度均为有限值时，`/submit` 不会发布 `inf`/`NaN` 权重。若最终权重确实超出
> float64 范围，整步按 `skipped` 处理，绝不会出现 `/submit` 成功但 `/weights`
> 报错、或 `/weights.npy` 下载到非有限值的状态。

### `GET /status`

训练端查询当前步进度与上一步结果：

```json
{
  "current_step": 1,
  "received_shards": 3,
  "expected_shards": 8,
  "overflow_cards": [],
  "weights_version": 1,
  "num_cards": 4,
  "num_shards": 2,
  "last_result": {
    "step": 0,
    "skipped": false,
    "num_cards": 4,
    "total_samples": 512,
    "old_version": 0,
    "new_version": 1
  }
}
```

跳过步的 `last_result.skipped` 为 `true`，其余可空字段为 `null`。

### `GET /weights`

返回请求开始时最新的**整版**权重（JSON 数组 + 版本号）。响应载荷是独立拷贝，
下载进行中发布的下一次更新不会改变本响应，也不会被下载阻塞。

### `GET /weights.npy`

同样的快照语义，返回 NumPy `.npy` 二进制，版本号在响应头 `X-Weights-Version`。

### `GET /health`

存活探针，附带当前步与版本摘要。

## 测试

```bash
pip install pytest httpx
python3 -m pytest tests/ -v
```

覆盖：完整加权更新、乱序、重传幂等/first-wins、并发重传、溢出全卡跳过、
溢出通知竞态、迟到旧步无效、未来步拒绝、参数校验、权重快照隔离、npy 下载、
配置加载与校验，以及所有分片梯度有限但中间量溢出的情形（可抵消时正常更新、
真正超出范围时整步跳过且两种下载保持上一版）。

## 目录结构

```
app/
  config.py       本地配置加载与校验
  schemas.py      请求模型
  aggregator.py   聚合核心（内存状态、加权 SGD、溢出/跳步）
  main.py         FastAPI 路由与异常处理
config/task.json  单任务配置
tests/            pytest 测试
Dockerfile
docker-compose.yml
```
